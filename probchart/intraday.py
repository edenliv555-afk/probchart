"""Intraday (hourly / 15-minute) probability models. Free Alpaca IEX bars.

Design chosen by walk-forward on TRAIN-era bars only (2022-01..2024-08-09), see intraday_research_report.md:
  features = the 7 daily-style features computed on the intraday bar series + 3 market-context features
             (SPY return since previous close, SPY last-bar return, stock-minus-SPY day return)
  model    = pooled logistic regression, same-session labels only
  "pre" model   = trained on TRAIN bars only, scored on bars from 2026-08-26 onward (out of sample for model selection)
  "final" model = TRAIN + those newer bars, used only for the live number
  display  = level re-centred on the last ~30 labelled sessions and shrunk toward that base rate (the raw model is
             over-confident: calibration slope 0.4-0.8 in the research)
TEST (2024-08-24..2025-08-24) and HOLDOUT (..2026-08-25) bars are never loaded.
"""
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NY = ZoneInfo("America/New_York")
HERE = Path(__file__).parent
CACHE = HERE / "intraday_cache"
START = "2026-08-26"
FRESH = date(2026, 8, 26)
SHRINK = 0.6
# tf: (alpaca timeframe, minutes per bar, horizons in bars)  -- 1H x 4 bars dropped: AUC < 0.5 on the fresh window
TFS = {"1H": ("1Hour", 60, [1, 2]), "15m": ("15Min", 15, [2, 4, 8])}
C_FROZEN = {"1H": 0.001, "15m": 0.0002}
BASE7 = ["r1", "r5", "r20", "rsi", "d200", "atr", "rng"]
COLS = BASE7 + ["spy_dret", "spy_r1", "rel_dret"]
LABELS = {
    "r1": ("שינוי בנר האחרון", lambda v: f"{v*100:+.2f}%", "התנועה בנר האחרון"),
    "r5": ("שינוי 5 נרות", lambda v: f"{v*100:+.2f}%", "התנועה ב-5 הנרות האחרונים"),
    "r20": ("שינוי 20 נרות", lambda v: f"{v*100:+.2f}%", "התנועה ב-20 הנרות האחרונים"),
    "rsi": ("RSI (14 נרות)", lambda v: f"{v:.0f}", "מדד מומנטום 0–100. מעל 70 'קנוי יתר', מתחת ל-30 'מכור יתר'"),
    "d200": ("מרחק מממוצע 200 נרות", lambda v: f"{v*100:+.1f}%", "כמה המחיר מעל/מתחת לממוצע של 200 הנרות האחרונים"),
    "atr": ("תנודתיות הנר (ATR)", lambda v: f"{v*100:.2f}%", "כמה המניה זזה בנר רגיל"),
    "rng": ("מיקום בטווח 20 נרות", lambda v: f"{v*100:.0f}% מהטווח", "0% = בתחתית, 100% = בשיא של 20 הנרות האחרונים"),
    "spy_dret": ("השוק (SPY) מאז הסגירה הקודמת", lambda v: f"{v*100:+.2f}%", "כיוון השוק הכללי היום. הגורם היחיד שהוסיף ערך בבדיקות"),
    "spy_r1": ("השוק (SPY) בנר האחרון", lambda v: f"{v*100:+.2f}%", "התנועה של השוק הכללי בנר האחרון"),
    "rel_dret": ("המניה מול השוק היום", lambda v: f"{v*100:+.2f}%", "כמה המניה חזקה/חלשה מהשוק מאז הסגירה הקודמת"),
}
state = {tf: {"ready": False, "msg": "ממתין", "models": {}, "stats": {}, "bpd": None, "nsym": ""} for tf in TFS}
_cache = {}


def fetch(sym, tf):
    kid, sec = os.getenv("ALPACA_API_KEY_ID"), os.getenv("ALPACA_SECRET_KEY")
    if not kid or not sec:
        raise ValueError("חסרים מפתחות Alpaca")
    rows, tok = [], None
    while True:
        url = (f"https://data.alpaca.markets/v2/stocks/{sym}/bars?timeframe={TFS[tf][0]}&start={START}T00:00:00Z"
               f"&adjustment=split&feed=iex&limit=10000" + (f"&page_token={tok}" if tok else ""))
        req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    j = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 4:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        rows += j.get("bars") or []
        tok = j.get("next_page_token")
        if not tok:
            break
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d.index = pd.to_datetime(d["t"]).dt.tz_convert(NY).dt.tz_localize(None)
    d = d.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})[
        ["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return d.between_time("09:00" if tf == "1H" else "09:30", "15:59")


def get(sym, tf, max_age=30):
    hit = _cache.get((sym, tf))
    if hit and time.time() - hit[0] < max_age:
        return hit[1]
    d = fetch(sym, tf)
    if d is None or d.empty:
        raise ValueError(f"אין נתוני {tf} עבור {sym}")
    _cache[(sym, tf)] = (time.time(), d)
    return d


def _safe(sym, tf):
    try:
        return get(sym, tf, max_age=3600)
    except Exception:
        return None


def feats_ix(d, spy):
    """Same 7 columns as the daily model, on the bar series, plus market context. Uses only bars <= t."""
    c, hi, lo = d["Close"], d["High"], d["Low"]
    f = pd.DataFrame(index=d.index)
    f["r1"] = c.pct_change().clip(-0.3, 0.3)
    f["r5"] = c.pct_change(5).clip(-0.5, 0.5)
    f["r20"] = c.pct_change(20).clip(-0.7, 0.7)
    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["d200"] = (c / c.rolling(200).mean() - 1).clip(-0.8, 0.8)
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.rolling(14).mean() / c
    rlo, rhi = c.rolling(20).min(), c.rolling(20).max()
    f["rng"] = (c - rlo) / (rhi - rlo + 1e-9)

    def dret(x):
        day = x.index.normalize()
        prev = x["Close"].groupby(day).last().shift(1)
        return x["Close"] / pd.Series(prev.reindex(day).values, index=x.index) - 1

    dr = dret(d)
    sdr = dret(spy).reindex(d.index)
    f["spy_dret"] = sdr.clip(-0.2, 0.2)
    f["spy_r1"] = spy["Close"].pct_change().clip(-0.1, 0.1).reindex(d.index)
    f["rel_dret"] = (dr.clip(-0.4, 0.4) - sdr).clip(-0.4, 0.4)
    return f.replace([np.inf, -np.inf], np.nan)


def labels(d, tf, h):
    """1 if close[t+h] > close[t], same session only, target bar exactly h bars later in clock time."""
    mins = TFS[tf][1]
    day = pd.Series(d.index.normalize(), index=d.index)
    c = d["Close"]
    t = pd.Series(d.index.hour * 60 + d.index.minute, index=d.index)
    fwd = c.groupby(day).shift(-h) / c - 1
    ok = (t.groupby(day).shift(-h) - t) == h * mins
    return (fwd > 0).astype(float).where(fwd.notna() & ok)


def _mk(tf):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_FROZEN[tf], max_iter=300))


def _train_bars(sym, tf):
    f = CACHE / f"{tf}_{sym}_train.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    return d[d.index <= pd.Timestamp("2024-08-09 23:59")]  # hard guard: nothing after TRAIN end


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def adjust(p, mdl):
    """Re-centre on recent base rate and shrink toward it (raw model is over-confident)."""
    pa = 1 / (1 + np.exp(-(_logit(np.asarray(p, dtype=float)) + mdl["off"])))
    return mdl["base"] + SHRINK * (pa - mdl["base"])


def build(tf, symbols, *_ignored):
    st = state[tf]
    st.update(ready=False, msg="טוען היסטוריית אימון...")
    spy_tr, spy_fr = _train_bars("SPY", tf), _safe("SPY", tf)
    if spy_tr is None or spy_fr is None:
        raise ValueError("חסרה היסטוריית SPY. הרץ את intraday_research.py להורדת נתוני אימון")
    with ThreadPoolExecutor(6) as ex:
        fresh = list(ex.map(lambda s: _safe(s, tf), symbols))
    seg_tr, seg_fr = {}, {}
    for s, fr in zip(symbols, fresh):
        tr = _train_bars(s, tf)
        if tr is not None and len(tr) > 2000:
            seg_tr[s] = (tr, feats_ix(tr, spy_tr))
        if fr is not None and len(fr) > 250:
            seg_fr[s] = (fr, feats_ix(fr, spy_fr))
    st["nsym"] = f"{len(seg_tr)} מניות באימון, {len(seg_fr)} בבדיקה"
    st["bpd"] = int(np.median([len(g) for d, _ in seg_fr.values() for _, g in d.groupby(d.index.date)]))
    for h in TFS[tf][2]:
        st["msg"] = f"מאמן {tf} אופק {h}..."

        def rows(seg):
            parts = []
            for s, (d, f) in seg.items():
                g = f[COLS].copy()
                g["y"] = labels(d, tf, h)
                g["day"] = d.index.normalize()
                parts.append(g.dropna())
            return pd.concat(parts)

        a_tr, a_fr = rows(seg_tr), rows(seg_fr)
        if len(a_tr) < 5000 or len(a_fr) < 500:
            continue
        m_pre = _mk(tf).fit(a_tr[COLS], a_tr["y"])
        both = pd.concat([a_tr, a_fr])
        m_fin = _mk(tf).fit(both[COLS], both["y"])
        P, Y = m_pre.predict_proba(a_fr[COLS])[:, 1], a_fr["y"].values
        B = np.full(len(Y), a_tr["y"].mean())
        last_days = sorted(a_fr["day"].unique())[-30:]
        k30 = a_fr["day"].isin(last_days).values
        base = float(Y[k30].mean())
        off = float(_logit(base) - _logit(P[k30].mean()))
        idx = np.digitize(P, np.arange(0.3, 0.8, 0.05))
        calib = []
        for i in np.unique(idx):
            k = idx == i
            if k.sum() >= 150:
                calib.append({"pred": round(float(P[k].mean()) * 100, 1), "actual": round(float(Y[k].mean()) * 100, 1), "n": int(k.sum())})
        st["models"][h] = {"pre": m_pre, "final": m_fin, "off": off, "base": base}
        st["stats"][h] = {"auc": round(float(roc_auc_score(Y, P)), 4), "brier": round(float(brier_score_loss(Y, P)), 5),
                          "brier_base": round(float(brier_score_loss(Y, B)), 5), "base_rate": round(float(Y.mean()) * 100, 1),
                          "n": int(len(Y)), "pmin": round(float(P.min()) * 100, 1), "pmax": round(float(P.max()) * 100, 1),
                          "calib": calib, "years": f"אימון על 2022–2024-08, בדיקה על {FRESH} עד היום (נתונים שלא שימשו לבחירת המודל) · {st['nsym']}"}
    st.update(ready=bool(st["models"]), msg="מוכן" if st["models"] else "אין מספיק נתונים")


def explain_ix(model, row, cols, top=6):
    sc, lr = model.steps[0][1], model.steps[1][1]
    vals = row[cols].astype(float).values
    z = sc.transform(vals.reshape(1, -1))[0]
    contrib = lr.coef_[0] * z
    logit = lr.intercept_[0] + contrib.sum()
    p = 1 / (1 + np.exp(-logit))
    out = []
    for c, v, k in zip(cols, vals, contrib):
        p0 = 1 / (1 + np.exp(-(logit - k)))
        lab, fmt, desc = LABELS[c]
        out.append({"label": lab, "value": fmt(v), "desc": desc, "pp": round(float((p - p0) * 100 * SHRINK), 2)})
    out.sort(key=lambda x: -abs(x["pp"]))
    return out[:top]


def analyze(sym, tf, h, ndays, verdict_fn, *_ignored):
    st = state[tf]
    if not st["ready"]:
        raise ValueError(f"מאמן את גרף {tf}: {st['msg']}")
    if h not in st["models"]:
        h = list(st["models"])[min(1, len(st["models"]) - 1)]
    sym = sym.upper().strip()
    df = get(sym, tf, max_age=30)
    spy = get("SPY", tf, max_age=30)
    F = feats_ix(df, spy)
    models = st["models"][h]
    prob = pd.Series(np.nan, index=df.index)
    ok = F[COLS].notna().all(axis=1)
    post = np.array([x >= FRESH for x in df.index.date]) & ok.values
    if post.any():
        prob[post] = adjust(models["pre"].predict_proba(F.loc[post, COLS])[:, 1], models)
    now_p, reasons = None, []
    if ok.iloc[-1]:
        now_p = float(adjust(models["final"].predict_proba(F[COLS].iloc[[-1]])[:, 1], models)[0])
        prob.iloc[-1] = now_p
        reasons = explain_ix(models["final"], F.iloc[-1], COLS)
    n = ndays * st["bpd"]
    c = df["Close"]
    lastp = float(c.iloc[-1])
    prevday = c[df.index.date < df.index[-1].date()]
    prev = float(prevday.iloc[-1]) if len(prevday) else lastp
    sig = float(c.pct_change().iloc[-300:].std()) * np.sqrt(h)
    bar_min = TFS[tf][1]
    ts = df.index[-1]
    left = (16 * 60 - (ts.hour * 60 + ts.minute + bar_min)) / bar_min
    now_ny = datetime.now(NY)
    note = None
    if ts.date() < now_ny.date() or now_ny.hour * 60 + now_ny.minute >= 16 * 60 or now_ny.weekday() >= 5:
        note = "השוק סגור כרגע: זו התחזית לפי הנר האחרון, והיא תתעדכן בפתיחה."
    elif left < h:
        note = f"נשארו בסשן רק {max(int(left), 0)} נרות, והאופק שבחרת חוצה את הסגירה. המודל נבנה לתנועות בתוך אותו יום בלבד."
    sel = slice(-n, None)
    ser = lambda s: [None if np.isnan(x) else round(float(x), 3) for x in s.iloc[sel]]
    stt = st["stats"][h]
    v = None if now_p is None else verdict_fn(now_p, stt, 0, False)
    return {
        "symbol": sym, "h": h, "tf": tf,
        "dates": [d.strftime("%m-%d %H:%M") for d in df.index[sel]],
        "close": ser(c), "sma50": ser(c.rolling(50).mean()), "sma200": ser(c.rolling(200).mean()),
        "prob": [None if np.isnan(x) else round(float(x) * 100, 1) for x in prob.iloc[sel]],
        "now": None if now_p is None else {"up": round(now_p * 100, 1), "down": round((1 - now_p) * 100, 1)},
        "price": lastp, "chg": round((lastp / prev - 1) * 100, 2), "src": "Alpaca (IEX)", "asof": now_ny.strftime("%H:%M:%S ET"),
        "stats": stt, "reasons": reasons,
        "tech": [{"group": "הערה", "title": "ניתוח טכני מפורט", "value": "", "tone": "neutral",
                  "text": "זמין בגרף היומי. בגרפים קצרים מוצגות רק הסיבות הסטטיסטיות. המספר מכויל מחדש לשיעור העלייה של 30 הימים האחרונים ומכווץ לכיוון 50% כי המודל הגולמי בטוח מדי בעצמו."}],
        "tech_score": 0, "adaptive": None,
        "range": [round(lastp * (1 - sig), 2), round(lastp * (1 + sig), 2), round(sig * 100, 2)],
        "verdict": v, "note": note,
    }
