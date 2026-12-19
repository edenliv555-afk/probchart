"""Live up/down probability chart. Standalone: does NOT touch bot.py / dashboard.py.
Run:  python probchart/app.py   ->  http://localhost:8090

Data: Sharadar cache (data_cache/sharadar_prices, 2021-08..2026-08) for history,
Alpaca (existing keys): SIP daily bars after the cache ends (15-min delayed, whole market), IEX for the live price.
No yfinance (CLAUDE.md rule).
Model: pooled logistic regression on the ~150 most liquid names, walk-forward by
year (train strictly before the test year) so the plotted probability line is
out-of-sample. Probability = P(close in N days > close today).
Known limits (shown in UI too): current-constituent universe (survivorship bias),
5-year window / one regime, costs not included -> probability != profit.
"""
import json
import pickle
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

import warnings

import numpy as np
import pandas as pd
import urllib.error
import urllib.request
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
try:
    from dotenv import load_dotenv
    load_dotenv(HERE.parent / ".env")
    from alpaca_data import get_alpaca_price
except Exception:  # alpaca optional
    def get_alpaca_price(symbol):
        return None

import adaptive as AD  # noqa: E402
from adaptive_vol_test import patched as _rules_with_vol  # adaptive library + 14 volume/delta rules (TRAIN test: neutral, by-the-book)
import longterm as LT  # noqa: E402
import intraday as IM  # noqa: E402

PORT = int(os.getenv("PORT", "8090"))
HOST = os.getenv("HOST", "127.0.0.1")  # cloud (Hugging Face Space): HOST=0.0.0.0 PORT=7860
HORIZONS = [1, 3, 5, 10]
FIRST_TEST_YEAR = 2023
STATS_CUTOFF = pd.Timestamp("2024-08-09")  # reliability numbers use TRAIN_A/B only (TEST/HOLDOUT stay untouched)
N_UNIVERSE = 150
SH = Path(os.getenv("SHARADAR_DIR", str(HERE.parent / "data_cache" / "sharadar_prices")))
FEATS = ["r1", "r5", "r20", "rsi", "d200", "atr", "rng"]  # no volume: Alpaca IEX volume != Sharadar volume
NY = ZoneInfo("America/New_York")

_lock = threading.Lock()
_state = {"ready": False, "msg": "מוריד נתונים...", "models": {}, "stats": {}}
_hist_cache = {}  # sym -> (ts, df)


GROUPS = {  # candidate building blocks from REGISTRY.md; each is tested one at a time vs the base set
    "H1": ["h1_e200", "h1_run", "h1_ext10"],
    "H4": ["h4_brk20", "h4_dist20h"],
    "H6": ["h6_atrrel", "h6_bbw"],
    "H8": ["h8_r60", "h8_r120"],
    "H10": ["h10_rs20", "h10_rs60"],
    "REG": ["mkt_d200", "mkt_r20"],
}


def feats(df, mkt=None):
    """All candidate columns. `mkt` = SPY close series (for H10 / REG), may be None."""
    c, hi, lo = df["Close"], df["High"], df["Low"]
    d = pd.DataFrame(index=df.index)
    d["r1"] = c.pct_change().clip(-0.3, 0.3)
    d["r5"] = c.pct_change(5).clip(-0.5, 0.5)
    d["r20"] = c.pct_change(20).clip(-0.7, 0.7)
    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    sma200 = c.rolling(200).mean()
    d["d200"] = (c / sma200 - 1).clip(-0.8, 0.8)
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    d["atr"] = atr / c
    rlo, rhi = c.rolling(20).min(), c.rolling(20).max()
    d["rng"] = (c - rlo) / (rhi - rlo + 1e-9)
    # H1: price vs long MA (EMA200, days in a row above SMA200, >10% above)
    d["h1_e200"] = (c / c.ewm(span=200, adjust=False).mean() - 1).clip(-0.8, 0.8)
    above = (c > sma200).astype(int)
    grp = (above != above.shift()).cumsum()
    d["h1_run"] = (above.groupby(grp).cumsum() * above).clip(upper=30).astype(float)
    d["h1_ext10"] = (d["d200"] > 0.10).astype(float)
    # H4: breakout above prior 20d high
    prior_hi = c.shift(1).rolling(20).max()
    d["h4_brk20"] = (c > prior_hi).astype(float)
    d["h4_dist20h"] = (c / prior_hi - 1).clip(-0.5, 0.5)
    # H6: volatility compression (ATR vs own 120d average, Bollinger width vs own 120d median)
    d["h6_atrrel"] = (atr / atr.rolling(120).mean()).clip(0, 3)
    bbw = c.rolling(20).std() / c.rolling(20).mean()
    d["h6_bbw"] = (bbw / bbw.rolling(120).median()).clip(0, 3)
    # H8: longer momentum
    d["h8_r60"] = c.pct_change(60).clip(-0.8, 1.5)
    d["h8_r120"] = c.pct_change(120).clip(-0.8, 2.5)
    # H10 + regime need the market series
    if mkt is not None:
        m = mkt.reindex(df.index).ffill()
        d["h10_rs20"] = (c.pct_change(20) - m.pct_change(20)).clip(-0.7, 0.7)
        d["h10_rs60"] = (c.pct_change(60) - m.pct_change(60)).clip(-1, 1.5)
        d["mkt_d200"] = (m / m.rolling(200).mean() - 1).clip(-0.5, 0.5)
        d["mkt_r20"] = m.pct_change(20).clip(-0.4, 0.4)
    return d.replace([np.inf, -np.inf], np.nan)


def sharadar_df(sym):
    f = SH / f"{sym}.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").drop_duplicates("date").set_index("date")
    k = d["closeadj"] / d["close"]
    return pd.DataFrame({"Open": d["open"] * k, "High": d["high"] * k, "Low": d["low"] * k,
                         "Close": d["closeadj"], "Volume": d["volume"].astype(float)})


def alpaca_bars(sym, start, feed="sip"):
    """Daily bars. Default feed = SIP (whole-market consolidated volume and prices; free plan allows it up to
    15 min ago, so end = now-16min). Falls back to IEX (~2% of market volume) if SIP is refused."""
    kid, sec = os.getenv("ALPACA_API_KEY_ID"), os.getenv("ALPACA_SECRET_KEY")
    if not kid or not sec:
        return None
    end = ""
    if feed == "sip":
        end = "&end=" + (datetime.now(timezone.utc) - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows, tok = [], None
    while True:
        url = (f"https://data.alpaca.markets/v2/stocks/{sym}/bars?timeframe=1Day&start={start}{end}"
               f"&adjustment=all&feed={feed}&limit=1000" + (f"&page_token={tok}" if tok else ""))
        req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    j = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 5:
                    time.sleep(2 * (attempt + 1))
                    continue
                if e.code in (401, 403, 422) and feed == "sip":
                    return alpaca_bars(sym, start, feed="iex")
                raise
        rows += j.get("bars") or []
        tok = j.get("next_page_token")
        if not tok:
            break
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d.index = pd.to_datetime(d["t"]).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    out = d.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})[
        ["Open", "High", "Low", "Close", "Volume"]].astype(float)
    out.attrs["feed"] = feed
    return out


def get_hist(sym, max_age=900):
    now = time.time()
    if os.getenv("CLOUD"):  # one batch run: keep everything downloaded in this run
        max_age = 1e9
    hit = _hist_cache.get(sym)
    if hit and now - hit[0] < max_age:
        return hit[1]
    df = sharadar_df(sym)
    if df is not None:  # splice Alpaca bars after the cache ends, rescaled so the join has no fake jump
        last = df.index[-1]
        tail = alpaca_bars(sym, last.strftime("%Y-%m-%d"))
        if tail is not None and last in tail.index:
            scale = df["Close"].iloc[-1] / tail.loc[last, "Close"]
            feed = tail.attrs.get("feed", "iex")
            tail = tail[tail.index > last].copy()
            df = df.copy()  # old part moves to the Alpaca (split- and dividend-adjusted) level, so the latest price is the real one
            df[["Open", "High", "Low", "Close"]] /= scale
            if abs(np.log(scale)) > 0.1:  # a split after the join: old share counts scale up; the dividend part (a few %) must not touch volume
                df["Volume"] *= scale
            df = pd.concat([df, tail])
            df.attrs["feed"] = feed
    else:
        df = alpaca_bars(sym, os.getenv("HIST_START", "2021-08-25"))  # cloud: no Sharadar files, longer Alpaca SIP history
    if df is None or df.empty:
        raise ValueError(f"אין נתונים עבור {sym}")
    df.attrs["fetched"] = datetime.now(NY)  # bars can only be complete up to this moment (SIP: 16 min earlier)
    _hist_cache[sym] = (now, df)
    return df


def _close_min(d):
    """Minutes after midnight (New York) of the regular close on date d: 13:00 on the NYSE early-close days
    (day after Thanksgiving, Dec 24, Jul 3 when they are trading days), else 16:00. Full holidays are not modelled:
    then there is no new bar either."""
    if d.month == 11 and d.weekday() == 4 and 22 <= d.day - 1 <= 28:  # Friday after the 4th Thursday
        return 13 * 60
    if (d.month, d.day) == (12, 24) and d.weekday() < 4:
        return 13 * 60
    if (d.month, d.day) == (7, 3) and d.weekday() < 4:
        return 13 * 60
    return 16 * 60


def _in_session(now=None):
    """Regular US session (weekday 9:30 to the close, New York)."""
    now = now or datetime.now(NY)
    m = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 30 <= m < _close_min(now.date())


def _news_cutoff(now=None):
    """Headlines after this time are ignored for the tone score: after 16:00 ET on a weekday it is that day's close,
    so the score logged after the close (and measured from that close) never uses after-hours news."""
    now = now or datetime.now(NY)
    cm = _close_min(now.date())
    if now.weekday() < 5 and now.hour * 60 + now.minute >= cm:
        return now.replace(hour=cm // 60, minute=cm % 60, second=0, microsecond=0)
    return now


def get_live(sym):
    if not _in_session():
        return (None, None)
    p = get_alpaca_price(sym)
    return (p, "Alpaca (IEX)") if p else (None, None)


PIT_ASOF = "2023-05-25"  # end of TRAIN_A: universe ranked only on liquidity known by then (no look at TEST/HOLDOUT-era prices)


def universe():
    """Top N_UNIVERSE names by average dollar volume measured on 2021-08..PIT_ASOF only (point-in-time ranking;
    still limited to names that exist today, so survivorship bias remains)."""
    cf = HERE / "universe_pit.json"
    key = f"{PIT_ASOF}|{N_UNIVERSE}"
    if cf.exists():
        j = json.load(open(cf))
        if j.get("key") == key:
            return j["syms"]
    cand = [x["symbol"] for x in json.load(open(HERE.parent / "liquid_universe.json")) if (SH / f"{x['symbol']}.parquet").exists()]
    score = {}
    for sym in cand:
        try:
            d = pd.read_parquet(SH / f"{sym}.parquet", columns=["date", "close", "volume"])
            d = d[pd.to_datetime(d["date"]) <= pd.Timestamp(PIT_ASOF)]
            if len(d) >= 300:
                score[sym] = float((d["close"] * d["volume"]).tail(250).mean())
        except Exception:
            pass
    syms = sorted(score, key=lambda k: -score[k])[:N_UNIVERSE]
    json.dump({"key": key, "syms": syms}, open(cf, "w"))
    return syms


def build():
    """Download universe, walk-forward train, collect honest OOS stats."""
    data = {}
    if os.getenv("CLOUD"):  # GitHub job: no licensed Sharadar files there, fetch Alpaca SIP in parallel
        def _g(sym):
            try:
                return sym, get_hist(sym)
            except Exception:
                return sym, None
        with ThreadPoolExecutor(4) as ex:
            pre = dict(ex.map(_g, universe()))
    for sym in universe():
        d = sharadar_df(sym)
        if d is None and os.getenv("CLOUD"):
            d = pre.get(sym)
        if d is not None and len(d) > 500:
            data[sym] = d
    mkt = get_hist("SPY")["Close"]
    frames = {s: feats(d, mkt) for s, d in data.items()}
    ckey = repr((max(d.index[-1] for d in data.values()).strftime("%Y-%m-%d"), sorted(data), HORIZONS, FEATS, "C0.005", STATS_CUTOFF))
    cf = HERE / "model_cache.pkl"
    try:
        if cf.exists():
            blob = pickle.load(open(cf, "rb"))
            if blob["key"] == ckey:
                _state["msg"] = "טוען מודלים שמורים..."
                LT.init(data, mkt)
                _state["universe_syms"] = list(data.keys())
                with _lock:
                    _state.update(models=blob["models"], stats=blob["stats"], ready=True, msg="מוכן")
                return _build_intraday(data)
    except Exception:
        pass
    years = sorted({y for f in frames.values() for y in f.index.year})
    test_years = [y for y in years if y >= FIRST_TEST_YEAR]
    models, stats = {}, {}
    for h in HORIZONS:
        _state["msg"] = f"מאמן מודל לאופק {h} ימים..."
        parts = []
        for s, f in frames.items():
            c = data[s]["Close"]
            y = (c.shift(-h) / c - 1 > 0).astype(float).where(c.shift(-h).notna())
            p = f.copy()
            p["y"] = y
            p["sym"] = s
            parts.append(p.dropna(subset=FEATS + ["y"]))
        allr = pd.concat(parts)
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.005, max_iter=300))
        models[h] = {}
        oos_p, oos_y, oos_b, oos_d = [], [], [], []
        for yr in test_years:
            tr = allr[allr.index < pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=20)]
            te = allr[allr.index.year == yr]
            if len(tr) < 10000 or te.empty:
                continue
            m = mk().fit(tr[FEATS], tr["y"])
            models[h][yr] = m
            oos_p.append(m.predict_proba(te[FEATS])[:, 1])
            oos_y.append(te["y"].values)
            oos_b.append(np.full(len(te), tr["y"].mean()))
            oos_d.append(te.index.values)
        models[h]["final"] = mk().fit(allr[FEATS], allr["y"])
        P, Y, B, Dd = map(np.concatenate, (oos_p, oos_y, oos_b, oos_d))
        keep = Dd <= np.datetime64(STATS_CUTOFF)
        P, Y, B = P[keep], Y[keep], B[keep]
        bins = np.arange(0.3, 0.8, 0.05)
        idx = np.digitize(P, bins)
        calib = []
        for i in np.unique(idx):
            mk_ = idx == i
            if mk_.sum() >= 200:
                calib.append({"pred": round(float(P[mk_].mean()) * 100, 1),
                              "actual": round(float(Y[mk_].mean()) * 100, 1), "n": int(mk_.sum())})
        stats[h] = {"auc": round(float(roc_auc_score(Y, P)), 4),
                    "brier": round(float(brier_score_loss(Y, P)), 5),
                    "brier_base": round(float(brier_score_loss(Y, B)), 5),
                    "base_rate": round(float(Y.mean()) * 100, 1), "n": int(len(Y)),
                    "pmin": round(float(P.min()) * 100, 1), "pmax": round(float(P.max()) * 100, 1),
                    "calib": calib, "years": "2023-01 עד 2024-08 (נתוני TRAIN בלבד)"}
    _state["msg"] = "בונה טבלאות לטווח ארוך..."
    LT.init(data, mkt)
    _state["universe_syms"] = list(data.keys())
    with _lock:
        _state.update(models=models, stats=stats, ready=True, msg="מוכן")
    try:
        pickle.dump({"key": ckey, "models": models, "stats": stats}, open(cf, "wb"))
    except Exception:
        pass
    _build_intraday(data)


def _build_intraday(data):
    if os.getenv("CLOUD"):
        return
    for tf_ in IM.TFS:
        try:
            IM.build(tf_, list(data.keys())[:60])
        except Exception as e:
            IM.state[tf_]["msg"] = f"שגיאה: {e}"


FEAT_INFO = {  # name: (Hebrew label, formatter, plain-language meaning)
    "r1": ("שינוי אתמול", lambda v: f"{v*100:+.1f}%", "התנועה של המניה ביום המסחר האחרון"),
    "r5": ("שינוי 5 ימים", lambda v: f"{v*100:+.1f}%", "התנועה בשבוע המסחר האחרון"),
    "r20": ("שינוי 20 ימים", lambda v: f"{v*100:+.1f}%", "התנועה בחודש המסחר האחרון"),
    "rsi": ("RSI פשוט (קלט המודל)", lambda v: f"{v:.0f}", "מדד מומנטום 0–100. מעל 70 'קנוי יתר', מתחת ל-30 'מכור יתר'"),
    "d200": ("מרחק מממוצע 200 יום", lambda v: f"{v*100:+.1f}%", "כמה המחיר מעל/מתחת לממוצע הארוך (מגמה כללית)"),
    "atr": ("תנודתיות יומית (ATR)", lambda v: f"{v*100:.1f}%", "כמה המניה זזה ביום רגיל"),
    "rng": ("מיקום בטווח 20 יום", lambda v: f"{v*100:.0f}% מהטווח", "0% = בתחתית חודש אחרון, 100% = בשיא"),
    "h1_e200": ("מרחק מ-EMA200", lambda v: f"{v*100:+.1f}%", "כמו הממוצע 200 אבל נותן משקל גדול יותר לימים אחרונים"),
    "h1_run": ("ימים רצופים מעל ממוצע 200", lambda v: f"{v:.0f}", "כמה ימים ברצף המחיר מעל הממוצע הארוך"),
    "h1_ext10": ("מעל 10% מהממוצע 200", lambda v: "כן" if v > 0.5 else "לא", "מניה 'מתוחה' הרחק מעל הממוצע"),
    "h4_brk20": ("פריצת שיא 20 יום", lambda v: "כן" if v > 0.5 else "לא", "האם היום נסגר מעל השיא של 20 הימים הקודמים"),
    "h4_dist20h": ("מרחק משיא 20 יום", lambda v: f"{v*100:+.1f}%", "כמה המחיר רחוק מהשיא האחרון"),
    "h6_atrrel": ("דחיסת תנודתיות (ATR)", lambda v: f"x{v:.2f}", "מתחת ל-1 = המניה רגועה מהרגיל, מעל 1 = סוערת מהרגיל"),
    "h6_bbw": ("רוחב בולינגר יחסי", lambda v: f"x{v:.2f}", "מתחת ל-1 = טווח מחירים צר מהרגיל (דחיסה)"),
    "h8_r60": ("מומנטום 60 יום", lambda v: f"{v*100:+.1f}%", "התנועה בכ-3 חודשים אחרונים"),
    "h8_r120": ("מומנטום 120 יום", lambda v: f"{v*100:+.1f}%", "התנועה בכ-6 חודשים אחרונים"),
    "h10_rs20": ("חוזק מול השוק (20 יום)", lambda v: f"{v*100:+.1f}%", "הביצוע של המניה פחות הביצוע של SPY בחודש האחרון"),
    "h10_rs60": ("חוזק מול השוק (60 יום)", lambda v: f"{v*100:+.1f}%", "הביצוע של המניה פחות SPY ב-3 חודשים"),
    "mkt_d200": ("מצב השוק (SPY מול ממוצע 200)", lambda v: f"{v*100:+.1f}%", "האם השוק כולו במגמת עלייה או ירידה"),
    "mkt_r20": ("שינוי השוק 20 יום", lambda v: f"{v*100:+.1f}%", "התנועה של SPY בחודש האחרון"),
}


def explain(model, row, cols, top=6):
    sc, lr = model.steps[0][1], model.steps[1][1]
    vals = row[cols].astype(float).values
    z = sc.transform(vals.reshape(1, -1))[0]
    contrib = lr.coef_[0] * z
    logit = lr.intercept_[0] + contrib.sum()
    p = 1 / (1 + np.exp(-logit))
    out = []
    for c, v, k in zip(cols, vals, contrib):
        p0 = 1 / (1 + np.exp(-(logit - k)))
        lab, fmt, desc = FEAT_INFO.get(c, (c, lambda x: f"{x:.2f}", ""))
        out.append({"label": lab, "value": fmt(v), "desc": desc, "pp": round(float((p - p0) * 100), 2)})
    out.sort(key=lambda x: -abs(x["pp"]))
    return out[:top]


def tech_analysis(df, h):
    """Descriptive chart reading (NOT the statistical model). Returns items + score."""
    c = df["Close"]
    last = float(c.iloc[-1])
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    items = []

    def add(group, title, value, tone, text):
        items.append({"group": group, "title": title, "value": value, "tone": tone, "text": text})

    if not np.isnan(sma200.iloc[-1]):
        d = last / sma200.iloc[-1] - 1
        slope = sma200.iloc[-1] / sma200.iloc[-21] - 1
        tone = "bull" if d > 0 and slope > 0 else ("bear" if d < 0 and slope < 0 else "neutral")
        add("מגמה", "מחיר מול ממוצע 200", f"{d*100:+.1f}%", tone,
            f"המחיר {'מעל' if d > 0 else 'מתחת ל'}ממוצע 200 יום והממוצע עצמו {'עולה' if slope > 0 else 'יורד'} — מגמה ארוכה {'חיובית' if tone == 'bull' else ('שלילית' if tone == 'bear' else 'מעורבת')}.")
    if not np.isnan(sma50.iloc[-1]):
        d50 = last / sma50.iloc[-1] - 1
        add("מגמה", "מחיר מול ממוצע 50", f"{d50*100:+.1f}%", "bull" if d50 > 0 else ("bear" if d50 < 0 else "neutral"),
            f"המחיר {'מעל' if d50 > 0 else 'מתחת ל'}ממוצע 50 יום — המגמה הבינונית {'חיובית' if d50 > 0 else 'שלילית'}.")
    if not (np.isnan(sma50.iloc[-1]) or np.isnan(sma200.iloc[-1])):
        gc = sma50.iloc[-1] > sma200.iloc[-1]
        add("מגמה", "ממוצע 50 מול 200", "מעל" if gc else "מתחת", "bull" if gc else ("bear" if sma50.iloc[-1] < sma200.iloc[-1] else "neutral"),
            "'צלב זהב' (ממוצע קצר מעל הארוך)" if gc else "'צלב מוות' (ממוצע קצר מתחת לארוך)")
    delta = c.diff()
    _gw = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]  # Wilder RSI, same as the chart
    _lw = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    rsi = np.nan if np.isnan(_lw) else ((100.0 if _gw > 0 else 50.0) if _lw == 0 else 100 - 100 / (1 + _gw / _lw))
    if not np.isnan(rsi):
        tone = "bear" if rsi > 70 else ("bull" if rsi < 30 else "neutral")
        txt = "קנוי יתר — לפעמים מקדים תיקון" if rsi > 70 else ("מכור יתר — לפעמים מקדים קפיצה" if rsi < 30 else "באזור ניטרלי, אין קיצוניות")
        add("מומנטום", "RSI (14)", f"{rsi:.0f}", tone, txt)
    r20 = c.iloc[-1] / c.iloc[-21] - 1
    add("מומנטום", "שינוי 20 ימים", f"{r20*100:+.1f}%", "bull" if r20 > 0.02 else ("bear" if r20 < -0.02 else "neutral"),
        "המניה עולה בחודש האחרון" if r20 > 0.02 else ("המניה יורדת בחודש האחרון" if r20 < -0.02 else "בלי כיוון ברור בחודש האחרון"))
    w = c.iloc[-252:]
    pos = (last - w.min()) / (w.max() - w.min() + 1e-9)
    add("מיקום", "מיקום בטווח שנה", f"{pos*100:.0f}%", "neutral",
        f"{(last / w.max() - 1) * 100:+.1f}% משיא השנה, {(last / w.min() - 1) * 100:+.1f}% מהשפל")
    hi20, lo20 = c.iloc[-21:-1].max(), c.iloc[-21:-1].min()
    hi60, lo60 = c.iloc[-61:-1].max(), c.iloc[-61:-1].min()
    add("תמיכה והתנגדות", "התנגדות קרובה (שיא סגירה 20/60 יום)", f"${hi20:.2f} / ${hi60:.2f}", "neutral",
        f"{(hi20 / last - 1) * 100:+.1f}% / {(hi60 / last - 1) * 100:+.1f}% מהמחיר")
    add("תמיכה והתנגדות", "תמיכה קרובה (שפל סגירה 20/60 יום)", f"${lo20:.2f} / ${lo60:.2f}", "neutral",
        f"{(lo20 / last - 1) * 100:+.1f}% / {(lo60 / last - 1) * 100:+.1f}% מהמחיר")
    ret = c.pct_change()
    sig = float(ret.iloc[-60:].std())
    ratio = float(ret.iloc[-20:].std() / ret.iloc[-120:].std())
    add("תנודתיות", "תנודה יומית טיפוסית", f"{sig*100:.1f}%", "neutral",
        f"התנודתיות האחרונה {'גבוהה' if ratio > 1.25 else ('נמוכה' if ratio < 0.8 else 'רגילה')} ביחס ל-6 חודשים (x{ratio:.2f})")
    bull = sum(i["tone"] == "bull" for i in items)
    bear = sum(i["tone"] == "bear" for i in items)
    n = bull + bear
    score = 0 if n == 0 else round((bull - bear) / max(n, 1) * 100)
    return items, score, sig * np.sqrt(h)


def verdict(prob, st, tech_score, tech_ok):
    base = st["base_rate"]
    pu = prob * 100
    edge = pu - base
    auc = st["auc"]
    skill = (st["brier_base"] - st["brier"]) / st["brier_base"] * 100
    bullets = [f"המערכת נבדקה על {st['n']:,} תחזיות מחוץ למדגם. AUC {auc} (0.50 = הטלת מטבע), והשיפור לעומת 'תמיד {base}%' הוא {skill:.2f}% בלבד."]
    if auc < 0.52:
        level, title = "none", "אין יתרון סטטיסטי מוכח"
        bullets.append(f"בממוצע מניות עולות ב-{base}% מהמקרים באופק הזה, וזה נכון גם לשוק כולו. המודל לא מצליח להבדיל בין ימים טובים לרעים, לכן {pu:.1f}% הוא בעיקר שיעור הבסיס. אל תבסס החלטה על המספר לבד.")
    elif abs(edge) < 2:
        level, title = "neutral", "ניטרלי: אין הטיה ברורה"
        bullets.append(f"הסיכוי קרוב לשיעור הבסיס ({base}%), הפרש של {edge:+.1f} נקודות בלבד.")
    elif edge > 0:
        level, title = "up", "יתרון קל לעלייה"
        bullets.append(f"הסיכוי גבוה ב-{edge:.1f} נקודות משיעור הבסיס ({base}%).")
    elif pu >= 50:
        level, title = "neutral", "פחות סיכוי לעלייה מהרגיל, אבל עדיין מעל 50%"
        bullets.append(f"הסיכוי נמוך ב-{abs(edge):.1f} נקודות משיעור הבסיס ({base}%), אבל הוא עדיין מעל 50%, כלומר עלייה נשארת התרחיש הסביר יותר.")
    else:
        level, title = "down", "יתרון קל לירידה"
        bullets.append(f"הסיכוי לעלייה ({pu:.1f}%) נמוך מ-50% וגם נמוך ב-{abs(edge):.1f} נקודות משיעור הבסיס ({base}%).")
    if tech_ok:
        agree = (edge > 0) == (tech_score > 0) and abs(tech_score) >= 20
        conflict = (edge > 0) != (tech_score > 0) and abs(tech_score) >= 20 and abs(edge) >= 2
        bullets.append(f"מצב הגרף בטווח קצר: {tech_score:+d}. " + ("הוא מסכים עם המודל." if agree else ("הוא סותר את המודל, סיבה להיזהר." if conflict else "אין הסכמה או סתירה ברורה.")))
    bullets.append("גם יתרון אמיתי הוא סטטיסטי בלבד: לא כולל עמלות והחלקה, ולא מבטיח רווח בעסקה בודדת.")
    return {"level": level, "title": title, "bullets": bullets, "edge": round(edge, 1), "skill": round(skill, 2)}


def stock_rules(df, mkt, h, st_base):
    """Per-stock adaptive panel: rules that were most reliable for THIS stock (shrunk), and whether they fire now."""
    try:
        R, valid = _rules_with_vol(df, mkt)
        c = df["Close"]
        fwd = c.shift(-h) / c - 1
        y = (fwd > 0).astype(float).where(fwd.notna())
        m = valid & y.notna()
        if m.sum() < 200:
            return None
        fit = AD.fit_stock(R[m].values, y[m].values, st_base)
        names = list(R.columns)
        now = R.iloc[[-1]].values
        p_now = float(AD.predict(fit, now)[0])
        rows = []
        for j, k in enumerate(fit["idx"]):
            rows.append({"name": names[k], "active": bool(R.iloc[-1, k]), "lift": round(float(fit["lift"][j]) * 100, 1),
                         "up_when": round(float(fit["pa"][j]) * 100, 1), "up_else": round(float(fit["pi"][j]) * 100, 1),
                         "n": int(fit["na"][j]), "t": round(float(fit["t"][j]), 1)})
        stats = json.loads((HERE / "adaptive_stats.json").read_text()).get(str(h)) if (HERE / "adaptive_stats.json").exists() else None
        return {"rows": rows, "p_now": round(p_now * 100, 1), "base": round(float(fit["base"]) * 100, 1), "oos": stats, "n_rules": len(names)}
    except Exception:
        return None


def market_weather(mkt):
    """Plain description of today's market (SPY): trend, 20d move, today's move, volatility."""
    if mkt is None or len(mkt) < 210:
        return None
    c = mkt.dropna()
    ma200 = float(c.rolling(200).mean().iloc[-1])
    r20 = float(c.iloc[-1] / c.iloc[-21] - 1)
    d1 = float(c.iloc[-1] / c.iloc[-2] - 1)
    vol = float(c.pct_change().iloc[-20:].std() * np.sqrt(252))
    above = float(c.iloc[-1]) > ma200
    state = "שוק עולה" if above and r20 > 0 else ("שוק יורד (מתחת לממוצע השנתי)" if (not above) and r20 < 0 else "שוק מעורב")
    return {"state": state, "above200": above, "d200": round((float(c.iloc[-1]) / ma200 - 1) * 100, 1), "r20": round(r20 * 100, 1), "r20_up": r20 > 0, "r20_dn": r20 < 0,
            "day": round(d1 * 100, 2), "vol": round(vol * 100), "down_day": d1 <= -0.005}


def vprofile(sym, start, end, bins=40):
    """Volume-by-price profile for a chosen date range (daily bars; each day's volume is spread evenly over its
    low-high range). Delta is a PROXY: each day's volume split into buy/sell by the close location in the day's range."""
    sym = sym.upper().strip()
    df = get_hist(sym).copy()
    sh = sharadar_df(sym)
    sh_end = sh.index[-1] if sh is not None else df.index[0]
    v = df["Volume"].astype(float).copy()
    tail = df.index > sh_end
    tail = tail & (df.attrs.get("feed") == "iex")
    if tail.sum() > 5 and sh is not None:  # IEX fallback only: IEX volume is a small share of consolidated, rescale via relative volume
        vt = v[tail]
        rv = (vt / vt.rolling(20, min_periods=5).mean().shift(1)).fillna(1.0)
        v[tail] = rv * float(sh["Volume"].iloc[-60:].mean())
    seg = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    if len(seg) < 2:
        return {"error": "טווח קצר מדי"}
    v = v.reindex(seg.index)
    lo, hi = float(seg["Low"].min()), float(seg["High"].max())
    edges = np.linspace(lo, hi + 1e-9, bins + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    buy, sell = np.zeros(bins), np.zeros(bins)
    cum = []
    run = 0.0
    for (d, r), vol in zip(seg.iterrows(), v.values):
        l, h, c_ = float(r["Low"]), float(r["High"]), float(r["Close"])
        k = np.where((edges[1:] > l) & (edges[:-1] < h))[0]
        if len(k) == 0:
            k = np.array([int(np.clip(np.searchsorted(edges, c_) - 1, 0, bins - 1))])
        w = vol / len(k)
        clv = 0.0 if h <= l else ((c_ - l) - (h - c_)) / (h - l)
        buy[k] += w * (1 + clv) / 2
        sell[k] += w * (1 - clv) / 2
        run += vol * clv
        cum.append(round(run / 1e6, 2))
    tot = buy + sell
    poc = int(tot.argmax())
    a_, b_, acc = poc, poc, tot[poc]
    while acc < 0.7 * tot.sum() and (a_ > 0 or b_ < bins - 1):
        up = tot[b_ + 1] if b_ < bins - 1 else -1
        dn = tot[a_ - 1] if a_ > 0 else -1
        if up >= dn:
            b_ += 1
            acc += tot[b_]
        else:
            a_ -= 1
            acc += tot[a_]
    last = float(seg["Close"].iloc[-1])
    pos = "מעל אזור הערך" if last > edges[b_ + 1] else ("מתחת לאזור הערך" if last < edges[a_] else "בתוך אזור הערך")
    delta = float(buy.sum() - sell.sum())
    return {"symbol": sym, "start": seg.index[0].strftime("%Y-%m-%d"), "end": seg.index[-1].strftime("%Y-%m-%d"), "n": int(len(seg)),
            "levels": [round(float(x), 4) for x in mid], "buy": [round(float(x) / 1e6, 3) for x in buy], "sell": [round(float(x) / 1e6, 3) for x in sell],
            "poc": round(float(mid[poc]), 4), "poc_i": int(poc), "vah": round(float(edges[b_ + 1]), 4), "val": round(float(edges[a_]), 4), "va": [int(a_), int(b_)],
            "last": round(last, 2), "pos": pos, "dist_poc": round((last / float(mid[poc]) - 1) * 100, 1),
            "delta_ratio": round(delta / float(tot.sum()) * 100, 1) if tot.sum() > 0 else 0.0, "cum_delta": cum[-1] if cum else 0,
            "ret": round(float(seg["Close"].iloc[-1] / seg["Close"].iloc[0] - 1) * 100, 1), "hi": round(hi, 2), "lo": round(lo, 2),
            "est": bool(tail.sum() > 5 and (seg.index > sh_end).any())}


def _regime(spy):
    try:
        import regime_test as RT
        return RT.market_state(spy)
    except Exception:
        return None


SECTOR_ETF = {"Technology": "XLK", "Communication Services": "XLC", "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP",
              "Energy": "XLE", "Financial Services": "XLF", "Healthcare": "XLV", "Industrials": "XLI", "Basic Materials": "XLB",
              "Real Estate": "XLRE", "Utilities": "XLU"}
INDUSTRY_ETF = {"Semiconductors": "SMH", "Semiconductor Equipment & Materials": "SMH", "Software - Application": "IGV",
                "Software - Infrastructure": "IGV", "Biotechnology": "XBI", "Banks - Regional": "KRE", "Oil & Gas E&P": "XOP"}
SECTOR_HE = {"Technology": "טכנולוגיה", "Communication Services": "תקשורת", "Consumer Cyclical": "צריכה מחזורית",
             "Consumer Defensive": "צריכה בסיסית", "Energy": "אנרגיה", "Financial Services": "פיננסים", "Healthcare": "בריאות",
             "Industrials": "תעשייה", "Basic Materials": "חומרי גלם", "Real Estate": "נדל\"ן", "Utilities": "תשתיות"}
ETF_HE = {"SMH": "שבבים", "IGV": "תוכנה", "XBI": "ביוטק", "KRE": "בנקים אזוריים", "XOP": "נפט וגז"}
_SECT = {}


def sector_of(sym):
    if not _SECT:
        try:
            t = pd.read_parquet(HERE.parent / "data_cache" / "sharadar_tickers_stocks.parquet", columns=["ticker", "sector", "industry"])
            _SECT.update({r.ticker: (r.sector, r.industry) for r in t.drop_duplicates("ticker").itertuples()})
        except Exception:
            try:  # cloud: small derived map shipped with the app
                _SECT.update({k: tuple(v) for k, v in json.load(open(HERE / "sectors.json")).items()})
            except Exception:
                _SECT["_"] = (None, None)
    return _SECT.get(sym, (None, None))


def sector_rs(sym, df, spy):
    """Stock vs its sector/industry ETF (21 and 63 trading days) and the ETF vs SPY (sector rotation). Prices: Alpaca SIP."""
    sec, ind = sector_of(sym)
    etf = INDUSTRY_ETF.get(ind) or SECTOR_ETF.get(sec)
    if not etf or etf == sym:
        return None
    e = get_hist(etf)["Close"].reindex(df.index).ffill()
    c, sp = df["Close"], spy.reindex(df.index).ffill()
    r = lambda x, n: float(x.iloc[-1] / x.iloc[-1 - n] - 1) * 100
    if len(c) < 70 or e.iloc[-64:].isna().any():
        return None
    line = c / e
    return {"etf": etf, "sector": ETF_HE.get(etf) or SECTOR_HE.get(sec, sec), "industry": ind,
            "rs21": round(r(c, 21) - r(e, 21), 1), "rs63": round(r(c, 63) - r(e, 63), 1),
            "etf_spy63": round(r(e, 63) - r(sp, 63), 1), "etf_r63": round(r(e, 63), 1),
            "line_up": bool(line.iloc[-1] > line.rolling(50).mean().iloc[-1])}


NEG_W = ["lawsuit", "class action", "downgrade", "halt", "probe", "investigation", "cut", "miss", "delay", "recall", "fraud",
         "subpoena", "warning", "plunge", "slump", "decline", "falls", "drops", "weak", "layoff", "sec charges", "restat", "ban", "tariff"]
POS_W = ["upgrade", "beat", "raise", "record", "wins", "partnership", "buyback", "repurchase", "approval", "approved", "surge",
         "jumps", "rally", "strong", "expands", "launch", "contract", "agreement", "selects", "outperform", "dividend increase"]
_news_cache = {}


def earnings_est(sym):
    """ESTIMATED report days from price/volume: days with a big stock-specific opening gap on unusual volume
    (both measured relative to SPY, quad-witching days excluded), at most one per ~40 sessions, last ~320 sessions.
    Next = same quarter last year + 364 days if found, else last + 91 days. Approximate (+-1 week)."""
    if sector_of(sym)[0] is None:
        return None, None, None
    df, spy = get_hist(sym), get_hist("SPY")

    def comp(x):
        v = x["Volume"]
        return v / v.rolling(50).median().shift(1), (x["Open"] / x["Close"].shift() - 1) * 100
    rv, gap = comp(df)
    srv, sgap = comp(spy)
    d = df.index[-320:]
    rvx = (rv / srv.reindex(df.index).ffill().clip(lower=0.5)).reindex(d)
    gx = (gap - sgap.reindex(df.index).fillna(0)).abs().reindex(d)
    q = np.array([(x.month in (3, 6, 9, 12) and 15 <= x.day <= 21 and x.weekday() in (3, 4)) for x in d])
    sc = (gx * np.sqrt(rvx.clip(lower=0))).fillna(0).values * (~q) * (rvx.fillna(0).values >= 1.6)
    picks = []
    for _ in range(5):
        i = int(sc.argmax())
        if sc[i] <= 0:
            break
        picks.append(d[i])
        sc[max(0, i - 40):i + 41] = 0
    if not picks:
        return None, None, None
    picks.sort()
    last = picks[-1]
    nxt = last + pd.Timedelta(days=91)
    today = pd.Timestamp(datetime.now(NY).date())
    while nxt < today - pd.Timedelta(days=3):
        nxt += pd.Timedelta(days=91)
    yr = [p_ for p_ in picks if abs((p_ + pd.Timedelta(days=364) - nxt).days) <= 12]
    if yr:
        nxt = yr[-1] + pd.Timedelta(days=364)
    while nxt.weekday() >= 5 or (nxt.month, nxt.day) in ((12, 25), (1, 1), (7, 4)):
        nxt += pd.Timedelta(days=1)
    return last, nxt, [p_.strftime("%Y-%m-%d") for p_ in picks]


def _tone(h):
    h = h.lower()
    return sum(w in h for w in POS_W) - sum(w in h for w in NEG_W)


_fh = {"t": 0.0, "cal": {}}


def earnings_cal(max_age=6 * 3600):
    """{symbol: sorted event days} from Finnhub's earnings calendar, ~130 days back to ~100 ahead, in 14-day windows
    (one request returns at most 1500 rows). Empty dict when there is no key or the service fails."""
    key = (os.getenv("FINNHUB_API_KEY") or "").strip().strip('"').strip("'")
    if not key:
        return {}
    if time.time() - _fh["t"] < max_age and _fh["cal"]:
        return _fh["cal"]
    today = datetime.now(NY).date()
    cal, ok = {}, False
    start = pd.Timestamp(today) - pd.Timedelta(days=130)
    while start <= pd.Timestamp(today) + pd.Timedelta(days=100):
        end = start + pd.Timedelta(days=13)
        url = (f"https://finnhub.io/api/v1/calendar/earnings?from={start:%Y-%m-%d}&to={end:%Y-%m-%d}&token={key}")
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                rows = json.loads(r.read()).get("earningsCalendar") or []
            ok = True
        except Exception:
            rows = []
        for x in rows:
            try:
                d = pd.Timestamp(x["date"])
            except Exception:
                continue
            if (x.get("hour") or "").lower() == "amc":  # after the close: the market reacts the next business day
                d += pd.offsets.BDay(1)
            cal.setdefault(str(x.get("symbol", "")).upper(), set()).add(d.normalize())
        start = end + pd.Timedelta(days=1)
    if ok:
        _fh.update(t=time.time(), cal={k: sorted(v) for k, v in cal.items()})
    return _fh["cal"]


def news(sym, max_age=900, pages=6):
    """Alpaca news (free, same key): last headlines with a simple keyword tone, plus an ESTIMATED earnings date:
    last report = the day with most earnings-related headlines in ~130 days; next = last + 91 days (approximate)."""
    sym = sym.upper().strip()
    hit = _news_cache.get(sym)
    if hit and time.time() - hit[0] < max_age and hit[2] >= pages:
        return hit[1]
    kid, sec = os.getenv("ALPACA_API_KEY_ID"), os.getenv("ALPACA_SECRET_KEY")
    if not kid or not sec:
        return None
    start = (datetime.now(timezone.utc) - timedelta(days=130)).strftime("%Y-%m-%dT%H:%M:%SZ")
    items, tok = [], None
    for _ in range(pages):
        url = (f"https://data.alpaca.markets/v1beta1/news?symbols={sym}&limit=50&sort=desc&start={start}"
               + (f"&page_token={tok}" if tok else ""))
        try:
            req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec})
            with urllib.request.urlopen(req, timeout=15) as r:
                j = json.loads(r.read())
        except Exception:
            break
        items += j.get("news") or []
        tok = j.get("next_page_token")
        if not tok:
            break
    now = datetime.now(timezone.utc)
    cut = pd.Timestamp(_news_cutoff())
    out_items = []
    tone7, n7 = 0, 0
    for n in items:
        t = pd.Timestamp(n["created_at"]).tz_convert(NY)
        h = n.get("headline") or ""
        tn = _tone(h)
        if t <= cut and (cut - t).days < 7:
            tone7 += tn
            n7 += 1
        if len(out_items) < 10:
            out_items.append({"t": t.strftime("%Y-%m-%d %H:%M"), "src": n.get("source", ""), "h": h, "url": n.get("url", ""), "tone": tn})
    last, nxt, picks = earnings_est(sym)
    # an explicit "reports ... results" headline beats the volume estimate for the most recent quarter
    no_w = ("project", "preview", "ahead of", "expect", " may ", "to report", "will report", "to announce", "date",
            "conference call", "schedule", "estimate", "consensus", "what to", "could", "options")
    for n in items:
        h = " " + (n.get("headline") or "").lower() + " "
        if ("results" in h and any(w in h for w in (" reports ", " announces ", " posts ", " delivers ")) and
                not any(w in h for w in no_w) and sector_of(sym)[0] is not None):
            t = pd.Timestamp(n["created_at"]).tz_convert(NY)
            d = pd.Timestamp(t.date()) + (pd.Timedelta(days=1) if t.hour >= 16 else pd.Timedelta(0))
            while d.weekday() >= 5:
                d += pd.Timedelta(days=1)
            if last is None or d > last + pd.Timedelta(days=3):
                last = d
                nxt = last + pd.Timedelta(days=91)
                while nxt.weekday() >= 5 or (nxt.month, nxt.day) in ((12, 25), (1, 1), (7, 4)):
                    nxt += pd.Timedelta(days=1)
            break
    src = "est"
    ev = earnings_cal().get(sym)
    if ev:
        today = pd.Timestamp(now.astimezone(NY).date())
        past, fut = [d for d in ev if d <= today], [d for d in ev if d > today]
        if past:
            last = past[-1]
        if fut:
            nxt, src = fut[0], "finnhub"
        elif past:
            nxt = last + pd.Timedelta(days=91)
            while nxt.weekday() >= 5:
                nxt += pd.Timedelta(days=1)
    days_to = None if nxt is None else int(np.busday_count(now.astimezone(NY).date(), nxt.date()))
    res = {"items": out_items, "n": len(items), "tone7": tone7, "n7": n7,
           "last_earn": last.strftime("%Y-%m-%d") if last is not None else None,
           "next_earn": nxt.strftime("%Y-%m-%d") if nxt is not None else None, "days_to": days_to, "earn_hist": picks, "earn_src": src}
    _news_cache[sym] = (time.time(), res, pages)
    return res


def _trend(c, fast, slow, slope_lag):
    """Textbook trend score in [-1,1]: price vs slow MA (0.4), fast MA vs slow MA (0.3), slow MA rising (0.3)."""
    f_, s_ = c.rolling(fast).mean(), c.rolling(slow).mean()
    if len(c) < slow + slope_lag or np.isnan(s_.iloc[-1]):
        return None
    x = (0.4 if c.iloc[-1] > s_.iloc[-1] else -0.4) + (0.3 if f_.iloc[-1] > s_.iloc[-1] else -0.3) \
        + (0.3 if s_.iloc[-1] > s_.iloc[-1 - slope_lag] else -0.3)
    return round(x, 1)


def mtf(df):
    """Multi-timeframe (weekly vs daily) trend, by the book. Weekly = 10/30-week MAs (Weinstein stage analysis)."""
    c = df["Close"]
    wk = c.resample("W-FRI").last().dropna()
    w, d = _trend(wk, 10, 30, 4), _trend(c, 50, 200, 10)
    if w is None or d is None:
        return None
    s30 = wk.rolling(30).mean()
    up30 = s30.iloc[-1] > s30.iloc[-5]
    above = wk.iloc[-1] > s30.iloc[-1]
    stage = ("שלב 2: מגמה עולה" if above and up30 else "שלב 4: מגמה יורדת" if not above and not up30
             else "שלב 3: היחלשות / טופ אפשרי" if not above and up30 else "שלב 1: בסיס / התאוששות אפשרית")
    if w >= 0.6 and d >= 0.6:
        al, tone = "שני הטווחים עולים: עסקה עם המגמה", "bull"
    elif w <= -0.6 and d <= -0.6:
        al, tone = "שני הטווחים יורדים: המגמה נגד קנייה", "bear"
    elif w >= 0.6 and d < 0.6:
        al, tone = "נסיגה בתוך מגמה שבועית עולה: לפי הספר אזור קנייה אם המחיר מתייצב", "neutral"
    elif w <= -0.6 and d > -0.6:
        al, tone = "עלייה נגד מגמה שבועית יורדת: זהירות, לרוב תיקון זמני", "neutral"
    else:
        al, tone = "אין מגמה ברורה באחד הטווחים לפחות: לחכות לכיוון", "neutral"
    return {"weekly": w, "daily": d, "stage": stage, "align": al, "tone": tone,
            "w_d30": round((wk.iloc[-1] / s30.iloc[-1] - 1) * 100, 1)}


def _vol60(sym, df):
    try:
        v = vprofile(sym, df.index[-60].strftime("%Y-%m-%d"), df.index[-1].strftime("%Y-%m-%d"))
        return {k: v[k] for k in ("pos", "delta_ratio", "dist_poc", "poc", "val", "vah")}
    except Exception:
        return None


def chart_data(sym, days):
    """Candles + indicators + key stats for the dashboard (daily bars)."""
    sym = sym.upper().strip()
    df = get_hist(sym).copy()
    price, src = get_live(sym)
    if price and df.index[-1].date() == datetime.now(NY).date() and abs(price / df["Close"].iloc[-1] - 1) < 0.3:
        df.loc[df.index[-1], "Close"] = price
        df.loc[df.index[-1], "High"] = max(df["High"].iloc[-1], price)
        df.loc[df.index[-1], "Low"] = min(df["Low"].iloc[-1], price)
    spy = get_hist("SPY")["Close"]
    sh = sharadar_df(sym)
    sh_end = sh.index[-1] if sh is not None else df.index[0]
    c, hi, lo, op, v = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
    sma = {n: c.rolling(n).mean() for n in (20, 50, 200)}
    sd20 = c.rolling(20).std(ddof=0)
    d = c.diff()
    _g, _l = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + _g / _l.replace(0, np.nan))).where(_l > 0, np.where(_g > 0, 100.0, 50.0))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    msig = macd.ewm(span=9, adjust=False).mean()
    # relative volume: one series with SIP (comparable with Sharadar); per source if we fell back to IEX
    rv = pd.Series(np.nan, index=df.index)
    segs = (df.index <= sh_end, df.index > sh_end) if df.attrs.get("feed") == "iex" else (df.index == df.index,)
    for seg in segs:
        vs = v[seg]
        if len(vs) > 5:
            rv[seg] = vs / vs.rolling(20, min_periods=5).mean().shift(1)
    _asof = df.attrs.get("fetched") or datetime.now(NY)
    if df.attrs.get("feed", "sip") == "sip":
        _asof = _asof - pd.Timedelta(minutes=16)  # free SIP data ends 15+ min before the request
    _cm = _close_min(_asof.date())
    _el = min(_asof.hour * 60 + _asof.minute, _cm) - (9 * 60 + 30)
    if df.index[-1].date() == _asof.date() and _asof.weekday() < 5 and _el < _cm - 9 * 60 - 30:
        # the last bar is today's, still in progress: project its volume to a full day (not shown in the first 15 minutes)
        rv.iloc[-1] = rv.iloc[-1] / (_el / (_cm - 9 * 60 - 30)) if _el >= 15 else np.nan
    sel = df.index >= df.index[-1] - pd.Timedelta(days=days)
    ser = lambda x, nd=3: [None if (x_ is None or np.isnan(x_)) else round(float(x_), nd) for x_ in x[sel]]
    spy_al = spy.reindex(df.index).ffill()
    first = df.index[sel][0]
    spy_scaled = spy_al / spy_al.loc[first] * c.loc[first]
    ret = lambda n: None if len(c) <= n else round(float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100, 1)
    r1d = c.pct_change()
    rs1 = r1d.iloc[-252:]
    rm = spy.pct_change().reindex(rs1.index)
    ok = rs1.notna() & rm.notna()
    beta = float(np.cov(rs1[ok], rm[ok])[0, 1] / np.var(rm[ok], ddof=1)) if ok.sum() > 100 else None
    hi52, lo52 = float(hi.iloc[-252:].max()), float(lo.iloc[-252:].min())
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    last = float(c.iloc[-1])
    levels = {"res60": round(float(hi.iloc[-61:-1].max()), 2), "sup60": round(float(lo.iloc[-61:-1].min()), 2),
              "res20": round(float(hi.iloc[-21:-1].max()), 2), "sup20": round(float(lo.iloc[-21:-1].min()), 2)}
    pats = []
    try:
        import patterns as PT
        pats = PT.latest(df)
    except Exception:
        pats = []
    return {
        "symbol": sym, "price": price or last, "src": src or "סגירה אחרונה", "chg": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
        "dates": [x.strftime("%Y-%m-%d") for x in df.index[sel]],
        "o": ser(op, 2), "h": ser(hi, 2), "l": ser(lo, 2), "c": ser(c, 2),
        "hx": {k: [None if np.isnan(x_) else round(float(x_), 2) for x_ in x.iloc[-756:]] for k, x in (("o", op), ("h", hi), ("l", lo), ("c", c))},
        "sma20": ser(sma[20], 2), "sma50": ser(sma[50], 2), "sma200": ser(sma[200], 2),
        "bbu": ser(sma[20] + 2 * sd20, 2), "bbl": ser(sma[20] - 2 * sd20, 2),
        "rsi": ser(rsi, 1), "macd": ser(macd, 3), "msig": ser(msig, 3), "mhist": ser(macd - msig, 3),
        "rv": ser(rv, 2), "v": ser(v, 0), "spy": ser(spy_scaled, 2), "levels": levels, "patterns": pats, "vol60": _vol60(sym, df), "mtf": mtf(df), "sect": sector_rs(sym, df, spy),
        "stats": {"r5": ret(5), "r21": ret(21), "r63": ret(63), "r126": ret(126), "r252": ret(252),
                  "hi52": round(hi52, 2), "lo52": round(lo52, 2), "from_hi": round((last / hi52 - 1) * 100, 1), "from_lo": round((last / lo52 - 1) * 100, 1),
                  "pos52": round((last - lo52) / (hi52 - lo52 + 1e-9) * 100), "beta": None if beta is None else round(beta, 2),
                  "atr": round(float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1] / last) * 100, 2), "rsi": round(float(rsi.iloc[-1]), 0),
                  "d200": None if np.isnan(sma[200].iloc[-1]) else round((last / float(sma[200].iloc[-1]) - 1) * 100, 1),
                  "d50": None if np.isnan(sma[50].iloc[-1]) else round((last / float(sma[50].iloc[-1]) - 1) * 100, 1),
                  "rv": None if np.isnan(rv.iloc[-1]) else round(float(rv.iloc[-1]), 2),
                  "rs3": None if len(c) < 64 else round((ret(63) or 0) - float(spy_al.iloc[-1] / spy_al.iloc[-64] - 1) * 100, 1)},
        "market": market_weather(spy), "regime": _regime(spy),
        "lag": int((spy.index > df.index[-1]).sum()), "last_bar": df.index[-1].strftime("%Y-%m-%d"),
    }


def analyze(sym, h, days):
    sym = sym.upper().strip()
    df = get_hist(sym).copy()
    price, src = get_live(sym)
    if price and df.index[-1].date() == datetime.now(NY).date() and abs(price / df["Close"].iloc[-1] - 1) < 0.3:
        df.loc[df.index[-1], "Close"] = price
    try:
        mkt = get_hist("SPY")["Close"]
    except Exception:
        mkt = None
    F = feats(df, mkt)
    models = _state["models"][h]
    prob = pd.Series(np.nan, index=df.index)
    for yr, m in models.items():
        if yr == "final":
            continue
        mask = (F.index.year == yr) & F[FEATS].notna().all(axis=1)
        if mask.any():
            prob[mask] = m.predict_proba(F.loc[mask, FEATS])[:, 1]
    last = F[FEATS].iloc[[-1]]
    now_p, reasons = None, []
    if last.notna().all(axis=1).iloc[0]:
        now_p = float(models["final"].predict_proba(last)[:, 1][0])
        prob.iloc[-1] = now_p
        reasons = explain(models["final"], F.iloc[-1], FEATS)
    items, tscore, sig_h = tech_analysis(df, h)
    adaptive = stock_rules(df, mkt, h, st_base=_state["stats"][h]["base_rate"] / 100)
    cut = df.index[-1] - pd.Timedelta(days=days)
    sel = df.index >= cut
    st = _state["stats"][h]
    c = df["Close"]
    lastp = float(c.iloc[-1])
    prev = float(c.iloc[-2]) if len(c) > 1 else lastp
    ser = lambda s: [None if np.isnan(x) else round(float(x), 3) for x in s[sel]]
    return {
        "symbol": sym, "h": h,
        "dates": [d.strftime("%Y-%m-%d") for d in df.index[sel]],
        "close": ser(c), "sma50": ser(c.rolling(50).mean()), "sma200": ser(c.rolling(200).mean()),
        "prob": [None if np.isnan(x) else round(float(x) * 100, 1) for x in prob[sel]],
        "now": None if now_p is None else {"up": round(now_p * 100, 1), "down": round((1 - now_p) * 100, 1)},
        "price": price or lastp, "chg": round((lastp / prev - 1) * 100, 2), "src": src or "סגירה אחרונה",
        "asof": datetime.now(NY).strftime("%H:%M:%S ET"), "stats": st,
        "reasons": reasons, "tech": items, "tech_score": tscore, "adaptive": adaptive, "market": market_weather(mkt),
        "range": [round(lastp * (1 - sig_h), 2), round(lastp * (1 + sig_h), 2), round(sig_h * 100, 1)],
        "verdict": None if now_p is None else verdict(now_p, st, tscore, True),
    }



# ----------------------------------------------------------------- daily scanner + live prediction log
LIVE_DIR = Path(os.getenv("LIVE_DIR", str(HERE / "live_log")))
_scan = {"rows": {}, "updated": None, "progress": 0, "total": 0, "busy": False}


def _row_for(sym, df, mkt):
    F = feats(df, mkt)
    last = F[FEATS].iloc[[-1]]
    if last.isna().any(axis=1).iloc[0]:
        return None
    R, valid = _rules_with_vol(df, mkt)
    c = df["Close"]
    out = {"symbol": sym, "price": round(float(c.iloc[-1]), 2), "chg": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
           "date": df.index[-1].strftime("%Y-%m-%d")}
    for h in (1, 5):
        p = float(_state["models"][h]["final"].predict_proba(last)[:, 1][0])
        fwd = c.shift(-h) / c - 1
        y = (fwd > 0).astype(float).where(fwd.notna())
        m = valid & y.notna()
        if m.sum() < 200:
            continue
        fit = AD.fit_stock(R[m].values, y[m].values, _state["stats"][h]["base_rate"] / 100)
        pa = float(AD.predict(fit, R.iloc[[-1]].values)[0])
        out[f"p{h}"] = round(p * 100, 1)
        out[f"nudge{h}"] = round((pa - fit["base"]) * 100, 2)
        out[f"pa{h}"] = round(pa * 100, 1)
        out[f"act{h}"] = [R.columns[k] for k in fit["idx"] if R.iloc[-1, k]]
    return out if "nudge5" in out else None


def _logged_dates():
    f = LIVE_DIR / "predictions.csv"
    if not f.exists():
        return set()
    return set(pd.read_csv(f, usecols=["date"])["date"].astype(str))


def maybe_log(rows):
    """Append today's (or the last closed bar's) predictions once. Append-only; never rewritten."""
    if not rows:
        return
    now = datetime.now(NY)
    bar = max(r["date"] for r in rows.values())
    closed = bar < now.strftime("%Y-%m-%d") or now.hour * 60 + now.minute >= 16 * 60 + 20
    if not closed or bar in _logged_dates():
        return
    LIVE_DIR.mkdir(exist_ok=True)
    recs = []
    for r in rows.values():
        if r["date"] != bar:
            continue
        for h in (1, 5):
            if f"nudge{h}" in r:
                recs.append({"date": bar, "logged_at": now.strftime("%Y-%m-%d %H:%M"), "sym": r["symbol"], "h": h,
                             "p_pooled": r[f"p{h}"], "nudge": r[f"nudge{h}"], "p_adaptive": r[f"pa{h}"],
                             "price": r["price"], "base": _state["stats"][h]["base_rate"]})
    f = LIVE_DIR / "predictions.csv"
    pd.DataFrame(recs).to_csv(f, mode="a", header=not f.exists(), index=False)


def resolve_outcomes():
    """For logged predictions whose horizon has passed, append realized outcome (append-only)."""
    pf, of = LIVE_DIR / "predictions.csv", LIVE_DIR / "outcomes.csv"
    if not pf.exists():
        return
    pr = pd.read_csv(pf)
    done = set()
    if of.exists():
        o = pd.read_csv(of)
        done = set(zip(o["date"].astype(str), o["sym"], o["h"]))
    new = []
    for (d, h), g in pr.groupby(["date", "h"]):
        rets = {}
        for s_ in g["sym"]:
            if (str(d), s_, int(h)) in done:
                continue
            try:
                c = get_hist(s_, max_age=3600)["Close"]
                i = c.index.searchsorted(pd.Timestamp(d))
                if c.index[i] == pd.Timestamp(d) and i + int(h) < len(c):
                    rets[s_] = float(c.iloc[i + int(h)] / c.iloc[i] - 1)
            except Exception:
                pass
        if rets:
            mk = float(np.mean(list(rets.values())))
            for s_, r_ in rets.items():
                new.append({"date": d, "sym": s_, "h": int(h), "ret": round(r_, 5), "up": int(r_ > 0), "mkt_ret": round(mk, 5)})
    if new:
        pd.DataFrame(new).to_csv(of, mode="a", header=not of.exists(), index=False)


def live_report():
    pf, of = LIVE_DIR / "predictions.csv", LIVE_DIR / "outcomes.csv"
    if not pf.exists():
        return {"n_pred": 0, "days": 0, "by_h": {}}
    pr = pd.read_csv(pf)
    out = {"n_pred": int(len(pr)), "days": int(pr["date"].nunique()), "by_h": {}}
    if not of.exists():
        return out
    m = pr.merge(pd.read_csv(of), on=["date", "sym", "h"])
    for h, g in m.groupby("h"):
        g = g.copy()
        g["ex"] = g["ret"] - g["mkt_ret"]
        res = {"matured": int(len(g)), "days": int(g["date"].nunique()), "up_rate": round(float(g["up"].mean()) * 100, 1),
               "base": round(float(g["base"].mean()), 1)}
        g["q"] = g.groupby("date")["nudge"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) if len(x) >= 20 else np.nan)
        if g["q"].notna().any():
            qs = g.groupby("q").agg(n=("up", "size"), up=("up", "mean"), ex=("ex", "mean"))
            res["quintiles"] = [{"q": int(i), "n": int(r.n), "up": round(float(r.up) * 100, 1), "ex": round(float(r.ex) * 100, 3)} for i, r in qs.iterrows()]
        out["by_h"][str(int(h))] = res
    return out


# ------------------------------------------------------------------ lean score ("by the book"), single source for UI + live log
def _cl(x, m):
    if x is None or not np.isfinite(x):  # min(1, nan) == 1 would turn a missing input fully bullish
        return 0.0
    return max(-1.0, min(1.0, x / m))


def _f1(x, nd=1):
    return f"{'+' if x > 0 else ''}{x:.{nd}f}"


def lean_from(a, b, c, nw):
    """Weighted 'by the book' lean score in [-1,1] from the dashboard pieces. Same logic the page shows."""
    sig = []
    base = a["stats"]["base_rate"]
    up = a["now"]["up"] if a.get("now") else None
    tilt = 0 if up is None else up - base
    sig.append({"n": "הסתברות קצרת טווח (מודל סטטיסטי)", "s": 0 if up is None else _cl(tilt, 5), "w": 0 if up is None else 0.5,
                "v": "--" if up is None else f"{up:.1f}% מול {base:.1f}% בממוצע", "d": "המודל לא הוכח כמבדיל, לכן משקלו נמוך"})
    ts = a.get("tech_score", 0)
    sig.append({"n": "ניתוח טכני של הגרף", "s": _cl(ts, 100), "w": 1.5, "v": f"ציון {'+' if ts > 0 else ''}{ts}",
                "d": "מחיר מול ממוצעים, מומנטום, תמיכה והתנגדות"})
    pats = c.get("patterns") or []
    if pats:
        net = sum((1 if x["direction"] == "bull" else -1) * (1 if x["age_bars"] <= 3 else 0.5) for x in pats)
        sig.append({"n": "תבניות בגרף", "s": _cl(net, 2), "w": 1, "v": " · ".join(x["name_he"] for x in pats),
                    "d": "לפי הספר, נוצרו ב-10 הימים האחרונים. לא הוכחו סטטיסטית"})
    mt = c.get("mtf")
    if mt:
        sig.append({"n": "מגמה שבועית (טווח גבוה)", "s": mt["weekly"], "w": 1.5, "v": f"{mt['stage']} · {_f1(mt['w_d30'])}% מממוצע 30 שבועות",
                    "d": "לפי הספר: עדיף לסחור עם המגמה השבועית ולא נגדה"})
    sx = c.get("sect")
    if sx:
        sig.append({"n": f"חוזק מול הסקטור ({sx['etf']})", "s": _cl(_cl(sx["rs63"], 15) * 0.6 + _cl(sx["rs21"], 8) * 0.4 + (0.15 if sx["line_up"] else -0.15), 1),
                    "w": 1, "v": f"3 חודשים {_f1(sx['rs63'])}% · חודש {_f1(sx['rs21'])}%", "d": "לפי הספר: מניה מובילה חזקה מהמניות הדומות לה"})
        sig.append({"n": f"הסקטור מול השוק ({sx['sector']})", "s": _cl(sx["etf_spy63"], 10), "w": 0.5,
                    "v": f"{sx['etf']} {_f1(sx['etf_spy63'])}% מול SPY ב-3 חודשים", "d": "רוטציה: כסף שנכנס לסקטור עוזר לכל המניות בו"})
    if nw and nw.get("n7", 0) >= 3:
        sig.append({"n": "טון החדשות (7 ימים)", "s": _cl(nw["tone7"], 4), "w": 0.5, "v": f"{nw['n7']} כתבות · טון {'+' if nw['tone7'] > 0 else ''}{nw['tone7']}",
                    "d": "ספירת מילים חיוביות ושליליות בכותרות. גס מאוד, משקל נמוך"})
    vv = c.get("vol60")
    if vv:
        ps = 0.5 if vv["pos"] == "מעל אזור הערך" else (-0.5 if vv["pos"] == "מתחת לאזור הערך" else 0)
        sig.append({"n": "פרופיל נפח ודלתא (60 יום)", "s": _cl(ps + _cl(vv["delta_ratio"], 12) * 0.5, 1), "w": 1,
                    "v": f"{vv['pos']} · דלתא {_f1(vv['delta_ratio'])}%", "d": "לפי הספר: מחיר מעל אזור הערך וקונים שולטים = חיובי. לא הוכח סטטיסטית, והדלתא קירוב"})
    mk = c.get("market") or a.get("market")
    if mk:
        sig.append({"n": "מצב השוק (SPY)", "s": _cl((0.5 if mk["above200"] else -0.5) + (0.25 if mk.get("r20_up", mk["r20"] > 0) else (-0.25 if mk.get("r20_dn", mk["r20"] < 0) else 0))
                                                   + (-0.25 if mk["day"] <= -0.5 else (0.25 if mk["day"] >= 0.5 else 0)), 1),
                    "w": 1, "v": f"{mk['state']} · היום {_f1(mk['day'], 2)}%", "d": "SPY מעל ממוצע 200" if mk["above200"] else "SPY מתחת לממוצע 200"})
    if b and b.get("fund"):
        sig.append({"n": "דוחות כספיים (צמיחה ורווחיות)", "s": 1 if b["tier"] == "גבוה" else (-1 if b["tier"] == "נמוך" else 0), "w": 1.5,
                    "v": f"{b['score']}/100 · {b['tier']}", "d": "יחסית לכ-150 המניות הנזילות"})
    if b:
        f12 = next((h_ for h_ in b.get("hist", []) if h_.get("h") == "12 חודשים"), None)
        sig.append({"n": "תמונת טווח ארוך", "s": ((0.7 if f12 and f12["up"] >= 70 else 0) if b.get("is_index") else _cl(b.get("pts", 0) - {"גבוה": 1, "נמוך": -1}.get(b.get("tier"), 0), 3)),
                    "w": 1, "v": b.get("label", ""), "d": f"בעבר {f12['up']}% מחלונות ה-12 חודשים הסתיימו בעלייה" if f12 else ""})
    for x in sig:
        x["s"] = round(float(x["s"]), 3)
        x["t"] = "bull" if x["s"] >= 0.25 else ("bear" if x["s"] <= -0.25 else "neutral")
    W = sum(x["w"] for x in sig)
    score = sum(x["w"] * x["s"] for x in sig) / W
    earn_soon = bool(nw and nw.get("days_to") is not None and 0 <= nw["days_to"] <= 7)
    if earn_soon:
        score *= 0.7
    score = round(score, 4)  # the published value; the label must come from the same number
    line = ("נטייה חזקה לקנייה" if score >= 0.45 else "נטייה לקנייה" if score >= 0.2 else "נטייה חזקה למכירה" if score <= -0.45
            else "נטייה למכירה" if score <= -0.2 else "ניטרלי: להחזיק / לחכות")
    return {"sig": sig, "score": round(score, 4), "line": line, "earn_soon": earn_soon}


def summary(sym, days=365, news_pages=6):
    sym = sym.upper().strip()
    get_hist(sym), get_hist("SPY")  # warm the cache once before the parallel parts

    def _b():
        df = get_hist(sym)
        price, _ = get_live(sym)
        try:
            return json.loads(json.dumps(LT.analyze_long(sym, df, get_hist("SPY")["Close"], price or float(df["Close"].iloc[-1])), default=_jdef))
        except Exception:
            return None

    def _nw():
        try:
            return news(sym, pages=news_pages)
        except Exception:
            return None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        fa, fb = ex.submit(analyze, sym, 5, 365), ex.submit(_b)
        fc, fn = ex.submit(lambda: json.loads(json.dumps(chart_data(sym, days), default=str))), ex.submit(_nw)
        a, b, c, nw = fa.result(), fb.result(), fc.result(), fn.result()
    try:
        import stock_prob as SP
        try:
            _r = SP.report(get_hist(sym), mkt=get_hist("SPY")["Close"])  # adds zr/beta/rr (move beyond the market)
        except TypeError:  # stock_prob without the mkt argument
            _r = SP.report(get_hist(sym))
        sp = json.loads(json.dumps(_r, default=_jdef))
    except Exception as e:
        sp = {"error": str(e)}
    return {"a": json.loads(json.dumps(a, default=_jdef)), "b": b, "c": c, "nw": nw, "lean": lean_from(a, b, c, nw), "sp": sp}


def _jdef(o):
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


LEAN_H = (1, 5, 10)


def lean_log_once():
    """Once per trading day after 16:20 ET: log the lean score of every universe stock (append-only), then resolve."""
    now = datetime.now(NY)
    f = LIVE_DIR / "lean_predictions.csv"
    if now.weekday() >= 5 or now.hour * 60 + now.minute < 16 * 60 + 20:
        return lean_resolve()
    spy_last = get_hist("SPY", max_age=900).index[-1].strftime("%Y-%m-%d")
    if spy_last != now.strftime("%Y-%m-%d"):
        return lean_resolve()  # holiday / no bar today
    if f.exists() and spy_last in set(pd.read_csv(f, usecols=["date"])["date"].astype(str)):
        return lean_resolve()
    LIVE_DIR.mkdir(exist_ok=True)
    recs = []
    for s_ in _state.get("universe_syms", []):
        try:
            r = summary(s_, 365, news_pages=1)
            if r["c"].get("dates", [""])[-1] != spy_last:
                continue
            L = r["lean"]
            rec = {"date": spy_last, "logged_at": now.strftime("%Y-%m-%d %H:%M"), "sym": s_, "price": r["c"]["price"],
                   "score": L["score"], "line": L["line"], "earn_soon": int(L["earn_soon"])}
            rec["sig"] = json.dumps({x["n"]: x["s"] for x in L["sig"]}, ensure_ascii=False)
            recs.append(rec)
        except Exception:
            pass
    if recs:
        pd.DataFrame(recs).to_csv(f, mode="a", header=not f.exists(), index=False)
    return lean_resolve()


def _lean_preds():
    f = LIVE_DIR / "lean_predictions.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["date"] = d["date"].astype(str)
    vf = LIVE_DIR / "lean_predictions_void.csv"
    if vf.exists():  # a whole logged day found invalid later (e.g. scored with an after-hours price): excluded everywhere
        d = d[~d["date"].isin(set(pd.read_csv(vf)["date"].astype(str)))]
    return d[[c for c in ["date", "sym", "price", "score", "line", "earn_soon", "sig"] if c in d.columns]]


_beta_cache = {}


def _beta_at(sym, date):
    """Point-in-time beta to SPY: daily returns of the 252 sessions up to and including `date` (needs 120+). 1.0 if unknown."""
    k = (sym, str(date))
    if k not in _beta_cache:
        b = 1.0
        try:
            t = pd.Timestamp(date)
            c = get_hist(sym, max_age=86400)["Close"]
            m = get_hist("SPY", max_age=86400)["Close"]
            r = pd.concat([c, m], axis=1, join="inner")
            r = r[r.index <= t].pct_change().dropna().iloc[-252:]
            if len(r) >= 120 and r.iloc[:, 1].var() > 0:
                b = float(r.iloc[:, 0].cov(r.iloc[:, 1]) / r.iloc[:, 1].var())
        except Exception:
            pass
        _beta_cache[k] = b
    return _beta_cache[k]


def _session_over(ts, asof=None):
    """True if the daily bar dated ts was a finished session when the data was downloaded (asof, New York time):
    its date is before that day, or the download was at least 30 min after that day's close."""
    asof = asof or datetime.now(NY)
    d = pd.Timestamp(ts).date()
    return d < asof.date() or (d == asof.date() and asof.hour * 60 + asof.minute >= _close_min(d) + 30)


def _outcomes_raw():
    """(all rows of lean_outcomes.csv, set of voided (date,h)). Rows are never edited; corrections are appended."""
    of = LIVE_DIR / "lean_outcomes.csv"
    o = pd.read_csv(of) if of.exists() else pd.DataFrame(columns=["date", "sym", "h", "ret", "spy_ret", "up"])
    o["date"] = o["date"].astype(str)
    vf = LIVE_DIR / "lean_outcomes_void.csv"
    void = set()
    if vf.exists():
        v = pd.read_csv(vf)
        void = set(zip(v["date"].astype(str), v["h"].astype(int)))
    return o, void


def lean_outcomes():
    """The valid outcome per (date,sym,h): the last row written; a voided (date,h) counts only once a correction row exists."""
    o, void = _outcomes_raw()
    if o.empty:
        return o
    n = o.groupby(["date", "sym", "h"])["ret"].transform("size")
    bad = [(d, int(h)) in void for d, h in zip(o["date"], o["h"])]
    o = o[~(pd.Series(bad, index=o.index) & (n == 1))]
    return o.drop_duplicates(["date", "sym", "h"], keep="last")


def lean_resolve():
    """Append realized returns (stock and SPY, close to close) once each horizon has passed and that session is over. Append-only."""
    pr = _lean_preds()
    if pr is None:
        return
    of = LIVE_DIR / "lean_outcomes.csv"
    done = set(zip(*[lean_outcomes()[k] for k in ("date", "sym", "h")])) if of.exists() else set()
    sdf = get_hist("SPY", max_age=3600)
    spy, s_at = sdf["Close"], sdf.attrs.get("fetched")
    new = []
    for (d, s_) in pr[["date", "sym"]].drop_duplicates().itertuples(index=False):
        need = [h for h in LEAN_H if (str(d), s_, int(h)) not in done]
        if not need:
            continue
        try:
            cdf = get_hist(s_, max_age=3600)
        except Exception:
            continue
        c, c_at = cdf["Close"], cdf.attrs.get("fetched")
        at = min([x for x in (s_at, c_at) if x is not None], default=None)  # the older download decides
        t = pd.Timestamp(d)
        if t not in c.index or t not in spy.index:
            continue
        i, j = c.index.get_loc(t), spy.index.get_loc(t)
        for h in need:
            if j + h >= len(spy):
                continue
            t2 = spy.index[j + h]  # the h-th market session after the prediction (a halted stock keeps the calendar)
            if t2 in c.index and _session_over(t2, at):
                r_ = float(c.loc[t2] / c.iloc[i] - 1)
                m_ = float(spy.iloc[j + h] / spy.iloc[j] - 1)
                new.append({"date": d, "sym": s_, "h": h, "ret": round(r_, 5), "spy_ret": round(m_, 5), "up": int(r_ > 0)})
    if new:
        pd.DataFrame(new).to_csv(of, mode="a", header=not of.exists(), index=False)


LEAN_ORDER = ["נטייה חזקה לקנייה", "נטייה לקנייה", "ניטרלי: להחזיק / לחכות", "נטייה למכירה", "נטייה חזקה למכירה"]


def lean_report():
    pr = _lean_preds()
    if pr is None:
        return {"n_pred": 0, "days": 0, "first": None, "by_h": {}, "today": []}
    out = {"n_pred": int(len(pr)), "days": int(pr["date"].nunique()), "first": str(pr["date"].min()), "last": str(pr["date"].max()), "by_h": {}}
    lastd = pr[pr["date"] == pr["date"].max()]
    out["today_counts"] = {k: int((lastd["line"] == k).sum()) for k in LEAN_ORDER}
    of = LIVE_DIR / "lean_outcomes.csv"
    if not of.exists():
        return out
    oc = lean_outcomes()
    m = pr.merge(oc, on=["date", "sym"])
    from scipy.stats import spearmanr
    m["beta"] = [_beta_at(s_, d_) for s_, d_ in zip(m["sym"], m["date"])]
    for h, g in m.groupby("h"):
        g = g.copy()
        # return beyond what the market move explains for this stock (beta x SPY): high-beta stocks do not "win" on up days
        g["ex"] = g["ret"] - g["beta"] * g["spy_ret"]
        # and net of the whole list's average that day: the list is equal-weight and SPY cap-weight, so a gap between them
        # (mega-caps leading) would push every bucket the same way and look like skill. The rank IC is unaffected.
        g["ex"] = g["ex"] - g.groupby("date")["ex"].transform("mean")
        g["uday"] = g.groupby("date")["up"].transform("mean")  # share of the whole list that rose that day = chance level
        keep = set(sorted(g["date"].unique())[::max(1, int(h))])  # non-overlapping dates for t
        rows = []
        for k in LEAN_ORDER:
            x = g[g["line"] == k]
            if len(x):
                dd = x.groupby("date").agg(ex=("ex", "mean"), up=("up", "mean"), base=("uday", "first"), n=("ex", "size"))
                ind = dd[dd.index.isin(keep)]["ex"]
                t = round(float(ind.mean() / (ind.std(ddof=1) / np.sqrt(len(ind)))), 2) if len(ind) >= 5 and ind.std(ddof=1) > 0 else None
                rows.append({"line": k, "n": int(len(x)), "days": int(len(dd)),
                             "up": round(float(dd["up"].mean()) * 100, 1), "base": round(float(dd["base"].mean()) * 100, 1),
                             "ret": round(float(x.groupby("date")["ret"].mean().mean()) * 100, 2),
                             "ex": round(float(dd["ex"].mean()) * 100, 2), "t": t})
        ics, dts = [], []
        for dt, x in g.groupby("date"):
            if len(x) >= 20:
                v = spearmanr(x["score"], x["ex"])[0]
                if not np.isnan(v):
                    ics.append(v)
                    dts.append(dt)
        ind = [v for v, dt in zip(ics, dts) if dt in keep]
        ic_t = round(float(np.mean(ind) / (np.std(ind, ddof=1) / np.sqrt(len(ind)))), 2) if len(ind) >= 5 and np.std(ind, ddof=1) > 0 else None
        out["by_h"][str(int(h))] = {"matured": int(len(g)), "days": int(g["date"].nunique()), "rows": rows,
                                     "all_up": round(float(g["up"].mean()) * 100, 1), "all_ret": round(float(g["ret"].mean()) * 100, 2),
                                     "ic": round(float(np.mean(ics)), 3) if ics else None, "ic_days": len(ics), "ic_t": ic_t, "ic_ind": len(ind),
                                     "unresolved": int(pr["date"].isin(set(oc.loc[oc["h"] == h, "date"])).sum() - len(g)),
                                     "sigs": _sig_report(g, int(h))}
    # one check mark rule for every component x horizon shown: two-sided 5% after Bonferroni, at least 20 independent days
    from scipy.stats import t as _tdist
    allr = [r for v in out["by_h"].values() for r in v["sigs"]]
    m_ = sum(1 for r in allr if r.get("kind", "stock") == "stock") or 1  # market-wide rows never get a mark: not counted
    for r in allr:
        need = float(_tdist.ppf(1 - 0.05 / (2 * m_), r["ind"] - 1)) if r.get("ind", 0) >= 20 else None
        r["t_need"] = round(need, 2) if need else None
        r["verdict"] = None if (need is None or r["ic_t"] is None) else ("ok" if r["ic_t"] >= need else ("inv" if r["ic_t"] <= -need else None))
    out["n_tests"] = m_
    return out


def _sig_report(g, h=1):
    """Per-component live check. Stock-specific signals: daily rank correlation (signal vs return over SPY) across stocks.
    Market-wide signals (same value for every stock that day): did the sign match SPY's direction, day by day.
    Significance (t) uses only every h-th date, so h-day outcomes do not overlap. hit% comes with its chance level ("base")."""
    from scipy.stats import spearmanr
    if "sig" not in g.columns:
        return []
    def _nm(n_):  # same component, per-stock label ("... (XLK)" / "... (SMH)") -> one row
        for base in ("חוזק מול הסקטור", "הסקטור מול השוק"):
            if n_.startswith(base):
                return base
        return n_
    S = pd.DataFrame([{_nm(k): v for k, v in json.loads(x).items()} if isinstance(x, str) else {} for x in g["sig"]], index=g.index)
    rows = []
    for n_ in S.columns:
        x = pd.DataFrame({"s": pd.to_numeric(S[n_], errors="coerce"), "ex": g["ex"], "spy": g["spy_ret"], "date": g["date"]}).dropna()
        if x.empty:
            continue
        per_day = x.groupby("date")["s"].nunique()
        if (per_day <= 1).mean() > 0.8:  # market-wide signal
            d = x.groupby("date").agg(s=("s", "first"), spy=("spy", "first"))
            d = d[d["s"].abs() >= 0.2]
            pu = float((d["spy"] > 0).mean()) if len(d) else 0.5
            base = float(np.where(d["s"] > 0, pu, 1 - pu).mean()) if len(d) else None
            rows.append({"n": n_, "kind": "market", "days": int(len(d)), "ind": int(len(d.iloc[::max(1, h)])), "ic": None, "ic_t": None,
                         "hit": round(float((np.sign(d["s"]) == np.sign(d["spy"])).mean()) * 100, 1) if len(d) else None,
                         "base": round(base * 100, 1) if base is not None else None, "obs": int(len(d))})
            continue
        cal = sorted(g["date"].unique())
        keep = set(cal[::max(1, h)])
        ics, dts = [], []
        for dt, y in x.groupby("date"):
            if len(y) >= 20 and y["s"].nunique() > 2:
                v = spearmanr(y["s"], y["ex"])[0]
                if not np.isnan(v):
                    ics.append(v)
                    dts.append(dt)
        ind = [v for v, dt in zip(ics, dts) if dt in keep]  # non-overlapping trading dates only
        strong = x[x["s"].abs() >= 0.3]
        t = None
        if len(ind) >= 5 and np.std(ind, ddof=1) > 0:
            t = round(float(np.mean(ind) / (np.std(ind, ddof=1) / np.sqrt(len(ind)))), 2)
        base = None
        if len(strong):
            pu = x.assign(u=(x["ex"] > 0).astype(float)).groupby("date")["u"].mean()
            pd_ = strong["date"].map(pu)
            base = round(float(np.where(strong["s"] > 0, pd_, 1 - pd_).mean()) * 100, 1)
        rows.append({"n": n_, "kind": "stock", "days": len(ics), "ind": len(ind), "ic": round(float(np.mean(ics)), 3) if ics else None, "ic_t": t,
                     "hit": round(float((np.sign(strong["s"]) == np.sign(strong["ex"])).mean()) * 100, 1) if len(strong) else None,
                     "base": base, "obs": int(len(strong))})
    rows.sort(key=lambda r: -(r["ic"] if r["ic"] is not None else -9))
    return rows


def lean_loop():
    while not _state["ready"]:
        time.sleep(5)
    while True:
        try:
            lean_log_once()
        except Exception:
            pass
        try:
            import hfsync
            hfsync.push(LIVE_DIR)
        except Exception:
            pass
        time.sleep(900)


def scan_once():
    syms = _state.get("universe_syms", [])
    mkt = get_hist("SPY")["Close"]
    _scan.update(busy=True, progress=0, total=len(syms))
    rows = {}
    for i, s_ in enumerate(syms):
        try:
            r = _row_for(s_, get_hist(s_, max_age=900), mkt)
            if r:
                rows[s_] = r
        except Exception:
            pass
        _scan["progress"] = i + 1
    _scan.update(rows=rows, updated=datetime.now(NY).strftime("%Y-%m-%d %H:%M ET"), busy=False)
    try:
        maybe_log(rows)
        resolve_outcomes()
    except Exception:
        pass


def scan_loop():
    while not _state["ready"]:
        time.sleep(3)
    while True:
        try:
            scan_once()
        except Exception:
            _scan["busy"] = False
        time.sleep(1800)


PAGE = r"""<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>מכ״ם הסתברות</title>
<meta name="robots" content="noindex,nofollow"><meta name="referrer" content="no-referrer">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.js" integrity="sha384-dug+JxfBvklEQdJ4AYuBBAIScUz0bVN73xpy273gcAwHjb3qI0fXmuYNaNfdyYJG" crossorigin="anonymous"></script>
<style>
:root{--bg:#111315;--s1:#1a1d21;--s2:#1a1d21;--bd:#2a2e33;--bd2:#363b41;--tx:#e6e8eb;--mu:#9aa0a6;--g:#4cb782;--r:#e0695f;--b:#7da3d9;--a:#d4a548;--gy:#7a8088}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font-family:"Segoe UI",Heebo,Arial,sans-serif;line-height:1.55;-webkit-font-smoothing:antialiased}
.top{position:sticky;top:0;z-index:9;display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;padding:10px 24px;background:rgba(17,19,21,.9);backdrop-filter:blur(10px);border-bottom:1px solid var(--bd)}
.brand{font-weight:800;font-size:17px;display:flex;align-items:center;gap:8px}.brand small{color:var(--mu);font-weight:500;font-size:12px}
.live{display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--g);font-weight:700}
.live i{width:7px;height:7px;border-radius:50%;background:var(--g);animation:p 1.6s infinite}
@keyframes p{0%{box-shadow:0 0 0 0 rgba(76,183,130,.6)}70%,100%{box-shadow:0 0 0 7px rgba(76,183,130,0)}}
form{display:flex;gap:6px}
input{background:var(--s1);color:var(--tx);border:1px solid var(--bd2);border-radius:8px;padding:8px 12px;font-size:15px;width:120px;text-transform:uppercase;font-weight:700;outline:none}
input:focus{border-color:var(--b)}
button{font:inherit;cursor:pointer;border:1px solid var(--bd2);background:var(--s1);color:var(--tx);border-radius:8px;padding:7px 12px;transition:.15s}
button:hover{border-color:var(--b)}
button.pri{background:var(--b);border-color:var(--b);color:#0f1114;font-weight:700}
.chips{display:flex;gap:5px;flex-wrap:wrap}.chips button{padding:4px 9px;font-size:12.5px;color:var(--mu)}
.seg{display:inline-flex;border:1px solid var(--bd2);border-radius:9px;overflow:hidden}.seg button{border:0;border-radius:0;background:transparent;color:var(--mu);padding:7px 13px;font-size:13px}
.seg button.on{background:var(--b);color:#0f1114;font-weight:700}
.mut{color:var(--mu);font-size:12.5px}
.titlebar{max-width:1340px;margin:0 auto;padding:18px 24px 0;display:flex;flex-wrap:wrap;gap:12px 28px;align-items:flex-end;justify-content:space-between}
.tk{font-size:30px;font-weight:800;letter-spacing:.5px}.tk span{font-size:14px;color:var(--mu);font-weight:500;margin-inline-start:10px}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--bd);width:100%}
.tabs button{border:0;border-radius:10px 10px 0 0;background:transparent;color:var(--mu);font-size:14.5px;padding:10px 18px;border-bottom:2px solid transparent}
.tabs button.on{color:var(--tx);border-bottom-color:var(--b);background:rgba(125,163,217,.08);font-weight:700}
.ctl{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
main{max-width:1340px;margin:0 auto;padding:16px 24px 50px}
.card{background:var(--s1);border:1px solid var(--bd);border-radius:14px;padding:18px 20px}
.eyebrow{font-size:11.5px;color:var(--mu);font-weight:700;letter-spacing:.6px;margin-bottom:8px}
h2{font-size:16px;margin:0 0 4px;font-weight:700}.sub{font-size:13px;color:var(--mu);margin:0 0 12px;line-height:1.7}
.hero{display:grid;grid-template-columns:1fr 1.55fr 1fr;gap:14px;margin-bottom:14px}.hero.hero-l{grid-template-columns:1.4fr 1fr}@media(max-width:700px){.hero.hero-l{grid-template-columns:minmax(0,1fr)}}.hero2{grid-template-columns:1.3fr 1fr}
.gauge{text-align:center}.gauge svg{width:100%;max-width:290px}
.pcts{display:flex;justify-content:center;gap:28px;margin-top:-6px}.pcts b{display:block;font-size:30px;line-height:1.1}.pcts span{font-size:12px;color:var(--mu)}
.up{color:var(--g)}.dn{color:var(--r)}
.verdict .t{font-size:22px;font-weight:800;margin:2px 0 8px;display:flex;align-items:center;gap:10px}
.verdict ul{margin:0;padding:0 18px 0 0;font-size:13.8px;color:#c9cdd2}.verdict li{margin:6px 0}
.badge{display:inline-grid;place-items:center;flex:none;width:34px;height:34px;border-radius:50%;font-size:17px}
.lv-up{border-color:rgba(76,183,130,.5);background:linear-gradient(180deg,rgba(76,183,130,.11),var(--s1))}.lv-up .badge{background:rgba(76,183,130,.2);color:var(--g)}
.lv-down{border-color:rgba(224,105,95,.5);background:linear-gradient(180deg,rgba(224,105,95,.11),var(--s1))}.lv-down .badge{background:rgba(224,105,95,.2);color:var(--r)}
.lv-none{border-color:rgba(212,165,72,.45);background:linear-gradient(180deg,rgba(212,165,72,.08),var(--s1))}.lv-none .badge{background:rgba(212,165,72,.2);color:var(--a)}
.lv-neutral .badge{background:rgba(125,163,217,.2);color:var(--b)}
.price .big{font-size:36px;font-weight:800;line-height:1.1}
.kv{display:flex;justify-content:space-between;font-size:12.8px;margin-top:9px;color:var(--mu);gap:8px;border-top:1px solid var(--bd);padding-top:9px}.kv b{color:var(--tx);font-weight:600}
.sec{margin-bottom:14px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}
.reason{padding:10px 0;border-bottom:1px solid var(--bd)}.reason:last-child{border:0}
.reason .row{display:flex;justify-content:space-between;gap:10px;font-size:14px}.reason .val{color:var(--mu)}
.bar{direction:ltr;position:relative;height:7px;border-radius:4px;background:#141619;margin:7px 0 4px}
.bar:before{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#3a3f45}
.bar i{position:absolute;top:0;bottom:0;border-radius:4px}
.d{font-size:12px;color:var(--mu)}.pp{font-weight:700;font-variant-numeric:tabular-nums}
.meter{direction:ltr;position:relative;height:9px;border-radius:6px;background:linear-gradient(90deg,var(--r),#3a3f45 50%,var(--g));margin:12px 0 4px}
.meter i{position:absolute;top:-4px;width:4px;height:17px;border-radius:2px;background:#fff;box-shadow:0 0 6px rgba(0,0,0,.6)}
.ml{display:flex;justify-content:space-between;font-size:11px;color:var(--mu);direction:ltr}
.grp{font-size:11.5px;color:var(--b);font-weight:700;margin:14px 0 2px;letter-spacing:.4px}
.ti{display:flex;gap:10px;padding:7px 0;border-bottom:1px solid var(--bd);font-size:13.5px}.ti:last-child{border:0}
.dot{flex:none;width:9px;height:9px;border-radius:50%;margin-top:7px}.bull{background:var(--g)}.bear{background:var(--r)}.neutral{background:var(--gy)}
.ti .a{display:flex;justify-content:space-between;gap:8px;font-weight:600}.ti .b{color:var(--mu);font-size:12.5px}
table{width:100%;border-collapse:collapse;font-size:13px}th{color:var(--mu);font-weight:600;font-size:11.5px;text-align:right;padding:6px 8px;border-bottom:1px solid var(--bd2)}
td{padding:9px 8px;border-bottom:1px solid var(--bd)}tr:last-child td{border:0}
.pill{display:inline-block;padding:2px 9px;border-radius:20px;font-size:11.5px;font-weight:700}
.pill.on{background:rgba(76,183,130,.18);color:var(--g)}.pill.off{background:rgba(118,132,154,.18);color:var(--gy)}
.rel{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:10px}.stat{background:var(--bg);border:1px solid var(--bd);border-radius:12px;padding:10px 12px}
.stat b{font-size:21px;display:block}.stat span{font-size:12px;color:var(--mu);line-height:1.5;display:block}
.note{font-size:12.5px;color:var(--mu);line-height:1.75}
.warn{margin-top:14px;padding:12px 14px;border:1px dashed var(--bd2);border-radius:12px;font-size:12.5px;color:var(--mu);line-height:1.8}
.caution{padding:10px 14px;border-radius:10px;background:rgba(212,165,72,.08);border:1px solid rgba(212,165,72,.35);font-size:13px;color:#dccb9f;line-height:1.7;margin-top:12px}
.msg{padding:34px;text-align:center;color:var(--mu)}
.skeleton{height:120px;border-radius:14px;background:linear-gradient(90deg,var(--s1),var(--s2),var(--s1));background-size:200% 100%;animation:sk 1.4s infinite;margin-bottom:14px}@keyframes sk{to{background-position:-200% 0}}
.pb{direction:ltr;height:6px;border-radius:4px;background:#141619;margin-top:5px;position:relative;overflow:hidden}.pb i{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.fund{display:grid;grid-template-columns:1fr 1fr;gap:4px 26px}.fi{padding:8px 0;border-bottom:1px solid var(--bd)}.fi .r{display:flex;justify-content:space-between;font-size:13.5px}.fi .r b{font-variant-numeric:tabular-nums}
.big2{font-size:34px;font-weight:800;line-height:1.15}
.dtop{display:grid;grid-template-columns:1.6fr 1fr 1fr 1fr;grid-template-areas:"v p q m";gap:14px;margin-bottom:14px}.dtop.hasbp{grid-template-columns:1.8fr 1fr 1fr;grid-template-areas:"v q m"}.dtop.hasbp>[style*="grid-area:p"]{display:none}
.tile .big2{font-size:34px;font-weight:800;margin:6px 0}
.mtf{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:-2px 0 10px;font-size:13px}.mtf span{border:1px solid var(--bd,#2a2e33);border-radius:6px;padding:2px 8px;font-weight:600}.mtf em{font-style:normal;color:var(--mut,#9aa0a6)}.earnw{background:rgba(212,165,72,.12);border:1px solid rgba(212,165,72,.5);color:#d4a548;border-radius:8px;padding:6px 10px;margin:0 0 10px;font-size:13px}.news{margin-top:12px;display:grid;grid-template-columns:1fr 1fr;gap:6px 18px}.nwi{display:flex;gap:8px;align-items:flex-start;padding:6px 0;border-bottom:1px solid rgba(255,255,255,.05)}.nwi a{color:inherit;text-decoration:none;font-size:13.5px;display:block;text-align:left}.nwi a:hover{text-decoration:underline}.nwi .dot{margin-top:6px;flex:none}@media(max-width:1000px){.news{grid-template-columns:1fr}}.vpgrid{display:grid;grid-template-columns:1.2fr 1fr;gap:16px}.kgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.kt{background:var(--bg);border:1px solid var(--bd);border-radius:12px;padding:10px 12px;display:flex;flex-direction:column;gap:2px}
.kt span{font-size:12px;color:var(--mu)}.kt b{font-size:18px}.kt i{font-size:11px;color:var(--mu);font-style:normal}
.legend2{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--mu);margin-top:8px}.legend2 i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-left:6px}
.sbar{position:relative;height:8px;width:120px;background:var(--bg);border-radius:4px;border:1px solid var(--bd)}.sbar i{position:absolute;top:0;bottom:0;border-radius:3px}
.sbar:after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--mu)}
@media(max-width:1000px){.vpgrid{grid-template-columns:1fr}.dtop{grid-template-columns:1fr 1fr;grid-template-areas:"v v" "p q" "m m"}.dtop.hasbp{grid-template-columns:1fr 1fr;grid-template-areas:"v v" "q m"}.kgrid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:1000px){.hero,.hero2,.two,.rel,.fund{grid-template-columns:1fr}}

@media(max-width:700px){
 .top{position:static;padding:6px 12px 6px;gap:6px 8px} .brand{font-size:15px;width:100%;gap:6px}.brand small{font-size:11.5px;margin-inline-start:auto} .top form{width:100%}.top form input{flex:1;min-width:0;width:auto}.top form .pri{min-width:64px;min-height:44px} #st{font-size:12px;width:100%;line-height:1.3} .titlebar{padding:10px 12px 0;gap:6px 12px}.tk{font-size:24px}
 .tabs{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none;-webkit-overflow-scrolling:touch}.tabs::-webkit-scrollbar{display:none}
 .tabs button{flex:1 0 auto;white-space:nowrap;padding:10px 7px;min-height:44px}
 .two{grid-template-columns:minmax(0,1fr)!important}
 #mbar{position:fixed;top:0;left:0;right:0;z-index:30;display:none;gap:8px;box-sizing:border-box;width:100%;overflow:hidden;white-space:nowrap;align-items:center;justify-content:space-between;padding:8px 14px;background:rgba(17,19,21,.94);backdrop-filter:blur(8px);border-bottom:1px solid var(--bd);font-size:14px}
 #mbar.on{display:flex}#mbar b{font-size:15px}#mbar>span{min-width:0;overflow:hidden;text-overflow:ellipsis}
 #d1{-webkit-touch-callout:none}
 .dtop.hasbp{grid-template-areas:"v v" "q m"!important} .dtop .tile{padding:12px 12px}.dtop .tile .big2{font-size:26px;margin:2px 0}.dtop .tile .eyebrow{margin-bottom:4px} .rgh{display:none}.dtop.hasbp>[style*="grid-area:p"]{display:none}
 .chips{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none;padding-bottom:2px}.chips::-webkit-scrollbar{display:none}
 .chips button{flex:none;min-height:40px;padding:8px 14px;font-size:14px}
 .seg button{min-height:40px;padding:9px 14px;font-size:14px}
 .favb{min-width:44px!important;min-height:44px}
 input,select{font-size:16px!important}
 .eyebrow{font-size:12.5px}.kt span{font-size:13px}.kt i{font-size:12.5px;line-height:1.5}.kt b{font-size:19px}
 .verdict ul{font-size:15px}.sub{font-size:14px}.caution{font-size:13.5px}.mut{font-size:13px}.pst{font-size:12px}
 .card{padding:16px 14px}
 button,a,.shd{touch-action:manipulation}
}
.pst{display:inline-block;font-size:12px;padding:1px 6px;border-radius:8px;border:1px solid var(--bd);color:var(--mu);margin-inline-start:4px;white-space:nowrap}.pst.ok{color:var(--g);border-color:rgba(76,183,130,.35)}.bprob{margin:-4px 0 10px;font-size:14px;line-height:1.6}
.pline{margin:2px 0 12px;padding:10px 12px;border:1px solid var(--bd);border-radius:10px;background:rgba(255,255,255,.02);font-size:14px;line-height:1.7}.pline a{color:var(--b);white-space:nowrap}
.shd{cursor:pointer;-webkit-tap-highlight-color:transparent;min-height:44px}
h2.shd::after,.shd h2::after{content:' ▾';color:var(--mu);font-size:13px}
.col{padding-bottom:12px}.col>*:not(.shd){display:none!important}.col .shd *:not(h2):not(:has(h2)):not(h2 *){display:none!important}
.col h2.shd::after,.col .shd h2::after{content:' ◂ לחץ לפתיחה';font-weight:400}
.shd h2:focus-visible{outline:2px solid #7da3d9;outline-offset:2px}@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important}}

body{background:var(--bg)}.card{background:var(--s1)}.tk,.price .big,.big2,.brand,.verdict .t{font-weight:600}
.live i{animation:none}.top{background:rgba(17,19,21,.96);backdrop-filter:none}
.tabs button.on{background:transparent;border-bottom-color:var(--tx)}button.pri{background:var(--tx);border-color:var(--tx);color:var(--bg)}.seg button.on{background:var(--tx);color:var(--bg)}
.hero1{padding:18px 18px 14px;margin-bottom:12px}.hero1.lv-up{border-color:rgba(76,183,130,.35)}.hero1.lv-down{border-color:rgba(224,105,95,.35)}
.vrow{display:flex;justify-content:space-between;align-items:center;gap:10px}.vt{font-size:24px;font-weight:600;line-height:1.25}.lv-up .vt{color:var(--g)}.lv-down .vt{color:var(--r)}
.vsc{font-size:17px;font-weight:600;padding:4px 12px;border-radius:8px;background:#23272c;font-variant-numeric:tabular-nums;white-space:nowrap}.lv-up .vsc{background:rgba(76,183,130,.14);color:var(--g)}.lv-down .vsc{background:rgba(224,105,95,.14);color:var(--r)}
.smeter{direction:ltr;position:relative;height:6px;border-radius:3px;background:#23272c;margin:14px 0 4px}.smeter i{position:absolute;top:0;bottom:0;border-radius:3px}.smeter:after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--mu)}
.sml{direction:ltr;display:flex;justify-content:space-between;font-size:11.5px;color:var(--mu)}
.bpl{font-size:15px;margin-top:14px;line-height:1.6}.disc{font-size:12px;color:var(--mu);margin-top:4px}
.why{margin-top:14px}.wh{font-size:14px;font-weight:600;margin-bottom:2px}.wr{display:flex;justify-content:space-between;gap:10px;padding:9px 0;border-top:1px solid var(--bd);font-size:14px}.wr .mut{text-align:left}
.mkl{font-size:13px;color:var(--mu);margin-top:10px}.hero1 .earnw{margin:10px 0 0}
.grpt{font-size:13px;color:var(--mu);margin:22px 2px 8px;font-weight:600}
.chd{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
.ctg{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}.ctg button{font-size:12.5px;padding:5px 10px;color:var(--mu)}.ctg button.on{color:var(--tx);border-color:var(--mu)}
main,.titlebar{max-width:880px}.lks{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}.caution{background:transparent;border:0;border-top:1px solid var(--bd);border-radius:0;color:var(--mu);padding:10px 0 0;font-size:12.5px}.warn{border-style:solid;border-color:var(--bd)}
.shd h2,h2.shd{display:flex;justify-content:space-between;align-items:center;gap:8px}
h2.shd::after,.shd h2::after{content:'⌄';color:var(--mu);font-size:16px;font-weight:400}
.col h2.shd::after,.col .shd h2::after{content:'‹';font-size:18px}
.sec.col{padding-top:6px;padding-bottom:6px;margin-bottom:8px}.col .shd{display:flex;align-items:center}.col .shd>*{flex:1}.col h2{margin:0}
@media(max-width:700px){
 .tabs{position:fixed;bottom:0;left:0;right:0;z-index:40;background:#16181b;border-top:1px solid var(--bd);border-bottom:0;padding:0 0 env(safe-area-inset-bottom);gap:0;overflow:visible}
 .tabs button{flex:1 1 0;border-radius:0;border:0;border-top:2px solid transparent;min-height:56px;font-size:13.5px;padding:8px 2px;background:transparent}
 .tabs button.on{border-top-color:var(--tx);border-bottom:0;background:transparent;color:var(--tx)}
 body{padding-bottom:76px}.vt{font-size:22px}
}
</style></head><body>
<div class="top">
 <div class="brand">מכ״ם הסתברות <span class="live"><i></i>חי</span><small>נייר בלבד · לא ייעוץ השקעות</small></div>
 <form onsubmit="go(event)"><input id="sym" value="AAPL" autocomplete="off" spellcheck="false"><button class="pri">הצג</button></form>
 <div class="chips" id="chips"></div>
 <span id="st" class="mut"></span>
</div>
<div class="titlebar">
 <div class="tk" id="tk">—</div>
 <div class="ctl" id="ctl"></div>
 <div class="tabs" id="tabs"></div>
</div>
<main id="app"><div class="skeleton"></div><div class="skeleton" style="height:300px"></div></main>
<script>
const $=id=>document.getElementById(id), f=(x,d=1)=>{if(x==null)return '--';const s=Number(x).toFixed(d);return /^-0(\.0*)?$/.test(s)?s.slice(1):s};
const HZ=[[1,'יום'],[3,'3 ימים'],[5,'5 ימים'],[10,'10 ימים']], DZ=[[180,'חצי שנה'],[365,'שנה'],[730,'שנתיים'],[1825,'5 שנים']];
const TICK=/^[A-Z0-9.\-]{1,10}$/;
const S={sym:TICK.test(localStorage.sym||'')?localStorage.sym:'AAPL',h:+(localStorage.h||5),days:+(localStorage.days||365),tab:localStorage.tab||'sum',sdays:+(localStorage.sdays||365),tf:localStorage.tf||'1D'};
const TF=[['1D','יומי'],['1H','שעה'],['15m','15 דק׳']];
const HZT={'1D':HZ,'1H':[[1,'שעה'],[2,'2 שעות']],'15m':[[2,'30 דק׳'],[4,'שעה'],[8,'שעתיים']]};
const DZT={'1D':DZ,'1H':[[5,'שבוע'],[10,'שבועיים'],[20,'חודש'],[60,'3 חודשים']],'15m':[[1,'יום מסחר'],[3,'3 ימים'],[5,'שבוע'],[10,'שבועיים']]};
const BARMIN={'1H':60,'15m':15};
function hlab(tf,h){if(tf=='1D')return h==1?'מחר':`בעוד ${h} ימים`;const m=h*BARMIN[tf];return m<60?`בעוד ${m} דקות`:(m==60?'בעוד שעה':`בעוד ${m/60} שעות`)}
let pc,qc,cc,timer;
const sg=x=>x>0?'+':'';
const N=s=>String(s).replace(/(\d{4}-\d\d-\d\d|\d+\/\d+|[+\-−]?\$?\d[\d,]*\.?\d*%?(?:\s?[–-]\s?[+\-−]?\$?\d[\d,]*\.?\d*%?)?)/g,'<bdi dir="ltr">$1</bdi>');
function seg(arr,key){return `<div class="seg">`+arr.map(([v,l])=>`<button class="${S[key]==v?'on':''}" onclick="S.${key}=${v};localStorage.${key}=${v};load()">${l}</button>`).join('')+`</div>`}
$('chips').innerHTML=['AAPL','NVDA','TSLA','MSFT','AMZN','META','SPY','QQQ'].map(s=>`<button onclick="S.sym='${s}';load()">${s}</button>`).join('');
function go(e){e.preventDefault();const v=$('sym').value.trim().toUpperCase();if(!TICK.test(v)){$('sym').value=S.sym;return}S.sym=v;load()}
function setTab(t){S.tab=t;if($('mbar'))$('mbar').classList.remove('on');localStorage.tab=t;load()}
function chrome(){
  $('sym').value=S.sym;localStorage.sym=S.sym;$('tk').innerHTML=S.sym;
  $('tabs').innerHTML=[['sum','מניה'],['scan','כל המניות'],['live','מעקב'],['about','מידע']].map(([k,l])=>`<button class="${S.tab==k?'on':''}" onclick="setTab('${k}')">${l}</button>`).join('');
  if(!HZT[S.tf].some(x=>x[0]==S.h))S.h=HZT[S.tf][1][0];
  if(!DZT[S.tf].some(x=>x[0]==S.days))S.days=DZT[S.tf][1][0];
  const tfs=`<div class="seg">`+TF.map(([v,l])=>`<button class="${S.tf==v?'on':''}" onclick="S.tf='${v}';localStorage.tf='${v}';load()">${l}</button>`).join('')+`</div>`;
  $('ctl').innerHTML=S.tab=='short'?`<span class="mut">גרף (נר)</span>${tfs}<span class="mut">אופק</span>${seg(HZT[S.tf],'h')}<span class="mut">טווח</span>${seg(DZT[S.tf],'days')}`:'';
}
async function api(path){try{return await (await fetch(path)).json()}catch(e){return {error:'שגיאת חיבור'}}}
async function load(){
  chrome();clearTimeout(timer);$('st').textContent='טוען...';
  if(S.tab=='about'){$('app').innerHTML=about();$('st').textContent='';return}
  if(S.tab=='scan'){await loadScan();return}
  if(S.tab=='sum'){await loadSum();return}
  if(S.tab=='live'){await loadLean();return}
  let r;
  if(S.tab=='short'){r=await api(`/api/data?symbol=${encodeURIComponent(S.sym)}&h=${S.h}&days=${S.days}&tf=${S.tf}`);
    if(r.error){fail(r.error);return}renderShort(r);$('st').textContent='עודכן '+r.asof+' · מתרענן כל 30 שניות';timer=setTimeout(load,30000)}
  else{r=await api(`/api/long?symbol=${encodeURIComponent(S.sym)}`);
    if(r.error){fail(r.error);return}renderLong(r);$('st').textContent='תיאור של העבר, לא תחזית'}
}
let DC=[],SC={bb:false,spy:false,ma:true,vp:false},VP=null;
async function loadSum(){
  const r=await api(`/api/summary?symbol=${encodeURIComponent(S.sym)}&days=${S.sdays}`);
  if(r.error){fail(r.error);return}
  const a=r.a,b=r.b,c=r.c;
  if(a.error){fail(a.error);return}
  if(c.error){fail(c.error);return}
  c.news=r.nw&&!r.nw.error?r.nw:null;c.lean=r.lean;c.sp=r.sp;
  renderSum(a,b&&!b.error?b:null,c);try{mobileEnhance(c)}catch(e){}$('st').textContent='עודכן '+a.asof+' · מתרענן כל דקה';timer=setTimeout(load,60000);
}
function calibHTML(cb){
  if(!cb||cb.error||!cb.kinds)return '';
  const up=cb.kinds.up||{},tc=cb.kinds.touch||{},pc=x=>x==null?'--':N(f(x*100,1)+'%'),sk=x=>x==null?'--':N(sg(x)+f(x*100,2)+'%');
  const HL={'1':'יום אחד','5':'5 ימים','10':'10 ימים'};
  const verdict=x=>!x.enough?`<span class="mut">מוקדם מדי (פחות מ-${N(cb.min_days)} ימי מסחר)</span>`:
    ((x.skill_vs_uni>0&&x.spread_t!=null&&x.spread_t>=2)?'<b class="up">יש הבדל אמיתי בין מניות</b>':'<span class="mut">אין עדות להבדל בין מניות</span>');
  const row=(lbl,x)=>`<tr><td><b>${lbl}</b></td><td>${N(x.n.toLocaleString())}<div class="mut">${N(x.days)} ימים</div></td><td>${pc(x.said)}</td><td>${pc(x.was)}</td>
    <td>${x.skill_vs_coin==null?'--':sk(x.skill_vs_coin)}</td><td>${sk(x.skill_vs_uni)}</td><td>${x.spread==null?'--':N(sg(x.spread)+f(x.spread*100,1)+' נק׳')}${x.spread_t!=null?`<div class="mut">t ${N(f(x.spread_t,1))}</div>`:''}</td><td>${verdict(x)}</td></tr>`;
  const rows=Object.keys(up).sort((a,b)=>a-b).map(h=>row('עלייה: '+HL[h],up[h])).concat(Object.keys(tc).map(h=>row(`יעד לפני סטופ (עד ${h} ימים)`,tc[h]))).join('');
  return `<section class="card sec"><h2>לוח כיול: האם ההסתברויות באתר מתממשות?</h2>
   <p class="sub">כל יום אחרי הסגירה נשמרות ההסתברויות שמוצגות באתר, ואחרי שהאופק עובר נבדק מה קרה בפועל. אי אפשר לשנות תחזית אחרי הפעם הראשונה (הקובץ רק גדל).</p>
   <div class="kgrid">${[['ימי מעקב',N(cb.days||0)],['תחזיות שנשמרו',N((cb.n_pred||0).toLocaleString())],['התחלה',cb.first?N(cb.first):'--'],['אחרון',cb.last?N(cb.last):'--']].map(([k,v])=>`<div class="kt"><span>${k}</span><b>${v}</b></div>`).join('')}</div>
   ${rows?`<div style="overflow-x:auto;margin-top:10px"><table><tr><th>תחזית</th><th>תוצאות</th><th>אמרנו (ממוצע)</th><th>קרה בפועל</th><th>שיפור מול 50%</th><th>שיפור מול "אין מידע על מניה"</th><th>הפרש שליש עליון–תחתון</th><th>מסקנה</th></tr>${rows}</table></div>
   <div class="caution" style="margin-top:10px"><b>איך לקרוא:</b> "אמרנו" מול "קרה בפועל" צריכים להיות קרובים. "שיפור" חיובי = ההסתברות של האתר הייתה מדויקת יותר מהשוואה (50%, או הממוצע של כל המניות באותו יום). "הפרש שליש" = כמה יותר עלו המניות שקיבלו את ההסתברות הגבוהה ביותר לעומת הנמוכה ביותר באותו יום. עד שיש לפחות ${N(cb.min_days)} ימים אין מסקנה. לא ייעוץ השקעות.</div>`
   :`<div class="msg" style="margin-top:10px">עדיין אין תוצאות. הראשונה תופיע יום מסחר אחרי הרישום הראשון, ותוצאות 5 ו-10 ימים אחרי שבוע ושבועיים.</div>`}</section>`;
}
async function loadLean(){
  const r=await api('/api/leanlog');if(r.error){fail(r.error);return}
  const cb=await api('/api/calib');
  const H={'1':'יום אחד','5':'5 ימים (שבוע)','10':'10 ימים (שבועיים)'};
  const col=k=>k.includes('קנייה')?'up':(k.includes('מכירה')?'dn':'');
  const tc=r.today_counts||{},hs0=Object.keys(r.by_h||{}).sort((a,b)=>b-a),hx=hs0.length?r.by_h[hs0.find(k=>(r.by_h[k].ic_ind||0)>=20)||hs0[hs0.length-1]]:null;
  const ans=!hx?'עוד אין תשובה. התוצאה הראשונה תופיע יום מסחר אחד אחרי הרישום, ותשובה אמינה צריכה בערך חודשיים.':
    ((hx.ic_ind||0)<20?`מוקדם מדי לקבוע: יש ${N(hx.ic_ind||0)} ימים בלתי-תלויים מתוך 20 שצריך לפחות.`:
    (hx.ic_t>=3&&hx.ic>0?`עד עכשיו הציון תואם את התוצאות (${N(hx.ic_ind)} ימים בלתי-תלויים): מניות עם ציון גבוה הצליחו יותר משאר המניות. זו תקופה אחת בשוק, וזה עוד יכול להשתנות.`:
    (hx.ic_t<=-3&&hx.ic<0?`עד עכשיו הציון הפוך (${N(hx.ic_ind)} ימים בלתי-תלויים): מניות עם ציון גבוה הצליחו פחות משאר המניות. זו תקופה אחת בשוק, וזה עוד יכול להשתנות.`:'עד עכשיו הציון לא תואם את התוצאות יותר ממה שהיה יוצא במקרה.')));
  let html=`<section class="card sec"><h2>האם הציון "נטייה לקנייה / למכירה" תואם את מה שקרה בפועל?</h2>
   <div class="pline" style="margin:0 0 10px"><b>התשובה כרגע:</b> ${ans}</div>
   <p class="sub">כל יום מסחר ב-16:20 (שעון ניו יורק) המערכת שומרת את הציון של כ-150 המניות, ואחרי יום, 5 ימים ו-10 ימים בודקת מה קרה בפועל. שום שורה לא נמחקת: טעות מתוקנת רק בשורה חדשה ובקובץ פסילה גלוי (16.12.2026 נפסל: הציון חושב עם מחיר מהמסחר שאחרי הסגירה). זה המבחן האמיתי, על עתיד שלא ראינו.</p>
   <div class="kgrid">${[['ימי מעקב',N(r.days||0)],['ציונים שנשמרו',N((r.n_pred||0).toLocaleString())],['התחלה',r.first?N(r.first):'מחר אחרי הסגירה'],['עדכון אחרון',r.last?N(r.last):'--']].map(([k,v])=>`<div class="kt"><span>${k}</span><b>${v}</b></div>`).join('')}</div>
   ${r.last?`<div class="mut" style="margin-top:10px">חלוקת הציונים ביום האחרון: ${Object.entries(tc).map(([k,v])=>`<span class="${col(k)}">${k} ${N(v)}</span>`).join(' · ')}</div>`:''}</section>`;
  const hs=Object.keys(r.by_h||{});
  for(const h of hs){const x=r.by_h[h];
    html+=`<section class="card sec"><h2>אחרי ${H[h]||h+' ימים'}</h2><p class="sub">${N(x.matured)} תוצאות מ-${N(x.days)} ימי מסחר. כל המניות יחד: עלו ${N(x.all_up+'%')}, תשואה ממוצעת ${N(sg(x.all_ret)+f(x.all_ret,2)+'%')}.${x.unresolved>0?` ${N(x.unresolved)} תחזיות הבשילו אבל לא נבדקו (חסר יום מסחר בנתונים של המניה), והן לא בחישוב.`:''} מ-17.12.2026 התשואה כוללת דיבידנדים (מחירים מתואמים); לפני כן רק שינוי מחיר.</p>
     <table><tr><th>הציון באותו יום</th><th>כמה פעמים</th><th>% שעלו</th><th>תשואה ממוצעת</th><th>מעבר לשוק*</th></tr>
     ${x.rows.map(y=>`<tr><td class="${col(y.line)}"><b>${y.line}</b></td><td>${N(y.n)}<div class="mut">${N(y.days)} ימים</div></td><td>${N(y.up+'%')}<div class="mut">במקרה: ${N(y.base+'%')}</div></td><td class="${y.ret>=0?'up':'dn'}">${N(sg(y.ret)+f(y.ret,2)+'%')}</td><td class="${y.ex>=0?'up':'dn'}">${N(sg(y.ex)+f(y.ex,2)+'%')}${y.t!=null?`<div class="mut">t ${N(f(y.t,1))}</div>`:''}</td></tr>`).join('')}</table>
     <div class="caution" style="margin-top:10px">איך לקרוא: אם הציון תואם את התוצאות, "נטייה חזקה לקנייה" צריכה להיות מעל "במקרה" ובפלוס ב"מעבר לשוק", ו"נטייה חזקה למכירה" הפוך, באופן עקבי לאורך זמן. *מעבר לשוק = תשואת המניה פחות מה שתנועת השוק מסבירה לה (בטא × SPY), ופחות הממוצע של כל המניות ברשימה באותו יום, כדי שמניות תנודתיות או יום שבו כל הרשימה זזה יחד לא ייראו כמו הצלחה של הציון. הממוצעים מחושבים קודם לכל יום ואז בין הימים, כי מניות באותו יום זזות יחד. ${x.ic!=null?`מתאם דירוג ממוצע בין הציון לתשואה מעבר לשוק: ${N(sg(x.ic)+f(x.ic,3))} (על פני ${N(x.ic_days)} ימים${x.ic_t!=null?`, t ${N(f(x.ic_t,1))} על ${N(x.ic_ind)} ימים בלתי-תלויים`:''}; 0 = אין קשר).`:''} מעט ימים = רעש, אל תסיק מסקנות לפני חודש-חודשיים.</div></section>`;
    const sg2=(x.sigs||[]);
    if(sg2.length){const E=v=>String(v).replace(/[&<>"']/g,''),ok=v=>v==null?'':(v>=0.03?'up':(v<=-0.03?'dn':'')),bar=v=>v==null?'':`<span style="display:inline-block;height:8px;width:${Math.min(60,Math.abs(v)*600)}px;background:${v>=0?'var(--g)':'var(--r)'};border-radius:3px;vertical-align:middle"></span>`;
      html+=`<section class="card sec"><h2>מי מהרכיבים צופה נכון? (אחרי ${H[h]||h+' ימים'})</h2>
       <p class="sub">כל אחד מהסימנים שמרכיבים את הציון, נבדק לבד על מה שקרה בפועל, מול SPY. מסודר מהטוב לגרוע.</p>
       <table><tr><th>רכיב</th><th>מתאם</th><th>פגיעה בכיוון</th><th>ימים</th></tr>
       ${sg2.map(y=>`<tr><td><b>${E(y.n)}</b>${y.kind=='market'?'<div class="mut">מצב שוק: נבדק מול כיוון SPY</div>':''}</td>
         <td class="${ok(y.ic)}" style="white-space:nowrap">${y.ic==null?'--':N(sg(y.ic)+f(y.ic,3))} ${bar(y.ic)}${y.verdict=='ok'?' <b title="עד עכשיו תואם את התוצאות (עבר את הסף המחמיר)">✓</b>':(y.verdict=='inv'?' <b class="dn" title="עד עכשיו הפוך, באופן עקבי">הפוך</b>':'')}</td>
         <td>${y.hit==null?'--':N(y.hit+'%')}<div class="mut">${y.base!=null?'במקרה: '+N(y.base+'%')+' · ':''}${N(y.obs)} מקרים</div></td><td>${N(y.days)}${y.ind!=null&&y.ind!=y.days?`<div class="mut">${N(y.ind)} בלתי-תלויים</div>`:''}</td></tr>`).join('')}</table>
       <div class="caution" style="margin-top:10px">⚠ נבדקים כאן ${N(sg2.length)} רכיבים בכמה אופקים. גם בלי שום יכולת, 1–2 מהם ייראו טובים במקרה. לכן ✓ מופיע רק אחרי 20 ימים בלתי-תלויים לפחות (ימים שהתוצאות שלהם לא חופפות, כל ${N(h)} ימים), ורק כשהתוצאה עוברת סף שמתוקן למספר הבדיקות (${N(r.n_tests||sg2.length)} בדיקות; בערך ‎|t|≥3.5). "במקרה" = כמה היה יוצא בניחוש עיוור באותם ימים: רכיב טוב צריך להיות מעליו. שינוי משקל ברכיב רק לפי הכלל שנקבע מראש (60 ימי מסחר לפחות), ורק באישורך.</div>
       <div class="caution" style="margin-top:10px"><b>מתאם</b>: האם מניות שקיבלו ברכיב הזה ציון גבוה יותר הצליחו יותר מ-SPY באותו יום. 0 = אין קשר, מעל +0.03 לאורך זמן = הרכיב תואם את התוצאות, מתחת ל-0.03- = הרכיב הפוך. <b>פגיעה בכיוון</b>: כשהרכיב היה ברור (חזק), באיזה אחוז מהמקרים הכיוון התאים. השווה ל"במקרה" שמתחת, לא ל-50%. ✓ = עד עכשיו עקבי מספיק כדי לא להיות מקרי (תקופה אחת בשוק, יכול להשתנות); "הפוך" = עקבי בכיוון ההפוך. פחות מ-20 ימים בלתי-תלויים = רעש.</div></section>`}}
  $('app').innerHTML=calibHTML(cb)+html;$('st').textContent='מתעדכן אוטומטית אחרי כל סגירה';
}
const COLDEF=['סיכוי לעלייה לפי ההיסטוריה','תוכנית עסקה לפי הספר','המספרים המרכזיים','איך הציון הכולל מורכב','מה אומר הגרף','חדשות ודוחות','למה המספרים','פרופיל נפח','תבניות בגרף','מה אומרים הדוחות'];
function mobileEnhance(c){
  const phone=matchMedia('(max-width:700px)').matches;
  let st={};try{st=JSON.parse(localStorage.colst2||'{}')}catch(e){}
  for(const sec of document.querySelectorAll('#app > section.sec:not(.fix), #app > section.two > .card')){
    const h=sec.querySelector('h2');if(!h)continue;
    let hd=h;while(hd.parentElement&&hd.parentElement!==sec)hd=hd.parentElement;
    hd.classList.add('shd');
    const key=h.textContent.replace(S.sym,'').replace(/^[:\s]+/,'').slice(0,22);
    const col=key in st?st[key]:true;
    sec.classList.toggle('col',col);
    h.tabIndex=0;h.setAttribute('role','button');h.onkeydown=e=>{if(e.key=='Enter'||e.key==' '){e.preventDefault();h.click()}};
    h.onclick=e=>{e.stopPropagation();const now=!sec.classList.contains('col');sec.classList.toggle('col',now);st[key]=now;try{localStorage.colst2=JSON.stringify(st)}catch(_){}
      if(!now){window.dispatchEvent(new Event('resize'));if(DC[0])DC[0].draw()}};
  }
  if(!phone){const b=$('mbar');if(b)b.classList.remove('on');return}
  let bar=$('mbar');if(!bar){bar=document.createElement('div');bar.id='mbar';document.body.appendChild(bar)}
  const L=c&&c.lean;if(!L){bar.classList.remove('on');return}
  const cls=L.score>=0.2?'up':(L.score<=-0.2?'dn':'');
  bar.innerHTML=`<b>${S.sym}</b><span>${N('$'+f(c.price,2))} <span class="${c.chg>=0?'up':'dn'}">${N(sg(c.chg)+f(c.chg,2)+'%')}</span></span><span class="${cls}"><b>${N(sg(L.score)+f(L.score*100,0))}</b> ${(L.line||'').replace('נטייה חזקה ל','חזק: ').replace('נטייה ל','').replace(': להחזיק / לחכות','')}</span>`;
  const top=document.querySelector('#app > section');
  if(window._mbo)window._mbo.disconnect();
  if(top){window._mbo=new IntersectionObserver(en=>bar.classList.toggle('on',!en[0].isIntersecting&&S.tab=='sum'));window._mbo.observe(top)}
}
function setRange(d){S.sdays=d;localStorage.sdays=d;load()}
function toggleSC(k){SC[k]=!SC[k];load()}
let PC=null;
function histTP(c,dir,sp,tp,NH){
  // every past day with a full NH-day window: enter at that close, same % stop / % target.
  // same day both touched = stop (conservative); a gap through the stop fills at the open; no hit = exit at the NH-th close.
  const X=c.hx||c,H=X.h,L=X.l,C=X.c,O=X.o||[],n=C.length;let w=0,ls=0,nt=0;const R=[];
  for(let i=0;i+NH<n;i++){const e=C[i];if(e==null)continue;const up=e*(1+dir*tp),st=e*(1-dir*sp);let r=null;
    for(let j=i+1;j<=i+NH;j++){const hi=H[j],lo=L[j];if(hi==null||lo==null)continue;
      const hitS=dir>0?lo<=st:hi>=st,hitT=dir>0?hi>=up:lo<=up;
      if(hitS){const o=O[j],fill=o==null?st:(dir>0?Math.min(st,o):Math.max(st,o));r=dir*(fill/e-1)/sp;ls++;break}
      if(hitT){r=tp/sp;w++;break}}
    if(r==null){const x=C[i+NH];if(x==null)continue;r=dir*(x/e-1)/sp;nt++}
    R.push(r)}
  const m=R.length,neff=m/NH;if(m<60||neff<10)return null;
  const mean=R.reduce((a,b)=>a+b,0)/m,sd=Math.sqrt(R.reduce((a,b)=>a+(b-mean)**2,0)/(m-1)),df=neff-1,
    tq=1.96+2.37/df+2.82/(df*df),se=sd/Math.sqrt(neff);
  return {p:w/m,pl:ls/m,pn:nt/m,pw:w+ls?w/(w+ls):null,ev:mean,lo:mean-tq*se,hi:mean+tq*se,m,neff}
}
function planCalc(c){
  const P=c.price,A=c.stats.atr*P/100,lv=c.levels||{},v6=c.vol60||{},last=a=>{if(!a)return null;for(let i=a.length-1;i>=0;i--)if(a[i]!=null)return a[i];return null};
  const sc=c.lean.score,dir=!(A>0)?0:(sc>=0.2?1:(sc<=-0.2?-1:0));
  const sup=[['תמיכה 20 יום',lv.sup20],['תמיכה 60 יום',lv.sup60],['תחתית אזור הערך',v6.val],['ממוצע 50',last(c.sma50)],['ממוצע 200',last(c.sma200)],['שפל 52 שבועות',c.stats.lo52]].filter(x=>x[1]!=null);
  const res=[['התנגדות 20 יום',lv.res20],['התנגדות 60 יום',lv.res60],['ראש אזור הערך',v6.vah],['POC',v6.poc],['שיא 52 שבועות',c.stats.hi52]].filter(x=>x[1]!=null);
  const all=sup.concat(res),
    below=all.filter(x=>x[1]<P-0.5*A).sort((x,y)=>y[1]-x[1]),
    above=all.filter(x=>x[1]>P+0.5*A).sort((x,y)=>x[1]-y[1]);
  const base={P,A,sc,dir,above,below};
  if(dir==0)return base;
  const lvl=dir>0?below[0]:above[0];
  let stop=lvl?lvl[1]-dir*0.5*A:P-dir*2*A,why=lvl?`${dir>0?'מתחת ל':'מעל '}${lvl[0]} (${N('$'+f(lvl[1],2))}) עם מרווח`:'2 ATR מהמחיר (אין רמה קרובה)';
  let rk=Math.abs(P-stop);
  if(rk<A){stop=P-dir*A;rk=A;why='מינימום 1 ATR, כדי שתנודה רגילה לא תפיל';}
  if(rk>4*A){stop=P-dir*2.5*A;rk=2.5*A;why='הרמה רחוקה מדי, הוגבל ל-2.5 ATR';} if(dir>0&&stop<0.05*P){stop=0.05*P;rk=P-stop;why='מחיר לא יורד מתחת ל-0: הוגבל ל-5% מהמחיר';}
  const fl=x=>dir<0?Math.max(x,0.05*P):x;  // a short target cannot be at or below $0
  const side=dir>0?above:below,tl=side[0],t1=tl?fl(tl[1]):fl(P+dir*2*rk),t2l=side.find(x=>dir*(x[1]-t1)>0.5*A);
  const t2=t2l?fl(t2l[1]):fl(P+dir*Math.max(3*rk,Math.abs(t1-P)*1.5)),rr=Math.abs(t1-P)/rk;
  const E=(t1+2*stop)/3,NH=20,ht=histTP(c,dir,rk/P,Math.abs(t1-P)/P,NH),be=1/(1+rr);
  return Object.assign(base,{stop,why,rk,tl,t1,t2l,t2,rr,E,NH,ht,be});
}
function planHTML(c){
  PC=c;
  const pc_=planCalc(c),{P,A,sc,dir,above,below}=pc_;
  let acct=10000,risk=1;try{acct=+localStorage.pacct||10000;risk=+localStorage.prisk||1}catch(e){}
  const D=x=>N('$'+f(x,2)),pct=x=>N(sg(x)+f(x,1)+'%');
  const head0=`<h2>תוכנית עסקה לפי הספר</h2><p class="sub">כניסה, סטופ ויעד לפי תמיכות, התנגדויות ותנודתיות (ATR ${N('$'+f(A,2))} ליום). לפי הספר, לא הוכח סטטיסטית. נייר בלבד, לא ייעוץ השקעות.</p>`;
  if(dir==0){
    const up=above[0],dn=below[0];
    return head0+`<div class="msg" style="text-align:right">הציון ניטרלי, אז אין כניסה עכשיו. לחכות לאחד מהשניים:</div><div class="kgrid" style="margin-top:10px">
     <div class="kt"><span>טריגר לקנייה: פריצה מעל</span><b class="up">${up?D(up[1]):'--'}</b><i>${up?up[0]:''}</i></div>
     <div class="kt"><span>סימן אזהרה: שבירה מתחת</span><b class="dn">${dn?D(dn[1]):'--'}</b><i>${dn?dn[0]:''}</i></div>
     <div class="kt"><span>מחיר עכשיו</span><b>${D(P)}</b><i>ציון ${N(sg(sc)+f(sc*100,0))}</i></div>
     <div class="kt"><span>תנודה יומית רגילה</span><b>${N('±$'+f(A,2))}</b><i>${N(f(c.stats.atr,1)+'%')}</i></div></div>`;
  }
  const {stop,why,rk,tl,t1,t2l,t2,rr,E,NH,ht,be}=pc_;
  const sh=Math.max(0,Math.min(Math.floor(acct*risk/100/rk),Math.floor(acct/P))),pos=sh*P,loss=sh*rk;
  const rrTone=['',rr>=1?`היעד רחוק פי ${f(rr,1)} מהסטופ`:'היעד קרוב יותר מהסטופ'];
  const evTone=!ht?['','--','אין מספיק היסטוריה']:(ht.lo>0?['up','חיובית','גם הקצה הנמוך של הטווח מעל 0']:(ht.hi<0?['dn','שלילית','גם הקצה הגבוה של הטווח מתחת ל-0']:['','לא ברורה','הטווח כולל את 0: ההיסטוריה לא מכריעה']));
  const head=dir>0?`<div class="msg" style="text-align:right;margin-bottom:10px;color:var(--g)">▲ כיוון: קנייה (ציון ${N(sg(sc)+f(sc*100,0))})</div>`:`<div class="msg" style="text-align:right;margin-bottom:10px;color:var(--r)">▼ כיוון: מכירה (ציון ${N(f(sc*100,0))}). אם אתה מחזיק: שקול יציאה. מכירה בחסר (short) רק אם אתה יודע מה אתה עושה.</div>`;
  return head0+head+`<div class="kgrid">
   <div class="kt"><span>כניסה</span><b>${D(P)}</b><i>מחיר עכשיו</i></div>
   <div class="kt"><span>סטופ (יציאה בהפסד)</span><b class="dn">${D(stop)}</b><i>${pct((stop/P-1)*100)} · ${why}</i></div>
   <div class="kt"><span>יעד 1</span><b class="up">${D(t1)}</b><i>${pct((t1/P-1)*100)} · ${tl?'הרמה הראשונה בדרך: '+tl[0]:'אין רמה בדרך: פי 2 מהסיכון'}</i></div>
   <div class="kt"><span>יעד 2</span><b class="up">${D(t2)}</b><i>${pct((t2/P-1)*100)} · ${t2l?t2l[0]:'אין רמה בדרך, לפי יחס'}</i></div>
   <div class="kt"><span>הפסד : רווח</span><b class="${rrTone[0]}"><bdi dir="ltr">1 : ${f(rr,1)}</bdi></b><i>${rrTone[1]} · כדי להרוויח צריך שהיעד יגיע ראשון ביותר מ-${N(f(be*100,0)+'%')} מהפעמים</i></div>
   <div class="kt"><span>בעבר: היעד הגיע לפני הסטופ</span><b class="${ht&&ht.pw!=null?(ht.pw>be&&ht.ev>0?'up':(ht.pw<be&&ht.ev<0?'dn':'')):''}">${ht&&ht.pw!=null?N(f(ht.pw*100,0)+'%'):'--'}</b><i>${ht?`מתוך העסקאות שהגיעו לאחד מהשניים · ב-${N(f(ht.pn*100,0)+'%')} אף אחד לא נגע תוך ${NH} ימים`:'פחות מ-10 חלונות בלתי-תלויים: אין מספיק היסטוריה'}</i></div>
   <div class="kt"><span>תוחלת לפי ההיסטוריה</span><b class="${evTone[0]}">${ht?N(sg(ht.ev)+f(ht.ev,2)+'R'):'--'}</b><i>${evTone[1]}${ht?` · טווח ${N(sg(ht.lo)+f(ht.lo,2))} עד ${N(sg(ht.hi)+f(ht.hi,2))}R · ${evTone[2]}`:''}</i></div>
   <div class="kt"><span>כמה מניות</span><b>${N(sh.toLocaleString())}</b><i>${N('$'+Math.round(pos).toLocaleString())} = ${N(f(pos/acct*100,0)+'%')} מהתיק</i></div>
   <div class="kt"><span>הפסד מקסימלי בסטופ</span><b class="dn">${N('$'+Math.round(loss).toLocaleString())}</b><i>${N(f(loss/acct*100,2)+'%')} מהתיק${loss/acct*100<risk-0.005?' · פחות מהסיכון שבחרת, כי אין בתיק כסף ליותר מניות':''}</i></div>
   <div class="kt"><span>הגדרות</span><i style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">תיק $<input id="pacct" type="number" inputmode="decimal" value="${acct}" style="width:90px;font-size:16px;padding:4px 6px;text-transform:none" onchange="setPlan()"> סיכון %<input id="prisk" type="number" inputmode="decimal" step="0.25" value="${risk}" style="width:64px;font-size:16px;padding:4px 6px" onchange="setPlan()"></i></div></div>
   ${rr<1.2&&dir*(E-stop)>0&&dir*(P-E)>0?`<div class="msg" style="text-align:right;margin-top:10px">כניסה טובה יותר לפי הספר: ${dir>0?'לחכות לירידה ל':'לחכות לעלייה ל'}<b>${D(E)}</b> (${pct((E/P-1)*100)}). שם, עם אותו סטופ ויעד, היחס הוא 1:2.</div>`:''}
   ${c.lean.earn_soon?'<div class="earnw" style="margin-top:10px">⚠ דוח רבעוני צפוי ב-7 ימי המסחר הקרובים: המחיר יכול לקפוץ מעבר לסטופ. לשקול להקטין כמות או לחכות לאחרי הדוח.</div>':''}
   <div class="caution" style="margin-top:10px">איך זה מחושב: הסטופ מעבר לתמיכה הקרובה (או ההתנגדות, במכירה) עם מרווח של חצי ATR, ובין 1 ל-4 ATR מהמחיר. יעד 1 הוא המכשול הראשון בכיוון העסקה (שם המחיר עלול להיעצר), ויעד 2 הרמה שאחריו. אם המכשול קרוב מהסטופ, העסקה לא כדאית לפי הספר. כמות המניות נקבעת כך שאם הסטופ נפגע תפסיד בדיוק את אחוז הסיכון שבחרת. מקובל 0.5%-2%.<br>"בעבר" ו"תוחלת": אותה עסקה (אותו מרחק באחוזים לסטופ וליעד) נבדקה על כל יום ב-${N((c.hx||c).c.length)} ימי המסחר האחרונים של ${S.sym}, עד ${NH} ימי מסחר. R = הסיכון שלך: <bdi dir="ltr">+1R</bdi> = הרווחת סכום שווה להפסד בסטופ. יום שבו נגעו גם בסטופ וגם ביעד נספר כסטופ, ופתיחה בפער מעבר לסטופ נספרת במחיר הפתיחה (הפסד גדול מ-1R). זו בדיקה על כל הימים, לא רק על ימים עם ציון דומה, והיא כוללת את המגמה של המניה בתקופה הזו, שלא בהכרח תימשך.</div>`;
}
function setPlan(){try{const a=+$('pacct').value,r=+$('prisk').value;if(a>0)localStorage.pacct=a;if(r>0&&r<=10)localStorage.prisk=r}catch(e){}if(PC)$('plan').innerHTML=planHTML(PC)}

function spHTML(sp){
  if(!sp||sp.error||!sp.h)return '';
  const H=[['1','מחר'],['5','5 ימי מסחר'],['10','10 ימי מסחר']],pc=x=>N(f(x*100,0)+'%'),sp1=sp.h['5']||{};
  const rows=H.map(([h,l])=>{const x=sp.h[h];if(!x||x.error)return '';
    const q=x.range,nw=s=>`<span style="white-space:nowrap">${s}</span>`;return `<tr><td>${l}<div class="mut" style="font-size:12px">מדגם ${x.sample_grade}</div></td><td><b style="font-size:17px">${pc(x.p_final)}</b><div class="mut" style="font-size:12px">${nw('בערך '+N(f(x.ci[0]*100,0)+'%–'+f(x.ci[1]*100,0)+'%'))}</div></td><td>${q?nw(N(sg(q['0.1']*100)+f(q['0.1']*100,1)+'%'))+' עד '+nw(N(sg(q['0.9']*100)+f(q['0.9']*100,1)+'%')):'--'}</td></tr>`}).join('');
  const t=(sp.h['1']||sp1).touch_hist,s=(sp.h['1']||sp1).touch_sim,tp=(sp.h['1']||sp1).touch_params;
  const st=sp1.state;
  return `<section class="card sec"><h2>סיכוי לעלייה לפי ההיסטוריה של המניה</h2>
   <p class="sub">מחושב משיעור העלייה בפועל של ${S.sym} בעבר (אותו אופק), עם הטווח שבו האחוז האמיתי כנראה נמצא. נבדק על 150 מניות ועל נתוני עבר שלא שימשו לבנייה: שום שיטה אחרת לא עקפה אותו, לכן זו התשובה הכנה. <b>כל המספרים כאן הם תיאור של העבר של המניה, לא תחזית.</b></p>
   <div style="overflow-x:auto"><table><thead><tr><th>תוך</th><th>סיכוי לעלייה</th><th>תשואה רגילה<div class="mut" style="font-weight:400;font-size:11.5px">8 מתוך 10 פעמים</div></th></tr></thead><tbody>${rows}</tbody></table></div>
   ${t&&tp?`<div class="kgrid" style="margin-top:12px">
     <div class="kt"><span>יעד ${N('+'+f(tp.up*100,1)+'%')} לפני סטופ ${N('-'+f(tp.dn*100,1)+'%')} (תוך ${N(tp.N)} ימים)</span><b class="up">${pc(t.p_up_first)}</b><i>היעד נפגע קודם</i></div>
     <div class="kt"><span>הסטופ נפגע קודם</span><b class="dn">${pc(t.p_dn_first)}</b><i>אותו יום = נחשב סטופ</i></div>
     <div class="kt"><span>אף אחד מהשניים</span><b>${pc(t.p_neither)}</b><i>${N(f(t.n_eff,0))} חלונות בלתי-תלויים</i></div>
     <div class="kt"><span>סימולציה, רק מחירי סגירה</span><b>${s?pc(s.p_up_first):'--'}</b><i>יעד קודם · בלי סחף עבר · לא רואה נגיעות בתוך היום, לכן בדרך כלל נמוך יותר</i></div></div>`:''}
   <div class="caution" style="margin-top:10px">${st?`מצב נוכחי: ${st.name}. זה תיאור בלבד, לא הוכח שהוא משנה את ההסתברות. `:''}טווח הביטחון הרחב הוא חלק מהתשובה: ההיסטוריה של מניה אחת קצרה, והסיכוי האמיתי קרוב ל-50% עד 54%. שימושי בעיקר כדי לדעת מה התנודה הסבירה ומה הסיכוי להגיע ליעד לפני הסטופ. לא ייעוץ השקעות.</div></section>`;
}
function planLine(c){
  let q;try{q=planCalc(c)}catch(e){return ''}
  const D=x=>N('$'+f(x,2)),go=`<a href="#plan" onclick="event.preventDefault();const p=$('plan');p.classList.remove('col');p.scrollIntoView({behavior:'smooth'})">לתוכנית המלאה</a>`;
  if(q.dir==0){const u=q.above[0],d=q.below[0];return `<div class="pline"><b>אין כניסה עכשיו.</b> ${u?`קנייה רק מעל ${D(u[1])}`:''}${u&&d?' · ':''}${d?`אזהרה מתחת ל-${D(d[1])}`:''} · ${go}</div>`}
  const ev=!q.ht?'':(q.ht.lo>0?'<span class="up">השתלם</span>':(q.ht.hi<0?'<span class="dn">לא השתלם</span>':'לא ברור שהשתלם'));
  return `<div class="pline"><b>${q.dir>0?'קנייה':'מכירה בחסר'} לפי הספר:</b> ${q.dir>0?'קונים':'מוכרים'} ב-${D(q.P)} · יוצאים בהפסד ב-<span class="dn">${D(q.stop)}</span> · ברווח ב-<span class="up">${D(q.t1)}</span>${ev?` · בעבר: ${ev}`:''} · ${go}</div>`;
}
function renderSum(a,b,c){
  const base=a.stats.base_rate,up=a.now?a.now.up:null,tilt=up==null?0:up-base;
  const f12=b?b.hist.find(h=>h.h=='12 חודשים'):null,mb=b&&b.market_base!=null?b.market_base:null,mk=c.market||a.market,st=c.stats,pats=c.patterns||[];
  const cl=(x,m)=>Math.max(-1,Math.min(1,x/m)),sig=c.lean.sig,mt=c.mtf,nw=c.news,earnSoon=c.lean.earn_soon;
  let score=c.lean.score;
  const bp=(c.sp&&!c.sp.error&&c.sp.h&&c.sp.h['5']&&!c.sp.h['5'].error&&c.sp.h['5'].ci)?c.sp.h['5']:null;
  const line=score>=0.45?'נטייה חזקה לקנייה':(score>=0.2?'נטייה לקנייה':(score<=-0.45?'נטייה חזקה למכירה':(score<=-0.2?'נטייה למכירה':'ניטרלי: להחזיק / לחכות')));
  const lv=score>=0.2?'up':(score<=-0.2?'down':'none');
  const why=sig.filter(x=>Math.abs(x.s)>=0.25).sort((x,y)=>y.w*Math.abs(y.s)-x.w*Math.abs(x.s)).slice(0,3);
  const tech=a.tech.filter(t=>t.tone!='neutral').slice(0,5);
  let strong=[],weak=[];
  if(b&&b.fund){const sc=b.fund.items.filter(i=>i.v!=null&&i.good!='val'&&i.pct!=null).map(i=>({k:i.k,s:i.good=='low'?100-i.pct:i.pct}));
    strong=sc.filter(x=>x.s>=66).sort((x,y)=>y.s-x.s).slice(0,3);weak=sc.filter(x=>x.s<=33).sort((x,y)=>x.s-y.s).slice(0,3)}
const esc=x=>String(x).replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
  const rets=[['שבוע',st.r5],['חודש',st.r21],['3 חודשים',st.r63],['חצי שנה',st.r126],['שנה',st.r252]];
  const pc_=v=>v==null?'--':N(sg(v)+f(v,1)+'%');
  const kv=(k,v,cls,hint)=>`<div class="kt"><span>${k}</span><b class="${cls||''}">${v}</b>${hint?`<i>${hint}</i>`:''}</div>`;
  const rsiT=st.rsi>=70?'קנוי יתר':(st.rsi<=30?'מכור יתר':'נייטרלי');
  const ranges=[[90,'3 חודשים'],[180,'חצי שנה'],[365,'שנה'],[1095,'3 שנים']];
  $('tk').innerHTML=`${S.sym}<span>${N('$'+f(c.price,2))} · <b class="${c.chg>=0?'up':'dn'}">${N(sg(c.chg)+f(c.chg,2)+'%')}</b></span>`;
  $('app').innerHTML=`
  <section class="card hero1 lv-${lv}">
   ${c.lag>0?`<div class="earnw">⚠ הנתון האחרון של ${N(S.sym)} הוא מ-${N(c.last_bar)}, ${c.lag==1?'יום מסחר אחד':N(c.lag)+' ימי מסחר'} לפני השוק (אולי המסחר בה הופסק). הניתוח לא עדכני.</div>`:''}
   <div class="vrow"><div class="vt">${line}</div><div class="vsc">${N(sg(score)+f(score*100,0))}</div></div>
   <div class="smeter" aria-hidden="true"><i style="${score>=0?`left:50%;width:${Math.min(50,score*50)}%;background:var(--g)`:`right:50%;width:${Math.min(50,-score*50)}%;background:var(--r)`}"></i></div>
   <div class="sml" aria-hidden="true"><span>מכירה</span><span>0</span><span>קנייה</span></div>
   ${earnSoon?`<div class="earnw">⚠ דוח רבעוני ${nw.earn_src=='finnhub'?'':'משוער '}${nw.days_to==0?'היום':(nw.days_to==1?'מחר':'בעוד '+N(nw.days_to)+' ימי מסחר')} (${N(nw.next_earn)}). לפני דוח הניתוח הטכני פחות שווה, הציון הוחלש ב-30%</div>`:''}
   ${bp?`<div class="bpl">בעבר <bdi>${S.sym}</bdi> עלתה תוך 5 ימי מסחר ב-<b>${N(f(bp.p_final*100,0)+'%')}</b> מהפעמים <span class="mut">(בערך ${N(f(bp.ci[0]*100,0)+'%'+'–'+f(bp.ci[1]*100,0)+'%')})</span></div>`:''}
   <div class="disc">ציון מתוך ±100 לפי ספרי ניתוח טכני · לא הוכח שהוא חוזה · תיאור, לא ייעוץ</div>
   ${why.length?`<div class="why"><div class="wh">למה</div>${why.map(x=>`<div class="wr"><span><b class="${x.s>0?'up':'dn'}">${x.s>0?'▲':'▼'}</b> ${x.n}</span><span class="mut">${N(x.v)}</span></div>`).join('')}</div>`:''}
   ${mk?`<div class="mkl">השוק (SPY): ${mk.state} · ${N(sg(mk.day)+f(mk.day,2)+'%')} היום</div>`:''}
  </section>
  <section class="card sec fix"><div class="chd"><h2>גרף</h2><div class="seg">${ranges.map(([d,l])=>`<button class="${S.sdays==d?'on':''}" onclick="setRange(${d})">${l}</button>`).join('')}</div></div>
   <div style="height:300px;position:relative;margin-top:10px"><canvas id="d1" role="img" aria-label="גרף נרות יומיים עם ממוצעים נעים"></canvas></div>
   <div class="legend2">${SC.ma?'<span><i style="background:#a78bda"></i>ממוצע 20</span><span><i style="background:#d4a548"></i>ממוצע 50</span><span><i style="background:#7da3d9"></i>ממוצע 200</span>':''}${pats.length?'<span>▲▼ תבנית שזוהתה</span>':''}</div>
   <div class="ctg"><button class="${SC.ma?'on':''}" onclick="toggleSC('ma')">ממוצעים</button><button class="${SC.bb?'on':''}" onclick="toggleSC('bb')">בולינגר</button><button class="${SC.spy?'on':''}" onclick="toggleSC('spy')">מול SPY</button><button class="${SC.vp?'on':''}" onclick="toggleSC('vp')">פרופיל נפח</button></div></section>
  <div class="grpt">פרטים נוספים</div>
  ${spHTML(c.sp)}
  <section class="card sec" id="plan">${planHTML(c)}</section>
  <section class="card sec"><h2>נפח, RSI ו-MACD</h2><p class="sub">הקש (או עמוד עם העכבר) על יום לפרטים.</p>
   <div style="height:90px;position:relative"><canvas id="d2" role="img" aria-label="גרף נפח מסחר"></canvas></div>
   <div style="height:110px;position:relative"><canvas id="d3" role="img" aria-label="גרף RSI"></canvas></div>
   <div style="height:110px;position:relative"><canvas id="d4" role="img" aria-label="גרף MACD"></canvas></div></section>
  <section class="card sec"><h2>המספרים המרכזיים</h2>
   <div class="kgrid">
    ${rets.map(([k,v])=>kv('תשואה '+k,pc_(v),v==null?'':(v>=0?'up':'dn'))).join('')}
    ${kv('RSI (14)',N(st.rsi),st.rsi>=70?'dn':(st.rsi<=30?'up':''),rsiT)}
    ${kv('מרחק מממוצע 200',st.d200==null?'--':pc_(st.d200),st.d200>=0?'up':'dn')}
    ${kv('מרחק מממוצע 50',st.d50==null?'--':pc_(st.d50),st.d50>=0?'up':'dn')}
    ${kv('מרחק משיא שנה',pc_(st.from_hi),'dn',`שיא ${N('$'+f(st.hi52,2))}`)}
    ${kv('מרחק משפל שנה',pc_(st.from_lo),'up',`שפל ${N('$'+f(st.lo52,2))}`)}
    ${kv('מיקום בטווח שנה',N(st.pos52+'%'),'','0% = שפל, 100% = שיא')}
    ${kv('תנודתיות יומית (ATR)',N(f(st.atr,2)+'%'),'','כמה זזה ביום רגיל')}
    ${kv('נפח מול ממוצע 20 יום',st.rv==null?'--':N('x'+f(st.rv,2)),st.rv>=1.5?'up':'','מעל x1.5 = פעילות חריגה')}
    ${kv('בטא מול SPY',st.beta==null?'--':N(f(st.beta,2)),'','1 = זז כמו השוק, מעל 1 = תנודתי יותר')}
    ${kv('חוזק יחסי ל-SPY (3 חודשים)',st.rs3==null?'--':pc_(st.rs3),st.rs3>=0?'up':'dn','הפרש תשואה מול השוק')}
    ${c.sect?kv('חוזק מול '+c.sect.etf+' (3 חודשים)',pc_(c.sect.rs63),c.sect.rs63>=0?'up':'dn',c.sect.sector+(c.sect.industry?' · '+c.sect.industry:'')):''}
    ${kv('תמיכה / התנגדות (60 יום)',N('$'+f(c.levels.sup60,2)+' / $'+f(c.levels.res60,2)),'','שפל ושיא של 60 הימים האחרונים')}
   </div></section>
  <section class="card sec"><h2>איך הציון הכולל מורכב</h2><p class="sub">כל אות מקבל ציון בין -1 ל-+1 ומשקל. אותות שהוכחו חלשים בבדיקות מקבלים משקל נמוך.</p>
    <table><tr><th>אות</th><th>מצב</th><th>משקל</th><th>ציון</th></tr>
    ${sig.map(x=>`<tr><td><span class="dot ${x.t}" style="display:inline-block;margin-left:6px"></span>${x.n}</td><td>${N(x.v)}</td><td class="mut">${N('x'+x.w)}</td><td><div class="sbar"><i style="${x.s>=0?`left:50%;width:${x.s*50}%;background:var(--g)`:`right:50%;width:${-x.s*50}%;background:var(--r)`}"></i></div></td></tr>`).join('')}</table></section>
  <section class="card sec"><h2>מה אומר הגרף</h2><p class="sub">קריאה תיאורית של המחיר, לא תחזית.</p>
    ${tech.length?tech.map(i=>`<div class="ti"><span class="dot ${i.tone}"></span><div style="flex:1"><div class="a"><span>${i.title}</span><span>${N(i.value)}</span></div><div class="d">${N(i.text)}</div></div></div>`).join(''):'<div class="mut">אין סימנים חזקים לאף כיוון.</div>'}</section>
  <section class="card sec"><h2>מה אומרים הדוחות</h2><p class="sub">${b&&b.fund?`שנת כספים ${b.fund.fy}. מיקום מול 150 המניות הנזילות.`:(b&&b.q&&b.q.length?'':'אין דוחות כספיים זמינים למניה הזו.')}</p>
    ${b&&b.q&&b.q.length?`<div class="mut" style="margin:2px 0 6px">רבעונים אחרונים, מהדוחות הרשמיים לרשות ניירות הערך האמריקאית (SEC)</div>
     <table><tr><th>רבעון</th><th>הכנסות</th><th>מול שנה קודמת</th><th>מרווח תפעולי</th><th>מרווח נקי</th></tr>${b.q.map(r=>`<tr><td style="white-space:nowrap"><bdi dir="ltr">${String(r.end).slice(5,7)}/${String(r.end).slice(2,4)}</bdi></td><td style="white-space:nowrap"><bdi dir="ltr">${r.rev>=1e9?'$'+f(r.rev/1e9,1)+'B':'$'+f(r.rev/1e6,0)+'M'}</bdi></td><td style="color:${r.rev_yoy==null?'inherit':(r.rev_yoy>=0?'var(--g)':'var(--r)')}">${r.rev_yoy==null?'--':N(sg(r.rev_yoy)+f(r.rev_yoy*100)+'%')}</td><td>${r.om==null?'--':N(f(r.om*100)+'%')}</td><td>${r.nm==null?'--':N(f(r.nm*100)+'%')}</td></tr>`).join('')}</table>
     <div class="mut" style="font-size:12px;margin:4px 0 10px">מידע בלבד, לא נכנס לציון.${b.fund?' הפסים למטה: הדוח השנתי מול 150 המניות.':''}</div>`:''}
    ${b&&b.fund?b.fund.items.filter(i=>i.v!=null).map(i=>{const p=i.pct??50,good=i.good=='high'?(p>=66?'g':(p<=33?'r':'n')):(i.good=='low'?(p<=33?'g':(p>=66?'r':'n')):'n'),col={g:'var(--g)',r:'var(--r)',n:'var(--gy)'}[good];
      const val=i.fmt=='pct'?N(sg(i.v)+f(i.v*100)+'%'):(i.fmt=='pp'?N(sg(i.v)+f(i.v*100)+' נק׳'):N(f(i.v)+'x'));
      return `<div class="fi"><div class="r"><span>${i.k}</span><b>${val}</b></div><div class="pb"><i style="width:${p}%;background:${col}"></i></div></div>`}).join(''):''}
    ${strong.length?`<div class="mut" style="margin-top:8px">חזק יחסית: ${strong.map(x=>x.k).join(' · ')}</div>`:''}${weak.length?`<div class="mut">חלש יחסית: ${weak.map(x=>x.k).join(' · ')}</div>`:''}</section>
  <section class="card sec"><h2>טווח ארוך</h2><p class="sub">בעבר ${S.sym} עלתה תוך 12 חודשים ב-${f12?N(f12.up+'%'):'--'} מהפעמים${mb!=null?` (השוק: ${N(mb+'%')})`:''}. תקופה אחת בשוק, לא תחזית.</p>
   <div class="lks"><button onclick="setTab('long')">לפירוט טווח ארוך</button>${typeof loadList=='undefined'?`<button onclick="setTab('short')">מודל לטווח קצר (ניסיוני)</button>`:''}</div></section>
  <section class="card sec" id="vpsec"><div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;align-items:center"><div><h2>פרופיל נפח ודלתא לטווח שסימנת</h2><p class="sub" style="margin:0">כמה מסחר נעשה בכל רמת מחיר ואיפה אזור הערך. <span class="pst">תיאור בלבד: בבדיקה שלנו לא חזה תשואה</span> סמן טווח בגרף (בטלפון: לחיצה ארוכה ואז גרירה) או בחר:</p></div>
   <div class="seg"><button onclick="presetSel(20)">20 ימים</button><button onclick="presetSel(60)">60 ימים</button><button onclick="presetSel(120)">120 ימים</button><button onclick="presetSel(0)">כל הטווח</button></div></div>
   <div id="vpbody" style="margin-top:12px"><div class="msg">טוען...</div></div></section>
  <section class="card sec"><h2>תבניות בגרף</h2><p class="sub">דגלים, ראש וכתפיים, שיא ושפל כפול, משולשים ופריצות טווח. בבדיקה על 3 שנים אף תבנית לא הראתה יתרון ניבוי, לכן הן מידע בלבד.</p>
    ${pats.length?pats.map(p=>`<div class="ti"><span class="dot ${p.direction=='bull'?'bull':'bear'}"></span><div style="flex:1"><div class="a"><span>${p.name_he}</span><span class="mut">לפני ${N(p.age_bars)} ימים</span></div><div class="d">${N(p.text_he||'')}${p.target?` · יעד ${N('$'+f(p.target,2))}`:''}${p.stop?` · ביטול מתחת/מעל ${N('$'+f(p.stop,2))}`:''}</div></div></div>`).join(''):'<div class="mut">לא זוהתה תבנית פעילה ב-10 הימים האחרונים.</div>'}</section>
  ${nw?`<section class="card sec"><h2>חדשות</h2><p class="sub">כותרות אחרונות. ירוק / אדום = מילים חיוביות / שליליות בכותרת (קירוב גס). דוח אחרון (משוער): ${nw.last_earn?N(nw.last_earn):'--'} · דוח הבא: ${nw.next_earn?N(nw.next_earn):'--'}${nw.days_to!=null?` (בעוד ${N(nw.days_to)} ימי מסחר, הערכה)`:''}</p>
   <div class="news">${nw.items.map(i=>`<div class="nwi"><span class="dot ${i.tone>0?'bull':(i.tone<0?'bear':'neutral')}"></span><div><a href="${/^https?:\/\//i.test(i.url||'')?esc(i.url):'#'}" target="_blank" rel="noopener noreferrer" dir="ltr">${esc(i.h)}</a><div class="mut" style="font-size:12px"><bdi dir="ltr">${i.t}</bdi> · ${esc(i.src)}</div></div></div>`).join('')||'<div class="msg">אין כתבות</div>'}</div></section>`:''}`;
  drawDash(c);attachSel(c);initSel(c);
}
let SEL=null,CUR=null,DRAG=false;
const vpPlug={id:'vpov',afterDatasetsDraw(ch){
  if(!SC.vp||!VP||!VP.levels||(VP.symbol&&VP.symbol!=S.sym))return;
  const y=ch.scales.y,{left,right,top,bottom}=ch.chartArea,g=ch.ctx,n=VP.levels.length,tot=VP.levels.map((_,i)=>VP.buy[i]+VP.sell[i]),mx=Math.max(...tot);
  if(!(mx>0))return;
  const step=n>0&&VP.hi>VP.lo?(VP.hi-VP.lo)/n:1,W=(right-left)*0.22,[va,vb]=VP.va||[-1,-1];
  g.save();
  for(let i=0;i<n;i++){
    const y1=y.getPixelForValue(VP.levels[i]+step/2),y2=y.getPixelForValue(VP.levels[i]-step/2);
    if(y2<top||y1>bottom)continue;
    const h=Math.max(1,Math.abs(y2-y1)-1),yy=Math.min(y1,y2)+0.5,wb=W*VP.buy[i]/mx,ws=W*VP.sell[i]/mx,a=i>=va&&i<=vb?0.42:0.2;
    g.fillStyle=`rgba(76,183,130,${a})`;g.fillRect(right-wb,yy,wb,h);
    g.fillStyle=`rgba(224,105,95,${a})`;g.fillRect(right-wb-ws,yy,ws,h);
  }
  const hl=(v,col,dash,txt)=>{const py=y.getPixelForValue(v);if(py<top||py>bottom)return;g.strokeStyle=col;g.lineWidth=1.3;g.setLineDash(dash);g.beginPath();g.moveTo(left,py);g.lineTo(right,py);g.stroke();
    g.setLineDash([]);g.font='11px Segoe UI, sans-serif';const tw=g.measureText(txt).width;g.fillStyle='rgba(17,19,21,.8)';g.fillRect(left+2,py-15,tw+8,14);g.fillStyle=col;g.textAlign='left';g.fillText(txt,left+6,py-4)};
  hl(VP.vah,'rgba(125,163,217,.9)',[5,4],'VAH $'+f(VP.vah,2));
  hl(VP.val,'rgba(125,163,217,.9)',[5,4],'VAL $'+f(VP.val,2));
  hl(VP.poc,'#d4a548',[],'POC $'+f(VP.poc,2));
  g.restore();
}};
const selPlug={id:'sel',beforeDatasetsDraw(ch){const vs=document.getElementById('vpsec');if(!SEL||(!SC.vp&&!DRAG&&(!vs||vs.classList.contains('col'))))return;const x=ch.scales.x,{top,bottom}=ch.chartArea,g=ch.ctx,a=Math.min(SEL.a,SEL.b),b=Math.max(SEL.a,SEL.b),xa=x.getPixelForValue(a)-3,xb=x.getPixelForValue(b)+3;g.save();g.fillStyle='rgba(125,163,217,.14)';g.fillRect(xa,top,xb-xa,bottom-top);g.strokeStyle='rgba(125,163,217,.75)';g.lineWidth=1;g.strokeRect(xa,top,xb-xa,bottom-top);g.restore()}};
window.addEventListener('mouseup',()=>{if(!DRAG||!CUR)return;DRAG=false;if(SEL&&Math.abs(SEL.a-SEL.b)>=2){const a=Math.min(SEL.a,SEL.b),b=Math.max(SEL.a,SEL.b);S.sel={s:CUR.dates[a],e:CUR.dates[b]};loadProfile(S.sel.s,S.sel.e)}else if(S.sel){initSel(CUR)}});
function attachSel(c){
  CUR=c;const cv=$('d1'),n=c.dates.length;cv.style.cursor='crosshair';cv.style.userSelect='none';cv.addEventListener('dragstart',e=>e.preventDefault());
  const idx=e=>{const r=cv.getBoundingClientRect(),v=DC[0].scales.x.getValueForPixel(e.clientX-r.left);return Math.max(0,Math.min(n-1,Math.round(v)))};
  cv.addEventListener('mousedown',e=>{if(e.button!=0)return;DRAG=true;const i=idx(e);SEL={a:i,b:i}});
  cv.addEventListener('mousemove',e=>{if(DRAG){SEL.b=idx(e);DC[0].draw()}});
  let lp=null,sx=0,sy=0,tsel=false;
  cv.addEventListener('touchstart',e=>{if(e.touches.length!=1)return;const t=e.touches[0];sx=t.clientX;sy=t.clientY;clearTimeout(lp);
    lp=setTimeout(()=>{tsel=true;const i=idx(t);SEL={a:i,b:i};DC[0].draw();try{navigator.vibrate&&navigator.vibrate(15)}catch(_){}},380)},{passive:true});
  cv.addEventListener('touchmove',e=>{const t=e.touches[0];if(tsel){e.preventDefault();SEL.b=idx(t);DC[0].draw()}else if(Math.abs(t.clientX-sx)>8||Math.abs(t.clientY-sy)>8)clearTimeout(lp)},{passive:false});
  const clearTips=()=>DC.forEach(ch=>{try{if(ch){ch.setActiveElements([]);ch.tooltip.setActiveElements([],{x:0,y:0});ch.update('none')}}catch(_){}});
  cv.addEventListener('touchend',()=>{clearTimeout(lp);if(!tsel)return;tsel=false;setTimeout(clearTips,50);
    if(Math.abs(SEL.a-SEL.b)>=2){const a=Math.min(SEL.a,SEL.b),b=Math.max(SEL.a,SEL.b);S.sel={s:CUR.dates[a],e:CUR.dates[b]};loadProfile(S.sel.s,S.sel.e)}else initSel(CUR)});
  cv.addEventListener('contextmenu',e=>e.preventDefault());
}
function initSel(c){
  const n=c.dates.length;let a=Math.max(0,n-60),b=n-1;
  if(S.sel){const i=c.dates.indexOf(S.sel.s),j=c.dates.indexOf(S.sel.e);if(i>=0&&j>i){a=i;b=j}else S.sel=null}
  SEL={a,b};DC[0].draw();loadProfile(c.dates[a],c.dates[b]);
}
function presetSel(k){
  if(!CUR)return;const n=CUR.dates.length,a=k?Math.max(0,n-k):0;S.sel={s:CUR.dates[a],e:CUR.dates[n-1]};SEL={a,b:n-1};DC[0].draw();loadProfile(S.sel.s,S.sel.e);
}
async function loadProfile(s,e){
  const el=$('vpbody');if(!el)return;
  const p=await api(`/api/vprofile?symbol=${encodeURIComponent(S.sym)}&start=${s}&end=${e}`);
  if(p.error){el.innerHTML=`<div class="msg">${p.error}</div>`;return}
  renderProfile(p);
}
function renderProfile(p){
  VP=p;if(DC[0])DC[0].draw();
  const el=$('vpbody');if(!el)return;
  const kv=(k,v,cls,h)=>`<div class="kt"><span>${k}</span><b class="${cls||''}">${v}</b>${h?`<i>${h}</i>`:''}</div>`;
  const dpos=p.delta_ratio>=3?'bull':(p.delta_ratio<=-3?'bear':'neutral');
  const posT=p.pos=='מעל אזור הערך'?'המחיר מעל המקום שבו נעשה רוב המסחר בטווח: הקונים דחפו אותו למעלה':(p.pos=='מתחת לאזור הערך'?'המחיר מתחת למקום שבו נעשה רוב המסחר בטווח: המוכרים דחפו אותו למטה':'המחיר בתוך האזור שבו נעשה רוב המסחר בטווח (איזון)');
  const dT=p.delta_ratio>=3?`דלתא חיובית (${N(sg(p.delta_ratio)+f(p.delta_ratio,1)+'%')}): בקירוב, הקונים שולטים בנפח בטווח הזה`:(p.delta_ratio<=-3?`דלתא שלילית (${N(f(p.delta_ratio,1)+'%')}): בקירוב, המוכרים שולטים בנפח בטווח הזה`:`דלתא קרובה לאפס (${N(sg(p.delta_ratio)+f(p.delta_ratio,1)+'%')}): אין שליטה ברורה של קונים או מוכרים`);
  el.innerHTML=`<div class="vpgrid"><div style="height:440px;position:relative"><canvas id="vpc" role="img" aria-label="פרופיל נפח: כמה מסחר נעשה בכל רמת מחיר"></canvas></div>
   <div><div class="kgrid" style="grid-template-columns:1fr 1fr">
    ${kv('הטווח שסומן','<bdi dir="ltr" style="font-size:14px">'+p.start+' → '+p.end+'</bdi>','',p.n+' ימי מסחר')}
    ${kv('נקודת שליטה (POC)',N('$'+f(p.poc,2)),'','המחיר עם הכי הרבה נפח')}
    ${kv('אזור ערך (70% מהנפח)',N('$'+f(p.val,2)+' – $'+f(p.vah,2)))}
    ${kv('מחיר אחרון',N('$'+f(p.last,2)),'',p.pos)}
    ${kv('מרחק מה-POC',N(sg(p.dist_poc)+f(p.dist_poc,1)+'%'),p.dist_poc>=0?'up':'dn')}
    ${kv('דלתא (קירוב)',N(sg(p.delta_ratio)+f(p.delta_ratio,1)+'%'),p.delta_ratio>=0?'up':'dn','קונים פחות מוכרים מתוך הנפח')}
    ${kv('תשואה בטווח',N(sg(p.ret)+f(p.ret,1)+'%'),p.ret>=0?'up':'dn')}
    ${kv('שיא / שפל בטווח',N('$'+f(p.hi,2)+' / $'+f(p.lo,2)))}</div>
    <div class="ti" style="margin-top:12px"><span class="dot ${p.pos=='מעל אזור הערך'?'bull':(p.pos=='מתחת לאזור הערך'?'bear':'neutral')}"></span><div style="flex:1"><div class="d">${posT}</div></div></div>
    <div class="ti"><span class="dot ${dpos}"></span><div style="flex:1"><div class="d">${dT}</div></div></div>
    <div class="caution">איך לקרוא: כל פס הוא כמות המסחר בטווח מחירים (ירוק = קונים, אדום = מוכרים). הפס הארוך ביותר הוא ה-POC, אזור הערך מסומן בצבע חזק. הדלתא היא קירוב: נפח כל יום מחולק לקונים ולמוכרים לפי מיקום הסגירה בטווח היום, כי אין לנו נתוני עסקאות אמיתיים בחינם.${p.est?' נפח הימים האחרונים מוערך יחסית לנפח הרגיל.':''} בבדיקות לא נמצא עדיין שפרופיל נפח מנבא מחירים, זה כלי תיאורי.</div></div></div>`;
  if(window.vpChart)window.vpChart.destroy();
  const L=[...p.levels].reverse(),B=[...p.buy].reverse(),Sl=[...p.sell].reverse(),n=L.length,[a,b]=p.va,inVA=i=>{const k=n-1-i;return k>=a&&k<=b};
  const pocI=p.poc_i!=null?n-1-p.poc_i:L.indexOf(p.poc),lastI=L.reduce((m,x,i)=>Math.abs(x-p.last)<Math.abs(L[m]-p.last)?i:m,0);
  const lastLine={id:'lastp',afterDatasetsDraw(ch){const y=ch.scales.y.getPixelForValue(lastI),{left,right}=ch.chartArea,g=ch.ctx;g.save();g.strokeStyle='#d4a548';g.setLineDash([5,4]);g.beginPath();g.moveTo(left,y);g.lineTo(right,y);g.stroke();g.fillStyle='#d4a548';g.font='11px Segoe UI';g.textAlign='right';g.fillText('מחיר אחרון $'+f(p.last,2),right-4,y-4);g.restore()}};
  window.vpChart=new Chart($('vpc'),{type:'bar',plugins:[lastLine],data:{labels:L.map(x=>'$'+f(x,2)),datasets:[
   {label:'קונים (קירוב)',data:B,backgroundColor:L.map((_,i)=>inVA(i)?'rgba(76,183,130,.85)':'rgba(76,183,130,.4)'),borderColor:L.map((_,i)=>i==pocI?'#fff':'transparent'),borderWidth:L.map((_,i)=>i==pocI?1.5:0)},
   {label:'מוכרים (קירוב)',data:Sl,backgroundColor:L.map((_,i)=>inVA(i)?'rgba(224,105,95,.85)':'rgba(224,105,95,.4)'),borderColor:L.map((_,i)=>i==pocI?'#fff':'transparent'),borderWidth:L.map((_,i)=>i==pocI?1.5:0)}]},
   options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{position:'bottom',labels:{boxWidth:14,usePointStyle:true}},tooltip:{rtl:true,backgroundColor:'#141619',borderColor:'#2a2e33',borderWidth:1,callbacks:{label:t=>`${t.dataset.label}: ${f(t.parsed.x,2)} מיליון מניות`}}},
   scales:{x:{stacked:true,position:'top',grid:{color:'rgba(255,255,255,.05)'},ticks:{callback:v=>v+'M'}},y:{stacked:true,grid:{display:false},ticks:{maxTicksLimit:14,autoSkip:true}}}}});
}
function drawDash(c){
  DC.forEach(x=>x&&x.destroy());DC=[];
  Chart.defaults.color='#9aa0a6';Chart.defaults.font.family='Segoe UI,Arial';
  const grid={color:'rgba(255,255,255,.05)'},yw=s=>{s.width=58},tip={rtl:true,backgroundColor:'#141619',borderColor:'#2a2e33',borderWidth:1,padding:10,titleColor:'#e6e8eb',bodyColor:'#c9cdd2'};
  const L=c.dates,n=L.length,G='#4cb782',R='#e0695f',up=i=>c.c[i]>=c.o[i];
  const colr=a=>c.c.map((_,i)=>up(i)?G:R);
  const hov=(e,els,chart)=>{DC.forEach(o=>{if(!o||o===chart)return;if(els.length){const i=els[0].index;o.setActiveElements([{datasetIndex:0,index:i}]);o.tooltip.setActiveElements([{datasetIndex:0,index:i}],{x:els[0].element.x,y:0})}else{o.setActiveElements([]);o.tooltip.setActiveElements([],{x:0,y:0})}o.update('none')})};
  const xs=(show)=>({ticks:{maxTicksLimit:8,display:show},grid,offset:true});
  const base=(extra)=>({responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},onHover:hov,layout:{padding:{left:0,right:0}},...extra});
  const line=(label,data,color,dash,w)=>({type:'line',label,data,borderColor:color,borderWidth:w||1.2,borderDash:dash||[],pointRadius:0,order:1});
  const ds=[{type:'bar',label:'טווח',data:L.map((_,i)=>[c.l[i],c.h[i]]),backgroundColor:colr(),borderColor:colr(),borderWidth:1,barPercentage:0.08,categoryPercentage:1,grouped:false,order:3},
    {type:'bar',label:'נר',data:L.map((_,i)=>[c.o[i],c.c[i]]),backgroundColor:colr(),borderColor:colr(),borderWidth:1,barPercentage:0.75,categoryPercentage:1,grouped:false,order:2}];
  if(SC.ma){ds.push(line('ממוצע 20',c.sma20,'#a78bda',[],1));ds.push(line('ממוצע 50',c.sma50,'#d4a548',[],1.4));ds.push(line('ממוצע 200',c.sma200,'#7da3d9',[],1.6))}
  if(SC.bb){ds.push(line('בולינגר עליון',c.bbu,'rgba(154,160,166,.55)',[4,3],1));ds.push(line('בולינגר תחתון',c.bbl,'rgba(154,160,166,.55)',[4,3],1))}
  if(SC.spy)ds.push(line('SPY (מנורמל)',c.spy,'#e6e8eb',[2,2],1.2));
  ds.push(line('התנגדות 60 יום',L.map(_=>c.levels.res60),'rgba(224,105,95,.5)',[6,4],1));ds.push(line('תמיכה 60 יום',L.map(_=>c.levels.sup60),'rgba(76,183,130,.5)',[6,4],1));
  const vals=[...c.l,...c.h,...(SC.bb?c.bbu.concat(c.bbl):[]),...(SC.spy?c.spy:[])].filter(v=>v!=null),ymin=Math.floor(Math.min(...vals)*0.985),ymax=Math.ceil(Math.max(...vals)*1.015);
  const pm=(c.patterns||[]).map(p=>({x:Math.max(0,n-1-(p.age_bars||0)),y:p.level||c.c[n-1],d:p.direction,t:p.name_he}));
  if(pm.length)ds.push({type:'line',label:'תבנית',data:L.map((_,i)=>{const m=pm.find(p=>p.x==i);return m?m.y:null}),showLine:false,pointStyle:L.map((_,i)=>{const m=pm.find(p=>p.x==i);return m&&m.d=='bear'?'triangle':'triangle'}),pointRotation:L.map((_,i)=>{const m=pm.find(p=>p.x==i);return m&&m.d=='bear'?180:0}),pointRadius:8,pointBackgroundColor:L.map((_,i)=>{const m=pm.find(p=>p.x==i);return m&&m.d=='bear'?R:G}),borderColor:'#fff',order:0});
  DC[0]=new Chart($('d1'),{type:'bar',plugins:[selPlug,vpPlug],data:{labels:L,datasets:ds},options:base({plugins:{legend:{display:false},tooltip:{...tip,callbacks:{title:t=>t.length?t[0].label:'',label:t=>{if(t.datasetIndex>1&&t.dataset.label!='תבנית')return null;if(t.datasetIndex==0)return null;if(t.datasetIndex==1){const i=t.dataIndex;return [`פתיחה ${f(c.o[i],2)}  גבוה ${f(c.h[i],2)}`,`נמוך ${f(c.l[i],2)}  סגירה ${f(c.c[i],2)}`]}const m=pm.find(p=>p.x==t.dataIndex);return m?m.t:null}}}},scales:{x:{ticks:{maxTicksLimit:5,align:'inner',maxRotation:0,callback:function(v){const d=this.getLabelForValue(v)||'';return d.slice(5,7)+'/'+d.slice(2,4)}},grid,offset:true},y:{position:'right',min:ymin,max:ymax,beginAtZero:false,ticks:{callback:v=>'$'+v},grid,afterFit:yw}}})});
  DC[1]=new Chart($('d2'),{type:'bar',data:{labels:L,datasets:[{label:'נפח יחסי',data:c.rv,backgroundColor:c.c.map((_,i)=>up(i)?'rgba(76,183,130,.55)':'rgba(224,105,95,.55)')}]},options:base({plugins:{legend:{display:false},tooltip:{...tip,callbacks:{label:t=>`נפח יחסי לממוצע 20 יום: x${f(t.parsed.y,2)}`}}},scales:{x:xs(false),y:{position:'right',min:0,suggestedMax:2.5,ticks:{callback:v=>'x'+v,maxTicksLimit:4},grid,afterFit:yw,title:{display:false}}}})});
  DC[2]=new Chart($('d3'),{type:'line',data:{labels:L,datasets:[{label:'RSI',data:c.rsi,borderColor:'#a78bda',borderWidth:1.4,pointRadius:0},{label:'70',data:L.map(_=>70),borderColor:'rgba(224,105,95,.5)',borderDash:[4,4],borderWidth:1,pointRadius:0},{label:'30',data:L.map(_=>30),borderColor:'rgba(76,183,130,.5)',borderDash:[4,4],borderWidth:1,pointRadius:0}]},options:base({plugins:{legend:{display:false},tooltip:{...tip,filter:t=>t.datasetIndex==0,callbacks:{label:t=>`RSI ${f(t.parsed.y,0)}`}}},scales:{x:xs(false),y:{position:'right',min:0,max:100,ticks:{stepSize:35,callback:v=>v},grid,afterFit:yw}}})});
  DC[3]=new Chart($('d4'),{type:'bar',data:{labels:L,datasets:[{type:'bar',label:'היסטוגרמה',data:c.mhist,backgroundColor:c.mhist.map(v=>v>=0?'rgba(76,183,130,.6)':'rgba(224,105,95,.6)'),order:2},{type:'line',label:'MACD',data:c.macd,borderColor:'#7da3d9',borderWidth:1.2,pointRadius:0,order:1},{type:'line',label:'סיגנל',data:c.msig,borderColor:'#d4a548',borderWidth:1.2,pointRadius:0,order:1}]},options:base({plugins:{legend:{display:false},tooltip:{...tip,filter:t=>t.datasetIndex==0,callbacks:{label:t=>`MACD ${f(c.macd[t.dataIndex],2)} · סיגנל ${f(c.msig[t.dataIndex],2)} · פער ${f(t.parsed.y,2)}`}}},scales:{x:{ticks:{maxTicksLimit:8,align:'inner',maxRotation:0},grid,offset:true},y:{position:'right',ticks:{maxTicksLimit:4},grid,afterFit:yw}}})});
}
async function loadScan(){
  const r=await api(`/api/scan?h=${S.sh||5}`);
  if(r.error){fail(r.error);return}
  renderScan(r);$('st').textContent=r.busy?`סורק... ${r.progress}/${r.total}`:'עודכן '+(r.updated||'--');
  timer=setTimeout(load,r.busy||!r.rows.length?4000:60000);
}
function renderScan(r){
  const top=r.rows.slice(0,15),bot=r.rows.slice(-8).reverse(),h=r.h;
  const row=x=>`<tr style="cursor:pointer" onclick="S.sym='${x.symbol}';setTab('short')"><td><b>${x.symbol}</b></td><td>${N('$'+f(x.price,2))}</td><td class="${x.chg>=0?'up':'dn'}">${N(sg(x.chg)+f(x.chg,2)+'%')}</td>
    <td class="${x.nudge>=0?'up':'dn'}"><b>${N(sg(x.nudge)+f(x.nudge,1))}</b></td><td>${N(f(x.pa)+'%')}</td><td>${N(f(x.p)+'%')}</td><td class="mut">${x.act.length?x.act.join(' · '):'—'}</td></tr>`;
  const head=`<tr><th>מניה</th><th>מחיר</th><th>שינוי היום</th><th>נטייה (נק׳)</th><th>הערכה אדפטיבית</th><th>מודל כללי</th><th>כללים פעילים</th></tr>`;
  const lv=r.live,lh=lv.by_h[String(h)];
  $('tk').innerHTML=`סורק יומי<span>${r.rows.length} מניות · אופק ${h==1?'יום':'5 ימים'}</span>`;
  $('app').innerHTML=`
  <section class="card sec"><div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px"><div><h2>המניות עם הנטייה החזקה ביותר היום</h2>
   <p class="sub">"נטייה" = כמה נקודות אחוז מעל שיעור הבסיס של המניה עצמה, לפי הכללים שהיו הכי עקביים בה. דירוג מניות זו מול זו, לא אחוז מוחלט. לחץ על מניה כדי לראות אותה בפירוט.</p></div>
   <div class="seg" style="align-self:flex-start"><button class="${h==5?'on':''}" onclick="S.sh=5;load()">5 ימים</button><button class="${h==1?'on':''}" onclick="S.sh=1;load()">יום</button></div></div>
   <div class="caution" style="margin:10px 0">בדיקת רווחיות בהיסטוריה (14 חודשים, עלויות כלולות): קנייה של 10 המניות המובילות בדירוג הזה לא ניצחה בחירה אקראית. הדירוג הוא אינדיקציה בלבד, לא איתות מסחר. המעקב החי למטה הוא הבדיקה האמיתית.</div>${r.rows.length?`<table>${head}${top.map(row).join('')}</table>`:`<div class="msg">${r.busy?`סורק ${r.progress}/${r.total} מניות... (בפעם הראשונה לוקח כמה דקות)`:'אין נתונים עדיין'}</div>`}</section>
  ${r.rows.length?`<section class="card sec"><h2>הנטייה החלשה ביותר</h2><table>${head}${bot.map(row).join('')}</table></section>`:''}
  <section class="card sec"><h2>מעקב חי: האם זה עובד בפועל?</h2>
   <p class="sub">כל יום אחרי הסגירה המערכת רושמת תחזית לכל המניות (קובץ שלא נמחק), ואחרי שהאופק עובר רושמת מה קרה. זה המבחן האמיתי היחיד, כי התחזיות נעשו לפני שהתוצאה ידועה.</p>
   <div class="stats"><div class="stat"><b>${lv.n_pred.toLocaleString()}</b><span>תחזיות שנרשמו (${lv.days} ימי מסחר)</span></div>
   <div class="stat"><b>${lh?lh.matured.toLocaleString():0}</b><span>תחזיות שהאופק שלהן עבר ויש תוצאה</span></div></div>
   ${lh&&lh.quintiles?`<table style="margin-top:12px"><tr><th>חמישון נטייה (1 = חלש, 5 = חזק)</th><th>עלו בפועל</th><th>תשואה עודפת על השוק</th><th>n</th></tr>${lh.quintiles.map(q=>`<tr><td>${q.q+1}</td><td>${N(q.up+'%')}</td><td class="${q.ex>=0?'up':'dn'}">${N(sg(q.ex)+q.ex+'%')}</td><td class="mut">${N(q.n)}</td></tr>`).join('')}</table>
   <div class="caution">אם הדירוג עובד, החמישון החזק (5) צריך להיות עקבית מעל החלש (1). כל עוד יש פחות מכמה עשרות ימי מסחר, זה רעש.</div>`:`<div class="caution">עדיין אין תחזיות שהאופק שלהן עבר. הרישום מתחיל אחרי הסגירה הקרובה, והתוצאות הראשונות מופיעות אחרי ${h} ימי מסחר. השרת צריך להיות פתוח אחרי הסגירה (16:20 שעון ניו יורק) כדי לרשום.</div>`}</section>`;
}
function fail(e){$('st').textContent=e;$('app').innerHTML=`<div class="msg">${e}</div>`;
  if(!/לא נמצאת|לא זמין|אין נתוני|שגויה/.test(String(e)))timer=setTimeout(load,15000)}  // retry only what can heal by itself
function gauge(p,base){
  const L=Math.PI*90,col=p>=base+2?'#4cb782':(p<=base-2?'#e0695f':'#7da3d9');
  const th=Math.PI*(1-base/100),bx=100+98*Math.cos(th),by=104-98*Math.sin(th),bx2=100+78*Math.cos(th),by2=104-78*Math.sin(th);
  return `<svg viewBox="0 0 200 118"><path d="M10 104 A90 90 0 0 1 190 104" fill="none" stroke="#24282d" stroke-width="15" stroke-linecap="round"/>
  <path d="M10 104 A90 90 0 0 1 190 104" fill="none" stroke="${col}" stroke-width="15" stroke-linecap="round" stroke-dasharray="${L*p/100} ${L}"/>
  <line x1="${bx}" y1="${by}" x2="${bx2}" y2="${by2}" stroke="#fff" stroke-width="2.5"/>
  <text x="100" y="86" text-anchor="middle" fill="#e6e8eb" font-size="33" font-weight="800">${f(p)}%</text>
  <text x="100" y="104" text-anchor="middle" fill="#9aa0a6" font-size="9.5">הקו הלבן = שיעור הבסיס ${base}%</text></svg>`}
function renderShort(r){
  const t=r.stats,v=r.verdict,hl=hlab(r.tf||'1D',r.h),icon={up:'▲',down:'▼',none:'⚖',neutral:'◆'}[v?v.level:'none'];
  const rs=r.reasons||[],mx=Math.max(3,...rs.map(x=>Math.abs(x.pp)));
  const grp={};r.tech.forEach(i=>(grp[i.group]=grp[i.group]||[]).push(i));
  const ad=r.adaptive;
  $('tk').innerHTML=`${r.symbol}<span>$${f(r.price,2)} · <b class="${r.chg>=0?'up':'dn'}">${N(sg(r.chg)+f(r.chg,2)+'%')}</b></span>`;
  $('app').innerHTML=`
  <section class="hero">
   <div class="card gauge"><div class="eyebrow">סיכוי לעלייה ${hl}${r.tf?` · גרף ${(TF.find(x=>x[0]==r.tf)||[0,''])[1]}`:''}</div>${r.now?gauge(r.now.up,t.base_rate):'<div class="msg">אין מספיק נתונים</div>'}
     <div class="pcts"><div><b class="up">${r.now?f(r.now.up):'--'}%</b><span>סיכוי לעלייה</span></div><div><b class="dn">${r.now?f(r.now.down):'--'}%</b><span>סיכוי לירידה</span></div></div></div>
   <div class="card verdict lv-${v?v.level:'none'}"><div class="eyebrow">האם הסיכוי לטובתנו?</div>
     <div class="t"><span class="badge">${icon}</span>${v?v.title:'אין מספיק נתונים'}</div>
     <ul>${v?v.bullets.map(b=>`<li>${N(b)}</li>`).join(''):''}</ul></div>
   <div class="card price"><div class="eyebrow">מחיר ותנודה</div><div class="big">$${f(r.price,2)}</div>
     <div class="${r.chg>=0?'up':'dn'}" style="font-weight:700">${N(sg(r.chg)+f(r.chg,2)+'%')} מהסגירה הקודמת</div>
     <div class="kv"><span>טווח סביר ${hl} (כ-68% מהמקרים)</span><b>${N('$'+f(r.range[0],2))} – ${N('$'+f(r.range[1],2))}</b></div>
     <div class="kv"><span>תנודה צפויה</span><b>${N('±'+f(r.range[2])+'%')}</b></div>
     <div class="kv"><span>מקור מחיר</span><b>${r.src}</b></div></div>
  </section>
  ${r.note?`<div class="caution" style="margin:0 0 14px">${r.note}</div>`:''}
  <section class="card sec"><h2>מחיר וסיכוי לעלייה לאורך זמן</h2>
   <p class="sub">למעלה: המחיר עם ממוצעים נעים (50 ו-200 יום). למטה: האחוז שהמערכת הייתה נותנת בכל יום, ממודל שלא ראה את העתיד. הקש (או עמוד עם העכבר) על יום כדי לראות עלייה וירידה באחוזים.</p>
   <div style="height:290px;position:relative"><canvas id="pc" role="img" aria-label="גרף מחיר לאורך זמן"></canvas></div>
   <div style="height:180px;position:relative;margin-top:6px"><canvas id="qc" role="img" aria-label="גרף הסיכוי לעלייה לאורך זמן"></canvas></div></section>
  <section class="two">
   <div class="card"><h2>למה? מה דוחף את הסיכוי</h2>
    <p class="sub">כל שורה היא מאפיין של המניה עכשיו. העמודה מראה כמה נקודות אחוז הוא מוסיף (ירוק) או מוריד (אדום) מהסיכוי. זה מה שהמודל למד מהעבר: תיאור סטטיסטי, לא הוכחה לסיבה.</p>
    ${rs.length?rs.map(x=>{const w=Math.min(50,Math.abs(x.pp)/mx*50);return `<div class="reason"><div class="row"><span>${x.label} <span class="val">· ${N(x.value)}</span></span><span class="pp ${x.pp>=0?'up':'dn'}">${N(sg(x.pp)+f(x.pp,2))} נק׳</span></div>
     <div class="bar"><i style="${x.pp>=0?`left:50%;width:${w}%;background:var(--g)`:`right:50%;width:${w}%;background:var(--r)`}"></i></div><div class="d">${N(x.desc)}</div></div>`}).join(''):'<div class="msg">אין נתונים</div>'}</div>
   <div class="card"><h2>מצב הגרף בטווח קצר</h2>
    <p class="sub">קריאה תיאורית של הגרף: מגמה, מומנטום, תמיכה והתנגדות. זה תיאור של המצב עכשיו ולא תחזית. מחוונים כאלה לא הראו יתרון יציב בבדיקות שלך.</p>
    <div class="meter"><i style="left:calc(${(r.tech_score+100)/2}% - 2px)"></i></div><div class="ml"><span>שלילי ${N('-100')}</span><span>ציון: <b style="color:var(--tx)">${N(sg(r.tech_score)+r.tech_score)}</b></span><span>${N('+100')} חיובי</span></div>
    ${Object.entries(grp).map(([g,a])=>`<div class="grp">${g}</div>`+a.map(i=>`<div class="ti"><span class="dot ${i.tone}"></span><div style="flex:1"><div class="a"><span>${i.title}</span><span>${N(i.value)}</span></div><div class="b">${N(i.text)}</div></div></div>`).join('')).join('')}</div>
  </section>
  ${ad?adaptivePanel(r,ad):''}
  <section class="card sec"><h2>עד כמה אפשר לסמוך על זה? (בדיקה מחוץ למדגם)</h2>
   <p class="sub">כל תחזית נבדקה מול מה שקרה בפועל, כשהמודל אומן רק על נתונים שקדמו לה. ${t.n.toLocaleString()} תחזיות, ${t.years}.</p>
   <div class="rel"><div class="stats">
     <div class="stat"><b>${t.auc}</b><span>AUC: היכולת להפריד ימים טובים מרעים. 0.50 = הטלת מטבע, 0.60 ומעלה = יתרון ממשי</span></div>
     <div class="stat"><b>${N(f(r.verdict?r.verdict.skill:0,2)+'%')}</b><span>שיפור מול "תמיד ${t.base_rate}%". אפס או שלילי = לא יותר טוב מניחוש לפי הממוצע</span></div>
     <div class="stat"><b>${N(t.pmin+'%'+'–'+t.pmax+'%')}</b><span>טווח האחוזים שהמודל נותן בפועל</span></div>
     <div class="stat"><b>${t.base_rate}%</b><span>שיעור הבסיס: באיזה אחוז מהמקרים מניה עלתה באופק הזה, בלי שום מודל</span></div></div>
    <div><div style="height:220px"><canvas id="cc" role="img" aria-label="גרף כיול: מה המערכת אמרה מול מה שקרה"></canvas></div><p class="note" style="margin-top:6px">גרף כיול: אופקי = מה שהמערכת אמרה, אנכי = מה שקרה. נקודות על האלכסון = המערכת אומרת אמת.</p></div></div>
   <div class="warn"><b>חשוב לדעת:</b> סיכוי גבוה אינו רווח, אין כאן עמלות והחלקה. הנתונים: Sharadar (היסטוריה עד 24.8.2026), Alpaca SIP כלל השוק (נרות יומיים מאז, בעיכוב 15 דקות) ו-Alpaca IEX (מחיר חי). רק מניות נזילות שקיימות היום (הטיית הישרדות), חלון של 5 שנים ומשטר שוק אחד. סביבת נייר בלבד, אין כאן פקודות מסחר ואין כאן ייעוץ השקעות.</div></section>`;
  draw(r);
}
function adaptivePanel(r,ad){
  const o=ad.oos;
  return `<section class="card sec"><h2>האלגוריתם שמתאים את עצמו למניה: מה עבד היסטורית דווקא ב-${r.symbol}</h2>
   <p class="sub">מתוך ${ad.n_rules} כללים נפוצים (ממוצעים, RSI, פריצות, גאפים ועוד), האלגוריתם מצא את 3 הכללים שהיו הכי עקביים במניה הזו, אחרי הקטנת תוצאות שמבוססות על מעט מקרים. כך עובד גם סוחר שמכיר "את האופי" של מניה.</p>
   <table><tr><th>הכלל</th><th>מצב עכשיו</th><th>עלתה כשהכלל פעיל</th><th>עלתה כשלא</th><th>פעמים</th><th>השפעה מוקטנת</th></tr>
   ${ad.rows.map(x=>`<tr><td>${x.name}</td><td><span class="pill ${x.active?'on':'off'}">${x.active?'פעיל עכשיו':'לא פעיל'}</span></td><td>${N(x.up_when+'%')}</td><td>${N(x.up_else+'%')}</td><td>${x.n}</td><td class="${x.lift>=0?'up':'dn'}">${N(sg(x.lift)+x.lift)} נק׳</td></tr>`).join('')}</table>
   <div class="kv"><span>הערכה אדפטיבית לעלייה (שיעור בסיס של המניה ${N(ad.base+'%')} + השפעת הכללים הפעילים)</span><b>${N(ad.p_now+'%')}</b></div>
   <div class="caution"><b>כמה אפשר לסמוך על זה?</b> בבדיקה מחוץ למדגם על 150 מניות, הגישה הזו לא הוכיחה יתרון: ${o?`AUC ${o.auc} (מול ${o.pooled_auc} במודל הכללי), ורק ${N(o.pos_share+'%')} מהמניות הראו קשר חיובי בין האות לתוצאה`:'הנתונים לא זמינים'}. בבדיקת עקביות נפרדת נמצא רמז חלש שהמניות ש"קל לחזות" נשארות כאלה מתקופה לתקופה, בעיקר באופק 5 ימים (AUC כ-0.53 אחרי הוצאת השפעת השוק, עקביות מובהקת). זה עדיין לא אושר מחוץ לתקופת הפיתוח ולא נבדק כרווח אחרי עלויות, לכן תתייחס לזה כהקשר ולא כאות קנייה.</div></section>`}
function renderLong(r){
  const f12=r.hist.find(h=>h.h=='12 חודשים');
  $('tk').innerHTML=`${S.sym}<span>${r.is_index?'מדד / קרן סל':'מניה'}</span>`;
  const tone=r.is_index?(f12&&f12.up>=70?'up':'none'):(r.pts>=2?'up':(r.pts<=-2?'none':'neutral'));
  const fundHtml=r.fund?`<section class="card sec"><h2>דוחות כספיים: איכות וצמיחה</h2>
   <p class="sub">דוח שנתי אחרון: שנת כספים ${r.fund.fy}, פורסם ב-${r.fund.pub}. הפס מראה את המיקום מול 150 המניות הנזילות (ימין = גבוה יותר). ציון כולל: <b style="color:var(--tx)">${r.score}/100</b> (${r.tier}).</p>
   <div class="fund">${r.fund.items.map(i=>{if(i.v==null)return `<div class="fi"><div class="r"><span>${i.k}</span><span class="mut">אין נתון</span></div></div>`;
     const val=i.fmt=='pct'?N(sg(i.v)+f(i.v*100)+'%'):(i.fmt=='pp'?N(sg(i.v)+f(i.v*100)+' נק׳'):N(f(i.v)+'x'));
     const p=i.pct??50,good=i.good=='high'?(p>=66?'g':(p<=33?'r':'n')):(i.good=='low'?(p<=33?'g':(p>=66?'r':'n')):'n');
     const col={g:'var(--g)',r:'var(--r)',n:'var(--gy)'}[good];
     const hint=i.good=='val'?(p>=66?'יקר ביחס לשאר':(p<=33?'זול ביחס לשאר':'ממוצע')):`${p}% מהמניות מתחתיה`;
     return `<div class="fi"><div class="r"><span>${i.k}</span><b>${val}</b></div><div class="pb"><i style="width:${p}%;background:${col}"></i></div><div class="d">${i.good=='val'?hint:N(hint)}</div></div>`}).join('')}</div></section>`
   :`<section class="card sec"><h2>דוחות כספיים</h2><p class="sub">${r.is_index?'לקרן סל או מדד אין דוחות כספיים. ההערכה מבוססת על ההיסטוריה שלו ועל שיעור הבסיס של השוק.':'לא נמצאו דוחות כספיים לסימול הזה.'}</p></section>`;
  $('app').innerHTML=`
  <section class="hero hero-l">
   <div class="card verdict lv-${tone}"><div class="eyebrow">תמונת טווח ארוך (לא תחזית מדויקת)</div>
    <div class="t"><span class="badge">${tone=='up'?'▲':(tone=='none'?'⚖':'◆')}</span>${r.label}</div>
    <ul>${r.why.map(w=>`<li>${N(w)}</li>`).join('')}</ul></div>
   <div class="card"><div class="eyebrow">איך זה נראה בעבר של ${S.sym}</div>
    <div class="big2 up">${f12?N(f12.up+'%'):'--'}</div><div class="mut">מחלונות ה-12 חודשים בחמש השנים האחרונות הסתיימו בעלייה${f12&&f12.beat!=null?` · ${N(f12.beat+'%')} מהם ניצחו את השוק`:''}</div>
    <div class="caution" style="margin-top:10px">חמש שנים ומשטר שוק אחד: זה תיאור של העבר ולא הבטחה. מניה שעלתה הרבה נראית "בטוחה" בדיעבד.</div></div>
  </section>
  <section class="card sec"><h2>היסטוריית ${S.sym}: כמה פעמים עלתה אחרי X חודשים</h2>
   <p class="sub">כל חלון הוא "קונים ביום מסוים ומחזיקים". החלונות חופפים ולכן אינם בלתי תלויים. מוצגים גם הטווח הטיפוסי (עשירון תחתון ועליון) כדי לראות את הסיכון.</p>
   <table><tr><th>אופק</th><th>עלתה</th><th>חציון</th><th>טווח טיפוסי (10%–90%)</th><th>ניצחה את SPY</th><th>חלונות</th></tr>
   ${r.hist.map(h=>`<tr><td><b>${h.h}</b></td><td class="${h.up>=50?'up':'dn'}">${N(h.up+'%')}</td><td>${N(sg(h.med)+h.med+'%')}</td><td>${N(h.p10+'%')} עד ${N('+'+h.p90+'%')}</td><td>${h.beat==null?'--':N(h.beat+'%')}</td><td class="mut">${N(h.n)}</td></tr>`).join('')}</table></section>
  ${fundHtml}
  <section class="two">
   <div class="card"><h2>מגמה ארוכה</h2><p class="sub">מצב המחיר ביחס לשנה האחרונה ולשוק.</p>
    ${r.trend.map(i=>`<div class="ti"><span class="dot ${i.tone}"></span><div style="flex:1"><div class="a"><span>${i.title}</span><span>${N(i.value)}</span></div></div></div>`).join('')}</div>
   <div class="card"><h2>מניות עם פרופיל דומה: מה קרה אחר כך</h2>
    <p class="sub">${r.similar.length?`${r.is_index?'':`הפרופיל של ${S.sym}: איכות-צמיחה ${r.tier}, מומנטום ${r.mom_tier}. `}${r.similar_note}.`:'אין מספיק נתונים להשוואה.'}</p>
    ${r.similar.length?`<table><tr><th>אופק</th><th>קבוצה</th><th>עלו</th><th>ניצחו שוק</th><th>n</th></tr>${r.similar.filter(x=>x.h!='3 חודשים').map(x=>`<tr><td>${x.h}</td><td>${x.group}</td><td>${N(x.up+'%')}</td><td>${N(x.beat+'%')}</td><td class="mut">${N(x.n)}</td></tr>`).join('')}</table>`:''}</div>
  </section>
  <section class="card sec"><h2>מה המספרים האלה לא יודעים</h2>
   <p class="note">לטווח ארוך מה שמניע מניה הוא העסק: ביקוש למוצר, תחרות, ניהול, מחיר. מניה כמו אנבידיה יכולה להיראות חזקה בגלל שהעסק צמח, וזה מה שמודד כרטיס הדוחות למעלה (צמיחה ומרווחים). הוא לא יודע מה יקרה בשנה הקרובה, ולא את מחיר המניה ביחס לעתיד. לכן אנחנו לא נותנים כאן "אחוז סיכוי" מדויק: עם חלון של 5 שנים אי אפשר לאמת מודל לטווח ארוך בצורה אמינה. מה שכן אפשר: להשוות לעבר של המניה, לשוק ולמניות דומות, ולהבין את הסיכון (טווח התוצאות).</p></section>`;
}
function about(){return `
 <section class="card sec"><h2>מה רואים במסך</h2>
  <p class="note"><b>נטייה לקנייה / למכירה (הציון):</b> סיכום של סימנים מספרי הניתוח הטכני ומהדוחות הכספיים: מגמה, ממוצעים, מומנטום, נפח, חוזק מול הסקטור ועוד. זה "לפי הספר". עוד לא הוכח שהוא חוזה את העתיד.<br>
  <b>סיכוי לעלייה לפי ההיסטוריה:</b> באיזה אחוז מהפעמים בעבר המניה הזאת עלתה בפרק זמן כזה, עם הטווח שבו האחוז האמיתי כנראה נמצא. זה לא תחזית חכמה: זו "שכיחות" מהעבר.<br>
  <b>תוכנית עסקה לפי הספר:</b> מחיר כניסה, יציאה בהפסד ויציאה ברווח, לפי רמות בגרף ותנודתיות המניה. ליד זה: מה היה קורה אילו עשו את אותה תוכנית בעבר, בכל יום בשלוש השנים האחרונות.<br>
  <b>טווח ארוך:</b> תיאור של העבר: תשואות לאורך שנים, דוחות כספיים, ומה קרה למניות דומות. לא תחזית.<br>
  <b>מעקב חי:</b> כל ערב נשמר הציון של כל המניות, ואחרי יום, שבוע ושבועיים בודקים מה קרה בפועל. זה המבחן היחיד שאי אפשר "לכוון" מראש.</p></section>
 <section class="card sec"><h2>מה בדקנו ומה יצא</h2>
  <p class="sub">כל הבדיקות נעשו על נתוני עבר שהמודל לא ראה, וחלק מהנתונים שמור בצד ולא נגעו בו בכלל.</p>
  <table><tr><th>בדיקה</th><th>תוצאה</th></tr>
  <tr><td>האם מצב הגרף (מגמה, נפח, תנודתיות, מצב השוק) עוזר לנחש אם מניה תעלה בימים הקרובים?</td><td>לא. בערך כמו הטלת מטבע, ולפעמים קצת גרוע מהאחוז ההיסטורי הפשוט של המניה</td></tr>
  <tr><td>5 דרכים אחרות לחשב את "הסיכוי לעלייה"</td><td>אף אחת לא עקפה בבירור את האחוז ההיסטורי של המניה. לכן הוא זה שמוצג</td></tr>
  <tr><td>כללים שנבחרים לכל מניה לפי העבר שלה</td><td>לא הוכח: עבד רק בפחות ממחצית המניות</td></tr>
  <tr><td>קנייה של 10 המניות "המבטיחות" כל שבוע, עם עמלות</td><td>לא הרוויח יותר מבחירה אקראית ולא יותר מהשוק</td></tr></table>
  <p class="note" style="margin-top:10px">המסקנה: המערכת טובה לתאר מצב ולתכנן עסקה עם יציאה ברורה, אבל עוד אין הוכחה שהיא יודעת לאן המניה תזוז. המעקב החי יגיד אם זה משתנה.</p></section>
 <section class="card sec"><h2>הגבלות</h2><p class="note">רק כ-150 מניות נזילות שקיימות היום, כך שמניות שנכשלו ונמחקו לא נכללות. העבר הוא בעיקר השנים האחרונות. ההשוואה לעבר בתוכנית העסקה לא כוללת עמלות. זו סביבת נייר בלבד: אין כאן פקודות מסחר ואין כאן ייעוץ השקעות.</p></section>`}
const cross={id:'cross',afterDatasetsDraw(c){const a=c.tooltip&&c.tooltip.getActiveElements();if(!a||!a.length)return;const x=a[0].element.x,{top,bottom}=c.chartArea,g=c.ctx;g.save();g.strokeStyle='rgba(255,255,255,.3)';g.setLineDash([4,4]);g.beginPath();g.moveTo(x,top);g.lineTo(x,bottom);g.stroke();g.restore()}};
function sync(){return(e,els,chart)=>{const o=chart===pc?qc:pc;if(!o)return;if(els.length){const i=els[0].index;o.setActiveElements([{datasetIndex:0,index:i}]);o.tooltip.setActiveElements([{datasetIndex:0,index:i}],{x:els[0].element.x,y:0})}else{o.setActiveElements([]);o.tooltip.setActiveElements([],{x:0,y:0})}o.update('none')}}
function draw(r){
  [pc,qc,cc].forEach(c=>c&&c.destroy());
  Chart.defaults.color='#9aa0a6';Chart.defaults.font.family='Segoe UI,Arial';
  const grid={color:'rgba(255,255,255,.05)'},yw=s=>{s.width=62},tip={rtl:true,backgroundColor:'#141619',borderColor:'#2a2e33',borderWidth:1,padding:10,titleColor:'#e6e8eb',bodyColor:'#c9cdd2'};
  pc=new Chart($('pc'),{type:'line',plugins:[cross],data:{labels:r.dates,datasets:[
    {label:'מחיר',data:r.close,borderColor:'#e6e8eb',borderWidth:1.8,pointRadius:0,fill:{target:'origin',above:'rgba(125,163,217,.07)'}},
    {label:'ממוצע 50',data:r.sma50,borderColor:'#d4a548',borderWidth:1.2,borderDash:[5,4],pointRadius:0},
    {label:'ממוצע 200',data:r.sma200,borderColor:'#7da3d9',borderWidth:1.2,borderDash:[5,4],pointRadius:0}]},
   options:{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},onHover:sync(),
    plugins:{legend:{position:'bottom',labels:{boxWidth:14,usePointStyle:true}},tooltip:{...tip,callbacks:{label:c=>c.parsed.y==null?null:`${c.dataset.label}: $${f(c.parsed.y,2)}`}}},
    scales:{x:{ticks:{maxTicksLimit:8},grid},y:{ticks:{callback:v=>'$'+v},grid,afterFit:yw}}}});
  const B=r.stats.base_rate;
  qc=new Chart($('qc'),{type:'line',plugins:[cross],data:{labels:r.dates,datasets:[
    {label:'סיכוי לעלייה',data:r.prob,borderColor:'#4cb782',borderWidth:2,pointRadius:0,spanGaps:false,fill:{target:{value:B},above:'rgba(76,183,130,.18)',below:'rgba(224,105,95,.18)'},
      segment:{borderColor:c=>c.p1.parsed.y>=B?'#4cb782':'#e0695f'}},
    {label:'שיעור בסיס',data:r.dates.map(_=>B),borderColor:'#9aa0a6',borderDash:[4,4],borderWidth:1,pointRadius:0}]},
   options:{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},onHover:sync(),
    plugins:{legend:{position:'bottom',labels:{boxWidth:14,usePointStyle:true}},tooltip:{...tip,filter:c=>c.datasetIndex==0,callbacks:{label:c=>c.parsed.y==null?null:`עלייה ${f(c.parsed.y)}%  ·  ירידה ${f(100-c.parsed.y)}%`}}},
    scales:{x:{ticks:{maxTicksLimit:8},grid},y:{min:25,max:75,ticks:{callback:v=>v+'%'},grid,afterFit:yw}}}});
  const cal=r.stats.calib;
  cc=new Chart($('cc'),{type:'scatter',data:{datasets:[
    {label:'בפועל',data:cal.map(c=>({x:c.pred,y:c.actual,n:c.n})),borderColor:'#7da3d9',backgroundColor:'#7da3d9',showLine:true,pointRadius:5,tension:.2},
    {label:'כיול מושלם',data:[{x:35,y:35},{x:70,y:70}],borderColor:'#9aa0a6',borderDash:[4,4],showLine:true,pointRadius:0}]},
   options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{position:'bottom',labels:{boxWidth:14,usePointStyle:true}},
    tooltip:{...tip,callbacks:{label:c=>c.raw.n?`אמרנו ${f(c.raw.x)}% → בפועל ${f(c.raw.y)}% (${c.raw.n.toLocaleString()} מקרים)`:null}}},
    scales:{x:{min:35,max:70,title:{display:true,text:'מה המערכת אמרה (%)'},grid},y:{min:35,max:70,title:{display:true,text:'מה קרה בפועל (%)'},grid}}}});
}
load();
</script></body></html>
"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            return self._send(200, PAGE, "text/html")
        if u.path == "/api/data":
            q = urllib.parse.parse_qs(u.query)
            if not _state["ready"]:
                return self._send(200, json.dumps({"error": "המערכת מתאתחלת: " + _state["msg"]}), "application/json")
            try:
                h = int(q.get("h", ["5"])[0])
                if q.get("tf", ["1D"])[0] == "1D" and h not in HORIZONS:
                    h = 5
                tf = q.get("tf", ["1D"])[0]
                if tf != "1D" and tf in IM.TFS:
                    out = IM.analyze(q.get("symbol", ["AAPL"])[0], tf, h, int(q.get("days", ["1"])[0]), verdict)
                else:
                    out = analyze(q.get("symbol", ["AAPL"])[0], h, int(q.get("days", ["365"])[0]))
                return self._send(200, json.dumps(out), "application/json")
            except Exception as e:
                return self._send(200, json.dumps({"error": f"שגיאה: {e}"}), "application/json")
        if u.path == "/api/long":
            q = urllib.parse.parse_qs(u.query)
            if not _state["ready"]:
                return self._send(200, json.dumps({"error": "המערכת מתאתחלת: " + _state["msg"]}), "application/json")
            try:
                sym = q.get("symbol", ["AAPL"])[0].upper().strip()
                df = get_hist(sym)
                price, _ = get_live(sym)
                out = LT.analyze_long(sym, df, get_hist("SPY")["Close"], price or float(df["Close"].iloc[-1]))
                return self._send(200, json.dumps(out, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (float(o) if isinstance(o, (np.floating, np.integer)) else str(o))), "application/json")
            except Exception as e:
                return self._send(200, json.dumps({"error": f"שגיאה: {e}"}), "application/json")
        if u.path == "/api/summary":
            q = urllib.parse.parse_qs(u.query)
            if not _state["ready"]:
                return self._send(200, json.dumps({"error": "המערכת מתאתחלת: " + _state["msg"]}), "application/json")
            try:
                out = summary(q.get("symbol", ["AAPL"])[0], int(q.get("days", ["365"])[0]))
            except Exception as e:
                out = {"error": f"שגיאה: {e}"}
            return self._send(200, json.dumps(out, ensure_ascii=False, default=_jdef), "application/json")
        if u.path == "/api/leanlog":
            try:
                out = lean_report()
            except Exception as e:
                out = {"error": str(e)}
            return self._send(200, json.dumps(out, ensure_ascii=False, default=_jdef), "application/json")
        if u.path == "/api/news":
            q = urllib.parse.parse_qs(u.query)
            try:
                out = news(q.get("symbol", ["AAPL"])[0]) or {"error": "אין מפתח Alpaca"}
            except Exception as e:
                out = {"error": str(e)}
            return self._send(200, json.dumps(out, ensure_ascii=False, default=str), "application/json")
        if u.path == "/api/vprofile":
            q = urllib.parse.parse_qs(u.query)
            try:
                out = vprofile(q.get("symbol", ["AAPL"])[0], q.get("start", ["2020-01-01"])[0], q.get("end", ["2100-01-01"])[0])
            except Exception as e:
                out = {"error": str(e)}
            return self._send(200, json.dumps(out, ensure_ascii=False, default=str), "application/json")
        if u.path == "/api/chart":
            q = urllib.parse.parse_qs(u.query)
            try:
                out = chart_data(q.get("symbol", ["AAPL"])[0], int(q.get("days", ["365"])[0]))
            except Exception as e:
                out = {"error": str(e)}
            return self._send(200, json.dumps(out, ensure_ascii=False, default=str), "application/json")
        if u.path == "/api/scan":
            q = urllib.parse.parse_qs(u.query)
            h = 1 if q.get("h", ["5"])[0] == "1" else 5
            rows = [r for r in _scan["rows"].values() if f"nudge{h}" in r]
            rows.sort(key=lambda r: -r[f"nudge{h}"])
            slim = [{"symbol": r["symbol"], "price": r["price"], "chg": r["chg"], "nudge": r[f"nudge{h}"], "pa": r[f"pa{h}"],
                     "p": r[f"p{h}"], "act": r[f"act{h}"], "date": r["date"]} for r in rows]
            try:
                live = live_report()
            except Exception:
                live = {"n_pred": 0, "days": 0, "by_h": {}}
            return self._send(200, json.dumps({"h": h, "rows": slim, "updated": _scan["updated"], "busy": _scan["busy"],
                                               "progress": _scan["progress"], "total": _scan["total"], "live": live}), "application/json")
        self._send(404, "not found", "text/plain")


if __name__ == "__main__":
    def _build_retry():
        for _ in range(6):
            try:
                build()
                return
            except Exception as e:
                _state["msg"] = f"שגיאה, מנסה שוב: {str(e)[:60]}"
                time.sleep(20)
    import hfsync
    hfsync.pull(LIVE_DIR)  # Space only: restore the live record before anything appends to it
    threading.Thread(target=_build_retry, daemon=True).start()
    threading.Thread(target=scan_loop, daemon=True).start()
    threading.Thread(target=lean_loop, daemon=True).start()
    print(f"http://localhost:{PORT}")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
