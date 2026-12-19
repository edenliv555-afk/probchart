"""Long-term view: a transparent scorecard, NOT a fitted probability.
Why: with a 5-year / one-regime window there are only ~1-3 independent 12-month outcomes, so a
fitted long-horizon model cannot be validated. What we can do honestly:
  1. the stock's own history (how often it was up after N months, vs the market),
  2. point-in-time fundamentals from SimFin annual income statements (growth, margins, valuation),
  3. how stocks with a similar profile did afterwards (TRAIN period only, dates <= 2024-08-09).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SIMFIN = HERE.parent / "data_cache" / "simfin_extract" / "us-income-annual.csv"
CUTOFF = pd.Timestamp("2024-08-24") - pd.Timedelta(days=15)
LONG_H = {"3 חודשים": 63, "6 חודשים": 126, "12 חודשים": 252}
_F = {}      # sym -> DataFrame of annual statements
_UNI = {}    # cached universe stats
GOOD = ["rev_g", "rev_cagr3", "gm", "om", "nm", "om_chg"]  # higher = better


def _load():
    if _F:
        return
    d = pd.read_csv(SIMFIN, sep=";", usecols=["Ticker", "Fiscal Year", "Report Date", "Publish Date",
                                                "Shares (Diluted)", "Revenue", "Gross Profit",
                                                "Operating Income (Loss)", "Net Income"])
    d.columns = ["sym", "fy", "rep", "pub", "sh", "rev", "gp", "op", "ni"]
    d["rep"] = pd.to_datetime(d["rep"], errors="coerce")
    d["pub"] = pd.to_datetime(d["pub"], errors="coerce").fillna(d["rep"] + pd.Timedelta(days=75))
    for s, g in d.sort_values(["sym", "pub"]).groupby("sym"):
        _F[s] = g.drop_duplicates("fy", keep="last").sort_values("fy").reset_index(drop=True)


def metrics_asof(sym, asof, price=None):
    _load()
    g = _F.get(sym)
    if g is None:
        return None
    g = g[g["pub"] <= asof]
    if len(g) < 2:
        return None
    cur, prev = g.iloc[-1], g.iloc[-2]
    if not (cur.rev > 0 and prev.rev > 0):
        return None
    m = {"fy": int(cur.fy), "pub": cur.pub, "rev": float(cur.rev),
         "rev_g": cur.rev / prev.rev - 1, "gm": cur.gp / cur.rev, "om": cur.op / cur.rev, "nm": cur.ni / cur.rev,
         "om_chg": cur.op / cur.rev - prev.op / prev.rev,
         "dil": (cur.sh / prev.sh - 1) if prev.sh and prev.sh > 0 else np.nan,
         "rev_cagr3": np.nan, "ps": np.nan, "pe": np.nan}
    if len(g) >= 4 and g.iloc[-4].rev > 0:
        m["rev_cagr3"] = (cur.rev / g.iloc[-4].rev) ** (1 / 3) - 1
    if price and cur.sh and cur.sh > 0:
        mc = price * cur.sh
        m["ps"] = mc / cur.rev
        m["pe"] = mc / cur.ni if cur.ni > 0 else np.nan
    return m


def _score_frame(rows):
    """rows: DataFrame indexed by sym with GOOD cols + dil. Returns percentile score 0-100."""
    r = rows[GOOD].rank(pct=True)
    r["dil"] = 1 - rows["dil"].rank(pct=True)
    return r.mean(axis=1, skipna=True) * 100, r


def init(data, spy):
    """Build the universe tables once (TRAIN-only similar-profile statistics)."""
    _load()
    closes = {s: d["Close"] for s, d in data.items()}
    now_rows = {}
    for s, c in closes.items():
        m = metrics_asof(s, pd.Timestamp.now(), float(c.iloc[-1]))
        if m:
            now_rows[s] = m
    uni_now = pd.DataFrame(now_rows).T
    for col in GOOD + ["dil", "ps", "pe"]:
        uni_now[col] = pd.to_numeric(uni_now[col], errors="coerce")
    _UNI["now"] = uni_now
    # similar-profile table: monthly cross-sections, point-in-time
    dates = pd.date_range("2022-09-30", CUTOFF, freq="ME")
    obs = []
    for D in dates:
        rows, mom = {}, {}
        for s, c in closes.items():
            i = c.index.searchsorted(D, side="right") - 1
            if i < 253 or c.index[i] < D - pd.Timedelta(days=5):
                continue
            m = metrics_asof(s, D, float(c.iloc[i]))
            if not m:
                continue
            rows[s] = m
            mom[s] = c.iloc[i - 21] / c.iloc[i - 252] - 1
        if len(rows) < 40:
            continue
        df = pd.DataFrame(rows).T
        for col in GOOD + ["dil"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        sc, _ = _score_frame(df)
        mo = pd.Series(mom)
        for s in df.index:
            c = closes[s]
            i = c.index.searchsorted(D, side="right") - 1
            rec = {"sym": s, "date": D, "score": sc.get(s), "mom": mo.get(s)}
            for lab, h in LONG_H.items():
                if i + h < len(c) and c.index[i + h] <= CUTOFF:
                    rec[lab] = c.iloc[i + h] / c.iloc[i] - 1
            obs.append(rec)
    o = pd.DataFrame(obs)
    for lab in LONG_H:
        o[lab + "_ex"] = o[lab] - o.groupby("date")[lab].transform("median")
    o["q"] = o.groupby("date")["score"].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=False))
    o["m"] = o.groupby("date")["mom"].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=False))
    _UNI["obs"] = o
    _UNI["dates"] = (dates[0], dates[-1])


def similar_table(q, m):
    """q, m in {0,1,2}: score tercile, momentum tercile of the stock now. Returns list of rows per horizon."""
    o = _UNI.get("obs")
    if o is None:
        return []
    out = []
    for lab in LONG_H:
        col = o[lab].dropna()
        base = (col > 0).mean()
        for name, sel in [("כל המניות", o), ("פרופיל איכות-צמיחה דומה", o[o["q"] == q]),
                          ("מומנטום דומה", o[o["m"] == m]), ("שני התנאים יחד", o[(o["q"] == q) & (o["m"] == m)])]:
            s = sel[lab].dropna()
            if len(s) < 30:
                continue
            ex = sel[lab + "_ex"].dropna()
            out.append({"h": lab, "group": name, "n": int(len(s)), "up": round(float((s > 0).mean()) * 100, 1),
                        "med": round(float(s.median()) * 100, 1), "beat": round(float((ex > 0).mean()) * 100, 1)})
    return out


def own_history(close, spy, sym=''):
    out = []
    for lab, h in LONG_H.items():
        if len(close) <= h + 20:
            continue
        r = (close.shift(-h) / close - 1).dropna()
        m = (spy.reindex(close.index).ffill()).pipe(lambda s: (s.shift(-h) / s - 1)).reindex(r.index)
        beat = (r > m).where(m.notna()).dropna()
        out.append({"h": lab, "n": int(len(r)), "up": round(float((r > 0).mean()) * 100, 1),
                    "med": round(float(r.median()) * 100, 1), "p10": round(float(r.quantile(.1)) * 100, 1),
                    "p90": round(float(r.quantile(.9)) * 100, 1),
                    "beat": round(float(beat.mean()) * 100, 1) if (len(beat) and sym != "SPY") else None})
    return out


ETFS = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "IVV", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC", "SMH", "SOXX", "ARKK", "TLT", "GLD", "SLV", "EEM", "EFA", "VEA", "VWO", "HYG", "LQD", "TQQQ", "SQQQ", "SPXL", "UPRO", "SOXL", "USO", "UVXY", "VXX", "VGT", "IBB", "XBI", "KRE", "XOP"}


def _quarters(sym):
    try:
        import sec_q
        return sec_q.quarters(sym)
    except Exception:
        return None


def analyze_long(sym, df, spy, price):
    """df: price history (Close/High/Low...), spy: market close series."""
    c = df["Close"]
    asof = pd.Timestamp.now()
    m = metrics_asof(sym, asof, price)
    uni = _UNI.get("now")
    fund, score, tercile = None, None, None
    if m and uni is not None and len(uni) > 20:
        u = uni.drop(index=[sym], errors="ignore").copy()
        u.loc["__me__"] = {k: m.get(k, np.nan) for k in u.columns}
        for col in GOOD + ["dil", "ps", "pe"]:
            u[col] = pd.to_numeric(u[col], errors="coerce")
        sc, rk = _score_frame(u)
        score = float(sc["__me__"])
        rp = float(sc.rank(pct=True)["__me__"])  # rank among the 150, same equal-count terciles as the historical table
        tercile = 0 if rp <= 1 / 3 else (1 if rp <= 2 / 3 else 2)
        pr = lambda col: None if pd.isna(m.get(col)) else round(float(u[col].rank(pct=True)["__me__"]) * 100)
        fund = {"fy": m["fy"], "pub": m["pub"].strftime("%Y-%m-%d"),
                "items": [
                    {"k": "צמיחת הכנסות (שנתית)", "v": m["rev_g"], "pct": pr("rev_g"), "fmt": "pct", "good": "high"},
                    {"k": "צמיחת הכנסות (ממוצע 3 שנים)", "v": m["rev_cagr3"], "pct": pr("rev_cagr3"), "fmt": "pct", "good": "high"},
                    {"k": "מרווח גולמי", "v": m["gm"], "pct": pr("gm"), "fmt": "pct", "good": "high"},
                    {"k": "מרווח תפעולי", "v": m["om"], "pct": pr("om"), "fmt": "pct", "good": "high"},
                    {"k": "מרווח נקי", "v": m["nm"], "pct": pr("nm"), "fmt": "pct", "good": "high"},
                    {"k": "שינוי במרווח התפעולי", "v": m["om_chg"], "pct": pr("om_chg"), "fmt": "pp", "good": "high"},
                    {"k": "דילול מניות (שנתי)", "v": m["dil"], "pct": pr("dil"), "fmt": "pct", "good": "low"},
                    {"k": "מחיר/מכירות (P/S)", "v": m["ps"], "pct": pr("ps"), "fmt": "x", "good": "val"},
                    {"k": "מחיר/רווח (P/E)", "v": m["pe"], "pct": pr("pe"), "fmt": "x", "good": "val"}]}
        for it in fund["items"]:
            it["v"] = None if pd.isna(it["v"]) else round(float(it["v"]), 4)
    # trend items
    last = float(c.iloc[-1])
    items = []
    if len(c) > 253:
        sma200 = c.rolling(200).mean().iloc[-1]
        mom = c.iloc[-22] / c.iloc[-253] - 1
        sp = spy.reindex(c.index).ffill()
        rs = (c.iloc[-1] / c.iloc[-253]) / (sp.iloc[-1] / sp.iloc[-253]) - 1
        dd = last / c.iloc[-252:].max() - 1
        vol = float(c.pct_change().iloc[-252:].std() * np.sqrt(252))
        mdd = float((c.iloc[-756:] / c.iloc[-756:].cummax() - 1).min())
        items = [{"title": "מחיר מול ממוצע 200", "value": f"{(last / sma200 - 1) * 100:+.1f}%", "tone": "bull" if last > sma200 else "bear"},
                 {"title": "מומנטום 12-1 (שנה בלי החודש האחרון)", "value": f"{mom * 100:+.1f}%", "tone": "bull" if mom > 0 else "bear"},
                 {"title": "ביצוע מול השוק (12 חודשים)", "value": f"{rs * 100:+.1f}%", "tone": "neutral" if sym == "SPY" else ("bull" if rs > 0 else "bear")},
                 {"title": "מרחק משיא שנה", "value": f"{dd * 100:+.1f}%", "tone": "neutral"},
                 {"title": "תנודתיות שנתית", "value": f"{vol * 100:.0f}%", "tone": "neutral"},
                 {"title": "ירידה מקסימלית (3 שנים)", "value": f"{mdd * 100:.0f}%", "tone": "neutral"}]
        mom_t = None
    hist = own_history(c, spy, sym)
    # momentum tercile vs universe obs distribution (use current stock's 12-1 vs last cross-section approx)
    similar, mt = [], None
    o = _UNI.get("obs")
    if tercile is not None and o is not None and len(c) > 253:
        mom = c.iloc[-22] / c.iloc[-253] - 1
        lastD = o["date"].max()
        ref = o[o["date"] == lastD]["mom"]
        mt = 0 if mom <= ref.quantile(1 / 3) else (1 if mom <= ref.quantile(2 / 3) else 2)
        similar = similar_table(tercile, mt)
    # descriptive summary (relative to other stocks; the whole market usually rises over the long run)
    f12 = next((h for h in hist if h["h"] == "12 חודשים"), None)
    is_index = fund is None and sym.upper() in ETFS
    pts, why = 0, []
    if fund is None and not is_index:
        why.append("אין לנו דוחות כספיים לחברה הזו (חברה חדשה, בלי הכנסות, או חסרה במאגר). מוצגת רק ההיסטוריה של המחיר")
    if is_index:
        label = ("מדד / קרן סל רחבה: בטווח ארוך נוטה לעלות" if f12 and f12["up"] >= 70
                 else "מדד / קרן סל: אין נתוני דוחות, ההיסטוריה שלו מעורבת")
        why.append("אין דוחות כספיים לקרן סל. ההערכה מבוססת על ההיסטוריה של המדד עצמו ועל שיעור הבסיס של השוק")
        why.append("לטווח ארוך מדד S&P 500 עלה בכ-3 מכל 4 שנים קלנדריות מאז 1928 (קירוב כללי מהידע הציבורי, לא מהנתונים שלנו)")
    else:
        if tercile is not None:
            pts += tercile - 1
            why.append(["צמיחה ורווחיות חלשות", "צמיחה ורווחיות בינוניות", "צמיחה ורווחיות חזקות"][tercile] + f" (ציון {score:.0f}/100 מול 150 המניות הנזילות)")
        if items:
            up = sum(i["tone"] == "bull" for i in items)
            dn = sum(i["tone"] == "bear" for i in items)
            pts += 1 if up == 3 else (-1 if dn == 3 else 0)
            why.append(f"מגמה ארוכה: {up} מתוך 3 מדדים חיוביים")
        if f12:
            pts += 1 if f12["up"] >= 75 else (-1 if f12["up"] <= 55 else 0)
        label = "פרופיל חזק מהממוצע" if pts >= 2 else ("פרופיל חלש מהממוצע" if pts <= -2 else "פרופיל ממוצע")
        why.append("'חלש' או 'חזק' הוא יחסי לשאר המניות. שוק המניות כולו נוטה לעלות בטווח ארוך, גם מניה 'חלשה' עולה לא פעם")
    return {"fund": fund, "score": None if score is None else round(score), "trend": items, "hist": hist,
            "similar": similar, "tier": None if tercile is None else ["נמוך", "בינוני", "גבוה"][tercile],
            "mom_tier": None if mt is None else ["נמוך", "בינוני", "גבוה"][mt],
            "label": label, "why": why, "pts": pts, "is_index": is_index,
            "market_base": next((x["up"] for x in similar if x["h"] == "12 חודשים" and x["group"] == "כל המניות"), None),
            "similar_note": "מחושב על 2022-09 עד 2024-07 בלבד (נתוני TRAIN), חפיפה גבוהה בין תצפיות ומשטר שוק אחד" if similar else "",
            "q": _quarters(sym)}  # SEC quarterly reports, display only (not in the lean score)
