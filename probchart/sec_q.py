"""Quarterly reports from SEC EDGAR (official, free, public domain). Idea taken from HKUDS/Vibe-Trading.

    python probchart/sec_q.py build      # refresh sec_quarterly.csv (universe + watchlist), ~2-4 minutes

quarters(sym) is display-only: it does not feed the lean score (weights frozen in PREREGISTRATION.md).
Point-in-time: every quarter keeps the date it was first filed; a fourth quarter is the annual figure
minus the first three (most companies never file Q4 alone) and is dated when the annual report was filed.
"""
import json
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CSV = HERE / "sec_quarterly.csv"
UA = "probchart-research/1.0 (personal non-commercial research)"
CONCEPTS = {
    "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense"],
    "gp": ["GrossProfit"],
    "op": ["OperatingIncomeLoss"],
    "ni": ["NetIncomeLoss", "ProfitLoss"],
}
_cache = None
CIK_FIX = {"DKNG": 1883685, "BLK": 2012383}   # re-organised under a new holding company (the old CIK stops in 2021/2024)


def _facts(cik):
    req = urllib.request.Request(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json",
                                 headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception:
            if attempt == 3:
                return None
            time.sleep(2 * (attempt + 1))


def _series(gaap, names):
    """One concept -> {(start, end): (value, first filed)} from 10-Q/10-K facts. Companies switch tags over the
    years and some file two revenue tags at once (gross vs net of interest), so one tag is used throughout: the one
    with the most recent period. Other tags only extend the history before that tag's first period."""
    per = {}
    for nm in names:
        d = {}
        for f in (gaap.get(nm, {}).get("units", {}).get("USD") or []):
            if f.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or "start" not in f:
                continue
            k = (f["start"], f["end"])
            if k not in d or f["filed"] < d[k][1]:
                d[k] = (float(f["val"]), f["filed"], nm)
        if d:
            per[nm] = d
    if not per:
        return {}
    main = max(per, key=lambda nm: (max(e for _, e in per[nm]), len(per[nm])))
    out = dict(per[main])
    first = min(e for _, e in out)
    for nm, d in per.items():
        for k, v in d.items():
            if k[1] < first and k not in out:
                out[k] = v
    return out


def extract(facts):
    """companyfacts json -> DataFrame [end, filed, rev, gp, op, ni] of 3-month quarters (Q4 derived)."""
    gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
    rows = {}
    for col, names in CONCEPTS.items():
        s = _series(gaap, names)
        q, yr = {}, {}
        for (a, b), (v, filed, _) in s.items():
            days = (pd.Timestamp(b) - pd.Timestamp(a)).days
            if 80 <= days <= 100:
                q[b] = (v, filed, a)
            elif 350 <= days <= 380:
                yr[b] = (v, filed, a)
        for b, (v, filed, a) in yr.items():      # Q4 = year - the three quarters inside it
            if b in q:
                continue
            inside = [x for e, x in q.items() if pd.Timestamp(a) <= pd.Timestamp(x[2]) and pd.Timestamp(e) < pd.Timestamp(b)
                      and pd.Timestamp(e) > pd.Timestamp(a)]
            if len(inside) == 3:
                q[b] = (v - sum(x[0] for x in inside), filed, None)
        for b, (v, filed, _) in q.items():
            r = rows.setdefault(b, {"end": b, "filed": filed})
            r[col] = v
            r["filed"] = max(r["filed"], filed)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows.values()).sort_values("end").reset_index(drop=True)


def build(syms=None):
    only = syms is not None                                  # a partial rebuild keeps every other name as it was
    old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["sym", "cik"])
    cik = dict(zip(old.sym, old.cik)) if "cik" in old else {}   # the cloud refresh has only this table
    src = [p / "data_cache" / "simfin_extract" / "us-companies.csv" for p in HERE.parents]
    src = [p for p in src if p.exists()]
    if src:                                                  # laptop: ticker -> SEC CIK from SimFin
        co = pd.read_csv(src[0], sep=";", usecols=["Ticker", "CIK"]).dropna()
        cik.update(zip(co.Ticker, co.CIK.astype(int)))
    cik.update(CIK_FIX)
    if "GOOG" in cik:
        cik.setdefault("GOOGL", cik["GOOG"])                 # one company, two share classes
    if syms is None:
        syms = json.load(open(HERE / "universe_pit.json"))["syms"]
        wl = HERE / "watchlist.txt"
        if wl.exists():
            syms += [ln.split("#")[0].strip().upper() for ln in wl.read_text().splitlines() if ln.split("#")[0].strip()]
    parts, miss = [], []
    for s in dict.fromkeys(syms):
        if s not in cik:
            miss.append(s)
            continue
        d = extract(_facts(cik[s]))
        time.sleep(0.15)                          # SEC asks for <= 10 requests a second
        if d.empty:
            miss.append(s)
            if len(old) and s in set(old.sym):    # a failed download keeps the last good copy
                parts.append(old[old.sym == s])
            continue
        d.insert(0, "sym", s)
        d.insert(1, "cik", int(cik[s]))
        parts.append(d[d.end >= "2019-01-01"])
    if not parts:
        return print("no SEC data downloaded; table left as it was")
    if only and len(old):
        parts.append(old[~old.sym.isin(syms)])
    out = pd.concat(parts, ignore_index=True).sort_values(["sym", "end"], kind="stable")
    for c in ("rev", "gp", "op", "ni"):
        out[c] = out[c].round(0)
    out.to_csv(CSV, index=False)
    print(f"{out.sym.nunique()} names, {len(out)} quarters -> {CSV.name}; built {date.today()}; no SEC data: {miss}")


def quarters(sym, asof=None, n=4):
    """Last n quarters known at `asof`, with year-on-year growth. None if the name has no SEC data."""
    global _cache
    if _cache is None:
        _cache = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["sym", "end", "filed", "rev", "gp", "op", "ni"])
    g = _cache[_cache.sym == sym.upper()]
    if asof is not None:
        g = g[pd.to_datetime(g.filed) <= pd.Timestamp(asof)]
    g = g.dropna(subset=["rev"])
    g = g[g.rev > 0]
    if len(g) < 2:
        return None
    ends = pd.to_datetime(g.end)
    out = []
    for i in range(len(g) - 1, max(len(g) - 1 - n, -1), -1):
        r, e = g.iloc[i], ends.iloc[i]
        prev = g[(ends - (e - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=20)]
        yoy = float(r.rev / prev.rev.iloc[-1] - 1) if len(prev) else None
        m = lambda c: None if pd.isna(r.get(c)) else round(float(r[c] / r.rev), 4)
        out.append({"end": r.end, "filed": r.filed, "rev": float(r.rev), "rev_yoy": None if yoy is None else round(yoy, 4),
                    "gm": m("gp"), "om": m("op"), "nm": m("ni")})
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(sys.argv[2:] or None)
