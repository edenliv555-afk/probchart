"""Live calibration record for stock_prob: log every forecast BEFORE the outcome is known (append-only), resolve it later
from real prices, then report whether the stated probabilities came true. Pure functions, no app import.

Two kinds of forecast are logged each trading day after the close:
  up    p = stock's own up-rate for h in (1, 5, 10) days            -> y = 1 if close[t+h] > close[t]
  touch p = share of past windows where +up% was hit before -dn%    -> y = 1 if the target was hit first within N days
          within N days (same day both = stop first)                   (barriers up/dn are stored in the row)
References the report compares against: a coin flip (0.5, for 'up') and the "no stock information" forecast
(mean of that day's forecasts over all stocks). A forecast has value only if it beats those on real, later data."""
from pathlib import Path

import numpy as np
import pandas as pd

PRED_COLS = ["date", "sym", "kind", "h", "p", "up", "dn"]
OUT_COLS = ["date", "sym", "kind", "h", "y"]
KEY = ["date", "sym", "kind", "h"]
MIN_DAYS = 30  # below this many matured days the report says "too early"
MIN_INDEP = 8  # and the top-vs-bottom spread needs at least this many NON-overlapping dates (h-day outcomes overlap)


def make_records(date, sym, sp):
    """Rows to log for one stock/day from stock_prob.report(). Probabilities are logged as they were shown."""
    rows, hs = [], (sp or {}).get("h") or {}
    for h in (1, 5, 10):
        x = hs.get(str(h))
        if x and "error" not in x and x.get("p_final") is not None:
            rows.append({"date": str(date), "sym": sym, "kind": "up", "h": h, "p": round(float(x["p_final"]), 4), "up": "", "dn": "",
                         "n_eff": float((x.get("base") or {}).get("n_eff") or 0.0)})  # n_eff is not written to the file (only used by add_pool_variant)
    x1 = hs.get("1")
    if x1 and "error" not in x1 and x1.get("touch_hist") and x1.get("touch_params"):
        tp = x1["touch_params"]
        rows.append({"date": str(date), "sym": sym, "kind": "touch", "h": int(tp["N"]), "p": round(float(x1["touch_hist"]["p_up_first"]), 4),
                     "up": tp["up"], "dn": tp["dn"]})
        if x1.get("touch_vn"):  # same barriers today, but history measured in each window's own range units (experimental twin of "touch")
            rows.append({"date": str(date), "sym": sym, "kind": "touch_vn", "h": int(tp["N"]), "p": round(float(x1["touch_vn"]["p_up_first"]), 4),
                         "up": tp["up"], "dn": tp["dn"]})
    return rows


POOL_M = 30.0  # fixed in PREREGISTRATION.md section 5 (candidate D)


def add_pool_variant(rows, m=POOL_M):
    """EXPERIMENTAL second forecast per stock/horizon, logged next to the headline so the live board can judge it:
    kind "uppool" = own up-rate shrunk toward the all-stocks mean of the same day's own rates, weight m effective observations.
    (TRAIN walk-forward: skill +0.007..+0.43% vs own rate, t 1.4-1.7: below the pre-registered t>=3 rule, so NOT the headline.)
    Pool = mean over the day's logged stocks (includes the stock itself: with ~150 names the difference is negligible)."""
    ups = [r for r in rows if r["kind"] == "up" and r.get("n_eff") is not None]
    pool = {}
    for r in ups:
        pool.setdefault(r["h"], []).append(r["p"])
    out = []
    for r in ups:
        if len(pool[r["h"]]) < 30:
            continue
        pm = float(np.mean(pool[r["h"]]))
        ne = float(r["n_eff"])
        out.append({**r, "kind": "uppool", "p": round((r["p"] * ne + m * pm) / (ne + m), 4)})
    return out


def append_new(path, rows):
    """Append rows whose (date, sym, kind, h) is not in the file yet. Never rewrites or deletes. Returns number appended."""
    if not rows:
        return 0
    cols = PRED_COLS if "p" in rows[0] else OUT_COLS
    new = pd.DataFrame(rows)[cols]
    try:
        old = pd.read_csv(path, dtype={"date": str, "sym": str})
        have = set(map(tuple, old[KEY].astype(str).itertuples(index=False, name=None)))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        old, have = None, set()
    keep = [tuple(map(str, r)) not in have for r in new[KEY].itertuples(index=False, name=None)]
    new = new[keep]
    if len(new):
        new.to_csv(path, mode="a", header=old is None, index=False)
    return int(len(new))


def append_rows(path, rows):
    """Plain append (no key de-duplication). Used for outcomes, where a correction row may legitimately repeat a voided key."""
    if not rows:
        return 0
    pd.DataFrame(rows)[OUT_COLS].to_csv(path, mode="a", header=not Path(path).exists(), index=False)
    return len(rows)


def load_void(path):
    """Set of (date, kind, h) strings whose already-written outcome rows must not be trusted (append-only file: nothing is deleted)."""
    try:
        v = pd.read_csv(path, dtype=str)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return set()
    return set(map(tuple, v[["date", "kind", "h"]].itertuples(index=False, name=None)))


def effective_outcomes(outs, void=frozenset()):
    """One row per (date,sym,kind,h): the LAST written. A voided (date,kind,h) only counts once a correction row exists
    (a key with a single row that is voided is dropped)."""
    if outs is None or not len(outs):
        return outs
    o = outs.copy()
    o["date"] = o["date"].astype(str)
    o["_n"] = o.groupby(KEY)["y"].transform("size")
    o = o.drop_duplicates(KEY, keep="last")
    bad = [(d, k, str(h)) in void for d, k, h in zip(o["date"], o["kind"], o["h"])]
    return o[~(pd.Series(bad, index=o.index) & (o["_n"] < 2))].drop(columns="_n")


def touch_outcome(high, low, entry, up, dn):
    """1 if the +up target is hit strictly before the -dn stop over the given future bars, else 0 (stop first, same bar, or neither)."""
    h, l = np.asarray(high, float), np.asarray(low, float)
    uh, dh = h >= entry * (1 + up), l <= entry * (1 - dn)
    fu = int(uh.argmax()) if uh.any() else len(h) + 1
    fd = int(dh.argmax()) if dh.any() else len(h) + 1
    return int(fu < fd)


def resolve(preds, done, get_df, last_complete=None, void=frozenset()):
    """Outcome rows for forecasts whose horizon has fully passed. get_df(sym) -> DataFrame (date index, High/Low/Close).
    last_complete: last date whose daily bar is FINISHED (an intraday run must pass yesterday, or the bar of the unfinished
    session would be treated as a close). Keys voided earlier and still without a correction are resolved again."""
    have = set()
    eff = effective_outcomes(done, void)
    if eff is not None and len(eff):
        have = set(map(tuple, eff[KEY].astype(str).itertuples(index=False, name=None)))
    cache, out = {}, []
    for r in preds.itertuples(index=False):
        if tuple(map(str, (r.date, r.sym, r.kind, r.h))) in have:
            continue
        if r.sym not in cache:
            try:
                cache[r.sym] = get_df(r.sym)
            except Exception:
                cache[r.sym] = None
        d = cache[r.sym]
        if d is not None and last_complete is not None:
            d = d[d.index <= pd.Timestamp(last_complete)]
        t = pd.Timestamp(r.date)
        if d is None or t not in d.index:
            continue
        i, n = d.index.get_loc(t), int(r.h)
        if i + n >= len(d):
            continue  # not matured yet
        if r.kind in ("up", "uppool"):
            y = int(d["Close"].iloc[i + n] > d["Close"].iloc[i])
        else:
            y = touch_outcome(d["High"].iloc[i + 1:i + n + 1], d["Low"].iloc[i + 1:i + n + 1], float(d["Close"].iloc[i]), float(r.up), float(r.dn))
        out.append({"date": str(r.date), "sym": r.sym, "kind": r.kind, "h": int(r.h), "y": y})
    return out


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def _spread(g, h):
    """Per date: mean outcome of the top third by forecast minus the bottom third; averaged over non-overlapping dates."""
    vals = []
    for _, x in g.groupby("date"):
        if len(x) < 30:
            continue
        x = x.sort_values("p")
        k = len(x) // 3
        vals.append(x["y"].iloc[-k:].mean() - x["y"].iloc[:k].mean())
    vals = np.array(vals[::max(1, int(h))])
    if len(vals) < 3:
        return None, None, len(vals)
    sd = vals.std(ddof=1)
    t = vals.mean() / (sd / np.sqrt(len(vals))) if sd > 0 else float(np.sign(vals.mean()) * 99.0)  # zero spread of the spread: perfectly consistent
    return float(vals.mean()), float(t), len(vals)


def report(preds, outs, void=frozenset()):
    """Plain dict for the page. preds/outs: DataFrames (or None). void: see load_void."""
    outs = effective_outcomes(outs, void)
    if preds is None or not len(preds):
        return {"n_pred": 0, "days": 0, "first": None, "last": None, "kinds": {}, "min_days": MIN_DAYS}
    p = preds.copy()
    p["date"] = p["date"].astype(str)
    out = {"n_pred": int(len(p)), "days": int(p["date"].nunique()), "first": p["date"].min(), "last": p["date"].max(),
           "min_days": MIN_DAYS, "kinds": {}}
    if outs is None or not len(outs):
        return out
    o = outs.copy()
    o["date"] = o["date"].astype(str)
    p["uni"] = p.groupby(["date", "kind", "h"])["p"].transform("mean")
    m = p.merge(o, on=KEY, how="inner")
    for (kind, h), g in m.groupby(["kind", "h"]):
        days = int(g["date"].nunique())
        d = {"n": int(len(g)), "days": days, "said": float(g["p"].mean()), "was": float(g["y"].mean()),
             "brier": brier(g["p"], g["y"]), "skill_vs_uni": 1 - brier(g["p"], g["y"]) / brier(g["uni"], g["y"])}
        if kind in ("up", "uppool"):
            d["skill_vs_coin"] = 1 - brier(g["p"], g["y"]) / brier([0.5] * len(g), g["y"])
        if kind == "uppool":  # head-to-head with the headline (own rate) on the same stock-days
            ow = m[(m["kind"] == "up") & (m["h"] == h)][["date", "sym", "p"]].rename(columns={"p": "p_own"})
            gg = g.merge(ow, on=["date", "sym"])
            if len(gg):
                d["skill_vs_own"] = 1 - brier(gg["p"], gg["y"]) / brier(gg["p_own"], gg["y"])
        sp_, st_, nd = _spread(g, h)
        d.update({"spread": sp_, "spread_t": st_, "spread_n": nd, "enough": days >= MIN_DAYS and nd >= MIN_INDEP})
        out["kinds"].setdefault(kind, {})[str(int(h))] = d
    return out
