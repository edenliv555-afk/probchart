"""Regime test: does a model that adapts to the SPY market state beat one pooled model?
TRAIN only (dates <= 2024-08-09, same rows/folds/embargo as feature_test.py). TEST/HOLDOUT never read.
Also exports market_state(spy) -> dict, a pure function the app can show as "market weather".
Run:  python probchart/regime_test.py     (writes probchart/regime_report.md)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr  # noqa: F401  (kept for parity with feature_test)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

MIN_STATE_ROWS = 5000   # per-state model needs at least this many train rows, else falls back to global model
MIN_DAYS_FOLD = 10      # a fold counts for a state-difference only if each state has >= this many days in it
STATE_VARS = ["S1", "S2", "S3", "S4"]
STATE_DESC = {
    "S1": ("SPY מעל ממוצע 200", "SPY מתחת לממוצע 200", "SPY close > its 200-day simple MA (1) / <= (0)"),
    "S2": ("SPY 20 יום חיובי", "SPY 20 יום שלילי", "SPY 20-day return > 0 (1) / <= 0 (0)"),
    "S3": ("יום ירידה (SPY < -0.5%)", "יום רגיל", "SPY today's return < -0.5% (1, 'down day') / else (0)"),
    "S4": ("תנודתיות גבוהה", "תנודתיות נמוכה", "SPY 20d realised vol > expanding median of its own past values (1) / else (0)"),
}
LABELS_HE = {"up": "שוק עולה", "down": "שוק יורד", "volatile": "שוק תנודתי", "mixed": "שוק מעורב"}
TRAIN_HIST = {"all": {"up_rate": {"1": {"rate": 50.9, "n": 81693}, "5": {"rate": 52.8, "n": 81693}, "10": {"rate": 53.8, "n": 81693}}, "n_days": 545, "n_rows": 81693}, "up": {"up_rate": {"1": {"rate": 51.3, "n": 40947}, "5": {"rate": 52.5, "n": 40947}, "10": {"rate": 52.8, "n": 40947}}, "n_days": 273, "n_rows": 40947}, "down": {"up_rate": {"1": {"rate": 60.2, "n": 3150}, "5": {"rate": 66.7, "n": 3150}, "10": {"rate": 74.0, "n": 3150}}, "n_days": 21, "n_rows": 3150}, "volatile": {"up_rate": {"1": {"rate": 50.4, "n": 22302}, "5": {"rate": 54.6, "n": 22302}, "10": {"rate": 56.7, "n": 22302}}, "n_days": 149, "n_rows": 22302}, "mixed": {"up_rate": {"1": {"rate": 48.4, "n": 15294}, "5": {"rate": 48.1, "n": 15294}, "10": {"rate": 47.9, "n": 15294}}, "n_days": 102, "n_rows": 15294}}  # filled from this script's own TRAIN run (see end of file); used by market_state when hist=None


# ----------------------------------------------------------------------------- market state (pure)
def state_frame(spy):
    """Per-day SPY state, using ONLY data up to each day's close. spy = Series of closes (DatetimeIndex)."""
    c = spy.dropna().astype(float)
    c = c[~c.index.duplicated()].sort_index()
    r1 = c.pct_change()
    ma200 = c.rolling(200).mean()
    r20 = c.pct_change(20)
    vol = r1.rolling(20).std() * np.sqrt(252)
    med = vol.expanding(min_periods=60).median()
    d = pd.DataFrame({"close": c, "ret1": r1, "ma200": ma200, "d200": c / ma200 - 1, "r20": r20, "vol": vol, "vol_med": med})
    ok = d[["ma200", "r20", "vol", "vol_med"]].notna().all(axis=1)
    d["S1"] = (c > ma200).astype(float).where(ok)
    d["S2"] = (r20 > 0).astype(float).where(ok)
    d["S3"] = (r1 < -0.005).astype(float).where(ok)
    d["S4"] = (vol > med).astype(float).where(ok)
    code = np.where(d["S4"] == 1, "volatile", np.where((d["S1"] == 1) & (d["S2"] == 1), "up",
                                                    np.where((d["S1"] == 0) & (d["S2"] == 0), "down", "mixed")))
    d["code"] = pd.Series(code, index=d.index).where(ok)
    return d


def market_state(spy, hist=None, asof=None):
    """'Market weather' from SPY closes only. spy: pd.Series of SPY closes (DatetimeIndex). asof: optional date.
    hist: table of how stocks behaved in each state in TRAIN (default TRAIN_HIST).
    Returns dict:
      asof (str), code ('up'|'down'|'volatile'|'mixed'), label (Hebrew), text (Hebrew one-liner),
      spy_vs_200ma_pct, spy_20d_ret_pct, spy_1d_ret_pct, vol20_ann_pct, vol_median_ann_pct, vol_regime ('high'|'low'),
      flags {S1..S4: bool}, flags_he {S1..S4: Hebrew text},
      history: {'n_days','n_rows','up_rate': {'1': {'rate': %, 'n': rows}, '5': ..., '10': ...}, 'all_up_rate': {...}} or None.
    """
    d = state_frame(spy if asof is None else spy[spy.index <= pd.Timestamp(asof)])
    d = d.dropna(subset=["code"])
    if d.empty:
        return None
    x = d.iloc[-1]
    code = x["code"]
    flags = {k: bool(x[k]) for k in STATE_VARS}
    he = {k: STATE_DESC[k][0] if flags[k] else STATE_DESC[k][1] for k in STATE_VARS}
    hist = TRAIN_HIST if hist is None else hist
    h = (hist or {}).get(code)
    text = (f"{LABELS_HE[code]}: SPY {x['d200']*100:+.1f}% מול ממוצע 200, תשואת 20 יום {x['r20']*100:+.1f}%, "
            f"תנודתיות 20 יום {x['vol']*100:.0f}% ({'גבוהה' if flags['S4'] else 'נמוכה'} ביחס לחציון {x['vol_med']*100:.0f}%)")
    return {"asof": str(d.index[-1].date()), "code": code, "label": LABELS_HE[code], "text": text,
            "spy_vs_200ma_pct": float(x["d200"] * 100), "spy_20d_ret_pct": float(x["r20"] * 100),
            "spy_1d_ret_pct": float(x["ret1"] * 100), "vol20_ann_pct": float(x["vol"] * 100),
            "vol_median_ann_pct": float(x["vol_med"] * 100), "vol_regime": "high" if flags["S4"] else "low",
            "flags": flags, "flags_he": he, "history": h, "history_all": (hist or {}).get("all")}


def hist_table(a_by_h, st):
    """TRAIN table: per composite state code, up-rate of stocks at each horizon (+ n rows, n days). a_by_h: {h: dataset}."""
    out = {}
    for name in ["all", "up", "down", "volatile", "mixed"]:
        rec = {"up_rate": {}}
        for h, a in a_by_h.items():
            code = st["code"].reindex(a.index)
            r = a if name == "all" else a[(code == name).values]
            rec["up_rate"][str(h)] = {"rate": round(float(r["y"].mean() * 100), 1) if len(r) else None, "n": int(len(r))}
            rec["n_days"] = int(r.index.nunique())
        rec["n_rows"] = rec["up_rate"]["1"]["n"] if "1" in rec["up_rate"] else None
        out[name] = rec
    return out


# ----------------------------------------------------------------------------- research code
def fit_pred(tr, te, cols):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300)).fit(tr[cols], tr["y"])
    return m.predict_proba(te[cols])[:, 1]


def folds(a, ft):
    """Same split logic as ft.walk (train strictly before fold start minus 20d embargo)."""
    for i, (s0, s1) in enumerate(ft.FOLDS):
        t0, t1 = pd.Timestamp(s0), pd.Timestamp(s1)
        tr = a[a.index < t0 - pd.Timedelta(days=20)]
        te = a[(a.index >= t0) & ((a.index < t1) | ((a.index <= t1) & (t1 == ft.CUTOFF)))].copy()
        if len(tr) < 10000 or te.empty:
            continue
        yield i, tr, te


def walk_variant(a, ft, variant, sv=None):
    """variant: base | sep (per-state models) | inter (feature x state) | ind (state indicator only)."""
    base = ft.BASE
    if variant == "inter":
        a = a.copy()
        for c in base:
            a[f"{c}*{sv}"] = a[c] * a[sv]
    out, fb = [], 0
    for i, tr, te in folds(a, ft):
        if variant == "base":
            p = fit_pred(tr, te, base)
        elif variant == "ind":
            p = fit_pred(tr, te, base + [sv])
        elif variant == "inter":
            p = fit_pred(tr, te, base + [sv] + [f"{c}*{sv}" for c in base])
        elif variant == "sep":
            p = fit_pred(tr, te, base)  # global model = fallback
            for v in (0.0, 1.0):
                trs, mk = tr[tr[sv] == v], (te[sv] == v).values
                if mk.sum() == 0:
                    continue
                if len(trs) < MIN_STATE_ROWS or trs["y"].nunique() < 2:
                    fb += 1
                    continue
                p[mk] = fit_pred(trs, te[mk], base)
        te["p"] = p
        te["b"] = tr["y"].mean()
        te["fold"] = i
        out.append(te)
    r = pd.concat(out)
    r.attrs["fallbacks"] = fb
    return r


def add_mn(r):
    g = r.groupby(level=0)
    r["pm"] = r["p"] - g["p"].transform("mean")
    r["ymn"] = (r["ret"] > g["ret"].transform("median")).astype(int)
    return r


def daily_ic(r, xcol, ycol="ret"):
    g = r.groupby(level=0)
    rx = g[xcol].rank()
    ry = g[ycol].rank()
    rx = rx - rx.groupby(level=0).transform("mean")
    ry = ry - ry.groupby(level=0).transform("mean")
    num = (rx * ry).groupby(level=0).sum()
    den = np.sqrt((rx ** 2).groupby(level=0).sum() * (ry ** 2).groupby(level=0).sum())
    ic = num / den
    ic[g.size() < 30] = np.nan
    return ic.replace([np.inf, -np.inf], np.nan)


def tstat(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return (x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan


def auc(y, p):
    return roc_auc_score(y, p) if len(y) > 50 and y.nunique() == 2 else np.nan


def summarize(r, h):
    """metrics on identical rows. Raw AUC, Brier skill, MN AUC (demeaned across stocks per day), daily rank-IC."""
    r = add_mn(r)
    skill = 1 - brier_score_loss(r["y"], r["p"]) / brier_score_loss(r["y"], r["b"])
    fold_auc = [auc(g["y"], g["p"]) for _, g in r.groupby("fold")]
    fold_mn = [auc(g["ymn"], g["pm"]) for _, g in r.groupby("fold")]
    ic = daily_ic(r, "p")
    dates = sorted(r.index.unique())[::h]
    icn = ic.reindex(dates).dropna()
    return {"auc": auc(r["y"], r["p"]), "skill": skill * 100, "fold_auc": fold_auc, "mn": auc(r["ymn"], r["pm"]),
            "fold_mn": fold_mn, "ic": icn.mean(), "t": tstat(icn.values), "icn": icn, "fb": r.attrs.get("fallbacks", 0)}


def pass_raw(v, b):
    n = sum(x > y for x, y in zip(v["fold_auc"], b["fold_auc"]))
    return (v["auc"] - b["auc"] >= 0.003) and (v["skill"] - b["skill"] > 0) and n >= 4, n


def pass_mn(v, b):
    n = sum(x > y for x, y in zip(v["fold_mn"], b["fold_mn"]))
    return (v["mn"] - b["mn"] >= 0.003) and (v["ic"] - b["ic"] > 0) and n >= 4, n


def fmt(x, d=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    t0 = time.time()
    import feature_test as ft
    import app
    data, spy = ft.load()
    spy = spy[spy.index <= ft.CUTOFF]  # never look past the TRAIN cutoff
    st = state_frame(spy)
    H = app.HORIZONS
    L = [
        "# Regime test: does a market-state-adaptive model beat one pooled model?", "",
        "**Data: Sharadar (TRAIN_A+TRAIN_B only, dates <= 2024-08-09; labels of the last rows reach forward by the horizon, as in feature_test.py). TEST/HOLDOUT not read. No yfinance.**  ",
        "5-year window, single market regime — robustness by year and by regime is weak by construction, not a project failure.  ",
        f"Universe: top {app.N_UNIVERSE} liquid names (point-in-time liquidity ranking, but only names that exist TODAY: survivorship bias, not a clean G0 pass).  ",
        "Framing: materials testing, not a verdict. Baseline = feature_test.py base model (7 features, pooled logistic, C=0.05, same 5 folds, 20d embargo). One change per variant.", "",
        "## Pre-declared before evaluation", "",
        "State variables (all from SPY closes up to and including day t; s(t) is known at the close of t):", ""]
    for k in STATE_VARS:
        L.append(f"- **{k}**: {STATE_DESC[k][2]}")
    L += ["",
          "Composite label for display only (not modelled, only described): volatile if S4=1; else up if S1=1 and S2=1; else down if S1=0 and S2=0; else mixed.", "",
          "Variants (each vs baseline, one state variable at a time): **(a) sep** = separate pooled logistic per state value "
          f"(fit on train rows of that state only; fallback to the global model if < {MIN_STATE_ROWS} train rows); "
          "**(b) inter** = global model + state indicator + 7 feature x state interaction terms; **(c) ind** = global model + state indicator only.", "",
          "Pass rule (pre-declared), per horizon: dAUC >= +0.003 AND dBrier-skill > 0 AND better fold-AUC in >= 4/5 folds; a variant passes overall if it passes at >= 2 of the 4 horizons. "
          "Because a regime that only shifts the base rate is not stock selection, the same rule is also applied on the MARKET-NEUTRAL scale "
          "(AUC of p minus the day's mean p vs 'return above the day's median return'; dMN-AUC >= +0.003 AND d daily rank-IC > 0 AND MN better in >= 4/5 folds at >= 2 horizons).", "",
          "Feature x state difference is called consistent only if: same sign of (IC state1 - IC state0) in >= 4 of the valid folds (a fold is valid if both states have >= "
          f"{MIN_DAYS_FOLD} days in it), same sign as the pooled difference, AND |Welch t| >= 2 on non-overlapping dates.", ""]

    a_by_h, res_by_h = {}, {}
    for h in H:
        a = ft.dataset(data, spy, h)
        for k in STATE_VARS:
            a[k] = st[k].reindex(a.index).values
        a["code"] = st["code"].reindex(a.index).values
        a = a.dropna(subset=STATE_VARS)
        a_by_h[h] = a
    # ---------------- state occupancy
    L += ["## State occupancy (rows used, TRAIN)", "", "| state | days with state=1 | days state=0 | fraction of days =1 |", "|---|---|---|---|"]
    a0 = a_by_h[H[0]]
    for k in STATE_VARS:
        dd = a0[k].groupby(level=0).first()
        L.append(f"| {k} | {int((dd == 1).sum())} | {int((dd == 0).sum())} | {dd.mean()*100:.0f}% |")
    L.append("")
    cd = a0["code"].groupby(level=0).first().value_counts()
    L.append("Composite days: " + ", ".join(f"{LABELS_HE[c]}={int(cd.get(c, 0))}" for c in LABELS_HE) + ".")
    L.append("")

    n_feat_cells, n_feat_flag = 0, 0
    flagged = []
    n_var, raw_pass, mn_pass = 0, {}, {}
    part2, part3 = [], []
    for h in H:
        a = a_by_h[h]
        base = walk_variant(a, ft, "base")
        chk = ft.walk(a, ft.BASE)  # sanity: must equal feature_test's baseline
        assert np.allclose(chk["p"].values, base["p"].values), "baseline mismatch vs ft.walk"
        base = add_mn(base)
        bs = summarize(base.copy(), h)
        dts = sorted(base.index.unique())[::h]
        icp = daily_ic(base, "p")
        icf = {c: daily_ic(base, c) for c in ft.BASE}
        fold_of = base["fold"].groupby(level=0).first()
        # ------- part 2: model per state
        part2.append(f"### Horizon {h} day(s): baseline model per state (n={len(base):,} eval rows, {base.index.nunique()} days; baseline AUC {bs['auc']:.4f}, MN-AUC {bs['mn']:.4f}, IC {bs['ic']:.4f})")
        part2.append("")
        part2.append("| state | value | days | base up-rate % (eval) | base up-rate % (all TRAIN rows) | AUC raw | AUC market-neutral | IC mean | IC t | folds AUC>0.5 |")
        part2.append("|---|---|---|---|---|---|---|---|---|---|")
        for k in STATE_VARS:
            for v in (1.0, 0.0):
                m = (base[k] == v).values
                sub = base[m]
                allm = a[a[k] == v]
                dd = pd.Index(dts)[pd.Index(dts).isin(sub.index.unique())]
                icv = icp.reindex(dd).dropna()
                fa = [auc(g["y"], g["p"]) for _, g in sub.groupby("fold")]
                nf = sum(x > 0.5 for x in fa if not np.isnan(x))
                part2.append(f"| {k} | {STATE_DESC[k][0] if v == 1 else STATE_DESC[k][1]} | {sub.index.nunique()} | {sub['y'].mean()*100:.1f} | {allm['y'].mean()*100:.1f} | "
                             f"{fmt(auc(sub['y'], sub['p']))} | {fmt(auc(sub['ymn'], sub['pm']))} | {fmt(icv.mean())} | {fmt(tstat(icv.values), 2)} | {nf}/{len([x for x in fa if not np.isnan(x)])} |")
        part2.append("")
        # ------- part 2: univariate feature IC by state
        for k in STATE_VARS:
            s_day = base[k].groupby(level=0).first()
            for c in ft.BASE:
                ic = icf[c].dropna()
                dfc = pd.DataFrame({"ic": ic, "s": s_day.reindex(ic.index), "f": fold_of.reindex(ic.index)})
                th = dfc.reindex(dts).dropna()
                a1, a0_ = th[th.s == 1].ic, th[th.s == 0].ic
                m1, m0 = dfc[dfc.s == 1].ic.mean(), dfc[dfc.s == 0].ic.mean()
                t1, t0 = tstat(a1.values), tstat(a0_.values)
                se = np.sqrt(a1.var(ddof=1) / len(a1) + a0_.var(ddof=1) / len(a0_)) if len(a1) > 2 and len(a0_) > 2 else np.nan
                td = (a1.mean() - a0_.mean()) / se if se and not np.isnan(se) else np.nan
                signs, valid = [], 0
                for fi, g in dfc.groupby("f"):
                    g1, g0 = g[g.s == 1].ic, g[g.s == 0].ic
                    if len(g1) >= MIN_DAYS_FOLD and len(g0) >= MIN_DAYS_FOLD:
                        valid += 1
                        signs.append(np.sign(g1.mean() - g0.mean()))
                pooled_sign = np.sign(m1 - m0)
                same = sum(s == pooled_sign for s in signs)
                cons = valid >= 4 and same >= 4 and abs(td) >= 2 if not np.isnan(td) else False
                n_feat_cells += 1
                n_feat_flag += int(cons)
                rec = dict(h=h, state=k, feat=c, ic1=m1, ic0=m0, t1=t1, t0=t0, td=td, same=same, valid=valid, cons=cons)
                part3.append(rec)
                if cons:
                    flagged.append(rec)
        # ------- part 3 variants
        res = {"base": bs}
        for k in STATE_VARS:
            for var in ("sep", "inter", "ind"):
                res[(var, k)] = summarize(walk_variant(a, ft, var, k), h)
        res_by_h[h] = res
        print(f"h={h} done {time.time()-t0:.0f}s", flush=True)

    # ---------------- write part 2
    L += ["## Question 2: does the SAME pooled model behave differently by state?", "",
          "Eval rows = the 5 walk-forward test folds (2023-05-26 .. 2024-08-09). 'AUC market-neutral' = p demeaned across stocks per day vs 'return above that day's median' (state-independent of market direction). "
          "IC = daily cross-sectional Spearman between model p and forward return; t on non-overlapping dates.", ""]
    # part2 was appended in horizon order; part2 text lists are flat
    L += part2
    L += ["### Univariate market-neutral feature strength by state (daily cross-sectional rank-IC of feature vs forward return)", "",
          "Cell: IC(state=1) / IC(state=0), fold-sign agreement of the difference (same/valid folds), Welch t of the difference. **bold** = passes the consistency rule above. Signed IC (a negative IC means the feature works as a reversal signal).", ""]
    for k in STATE_VARS:
        L += [f"**{k}: 1 = {STATE_DESC[k][0]}, 0 = {STATE_DESC[k][1]}**", "", "| feature | " + " | ".join(f"h={h}" for h in H) + " |", "|---|" + "---|" * len(H)]
        for c in ft.BASE:
            cells = []
            for h in H:
                r = next(x for x in part3 if x["h"] == h and x["state"] == k and x["feat"] == c)
                s = f"{r['ic1']:+.3f}/{r['ic0']:+.3f} ({r['same']}/{r['valid']}, t={fmt(r['td'], 1)})"
                cells.append(f"**{s}**" if r["cons"] else s)
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("")
    L.append(f"Consistent feature x state differences: **{n_feat_flag} of {n_feat_cells}** cells (4 states x 7 features x 4 horizons). "
             f"By chance alone |t|>=2 happens in ~5% of cells (~{0.05*n_feat_cells:.0f}), and a >=4/5 same-sign fold pattern happens by chance in 37.5% of cells, "
             "so a handful of flags is what noise would give. State days are also highly persistent, so the effective sample is far smaller than the day count.")
    L.append("")
    if flagged:
        L += ["Flagged cells:", ""]
        for r in flagged:
            L.append(f"- h={r['h']} {r['state']} {r['feat']}: IC state1 {r['ic1']:+.3f} vs state0 {r['ic0']:+.3f}, folds {r['same']}/{r['valid']}, t_diff {r['td']:.1f}")
        L.append("")
    # ---------------- write part 3
    L += ["## Question 3: regime-adaptive modelling vs baseline (identical rows, folds, embargo)", "",
          "dAUC / dSkill / dMN / dIC are vs the baseline on the same rows. Skill = Brier skill vs constant global train base rate (%). "
          "'folds' = folds where the variant's AUC beats the baseline's AUC (raw / market-neutral). fb = state models that fell back to the global model (fold x state).", ""]
    for h in H:
        b = res_by_h[h]["base"]
        L += [f"### Horizon {h}", "", f"Baseline: AUC {b['auc']:.4f}, skill {b['skill']:.3f}%, MN-AUC {b['mn']:.4f}, IC {b['ic']:.4f} (t {b['t']:.2f})", "",
              "| state | variant | AUC | dAUC | skill % | dSkill | folds raw | MN-AUC | dMN | folds MN | IC | dIC | dIC paired t | IC t | fb | pass raw | pass MN |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in STATE_VARS:
            for var in ("sep", "inter", "ind"):
                v = res_by_h[h][(var, k)]
                pr, nr = pass_raw(v, b)
                pm, nm = pass_mn(v, b)
                n_var += 1
                raw_pass.setdefault((var, k), []).append(pr)
                mn_pass.setdefault((var, k), []).append(pm)
                L.append(f"| {k} | {var} | {v['auc']:.4f} | {v['auc']-b['auc']:+.4f} | {v['skill']:.3f} | {v['skill']-b['skill']:+.3f} | {nr}/5 | "
                         f"{v['mn']:.4f} | {v['mn']-b['mn']:+.4f} | {nm}/5 | {v['ic']:.4f} | {v['ic']-b['ic']:+.4f} | {fmt(tstat((v['icn']-b['icn']).values), 2)} | {v['t']:.2f} | {v['fb']} | {'YES' if pr else 'no'} | {'YES' if pm else 'no'} |")
        L.append("")
    L += ["### Pass summary (horizons passed, need >= 2 of 4)", "", "| state | variant | raw-rule horizons | MN-rule horizons | verdict |", "|---|---|---|---|---|"]
    winners = []
    for k in STATE_VARS:
        for var in ("sep", "inter", "ind"):
            nr, nm = sum(raw_pass[(var, k)]), sum(mn_pass[(var, k)])
            verdict = "PASS (raw)" if nr >= 2 else "no"
            if nm >= 2:
                verdict += " / PASS (market-neutral)"
            if nr >= 2 or nm >= 2:
                winners.append((var, k, nr, nm))
            L.append(f"| {k} | {var} | {nr}/4 | {nm}/4 | {verdict} |")
    L += ["", f"**Variants passing: {len(winners)} of {len(raw_pass)} (state x variant) combinations.** " + (", ".join(f"{v}-{k} (raw {a_}/4, MN {b_}/4)" for v, k, a_, b_ in winners) if winners else "None passed: null result."),
          f"Comparisons run in Q3: {n_var} (4 states x 3 variants x 4 horizons), each judged on 2 scales. Q2 added {n_feat_cells} feature x state difference cells. "
          "Multiple-comparison caveat: with this many looks, a stray pass is expected by chance; none is a confirmation, and any pass would still need TEST (max 3 looks, only on the owner's instruction). "
          "Per-fold AUC wins have a 37.5% chance each of reaching 4/5 under a null, and states are persistent runs of days, so folds are not independent.", ""]

    # ---------------- Q4 market weather
    hist = hist_table({h: a_by_h[h] for h in (1, 5, 10)}, st)
    last = market_state(spy, hist=hist)
    L += ["## Question 4: market weather (importable: `from regime_test import market_state`)", "",
          "Stock up-rate (% of stock-days with positive forward return, universe pooled) by composite market state, TRAIN rows only (2022-06..2024-08-09):", "",
          "| state | days | rows | up% 1d | up% 5d | up% 10d |", "|---|---|---|---|---|---|"]
    for nme, rec in hist.items():
        ur = rec["up_rate"]
        L.append(f"| {LABELS_HE.get(nme, 'כל הימים')} | {rec['n_days']} | {rec['n_rows']:,} | {ur['1']['rate']} | {ur['5']['rate']} (n={ur['5']['n']:,}) | {ur['10']['rate']} (n={ur['10']['n']:,}) |")
    L += ["", "Example output at the TRAIN cutoff: `" + json.dumps({k: v for k, v in last.items() if k not in ("history", "history_all")}, ensure_ascii=False) + "`", "",
          "Signature: `market_state(spy: pd.Series, hist=None, asof=None) -> dict | None`. Keys: asof, code (up/down/volatile/mixed), label (Hebrew), text (Hebrew one-liner), "
          "spy_vs_200ma_pct, spy_20d_ret_pct, spy_1d_ret_pct, vol20_ann_pct, vol_median_ann_pct, vol_regime (high/low), flags{S1..S4}, flags_he{S1..S4}, "
          "history{up_rate{'1','5','10'->{rate,n}}, n_days, n_rows}, history_all. Needs >= ~260 SPY closes. Descriptive only: not a trading signal.", "",
          "```json", json.dumps(hist, ensure_ascii=False), "```", ""]
    L += ["**WHY THIS COULD BE FAKE:** one 14-month evaluation window in one regime (SPY above its 200MA most of the time, so the 'below' states have few and persistent days); universe is survivors only; "
          "stocks on the same day share the market move, so effective n is days, not rows; state days come in long runs so folds are not independent; "
          f"{n_var} variant comparisons + {n_feat_cells} feature-state cells were run, so a few apparent effects are expected by chance; the up/down rate by state mostly reflects the market's own drift, not stock selection. "
          "Nothing here is tuned to rescue a result; thresholds (0.5% down day, 20d, 200MA, expanding median, 5000-row fallback) were fixed before looking.", ""]
    (HERE / "regime_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-40:]))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
