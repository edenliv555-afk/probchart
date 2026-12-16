"""Per-stock adaptive signal engine.

Idea: a library of ~60 simple, standard chart rules. For EACH stock the engine looks at its own
history, finds the rules whose firing was followed by up/down moves most reliably (in-sample, small
samples shrunk toward zero) and uses the top few to nudge that stock's probability.
This is exactly what a discretionary trader does ("this stock bounces off RSI<30"), but whether it
works out-of-sample is an EMPIRICAL question -> `python probchart/adaptive.py test` answers it on
TRAIN_A/TRAIN_B only (TEST/HOLDOUT never read) and writes probchart/adaptive_report.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

MIN_ACT = 25      # a rule must have fired at least this many times (and not-fired too)
K0 = 40           # shrink: lift * n/(n+K0)
TOPK = 3          # rules combined per stock
BASE_W = 250      # shrink stock base-rate toward the pooled base-rate


def _rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def rule_matrix(df, mkt=None):
    """Boolean DataFrame (rows = days, cols = rules). Uses only data up to each row's close."""
    c, h, l, o = df["Close"], df["High"], df["Low"], df["Open"]
    R = {}
    ret = c.pct_change()
    mas = {n: c.rolling(n).mean() for n in (10, 20, 50, 100, 200)}
    for n in (20, 50, 100, 200):
        R[f"מעל ממוצע {n}"] = c > mas[n]
        R[f"מתחת לממוצע {n}"] = c < mas[n]
    R["ממוצע 50 מעל 200"] = mas[50] > mas[200]
    R["ממוצע 200 עולה"] = mas[200] > mas[200].shift(10)
    R["ממוצע 50 עולה"] = mas[50] > mas[50].shift(5)
    R["מעל 200 ומתחת ל-20 (נסיגה במגמה)"] = (c > mas[200]) & (c < mas[20])
    for n in (2, 5, 14):
        r = _rsi(c, n)
        lo, hi = (10, 90) if n == 2 else (30, 70)
        R[f"RSI{n} נמוך (<{lo})"] = r < lo
        R[f"RSI{n} גבוה (>{hi})"] = r > hi
    for n in (10, 20, 55):
        R[f"פריצת שיא {n} יום"] = c > c.shift(1).rolling(n).max()
        R[f"שבירת שפל {n} יום"] = c < c.shift(1).rolling(n).min()
    for n in (10, 20):
        z = (c - c.rolling(n).mean()) / c.rolling(n).std()
        R[f"z-score {n} נמוך (<-1.5)"] = z < -1.5
        R[f"z-score {n} גבוה (>1.5)"] = z > 1.5
    R["3 ימי ירידה רצופים"] = (ret < 0).rolling(3).sum() == 3
    R["3 ימי עלייה רצופים"] = (ret > 0).rolling(3).sum() == 3
    R["5 ימי ירידה מתוך 6"] = (ret < 0).rolling(6).sum() >= 5
    gap = o / c.shift() - 1
    R["גאפ למטה (>2%)"] = gap < -0.02
    R["גאפ למעלה (>2%)"] = gap > 0.02
    R["ירידה חדה ביום (>3%)"] = ret < -0.03
    R["עלייה חדה ביום (>3%)"] = ret > 0.03
    for n in (20, 60, 120):
        R[f"מומנטום {n} חיובי"] = c.pct_change(n) > 0
        R[f"מומנטום {n} שלילי"] = c.pct_change(n) < 0
    pos = (c - l) / (h - l + 1e-9)
    R["נסגר בראש הטווח היומי"] = pos > 0.8
    R["נסגר בתחתית הטווח היומי"] = pos < 0.2
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    R["תנודתיות מתכווצת"] = atr < 0.75 * atr.rolling(120).mean()
    R["תנודתיות מתרחבת"] = atr > 1.4 * atr.rolling(120).mean()
    R["קרוב לשיא שנה (<5%)"] = c > 0.95 * c.rolling(252, min_periods=200).max()
    R["רחוק משיא שנה (>25%)"] = c < 0.75 * c.rolling(252, min_periods=200).max()
    R["קרוב לשפל שנה (<10%)"] = c < 1.10 * c.rolling(252, min_periods=200).min()
    if mkt is not None:
        m = mkt.reindex(df.index).ffill()
        R["חזק מהשוק (20 יום)"] = c.pct_change(20) > m.pct_change(20)
        R["חלש מהשוק (20 יום)"] = c.pct_change(20) < m.pct_change(20)
        R["השוק מעל ממוצע 200"] = m > m.rolling(200).mean()
        R["השוק מתחת לממוצע 200"] = m < m.rolling(200).mean()
        R["השוק ירד >1% היום"] = m.pct_change() < -0.01
    out = pd.DataFrame(R, index=df.index)
    valid = c.rolling(252, min_periods=200).count() >= 200  # warm-up
    return out.fillna(False).astype(bool), valid


def fit_stock(Rm, y, pooled_base):
    """Rm: (T,K) bool, y: (T,) 0/1. Returns dict with base, top rule idx, shrunk lifts, t-stats."""
    n = len(y)
    up = y.sum()
    na = Rm.sum(0).astype(float)
    ua = (Rm * y[:, None]).sum(0)
    ni, ui = n - na, up - ua
    ok = (na >= MIN_ACT) & (ni >= MIN_ACT)
    pa, pi = ua / np.maximum(na, 1), ui / np.maximum(ni, 1)
    lift = pa - pi
    se = np.sqrt(pa * (1 - pa) / np.maximum(na, 1) + pi * (1 - pi) / np.maximum(ni, 1)) + 1e-9
    t = lift / se
    idx = np.argsort(-np.where(ok, np.abs(t), 0))[:TOPK]
    idx = idx[ok[idx]]
    shr = lift * na / (na + K0)
    base = (up + BASE_W * pooled_base) / (n + BASE_W)
    return {"base": base, "idx": idx, "lift": shr[idx], "t": t[idx], "frac": (na / n)[idx], "na": na[idx],
            "pa": pa[idx], "pi": pi[idx]}


def predict(fit, Rm):
    """Probability per row of Rm (T,K bool)."""
    if len(fit["idx"]) == 0:
        return np.full(len(Rm), fit["base"])
    adj = ((Rm[:, fit["idx"]].astype(float) - fit["frac"]) * fit["lift"]).sum(1) / TOPK
    return np.clip(fit["base"] + adj, 0.2, 0.8)


# ------------------------------------------------------------------ test harness (TRAIN only)
def run_test():
    import time
    import feature_test as ft
    import app
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from scipy.stats import spearmanr
    t0 = time.time()
    data, spy = ft.load()
    rules = {}
    for s, d in data.items():
        rules[s] = rule_matrix(d, spy)
    names = list(next(iter(rules.values()))[0].columns)
    jstats = {}
    lines = ["# Per-stock adaptive engine — out-of-sample test", "",
             "**Data: Sharadar, TRAIN_A+TRAIN_B only (dates <= 2024-08-09). TEST/HOLDOUT not read.**  ",
             "5-year window, single market regime — robustness by year and by regime is weak by construction, not a project failure.  ",
             f"Universe: top {app.N_UNIVERSE} liquid names that exist TODAY (survivorship bias — not a clean G0 pass).  ",
             f"Rule library: {len(names)} rules. Per stock: top {TOPK} by |t| of in-sample lift (min {MIN_ACT} firings), lifts shrunk by n/(n+{K0}).  ",
             "Folds & gaps identical to feature_test.py. Comparison set = same rows as the pooled model.", ""]
    for h in app.HORIZONS:
        a = ft.dataset(data, spy, h)
        pooled = ft.walk(a, ft.BASE)  # baseline (pooled logistic) on identical rows
        res = []
        sel_count = {}
        per_stock = {}
        for fi, (s0, s1) in enumerate(ft.FOLDS):
            t0_, t1_ = pd.Timestamp(s0), pd.Timestamp(s1)
            for s, d in data.items():
                Rdf, valid = rules[s]
                c = d["Close"]
                fwd = c.shift(-h) / c - 1
                y = (fwd > 0).astype(float).where(fwd.notna())
                m = valid & y.notna() & (Rdf.index < t0_ - pd.Timedelta(days=20)) & (Rdf.index <= ft.CUTOFF)
                if m.sum() < 150:
                    continue
                pb = a["y"][a["sym"] == s]
                pooled_base = float(y[m].mean())
                fit = fit_stock(Rdf[m].values, y[m].values, pooled_base)
                te_idx = a.index[(a["sym"] == s) & (a.index >= t0_) & (a.index < t1_)]
                if len(te_idx) == 0:
                    continue
                Rte = Rdf.loc[te_idx].values
                p = predict(fit, Rte)
                res.append(pd.DataFrame({"sym": s, "pa": p, "stock_base": fit["base"], "fold": fi}, index=te_idx))
                for k in fit["idx"]:
                    sel_count[names[k]] = sel_count.get(names[k], 0) + 1
        ad = pd.concat(res).reset_index().rename(columns={"index": "date"})
        pj = pooled.reset_index().rename(columns={"index": "date", "Date": "date"})
        pj = pj.rename(columns={pj.columns[0]: "date"})
        m = pj.merge(ad[["date", "sym", "pa", "stock_base"]], on=["date", "sym"], how="inner")
        m["pc"] = np.clip(m["p"] + (m["pa"] - m["stock_base"]), 0.05, 0.95)  # pooled + stock-specific nudge
        lines += [f"## Horizon {h} day(s) — n={len(m):,} OOS rows", "",
                  "| model | AUC | Brier skill % | folds > pooled AUC | IC mean | IC t |", "|---|---|---|---|---|---|"]
        out = {}
        for name, col in [("pooled (baseline)", "p"), ("per-stock adaptive", "pa"), ("pooled + stock nudge", "pc")]:
            r = m.copy()
            r["p"] = r[col]
            r["b"] = r["stock_base"] if col != "p" else r["b"]
            r = r.set_index("date")
            auc = roc_auc_score(r["y"], r["p"])
            skill = (1 - brier_score_loss(r["y"], r["p"]) / brier_score_loss(r["y"], r["b"])) * 100
            fa = [roc_auc_score(g["y"], g["p"]) for _, g in r.groupby("fold")]
            dates = sorted(r.index.unique())[::h]
            ics = np.array([spearmanr(r.loc[d_]["p"], r.loc[d_]["ret"])[0] for d_ in dates
                            if isinstance(r.loc[d_], pd.DataFrame) and len(r.loc[d_]) >= 30])
            ics = ics[~np.isnan(ics)]
            t = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))
            out[name] = (auc, skill, fa, ics.mean(), t)
        bfa = out["pooled (baseline)"][2]
        for name, (auc, skill, fa, ic, t) in out.items():
            beat = "-" if name.startswith("pooled (") else f"{sum(x > y for x, y in zip(fa, bfa))}/{len(fa)}"
            lines.append(f"| {name} | {auc:.4f} | {skill:.3f} | {beat} | {ic:.4f} | {t:.2f} |")
        # share of stocks with positive OOS rank-correlation
        pos = []
        for s, g in m.groupby("sym"):
            if len(g) > 60:
                pos.append(spearmanr(g["pa"], g["ret"])[0] > 0)
        lines += ["", f"Stocks whose own adaptive signal had positive OOS rank-correlation: {np.mean(pos)*100:.1f}% of {len(pos)} (coin-flip = 50%).",
                  "Most often selected rules: " + ", ".join(f"{k} ({v})" for k, v in sorted(sel_count.items(), key=lambda x: -x[1])[:6]), ""]
        jstats[h] = {"auc": round(out["per-stock adaptive"][0], 4), "pooled_auc": round(out["pooled (baseline)"][0], 4),
                     "skill": round(out["per-stock adaptive"][1], 2), "ic_t": round(out["per-stock adaptive"][4], 2),
                     "pos_share": round(float(np.mean(pos)) * 100, 1), "n": int(len(m))}
        print(f"h={h} done {time.time()-t0:.0f}s", flush=True)
    lines += ["Reading guide: the adaptive model only counts as useful if AUC is clearly above the pooled baseline AND above 0.52 AND wins in >=4/5 folds with positive IC t. Otherwise per-stock tuning is fitting noise.", "",
              "**WHY THIS COULD BE FAKE:** (1) ~60 rules x 150 stocks -> the in-sample 'best rule' is chosen from many candidates and is mostly noise; only the OUT-of-sample columns above matter. "
              "(2) 14 months of evaluation in one regime. (3) Survivor universe. (4) Folds share market days, so effective sample is much smaller than n."]
    import json
    (HERE / "adaptive_stats.json").write_text(json.dumps(jstats))
    (HERE / "adaptive_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_test()
