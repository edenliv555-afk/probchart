"""Honest per-stock up/down probability, built from small independent pure functions (numpy/pandas only, no app import).
Every function uses only data it is handed; analyze() truncates to `asof` so nothing after that date can leak in.
Each function has a known-answer test in test_stock_prob.py. Not investment advice.

Pieces:
  wilson            confidence interval for a rate
  base_rate         the stock's own historical up-rate over h days (+ CI on the EFFECTIVE sample, n/h)
  state_codes       simple fixed trend/momentum state (not tuned): above 200d MA x 20d return bucket
  shrunk_rate       state up-rate pulled toward the base rate (Beta prior of strength m)
  range_quantiles   likely h-day return range, scaled by current EWMA volatility
  touch_hist        how often +up% was hit before -dn% within N days, from the stock's own High/Low history
  touch_sim         same question by block-bootstrap of the stock's own returns (cross-check)
  walk_forward      what the forecast WOULD have said at each past date, vs what happened (for calibration)
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

STATE_NAMES = {0: "מתחת לממוצע 200, ירידה חדה (20 יום)", 1: "מתחת לממוצע 200, ניטרלי", 2: "מתחת לממוצע 200, עלייה חדה",
               3: "מעל ממוצע 200, ירידה חדה", 4: "מעל ממוצע 200, ניטרלי", 5: "מעל ממוצע 200, עלייה חדה"}


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n. n<=0 -> (0, 1)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - w), min(1.0, c + w)


def up_outcomes(close, h):
    """y[i] = 1 if close[i+h] > close[i], 0 if not, NaN for the last h (outcome not known yet)."""
    c = np.asarray(close, float)
    y = np.full(len(c), np.nan)
    if len(c) > h:
        y[: len(c) - h] = (c[h:] > c[:-h]).astype(float)
    return y


def base_rate(close, h):
    """Own historical up-rate. Windows overlap, so the honest sample size is n/h, and the CI uses that."""
    y = up_outcomes(close, h)
    y = y[~np.isnan(y)]
    n = len(y)
    if n == 0:
        return {"p": np.nan, "n": 0, "n_eff": 0.0, "lo": 0.0, "hi": 1.0}
    p = float(y.mean())
    n_eff = n / h
    lo, hi = wilson(p * n_eff, n_eff)
    return {"p": p, "n": n, "n_eff": n_eff, "lo": lo, "hi": hi}


def state_codes(close):
    """0..5 = (above 200d MA) * 3 + (20d return bucket: <-5% -> 0, -5..+5% -> 1, >+5% -> 2). -1 while < 200 closes.
    Thresholds are fixed round numbers chosen up front, not fitted."""
    c = pd.Series(np.asarray(close, float))
    sma = c.rolling(200).mean()
    r20 = c / c.shift(20) - 1
    above = (c > sma).astype(int)
    b = np.where(r20 < -0.05, 0, np.where(r20 > 0.05, 2, 1))
    code = (above * 3 + b).to_numpy().copy()
    code[(sma.isna() | r20.isna()).to_numpy()] = -1
    return code.astype(int)


def shrunk_rate(p_state, n_eff, p_base, m=30.0):
    """Beta-prior shrinkage: with little data the answer stays near the base rate; with lots it follows the state."""
    return (p_state * n_eff + m * p_base) / (n_eff + m)


def range_quantiles(close, h, qs=(0.1, 0.25, 0.5, 0.75, 0.9), lam=0.94, warmup=30):
    """h-day return quantiles: history of fwd_logret / (ewma_vol * sqrt(h)), rescaled by TODAY's ewma vol."""
    c = np.asarray(close, float)
    lr = pd.Series(np.log(c)).diff()
    vol = np.sqrt((lr ** 2).ewm(alpha=1 - lam, adjust=False).mean()).to_numpy()  # vol[t] uses returns up to t
    n = len(c)
    if n <= h + warmup + 5:
        return None
    t = np.arange(warmup, n - h)
    z = np.log(c[t + h] / c[t]) / (vol[t] * np.sqrt(h))
    z = z[np.isfinite(z)]
    if len(z) < 50:
        return None
    zq = np.quantile(z, qs)
    return {q: float(np.exp(v * vol[-1] * np.sqrt(h)) - 1) for q, v in zip(qs, zq)}


def touch_hist(high, low, close, up, dn, N):
    """Entry at close[t]; first of N following days where High >= entry*(1+up) (win) or Low <= entry*(1-dn) (stop).
    Same day both -> counted as stop first (conservative). Returns shares of up-first / dn-first / neither."""
    H, L, C = (np.asarray(x, float) for x in (high, low, close))
    n = len(C)
    if n <= N + 1:
        return None
    Hw = sliding_window_view(H[1:], N)[: n - N]
    Lw = sliding_window_view(L[1:], N)[: n - N]
    c = C[: n - N, None]
    uh, dh = Hw >= c * (1 + up), Lw <= c * (1 - dn)
    big = N + 1
    fu = np.where(uh.any(1), uh.argmax(1), big)
    fd = np.where(dh.any(1), dh.argmax(1), big)
    up_first = fu < fd
    dn_first = (fd <= fu) & (fd < big)
    m = n - N
    return {"p_up_first": float(up_first.mean()), "p_dn_first": float(dn_first.mean()),
            "p_neither": float(1 - up_first.mean() - dn_first.mean()), "n": int(m), "n_eff": m / N}


def touch_hist_vn(high, low, close, k_up, k_dn, N, w=14):
    """Like touch_hist, but the barriers of every past window are k x THAT day's own typical range (mean (High-Low)/Close of the
    w days up to its entry, known at the entry close), so "+2 ranges before -1 range" is measured in comparable units across calm
    and wild periods. Today's range is not applied to old windows. Needs w + N + 2 rows."""
    H, L, C = (np.asarray(x, float) for x in (high, low, close))
    n = len(C)
    if n <= N + w + 1:
        return None
    rg = pd.Series((H - L) / C).rolling(w).mean().to_numpy()
    m = n - N
    Hw = sliding_window_view(H[1:], N)[:m]
    Lw = sliding_window_view(L[1:], N)[:m]
    ok = np.isfinite(rg[:m]) & (rg[:m] > 0)
    c = C[:m, None]
    uh = Hw >= c * (1 + k_up * rg[:m, None])
    dh = Lw <= c * (1 - k_dn * rg[:m, None])
    big = N + 1
    fu = np.where(uh.any(1), uh.argmax(1), big)
    fd = np.where(dh.any(1), dh.argmax(1), big)
    upf, dnf = (fu < fd)[ok], ((fd <= fu) & (fd < big))[ok]
    k = int(ok.sum())
    return {"p_up_first": float(upf.mean()), "p_dn_first": float(dnf.mean()), "p_neither": float(1 - upf.mean() - dnf.mean()),
            "n": k, "n_eff": k / N}


def touch_sim(logret, up, dn, N, nsims=4000, block=5, seed=0, demean=True):
    """Same question by simulation: N-day paths made of random blocks of the stock's own daily log returns, closes only.
    demean=True removes the sample's average daily drift: the past drift of a 3-5 year window is one regime's luck, not a forecast."""
    r = np.asarray(logret, float)
    r = r[np.isfinite(r)]
    if demean:
        r = r - r.mean()
    if len(r) < block + 10:
        return None
    rng = np.random.default_rng(seed)
    nb = -(-N // block)
    starts = rng.integers(0, len(r) - block + 1, size=(nsims, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(nsims, -1)[:, :N]
    cum = np.cumsum(r[idx], axis=1)
    uh, dh = cum >= np.log1p(up), cum <= np.log1p(-dn)
    big = N + 1
    fu = np.where(uh.any(1), uh.argmax(1), big)
    fd = np.where(dh.any(1), dh.argmax(1), big)
    pu, pd_ = float((fu < fd).mean()), float(((fd < fu)).mean())
    return {"p_up_first": pu, "p_dn_first": pd_, "p_neither": 1 - pu - pd_}


def walk_forward(close, h, m=30.0, start=260, step=None):
    """At each past date t (every `step` days, default h = non-overlapping outcomes) compute the forecasts using ONLY
    outcomes that were already known at t (i + h <= t), then attach what actually happened (up from t to t+h)."""
    c = np.asarray(close, float)
    n = len(c)
    y = up_outcomes(c, h)
    st = state_codes(c)
    rows = []
    for t in range(start, n - h, step or h):
        j = t - h  # last index whose outcome is known at t
        if j < 30 or st[t] < 0:
            continue
        yk, sk = y[: j + 1], st[: j + 1]
        p0 = yk.mean()
        sel = sk == st[t]
        ns = int(sel.sum())
        ps = float(yk[sel].mean()) if ns else p0
        rows.append((t, p0, ps, shrunk_rate(ps, ns / h, p0, m), ns / h, y[t]))
    return pd.DataFrame(rows, columns=["t", "p_base", "p_state", "p_shrunk", "n_eff_state", "y"])


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def skill(p_model, p_ref, y):
    """1 - Brier(model)/Brier(reference). >0 means the model beat the reference; 0 = no better; <0 = worse."""
    return 1 - brier(p_model, y) / brier(p_ref, y)


def reliability(p, y, bins=(0, .4, .45, .5, .55, .6, .65, 1.0001)):
    """Table: for forecasts in each probability bin, how often did it really go up?"""
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (p >= lo) & (p < hi)
        if s.sum():
            out.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(s.sum()), "said": float(p[s].mean()), "was": float(y[s].mean())})
    return out


def analyze(df, h=5, asof=None, up=0.05, dn=0.03, N=10, m=30.0):
    """df: DataFrame indexed by date with High/Low/Close. Uses only rows <= asof."""
    d = df if asof is None else df[df.index <= pd.Timestamp(asof)]
    c = d["Close"].to_numpy(float)
    if len(c) < 260:
        return {"error": "פחות מ-260 ימי מסחר: אין מספיק היסטוריה"}
    base = base_rate(c, h)
    y = up_outcomes(c, h)
    st = state_codes(c)
    now = int(st[-1])
    known = ~np.isnan(y) & (st >= 0)
    sel = known & (st == now)
    ns = int(sel.sum())
    ps = float(y[sel].mean()) if ns else base["p"]
    n_eff_s = ns / h
    p_sh = shrunk_rate(ps, n_eff_s, base["p"], m)
    grade = "חלש" if n_eff_s < 15 else ("בינוני" if n_eff_s < 40 else "סביר")
    # HEADLINE = own base rate. stock_prob_eval.py (TRAIN, walk-forward): state-conditioned/shrunk forecasts did NOT beat it
    # (skill -0.5%..+0.1%, unshrunk -3%..-12%), so the state is shown as description only.
    return {
        "asof": str(d.index[-1].date()), "h": h, "base": base,
        "state": {"code": now, "name": STATE_NAMES.get(now, "?"), "n": ns, "n_eff": n_eff_s, "p": ps,
                  "p_shrunk": float(p_sh), "proven": False, "note": "תיאור בלבד: לא עקף את שיעור העלייה ההיסטורי בבדיקה"},
        "p_final": base["p"], "ci": (base["lo"], base["hi"]), "sample_grade": grade,
        "range": range_quantiles(c, h),
        "touch_hist": touch_hist(d["High"], d["Low"], c, up, dn, N),
        "touch_sim": touch_sim(np.diff(np.log(c)), up, dn, N),
        "touch_params": {"up": up, "dn": dn, "N": N},
        "touch_vn": _vn(d, up, dn, N),
    }


def _vn(d, up, dn, N):
    atr = float(((d["High"] - d["Low"]) / d["Close"]).tail(14).mean())
    return touch_hist_vn(d["High"], d["Low"], d["Close"], up / atr, dn / atr, N) if atr > 0 else None


def today_stats(close, lam=0.94):
    """What is unusual about the LAST bar, using only data up to it:
    z1 = last 1d log-return / EWMA vol known the day before; vr = today's EWMA vol / its median over the last year;
    pos52 = position inside the 52-week range (0 = at the low, 1 = at the high)."""
    c = np.asarray(close, float)
    if len(c) < 260:
        return None
    lr = pd.Series(np.log(c)).diff()
    vol = np.sqrt((lr ** 2).ewm(alpha=1 - lam, adjust=False).mean()).to_numpy()
    w = c[-252:]
    pos = float((c[-1] - w.min()) / (w.max() - w.min())) if w.max() > w.min() else 0.5
    return {"z1": float(lr.iloc[-1] / vol[-2]), "vr": float(vol[-1] / np.median(vol[-252:])), "pos52": pos,
            "r1": float(c[-1] / c[-2] - 1)}


def residual_z(stock, mkt, lam=0.94, win=252):
    """Market-neutral move of the LAST day. stock/mkt = Close Series with a date index.
    beta = OLS slope of stock vs market daily log-returns over the `win` days BEFORE the last day (no look-ahead);
    residual = r_stock - beta * r_mkt; z = last residual / EWMA vol of the residual known the day before.
    Returns {"zr", "beta", "rr"} or None when there is too little overlapping data."""
    j = pd.concat([np.log(pd.Series(stock)), np.log(pd.Series(mkt))], axis=1, join="inner").dropna().diff().dropna()
    if len(j) < win // 2 + 2:
        return None
    rs, rm = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
    h_s, h_m = rs[-win - 1:-1], rm[-win - 1:-1]
    vm = np.var(h_m)
    beta = float(np.cov(h_s, h_m, ddof=0)[0, 1] / vm) if vm > 0 else 0.0
    res = pd.Series(rs - beta * rm)
    vol = np.sqrt((res ** 2).ewm(alpha=1 - lam, adjust=False).mean()).to_numpy()
    if not vol[-2] > 0 or float(np.var(res.to_numpy()[:-1])) < 1e-12:  # residual is only float noise (e.g. the market vs itself)
        return None
    return {"zr": float(res.iloc[-1] / vol[-2]), "beta": beta, "rr": float(res.iloc[-1])}


def report(df, horizons=(1, 5, 10), touch_n=10, mkt=None):
    """Everything the page needs for one stock, JSON-friendly. Barriers scale with the stock's own daily range:
    target = +2 x R, stop = -1 x R, where R = mean (High-Low)/Close over the last 14 days (a plain range, smaller than the textbook
    true ATR, which also counts gaps; the JSON key stays atr_pct for the page)."""
    c = df["Close"].to_numpy(float)
    if len(c) < 260:
        return {"error": "פחות מ-260 ימי מסחר"}
    atr = float(((df["High"] - df["Low"]) / df["Close"]).tail(14).mean())
    up, dn = round(2 * atr, 4), round(atr, 4)
    out = {"atr_pct": atr * 100, "h": {}, "today": today_stats(c)}
    if mkt is not None and out["today"] is not None:  # market-neutral version of today's move (optional: needs the market Close series)
        out["today"].update(residual_z(df["Close"], mkt) or {})
    for h in horizons:
        r = analyze(df, h=h, up=up, dn=dn, N=touch_n)
        if h != horizons[0] and "error" not in r:  # barrier results do not depend on h: keep them once
            r.pop("touch_hist", None), r.pop("touch_sim", None), r.pop("touch_vn", None)
        out["h"][str(h)] = r
    return out
