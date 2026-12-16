"""Volume profile + volume-delta PROXY from intraday (15-minute) bars. Pure functions, causal, no I/O.

IMPORTANT CAVEATS (read before using the numbers)
* Volume is Alpaca IEX volume = a few percent of consolidated volume. Its SHAPE across price/time is usable as a
  RELATIVE profile; its absolute size is not meaningful.
* TRUE buy/sell delta needs tick data with aggressor side, which is not available free. DELTA HERE IS A PROXY:
    delta_sign : bar volume x sign(close-open)  (tick-rule-like; falls back to sign(close-prev close) when close==open)
    delta_clv  : bar volume x CLV, CLV = ((C-L)-(H-C))/(H-L)  in [-1,1]   (primary "delta")
  Both are approximations from candle shape, not real buyer/seller counts.
* Time convention: bar timestamps are bar OPEN times (as in the Alpaca cache). A bar counts as known only once it
  is complete: open + bar_minutes <= as_of. Passing a bare date (midnight) therefore means "previous days only";
  to include all of day D pass D 16:00.
* Each bar's volume (and signed volume) is spread uniformly over the price bins its [Low, High] range overlaps
  (zero-range bars go to the bin of the close).
"""
import numpy as np
import pandas as pd

VA_FRAC = 0.70
DELTA_FLAT = 0.03   # |delta_ratio| below this is called "neutral" in latest_summary (documented, descriptive only)


# ----------------------------------------------------------------------------- core
def _signs(o, c):
    s = np.sign(c - o)
    z = s == 0
    if z.any():
        prev = np.concatenate([[c[0]], c[:-1]])
        s = np.where(z, np.sign(c - prev), s)
    return s


def _core(o, h, l, c, v, bins, va_frac=VA_FRAC):
    """Profile of numpy bar arrays (already time ordered). Returns dict of arrays/scalars."""
    lo, hi = float(np.min(l)), float(np.max(h))
    if hi <= lo:
        hi = lo * (1 + 1e-6) if lo > 0 else lo + 1e-6
    edges = np.linspace(lo, hi, bins + 1)
    rng = h - l
    left = np.maximum(l[:, None], edges[None, :-1])
    right = np.minimum(h[:, None], edges[None, 1:])
    ov = np.clip(right - left, 0, None)
    w = np.zeros_like(ov)
    ok = rng > 0
    w[ok] = ov[ok] / rng[ok, None]
    if (~ok).any():  # zero-range bars: whole volume in the close's bin
        bi = np.clip(np.searchsorted(edges, c[~ok], side="right") - 1, 0, bins - 1)
        w[np.where(~ok)[0], bi] = 1.0
    clv = np.where(ok, ((c - l) - (h - c)) / np.where(ok, rng, 1.0), 0.0)
    sgn = _signs(o, c)
    vol = w.T @ v
    d_clv = w.T @ (v * clv)
    d_sgn = w.T @ (v * sgn)
    centers = (edges[:-1] + edges[1:]) / 2
    tot = vol.sum()
    pi = int(np.argmax(vol))
    # value area: expand from POC, adding the heavier pair of neighbouring bins, until va_frac of volume
    a = b = pi
    acc = vol[pi]
    while acc < va_frac * tot and (a > 0 or b < bins - 1):
        up = vol[b + 1:b + 3].sum() if b < bins - 1 else -1.0
        dn = vol[max(a - 2, 0):a].sum() if a > 0 else -1.0
        if up >= dn:
            nb = min(b + 2, bins - 1)
            acc += vol[b + 1:nb + 1].sum()
            b = nb
        else:
            na = max(a - 2, 0)
            acc += vol[na:a].sum()
            a = na
    val, vah = float(edges[a]), float(edges[b + 1])
    # high / low volume nodes on a 3-bin smoothed profile
    k = np.array([1, 2, 1]) / 4.0
    sm = np.convolve(np.pad(vol, 1, mode="edge"), k, mode="valid")
    m = tot / bins
    hvn, lvn = [], []
    tol = 1e-9 * max(float(sm.max()), 1e-12)
    runs, i = [], 0  # group consecutive (near-)equal bins so flat plateaus/gaps count once, at their centre
    while i < bins:
        j = i
        while j + 1 < bins and abs(sm[j + 1] - sm[i]) <= tol:
            j += 1
        runs.append((i, j, sm[i]))
        i = j + 1
    for k in range(len(runs)):  # peaks may sit at the edge of the range; troughs only inside
        (i0, i1, val_) = runs[k]
        lft = runs[k - 1][2] if k > 0 else -np.inf
        rgt = runs[k + 1][2] if k < len(runs) - 1 else -np.inf
        ctr = float(centers[(i0 + i1) // 2]) if (i1 - i0) % 2 == 0 else float((centers[i0 + (i1 - i0) // 2] + centers[i0 + (i1 - i0) // 2 + 1]) / 2)
        if val_ > lft and val_ > rgt and val_ >= 1.25 * m:
            hvn.append(ctr)
        if 0 < k < len(runs) - 1 and val_ < lft and val_ < rgt and val_ <= 0.6 * m:
            lvn.append(ctr)
    return dict(edges=edges, centers=centers, vol=vol, d_clv=d_clv, d_sgn=d_sgn, poc=float(centers[pi]),
                val=val, vah=vah, hvn=hvn, lvn=lvn, clv=clv, sgn=sgn)


def _arrays(bars):
    b = bars.sort_index()
    f = lambda k: b[k].to_numpy(float)
    return b, f("Open"), f("High"), f("Low"), f("Close"), f("Volume")


def _empty(msg):
    return {"ok": False, "msg": msg}


# ----------------------------------------------------------------------------- public API
def profile(bars, n_days, bins=40, as_of=None, bar_minutes=15):
    """Volume profile + delta proxy over the last `n_days` trading days present in `bars` (a DataFrame with a
    datetime index = bar open times and columns Open High Low Close Volume), using only COMPLETE bars with
    open + bar_minutes <= as_of (as_of=None: all bars).

    Returns dict (ok=False and msg if no usable bars):
      ok, days (list of date strings), n_bars, bins, lo, hi, last_close,
      price_levels (bin centres), volume (per level), delta (per level, CLV proxy), delta_sign (per level, sign proxy),
      poc (price of max volume), vah, val (70% value area edges), hvn, lvn (price lists),
      volume_total, delta_total, delta_sign_total, delta_ratio (=delta_total/volume_total), delta_ratio_sign,
      daily (list of per-day dicts: date, volume, delta, delta_sign, cum_delta, cum_delta_sign),
      cum_delta_bars (dict: t = iso strings, v = running CLV delta per bar over the window)
    """
    if bars is None or len(bars) == 0:
        return _empty("no bars")
    b = bars.sort_index()
    if as_of is not None:
        b = b[b.index + pd.Timedelta(minutes=bar_minutes) <= pd.Timestamp(as_of)]
    if len(b) == 0:
        return _empty("no bars before as_of")
    day = b.index.normalize()
    days = day.unique()[-int(n_days):]
    b = b[day.isin(days)]
    _, o, h, l, c, v = _arrays(b)
    r = _core(o, h, l, c, v, bins)
    vt = float(v.sum())
    dt = float((v * r["clv"]).sum())
    dst = float((v * r["sgn"]).sum())
    dd = b.index.normalize()
    daily, cum, cums = [], 0.0, 0.0
    for d in days:
        m = (dd == d)
        dv, ds = float((v[m] * r["clv"][m]).sum()), float((v[m] * r["sgn"][m]).sum())
        cum += dv
        cums += ds
        daily.append(dict(date=str(d.date()), volume=float(v[m].sum()), delta=dv, delta_sign=ds,
                          cum_delta=cum, cum_delta_sign=cums))
    return dict(ok=True, days=[str(d.date()) for d in days], n_bars=len(b), bins=bins,
                lo=float(r["edges"][0]), hi=float(r["edges"][-1]), last_close=float(c[-1]),
                price_levels=r["centers"].tolist(), volume=r["vol"].tolist(), delta=r["d_clv"].tolist(),
                delta_sign=r["d_sgn"].tolist(), poc=r["poc"], vah=r["vah"], val=r["val"], hvn=r["hvn"], lvn=r["lvn"],
                volume_total=vt, delta_total=dt, delta_sign_total=dst,
                delta_ratio=dt / vt if vt else 0.0, delta_ratio_sign=dst / vt if vt else 0.0,
                daily=daily, cum_delta_bars=dict(t=[str(t) for t in b.index], v=np.cumsum(v * r["clv"]).tolist()))


def _slope_norm(daily_delta, daily_vol):
    """OLS slope of the cumulative daily delta, divided by mean daily volume (dimensionless, per day)."""
    cd = np.cumsum(daily_delta)
    if len(cd) < 3 or np.mean(daily_vol) <= 0:
        return np.nan
    x = np.arange(len(cd), dtype=float)
    return float(np.polyfit(x, cd, 1)[0] / np.mean(daily_vol))


def latest_summary(bars15m, price, n_days_profile=10, n_days_delta=5, as_of=None, bins=40, bar_minutes=15):
    """Hebrew plain-text summary + numbers for the dashboard. `price` = current price (float).

    Returns dict: ok, lines (list[str], Hebrew), disclaimer (str), price, poc, vah, val, hvn, lvn,
      dist_poc_pct (price vs POC, %), pos_in_value_area ('below'|'inside'|'above'),
      delta_ratio (net signed volume / total volume over n_days_delta, CLV proxy), delta_ratio_1d (last day),
      delta_trend ('up'|'down'|'flat', from the slope of cumulative daily delta over n_days_delta),
      cum_delta_slope, n_days_profile, n_days_delta
    """
    p = profile(bars15m, n_days_profile, bins=bins, as_of=as_of, bar_minutes=bar_minutes)
    if not p["ok"]:
        return dict(ok=False, lines=["אין מספיק נתוני 15 דקות לחישוב פרופיל נפח"], msg=p["msg"])
    pd_ = profile(bars15m, n_days_delta, bins=bins, as_of=as_of, bar_minutes=bar_minutes)
    p1 = profile(bars15m, 1, bins=bins, as_of=as_of, bar_minutes=bar_minutes)
    price = float(price)
    poc, vah, val = p["poc"], p["vah"], p["val"]
    pos = "above" if price > vah else ("below" if price < val else "inside")
    dist = (price / poc - 1) * 100
    dr, dr1 = pd_["delta_ratio"], p1["delta_ratio"]
    slope = _slope_norm([x["delta"] for x in pd_["daily"]], [x["volume"] for x in pd_["daily"]])
    trend = "flat" if (np.isnan(slope) or abs(slope) < DELTA_FLAT) else ("up" if slope > 0 else "down")
    nd, nv = len(pd_["days"]), len(p["days"])
    L = []
    if pos == "above":
        L.append(f"המחיר מעל אזור הערך (אזור שבו נסחרו 70% מהמחזור ב-{nv} הימים האחרונים: {val:.2f}–{vah:.2f})")
    elif pos == "below":
        L.append(f"המחיר מתחת לאזור הערך (אזור שבו נסחרו 70% מהמחזור ב-{nv} הימים האחרונים: {val:.2f}–{vah:.2f})")
    else:
        L.append(f"המחיר בתוך אזור הערך ({val:.2f}–{vah:.2f}), שבו נסחרו 70% מהמחזור ב-{nv} הימים האחרונים")
    L.append(f"נקודת השליטה (POC) ב-{poc:.2f}: המחיר שבו נסחר הכי הרבה מחזור. המחיר "
             f"{'מעליה' if dist >= 0 else 'מתחתיה'} ב-{abs(dist):.1f}%")
    if dr > DELTA_FLAT:
        L.append(f"דלתא חיובית: הקונים שולטים ב-{nd} הימים האחרונים (קירוב)")
    elif dr < -DELTA_FLAT:
        L.append(f"דלתא שלילית: המוכרים שולטים ב-{nd} הימים האחרונים (קירוב)")
    else:
        L.append(f"דלתא ניטרלית ב-{nd} הימים האחרונים: אין שליטה ברורה של קונים או מוכרים (קירוב)")
    L.append("היום האחרון: " + ("קונים חזקים יותר" if dr1 > DELTA_FLAT else "מוכרים חזקים יותר" if dr1 < -DELTA_FLAT
                               else "שוויון בין קונים למוכרים") + " (קירוב)")
    disc = ("המחזור הוא מבורסת IEX בלבד (כמה אחוזים מהמחזור הכולל) והדלתא היא קירוב לפי צורת הנרות, לא נתוני "
            "קונה/מוכר אמיתיים. בבדיקות אחורה על נתוני אימון לא הוכח שהמדדים האלה מנבאים כיוון מחיר. להסבר בלבד.")
    return dict(ok=True, lines=L, disclaimer=disc, price=price, poc=poc, vah=vah, val=val, hvn=p["hvn"], lvn=p["lvn"],
                dist_poc_pct=dist, pos_in_value_area=pos, delta_ratio=dr, delta_ratio_1d=dr1, delta_trend=trend,
                cum_delta_slope=slope, n_days_profile=nv, n_days_delta=nd)


def daily_features(bars, ns=(5, 10), bins=40, max_span_factor=3):
    """Causal features at each day's CLOSE (uses only that day's and the previous n-1 days' complete bars).
    Returns DataFrame indexed by trading date with, for each n in ns: dist_poc_n, va_pos_n, dr_n, drs_n, cds_n
    and (always) dr_1, drs_1.
      dist_poc_n = close/POC - 1;  va_pos_n = (close-VAL)/(VAH-VAL) clipped to [-1,2];
      dr_n / drs_n = net CLV / sign signed volume over the window / total volume;
      cds_n = slope of cumulative daily CLV-delta / mean daily volume (per day).
    Windows spanning > max_span_factor*n calendar days (missing cache days) give NaN."""
    b, o, h, l, c, v = _arrays(bars)
    if len(b) == 0:
        return pd.DataFrame()
    day = b.index.normalize()
    ud, start = np.unique(day.values, return_index=True)
    end = np.append(start[1:], len(b))
    clv = np.where(h > l, ((c - l) - (h - c)) / np.where(h > l, h - l, 1.0), 0.0)
    sgn = _signs(o, c)
    dv = np.array([v[s:e].sum() for s, e in zip(start, end)])
    dd = np.array([(v[s:e] * clv[s:e]).sum() for s, e in zip(start, end)])
    dds = np.array([(v[s:e] * sgn[s:e]).sum() for s, e in zip(start, end)])
    out = {"dr_1": dd / np.where(dv > 0, dv, np.nan), "drs_1": dds / np.where(dv > 0, dv, np.nan)}
    for n in ns:
        for k in ("dist_poc", "va_pos", "dr", "drs", "cds"):
            out[f"{k}_{n}"] = np.full(len(ud), np.nan)
        for i in range(n - 1, len(ud)):
            if (ud[i] - ud[i - n + 1]) / np.timedelta64(1, "D") > max_span_factor * n:
                continue
            s, e = start[i - n + 1], end[i]
            r = _core(o[s:e], h[s:e], l[s:e], c[s:e], v[s:e], bins)
            cl = c[e - 1]
            tv = dv[i - n + 1:i + 1].sum()
            out[f"dist_poc_{n}"][i] = cl / r["poc"] - 1
            w = r["vah"] - r["val"]
            out[f"va_pos_{n}"][i] = np.clip((cl - r["val"]) / w, -1, 2) if w > 0 else np.nan
            out[f"dr_{n}"][i] = dd[i - n + 1:i + 1].sum() / tv if tv > 0 else np.nan
            out[f"drs_{n}"][i] = dds[i - n + 1:i + 1].sum() / tv if tv > 0 else np.nan
            out[f"cds_{n}"][i] = _slope_norm(dd[i - n + 1:i + 1], dv[i - n + 1:i + 1])
    return pd.DataFrame(out, index=pd.DatetimeIndex(ud))


def daily_proxies(df, n=20):
    """Daily-bar (Sharadar-style, columns Open High Low Close Volume, consolidated volume) proxies, causal.
    obv20 = (OBV_t - OBV_{t-n}) / sum(volume, n)          (net signed volume share)
    ad20  = sum(CLV*volume, n) / sum(volume, n)           (accumulation/distribution, CLV-volume)
    upv20 = sum(volume on up-close days, n) / sum(volume, n)
    """
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].astype(float)
    sv = v.rolling(n).sum().replace(0, np.nan)
    sign = np.sign(c.diff()).fillna(0)
    obv = (sign * v).cumsum()
    clv = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    up = (v * (c.diff() > 0)).rolling(n).sum()
    return pd.DataFrame({f"obv{n}": (obv - obv.shift(n)) / sv, f"ad{n}": (clv.fillna(0) * v).rolling(n).sum() / sv,
                         f"upv{n}": up / sv}, index=df.index)
