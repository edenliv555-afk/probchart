"""Causal chart-pattern detector for daily bars (pure functions, no I/O).

Every value at row t uses ONLY bars <= t.  Swing pivots (k=5) are confirmed k bars after they occur:
a pivot at bar i is usable only from bar i+k on.  A pattern is flagged 1.0 on the single bar where it
becomes ACTIONABLE (neckline / breakout close), never earlier.
Parameters below are FIXED IN ADVANCE and are not to be tuned on results (see pattern_report.md).

Public API
    pivots(df, k=5, shifted=False) -> DataFrame[ph, pl]      swing high / low prices at the pivot bar
    pattern_frame(df)              -> DataFrame[PATTERNS]    1.0 on the actionable bar, else 0.0
    latest(df)                     -> list[dict]             live patterns (formed within last 10 bars, not invalidated)
    PATTERNS, BULL, BEAR, HE, EN   -> names / direction / Hebrew-English labels
"""
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ fixed parameters
K = 5                 # pivot half-window (confirmation delay)
WARM = 70             # no signals before this bar index
TOL_EQ = 0.03         # double top/bottom: the two extremes within 3%
DEPTH = 0.05          # double top/bottom: valley/peak between them >= 5% from the extremes
SEP = (10, 60)        # double top/bottom: bars between the two extremes
MAXAGE = 20           # breakout must come within 20 bars of the last pivot
HS_HEAD = 0.03        # head beyond both shoulders by >= 3%
HS_SH = 0.05          # shoulders within 5% of each other
HS_TR = 0.05          # the two neckline troughs within 5% of each other
HS_SPAN = 80          # left shoulder -> right shoulder <= 80 bars
POLE = 0.08           # flag pole >= 8% ...
POLE_BARS = 10        # ... within <= 10 bars
FLAG_MIN, FLAG_MAX = 3, 8      # flag length in bars
FLAG_RANGE = 0.08     # flag high-low range <= 8% of pole-end close
FLAG_RETR = 0.5       # flag stays within 50% of the pole
FLAG_TOP = 0.01       # flag highs may not exceed the pole-end high by more than 1%
TRI_FLAT = 0.02       # flat side of ascending/descending triangle within 2%
TRI_SLOPE = 0.02      # sloping sides must move >= 2% between the two pivots
TRI_SPAN = 60         # first -> last of the 4 pivots <= 60 bars
TRI_AGE = 25          # breakout within 25 bars of the last pivot
BOX_N = 25            # range box length (bars before the breakout bar)
BOX_W = 0.10          # box (high-low)/low <= 10%
BOX_TOUCH = 0.03      # a pivot "touches" an edge if within 3% of it
BOX_MIN_TOUCH = 2     # >= 2 confirmed pivot touches on each edge
LIVE_BARS = 10        # latest(): pattern formed within the last 10 bars

PATTERNS = ["double_top", "double_bottom", "head_shoulders", "inv_head_shoulders",
            "bull_flag", "bear_flag", "asc_triangle", "desc_triangle",
            "sym_tri_up", "sym_tri_down", "range_up", "range_down"]
BULL = ["double_bottom", "inv_head_shoulders", "bull_flag", "asc_triangle", "sym_tri_up", "range_up"]
BEAR = ["double_top", "head_shoulders", "bear_flag", "desc_triangle", "sym_tri_down", "range_down"]
HE = {"double_top": "שיא כפול", "double_bottom": "שפל כפול", "head_shoulders": "ראש וכתפיים",
      "inv_head_shoulders": "ראש וכתפיים הפוך", "bull_flag": "דגל שורי", "bear_flag": "דגל דובי",
      "asc_triangle": "משולש עולה", "desc_triangle": "משולש יורד", "sym_tri_up": "משולש מתכנס",
      "sym_tri_down": "משולש מתכנס", "range_up": "פריצת טווח", "range_down": "פריצת טווח"}
EN = {"double_top": "double top", "double_bottom": "double bottom", "head_shoulders": "head and shoulders",
      "inv_head_shoulders": "inverse head and shoulders", "bull_flag": "bull flag", "bear_flag": "bear flag",
      "asc_triangle": "ascending triangle", "desc_triangle": "descending triangle",
      "sym_tri_up": "symmetrical triangle breakout up", "sym_tri_down": "symmetrical triangle breakout down",
      "range_up": "range breakout up", "range_down": "range breakout down"}
_WHAT = {  # one plain-Hebrew explanation per pattern
    "double_top": "המחיר נבלם פעמיים באותו אזור ואז נסגר מתחת לשפל שביניהם, סימן אפשרי לירידה",
    "double_bottom": "המחיר נעצר פעמיים באותו אזור ואז נסגר מעל השיא שביניהם, סימן אפשרי לעלייה",
    "head_shoulders": "נוצרו שלוש פסגות כשהאמצעית גבוהה ביותר, והמחיר נסגר מתחת לקו הצוואר, סימן אפשרי לירידה",
    "inv_head_shoulders": "נוצרו שלושה שפלים כשהאמצעי נמוך ביותר, והמחיר נסגר מעל קו הצוואר, סימן אפשרי לעלייה",
    "bull_flag": "אחרי זינוק חד המחיר נח כמה ימים בירידה קלה ואז פרץ למעלה, סימן אפשרי להמשך עלייה",
    "bear_flag": "אחרי נפילה חדה המחיר נח כמה ימים בעלייה קלה ואז שבר למטה, סימן אפשרי להמשך ירידה",
    "asc_triangle": "המחיר פרץ מעל תקרה שטוחה אחרי שפלים שהולכים ועולים, סימן אפשרי לעלייה",
    "desc_triangle": "המחיר שבר מתחת לרצפה שטוחה אחרי שיאים שהולכים ויורדים, סימן אפשרי לירידה",
    "sym_tri_up": "המחיר התכווץ בין שיאים יורדים לשפלים עולים ופרץ כלפי מעלה, סימן אפשרי לעלייה",
    "sym_tri_down": "המחיר התכווץ בין שיאים יורדים לשפלים עולים ושבר כלפי מטה, סימן אפשרי לירידה",
    "range_up": "המחיר נע זמן בטווח צר ופרץ מעל קצהו העליון, סימן אפשרי לעלייה",
    "range_down": "המחיר נע זמן בטווח צר ושבר מתחת לקצהו התחתון, סימן אפשרי לירידה",
}


# ------------------------------------------------------------------ pivots
def _pivot_mask(x, k, high):
    n = len(x)
    out = np.zeros(n, bool)
    if n < 2 * k + 1:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(x, 2 * k + 1)
    c, left, right = w[:, k], w[:, :k], w[:, k + 1:]
    if high:
        ok = (c > left.max(1)) & (c >= right.max(1))
    else:
        ok = (c < left.min(1)) & (c <= right.min(1))
    out[k:n - k] = ok
    return out


def pivots(df, k=K, shifted=False):
    """Swing highs/lows. Row i holds ph = High[i] if bar i is the extreme of bars i-k..i+k (else NaN), same for pl.
    A pivot at row i is only KNOWN at row i+k.  shifted=True moves each pivot to its confirmation row (i+k),
    i.e. the strictly causal view (row t contains only pivots usable at t)."""
    H, L = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    ph = np.where(_pivot_mask(H, k, True), H, np.nan)
    pl = np.where(_pivot_mask(L, k, False), L, np.nan)
    out = pd.DataFrame({"ph": ph, "pl": pl}, index=df.index)
    return out.shift(k) if shifted else out


# ------------------------------------------------------------------ core scan
def _scan(df, start=WARM, k=K):
    """Return list of (t, key, level, target, stop) for every bar t >= start. Uses only bars <= t at each t."""
    H, L, C = (df[c].to_numpy(float) for c in ("High", "Low", "Close"))
    n = len(C)
    PH = np.flatnonzero(_pivot_mask(H, k, True))
    PL = np.flatnonzero(_pivot_mask(L, k, False))
    cs, hs, ls = pd.Series(C), pd.Series(H), pd.Series(L)
    mx11, mn11 = cs.rolling(11).max().to_numpy(), cs.rolling(11).min().to_numpy()
    pmn, pmx = cs.shift(1).rolling(POLE_BARS).min().to_numpy(), cs.shift(1).rolling(POLE_BARS).max().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        pole_up = (C >= mx11) & (C / pmn - 1 >= POLE)
        pole_dn = (C <= mn11) & (C / pmx - 1 <= -POLE)
    BU = hs.shift(1).rolling(BOX_N).max().to_numpy()
    BL = ls.shift(1).rolling(BOX_N).min().to_numpy()
    ev = []
    for t in range(max(start, 2 * k + 1), n):
        ct = C[t]
        nh, nl = np.searchsorted(PH, t - k, "right"), np.searchsorted(PL, t - k, "right")
        found = {}

        def emit(key, level, target, stop):
            if key not in found:
                found[key] = (t, key, float(level), float(target), float(stop))

        # ---- double top / bottom
        if nh >= 2:
            i1, i2 = PH[nh - 2], PH[nh - 1]
            h1, h2 = H[i1], H[i2]
            if SEP[0] <= i2 - i1 <= SEP[1] and abs(h1 - h2) / max(h1, h2) <= TOL_EQ and t - i2 <= MAXAGE:
                T = L[i1:i2 + 1].min()
                top = max(h1, h2)
                if (min(h1, h2) - T) / min(h1, h2) >= DEPTH and ct < T and C[i2:t].min() >= T \
                        and H[i2 + 1:t + 1].max() <= top * (1 + TOL_EQ):
                    emit("double_top", T, T - ((h1 + h2) / 2 - T), top)
        if nl >= 2:
            i1, i2 = PL[nl - 2], PL[nl - 1]
            l1, l2 = L[i1], L[i2]
            if SEP[0] <= i2 - i1 <= SEP[1] and abs(l1 - l2) / max(l1, l2) <= TOL_EQ and t - i2 <= MAXAGE:
                P = H[i1:i2 + 1].max()
                bot = min(l1, l2)
                if (P - max(l1, l2)) / P >= DEPTH and ct > P and C[i2:t].max() <= P \
                        and L[i2 + 1:t + 1].min() >= bot * (1 - TOL_EQ):
                    emit("double_bottom", P, P + (P - (l1 + l2) / 2), bot)
        # ---- head and shoulders / inverse
        if nh >= 3:
            i1, i2, i3 = PH[nh - 3], PH[nh - 2], PH[nh - 1]
            h1, h2, h3 = H[i1], H[i2], H[i3]
            if i3 - i1 <= HS_SPAN and t - i3 <= MAXAGE and h2 >= max(h1, h3) * (1 + HS_HEAD) \
                    and abs(h1 - h3) / max(h1, h3) <= HS_SH:
                T1, T2 = L[i1:i2 + 1].min(), L[i2:i3 + 1].min()
                N = (T1 + T2) / 2
                if abs(T1 - T2) / max(T1, T2) <= HS_TR and ct < N and C[i3:t].min() >= N \
                        and H[i3 + 1:t + 1].max() <= h2:
                    emit("head_shoulders", N, N - (h2 - N), h3)
        if nl >= 3:
            i1, i2, i3 = PL[nl - 3], PL[nl - 2], PL[nl - 1]
            l1, l2, l3 = L[i1], L[i2], L[i3]
            if i3 - i1 <= HS_SPAN and t - i3 <= MAXAGE and l2 <= min(l1, l3) * (1 - HS_HEAD) \
                    and abs(l1 - l3) / max(l1, l3) <= HS_SH:
                P1, P2 = H[i1:i2 + 1].max(), H[i2:i3 + 1].max()
                N = (P1 + P2) / 2
                if abs(P1 - P2) / max(P1, P2) <= HS_TR and ct > N and C[i3:t].max() <= N \
                        and L[i3 + 1:t + 1].min() >= l2:
                    emit("inv_head_shoulders", N, N + (N - l2), l3)
        # ---- flags
        for Lb in range(FLAG_MIN, FLAG_MAX + 1):
            e = t - 1 - Lb
            if e < POLE_BARS:
                break
            if pole_up[e] and "bull_flag" not in found:
                ph_ = C[e] - pmn[e]
                fh, fl = H[e + 1:t].max(), L[e + 1:t].min()
                if fh <= H[e] * (1 + FLAG_TOP) and fl >= C[e] - FLAG_RETR * ph_ and (fh - fl) / C[e] <= FLAG_RANGE \
                        and C[e + 1:t].max() <= C[e] and C[t - 1] < C[e] and ct > max(fh, C[e]):
                    emit("bull_flag", max(fh, C[e]), max(fh, C[e]) + ph_, fl)
            if pole_dn[e] and "bear_flag" not in found:
                ph_ = pmx[e] - C[e]
                fh, fl = H[e + 1:t].max(), L[e + 1:t].min()
                if fl >= L[e] * (1 - FLAG_TOP) and fh <= C[e] + FLAG_RETR * ph_ and (fh - fl) / C[e] <= FLAG_RANGE \
                        and C[e + 1:t].min() >= C[e] and C[t - 1] > C[e] and ct < min(fl, C[e]):
                    emit("bear_flag", min(fl, C[e]), min(fl, C[e]) - ph_, fh)
        # ---- triangles
        if nh >= 2 and nl >= 2:
            ih1, ih2, il1, il2 = PH[nh - 2], PH[nh - 1], PL[nl - 2], PL[nl - 1]
            h1, h2, l1, l2 = H[ih1], H[ih2], L[il1], L[il2]
            last = max(ih2, il2)
            if last - min(ih1, il1) <= TRI_SPAN and t - last <= TRI_AGE:
                if abs(h1 - h2) / max(h1, h2) <= TRI_FLAT and l2 >= l1 * (1 + TRI_SLOPE):      # ascending
                    R = max(h1, h2)
                    if ct > R and C[ih2:t].max() <= R and C[il2:t].min() >= l2:
                        emit("asc_triangle", R, R + (R - l1), l2)
                if abs(l1 - l2) / max(l1, l2) <= TRI_FLAT and h2 <= h1 * (1 - TRI_SLOPE):      # descending
                    S = min(l1, l2)
                    if ct < S and C[il2:t].min() >= S and C[ih2:t].max() <= h2:
                        emit("desc_triangle", S, S - (h1 - S), h2)
                if h2 <= h1 * (1 - TRI_SLOPE) and l2 >= l1 * (1 + TRI_SLOPE):                  # symmetrical
                    sh, sl = (h2 - h1) / (ih2 - ih1), (l2 - l1) / (il2 - il1)
                    up_t, lo_t = h2 + sh * (t - ih2), l2 + sl * (t - il2)
                    up_p, lo_p = up_t - sh, lo_t - sl
                    hgt = max(h1, h2) - min(l1, l2)
                    if up_t > lo_t and lo_p <= C[t - 1] <= up_p:
                        if ct > up_t:
                            emit("sym_tri_up", up_t, up_t + hgt, l2)
                        elif ct < lo_t:
                            emit("sym_tri_down", lo_t, lo_t - hgt, h2)
        # ---- rectangle / range breakout
        U, Lw = BU[t], BL[t]
        if U == U and Lw == Lw and (U - Lw) / Lw <= BOX_W and (ct > U or ct < Lw):
            a, b = np.searchsorted(PH, t - BOX_N, "left"), np.searchsorted(PH, t - 1 - k, "right")
            nth = int((H[PH[a:b]] >= U * (1 - BOX_TOUCH)).sum())
            a, b = np.searchsorted(PL, t - BOX_N, "left"), np.searchsorted(PL, t - 1 - k, "right")
            ntl = int((L[PL[a:b]] <= Lw * (1 + BOX_TOUCH)).sum())
            if nth >= BOX_MIN_TOUCH and ntl >= BOX_MIN_TOUCH:
                if ct > U:
                    emit("range_up", U, U + (U - Lw), Lw)
                else:
                    emit("range_down", Lw, Lw - (U - Lw), U)
        ev.extend(found.values())
    return ev


def pattern_frame(df):
    """DataFrame indexed like df, one 0/1 float column per pattern (PATTERNS order). 1.0 on the actionable bar."""
    out = np.zeros((len(df), len(PATTERNS)))
    col = {p: j for j, p in enumerate(PATTERNS)}
    for t, key, *_ in _scan(df):
        out[t, col[key]] = 1.0
    return pd.DataFrame(out, index=df.index, columns=PATTERNS)


def _fmt(x):
    return f"{x:.2f}"


def latest(df):
    """Live patterns on the last bar: formed within the last LIVE_BARS bars and not invalidated since.
    -> list of dicts {name_he, name_en, direction 'bull'|'bear', age_bars (0 = today), level, target, stop, text_he, key, date}"""
    n = len(df)
    if n < WARM + 1:
        return []
    C = df["Close"].to_numpy(float)
    res = {}
    for t, key, level, target, stop in _scan(df, start=max(WARM, n - 1 - LIVE_BARS)):
        bull = key in BULL
        after = C[t + 1:]
        if len(after) and ((bull and after.min() < stop) or ((not bull) and after.max() > stop)):
            continue  # invalidated (closed beyond the stop level)
        res[key] = (t, level, target, stop)
    out = []
    for key, (t, level, target, stop) in sorted(res.items(), key=lambda kv: -kv[1][0]):
        age = n - 1 - t
        when = "היום" if age == 0 else f"לפני {age} ימי מסחר"
        verb = "פריצה" if key in BULL else "שבירה"
        text = (f"{HE[key]} ({'שורי' if key in BULL else 'דובי'}): {_WHAT[key]}; {verb} ב-{_fmt(level)} {when}, "
                f"יעד מדוד {_fmt(target)}, התבנית מתבטלת אם המחיר נסגר {'מתחת' if key in BULL else 'מעל'} {_fmt(stop)}.")
        out.append({"name_he": HE[key], "name_en": EN[key], "direction": "bull" if key in BULL else "bear",
                    "age_bars": int(age), "level": level, "target": target, "stop": stop, "text_he": text,
                    "key": key, "date": df.index[t]})
    return out
