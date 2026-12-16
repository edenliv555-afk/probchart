"""One-variable test: add 14 daily volume / delta-proxy rules to the per-stock adaptive library.
Baseline = adaptive.py as is (adaptive_report.md). Everything else identical (folds, gaps, universe, TRAIN only).
Pre-declared pass rule (before running): adaptive AUC with vol rules must beat the baseline adaptive AUC by >= +0.003
at >= 2 of 4 horizons AND win in >= 4/5 folds vs baseline-pooled AUC at those horizons, Brier skill not lower.
Writes to vol_variant/ only (never overwrites adaptive_report.md). Delta = candle-shape proxy, not real buyer/seller volume."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import adaptive as ad

_orig = ad.rule_matrix

def vol_rules(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].astype(float)
    R = {}
    ret = c.pct_change()
    rv = v / v.rolling(20).mean().shift(1)
    clv = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    sv20 = v.rolling(20).sum().replace(0, np.nan)
    ad20 = (clv.fillna(0) * v).rolling(20).sum() / sv20
    ad5 = (clv.fillna(0) * v).rolling(5).sum() / v.rolling(5).sum().replace(0, np.nan)
    upv = (v * (ret > 0)).rolling(20).sum() / sv20
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    obv20 = (obv - obv.shift(20)) / sv20
    for n in (20, 60):  # volume-weighted mean price (POC proxy)
        vw = (c * v).rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)
        R[f"מעל מחיר ממוצע משוקלל נפח {n}"] = c > vw * 1.02
        R[f"מתחת למחיר ממוצע משוקלל נפח {n}"] = c < vw * 0.98
    R["דלתא 20 יום חיובית (קירוב)"] = ad20 > 0.08
    R["דלתא 20 יום שלילית (קירוב)"] = ad20 < -0.08
    R["דלתא 5 ימים חיובית (קירוב)"] = ad5 > 0.2
    R["דלתא 5 ימים שלילית (קירוב)"] = ad5 < -0.2
    R["נפח עולים גבוה (20 יום)"] = upv > 0.58
    R["נפח עולים נמוך (20 יום)"] = upv < 0.42
    R["OBV עולה"] = obv20 > 0.1
    R["OBV יורד"] = obv20 < -0.1
    R["יום עלייה בנפח חריג"] = (rv > 2) & (ret > 0)
    R["יום ירידה בנפח חריג"] = (rv > 2) & (ret < 0)
    return pd.DataFrame(R, index=df.index).fillna(False).astype(bool)

def patched(df, mkt=None):
    out, valid = _orig(df, mkt)
    return pd.concat([out, vol_rules(df)], axis=1), valid

if __name__ == "__main__":
    ad.rule_matrix = patched
    ad.HERE = HERE / "vol_variant"
    ad.run_test()
