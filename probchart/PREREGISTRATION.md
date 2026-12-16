# Pre-registration: what may change on the site, and on what evidence

Written 2026-12-16, before any live outcome exists in `live_log/calib_*.csv` or the per-signal record.
Whoever changes a rule below must do it through a new dated entry at the bottom, never by editing this text.
Not investment advice. Paper trading only.

## 1. Frozen until there is evidence
- `stock_prob.py`: the 6 state buckets (above/below 200d MA x 20d return < -5% / -5..+5% / > +5%), shrinkage strength m=30,
  EWMA lambda 0.94, touch barriers (+2 ATR% target / -1 ATR% stop, N=10 days, same bar = stop first).
- Headline probability = the stock's own historical up-rate with its 95% Wilson interval (effective n = n/h).
  Reason: on 150 names, TRAIN, walk-forward, no state-conditioned or shrunk variant beat it (`stock_prob_report.md`).
- Lean-score weights and the trade-plan mechanics (support/resistance, ATR stop) stay as they are.

## 2. When a component or rule may be re-weighted or dropped
All of the following, no exception:
1. At least **60 trading days** of resolved live record for that horizon.
2. Statistic computed on **non-overlapping dates** only (every h-th date), so 5d and 10d outcomes are not double counted.
3. Significance **|t| >= 3** (or Holm-adjusted p < 0.05 across the whole family of components x horizons), at **>= 2 horizons**, same sign.
4. The effect beats the same-day reference (the mean forecast of all stocks that day), not just 50%.
5. **the owner approves** the change. Claude never re-weights on its own.
Anything weaker is reported as "no evidence either way", not as a finding. A component that fails is not deleted for failing early.

## 3. How the calibration board is read
- A row is called "enough" only with >= 30 matured days AND >= 8 non-overlapping dates for its spread statistic.
- "Real difference between stocks" needs skill vs the all-stocks reference > 0 AND spread t >= 2 (descriptive label, not a trading signal).
- Forecasts are logged once, after the close, append-only. Existing rows are never edited or deleted; corrections are new rows.

## 4. What this does not cover
- HOLDOUT (2025-08-24..2026-08-25) stays untouched; its single look was already spent on the baseline AUC (burn_log.md #6).
- Everything above uses a 5-year window and one market regime: robustness by year and regime is weak by construction, not a project failure.

## Log of changes to this file
- 2026-12-16: created.
