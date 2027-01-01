# Backtesting and Research

## Engines

- `engine.run(...)` — one-shot exits at stop or target with costs
  (spread/slippage/commission), gap handling and open-position reporting.
- `engine.run_managed(...)` — full position lifecycle: partial exits at
  TP1/TP2/TP3 (1R/2R/3R, default 50/30/20), break-even after TP1, daily
  swap accrual, commission per partial exit, per-exit audit rows and
  `position_totals` aggregation.

Conservative conventions in both: stop wins same-bar ambiguity; gap opens are
honoured against the stop; open positions are reported separately and never
realized.

## Run

    python run_backtest.py 30000

Uses real MT5 history (Windows + terminal required) and writes
`trades_<strategy>.csv` plus `backtest_summary.csv` with 70/30 in/out splits.

## Research stack

- `walkforward.py` — chronological folds, minimum-sample gates, Wilson CIs,
  OOS stability and overfit detection (OOS expectancy < half of IS).
- `montecarlo.py` — seeded bootstrap of the R sequence with optional cost
  jitter; net-R percentiles, drawdown distribution, the
  drawdown-THRESHOLD probability (`p_drawdown_threshold`, default 10R —
  NOT called ruin), true risk of ruin only under an explicit account
  model, worst losing streak. Deterministic given the seed, and every
  result embeds the actual simulation count and seed.
- `time_machine.py` — reruns a strategy at a past `as_of` using only candles
  closed before it, grades what happened after (TP/SL within a horizon) and
  stores the experiment for exact replay.
- `performance.py` — metrics with confidence intervals, session breakdown,
  committee calibration (Brier) and Red Team veto quality.

## Interpretation rules

- No win rate without expectancy, sample size and a confidence interval.
- Below the minimum sample (20 trades) results are INSUFFICIENT_DATA.
- In-sample results alone are never evidence of edge.
- Historical results never guarantee future performance.
