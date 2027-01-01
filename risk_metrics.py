"""Risk/return metrics over completed trades — PR #8 §6.

Every function here operates on the REALIZED R multiples of COMPLETED,
QUALIFIED trades only (open / ambiguous / expired records never enter an
R series), and every result carries its trade count so no statistic is
ever read without its sample size.

Honesty rules (deliberate, documented):

- ``profit_factor``: gross wins / |gross losses| in R. When there are no
  losing trades the ratio is mathematically undefined — the sentinel
  string ``"undefined_no_gross_loss"`` is returned instead of infinity,
  together with the counts that made it undefined.
- ``max_drawdown_r``: peak-to-trough drawdown of the CUMULATIVE-R equity
  curve started at 0 (additive R accounting; identical to fixed-fractional
  risk expressed in R units). Reports magnitude, peak/trough positions,
  duration (peak -> trough) and recovery (trough -> new high) in TRADES,
  and whether the curve never recovered. Percent-of-capital drawdowns are
  NOT computed here: they require sizing, compounding and starting-capital
  assumptions that belong to an explicit account model, not to R math.
- ``expectancy_suite``: mean R, dispersion, a t-based 95% CI on the mean,
  win rate with Wilson interval, profit factor and payoff ratio — one
  payload, one sample size.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

UNDEFINED_NO_GROSS_LOSS = "undefined_no_gross_loss"
EQUITY_CURVE_METHOD = ("cumulative R from initial 0R equity (additive); drawdown "
                       "includes initial point; duration/recovery in trades")


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a win-rate proportion.

    Lives in this leaf module so every consumer (walkforward re-exports it,
    performance, quant reports) shares ONE implementation.
    """
    if n <= 0 or wins < 0 or wins > n:
        return None
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _r_array(values: Iterable[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value; normal approximation for
    df > 30. Small-sample CIs stay honest instead of over-narrow."""
    table = [(1, 12.706), (2, 4.303), (3, 3.182), (5, 2.571), (7, 2.447),
             (10, 2.228), (15, 2.145), (20, 2.086), (30, 2.042)]
    for bound, t in table:
        if df <= bound:
            return t
    return 1.960


def profit_factor(r_values: Iterable[float]) -> dict[str, Any]:
    """Gross profit / |gross loss| in R, with the counts behind it.

    No losing trades -> ``value`` is the ``undefined_no_gross_loss``
    sentinel (never ``inf``): a ratio with a zero denominator is not a
    number, and reporting one would fabricate an unbounded edge.
    """
    r = _r_array(r_values)
    wins = r[r > 0]
    losses = r[r < 0]
    flats = r[r == 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    if len(r) == 0:
        return {"trades": 0, "value": None, "winning_trades": 0,
                "losing_trades": 0, "flat_trades": 0,
                "gross_win_r": None, "gross_loss_r": None}
    value: float | str | None
    if gross_loss == 0:
        value = UNDEFINED_NO_GROSS_LOSS if len(wins) else None
    else:
        value = round(gross_win / gross_loss, 3)
    return {"trades": int(len(r)), "value": value,
            "winning_trades": int(len(wins)), "losing_trades": int(len(losses)),
            "flat_trades": int(len(flats)),
            "gross_win_r": round(gross_win, 3), "gross_loss_r": round(gross_loss, 3)}


def max_drawdown_r(r_values: Iterable[float]) -> dict[str, Any]:
    """Peak-to-trough drawdown of the cumulative-R curve, with timing.

    ``duration_trades`` counts trades from the equity peak to the trough;
    ``recovery_trades`` counts trades from the trough back to a NEW equity
    high (None when the curve is still underwater at the end of the
    sample). Trade positions are 0-based; the initial equity point is
    reported as peak_trade = -1 when it is the drawdown peak.
    """
    r = _r_array(r_values)
    n = int(len(r))
    if n == 0:
        return {"trades": 0, "max_dd_r": 0.0, "peak_trade": None,
                "trough_trade": None, "duration_trades": None,
                "recovery_trades": None, "recovered": None,
                "underwater_at_end": None, "method": EQUITY_CURVE_METHOD}
    # Include the initial balance (0R) as an explicit peak.
    equity = np.concatenate(([0.0], r.cumsum()))
    running_max = np.maximum.accumulate(equity)
    drawdowns = running_max - equity
    trough_point = int(np.argmax(drawdowns))
    max_dd = float(drawdowns[trough_point])
    peak_value = float(running_max[trough_point])
    peak_point = int(np.flatnonzero(
        equity[:trough_point + 1] == peak_value)[-1])
    if max_dd <= 0:
        peak_trade = trough_trade = None
        duration = 0
        recovered, recovery = True, 0
    else:
        # Point 0 is the initial balance (trade -1); point i+1 is equity after trade i.
        peak_trade = peak_point - 1
        trough_trade = trough_point - 1
        duration = trough_point - peak_point
        later = np.flatnonzero(equity[trough_point + 1:] >= peak_value)
        recovered = bool(len(later))
        recovery = int(later[0]) + 1 if recovered else None
    return {"trades": n, "max_dd_r": round(max_dd, 3),
            "peak_trade": peak_trade, "trough_trade": trough_trade,
            "duration_trades": duration,
            "recovery_trades": recovery,
            "recovered": recovered,
            "underwater_at_end": not recovered,
            "method": EQUITY_CURVE_METHOD}


def expectancy_suite(r_values: Iterable[float]) -> dict[str, Any]:
    """Expectancy with its dispersion, CIs, profit factor and payoff ratio."""
    r = _r_array(r_values)
    n = int(len(r))
    pf = profit_factor(r)
    if n == 0:
        return {"trades": 0, "expectancy_r": None, "stdev_r": None,
                "expectancy_ci95": None, "win_rate": None,
                "win_rate_wilson_95": None, "winning_trades": 0,
                "losing_trades": 0, "flat_trades": 0,
                "average_win_r": None, "average_loss_r": None,
                "net_r": None, "profit_factor": pf, "payoff_ratio": None}
    mean = float(r.mean())
    std = float(r.std(ddof=1)) if n > 1 else None
    if std is not None and std > 0:
        half = _t_crit_95(n - 1) * std / math.sqrt(n)
        ci = (round(mean - half, 3), round(mean + half, 3))
    else:
        ci = (round(mean, 3), round(mean, 3)) if std == 0 else None
    wins = r[r > 0]
    losses = r[r < 0]
    flats = r[r == 0]
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    payoff = (round(avg_win / abs(avg_loss), 3)
              if avg_win is not None and avg_loss not in (None, 0.0) else None)
    return {"trades": n,
            "expectancy_r": round(mean, 3),
            "stdev_r": None if std is None else round(std, 3),
            "expectancy_ci95": ci,
            "win_rate": round(len(wins) / n, 4),
            "win_rate_wilson_95": wilson_ci(int(len(wins)), n),
            "winning_trades": int(len(wins)),
            "losing_trades": int(len(losses)),
            "flat_trades": int(len(flats)),
            "average_win_r": None if avg_win is None else round(avg_win, 3),
            "average_loss_r": None if avg_loss is None else round(avg_loss, 3),
            "net_r": round(float(r.sum()), 3),
            "profit_factor": pf,
            "payoff_ratio": payoff}
