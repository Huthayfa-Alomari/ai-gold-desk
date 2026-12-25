"""Monte Carlo resampling of trade sequences with randomized execution costs.

Bootstraps the realized trade list (R multiples), optionally perturbing costs,
to estimate the distribution of outcomes: net R percentiles, drawdown
distribution, risk of ruin, losing-streak stress. Every result carries the
seed, so any figure can be reproduced deterministically.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_SIMULATIONS = 2000
RISK_OF_RUIN_DD_R = 10.0  # drawdown in R units treated as ruin for a 1%-risk account


@dataclass(frozen=True)
class MonteCarloResult:
    simulations: int
    seed: int
    net_r_p05: float
    net_r_p50: float
    net_r_p95: float
    max_dd_r_p50: float
    max_dd_r_p95: float
    risk_of_ruin: float
    worst_losing_streak: int
    randomized_costs: bool
    insufficient_data: bool = False


def _equity_path(r_values: np.ndarray) -> np.ndarray:
    return np.cumsum(r_values)


def _max_drawdown(path: np.ndarray) -> float:
    if len(path) == 0:
        return 0.0
    running_max = np.maximum.accumulate(np.concatenate([[0.0], path]))[1:]
    drawdowns = running_max - path
    return float(drawdowns.max()) if drawdowns.size else 0.0


def simulate(trades: pd.DataFrame, *, simulations: int = DEFAULT_SIMULATIONS,
             seed: int = 7, cost_jitter: float = 0.0,
             ruin_dd_r: float = RISK_OF_RUIN_DD_R) -> MonteCarloResult:
    """Bootstrap the realized R sequence; optionally jitter costs per resample.

    cost_jitter is a fraction (e.g. 0.2 = +/-20% random cost noise) applied as
    multiplicative noise on each resampled trade's R when randomized costs are on.
    """
    if simulations < 100:
        raise ValueError("at least 100 simulations are required for stable percentiles")
    realized = trades[trades.r.notna()] if "r" in trades.columns else trades
    r_values = realized.r.to_numpy(dtype=float) if len(realized) else np.array([])
    if len(r_values) < 10:
        return MonteCarloResult(simulations=simulations, seed=seed, net_r_p05=0.0,
                                net_r_p50=0.0, net_r_p95=0.0, max_dd_r_p50=0.0,
                                max_dd_r_p95=0.0, risk_of_ruin=0.0,
                                worst_losing_streak=0, randomized_costs=cost_jitter > 0,
                                insufficient_data=True)

    rng = np.random.default_rng(seed)
    nets, drawdowns, streaks, ruins = [], [], [], 0
    for _ in range(simulations):
        sample = rng.choice(r_values, size=len(r_values), replace=True)
        if cost_jitter > 0:
            noise = rng.uniform(-cost_jitter, cost_jitter, size=len(sample))
            # Cost noise hits the R of each trade proportionally.
            sample = sample * (1 - np.abs(noise) * np.where(sample < 0, 1.0, 0.5))
        path = _equity_path(sample)
        nets.append(float(path[-1]) if len(path) else 0.0)
        drawdowns.append(_max_drawdown(path))
        losses = sample <= 0
        streak = 0
        best = 0
        for is_loss in losses:
            streak = streak + 1 if is_loss else 0
            best = max(best, streak)
        streaks.append(best)
        if drawdowns[-1] >= ruin_dd_r:
            ruins += 1

    net = np.array(nets)
    dd = np.array(drawdowns)
    return MonteCarloResult(
        simulations=simulations,
        seed=seed,
        net_r_p05=round(float(np.percentile(net, 5)), 2),
        net_r_p50=round(float(np.percentile(net, 50)), 2),
        net_r_p95=round(float(np.percentile(net, 95)), 2),
        max_dd_r_p50=round(float(np.percentile(dd, 50)), 2),
        max_dd_r_p95=round(float(np.percentile(dd, 95)), 2),
        risk_of_ruin=round(ruins / simulations, 4),
        worst_losing_streak=int(max(streaks)),
        randomized_costs=cost_jitter > 0,
    )


def scenario_analysis(trades: pd.DataFrame, *, skip_first_n: int = 10) -> dict:
    """Deterministic stress views: what if the worst losing streak had started
    on day one, and what does the tail of the realized sequence look like."""
    realized = trades[trades.r.notna()] if "r" in trades.columns else trades
    if realized.empty:
        return {"trades": 0, "skip_first_n": skip_first_n, "insufficient_data": True}
    r = realized.r.to_numpy(dtype=float)
    losses = r <= 0
    streak = best = 0
    for is_loss in losses:
        streak = streak + 1 if is_loss else 0
        best = max(best, streak)
    worst_tail = sorted(r)[:min(skip_first_n, len(r))]
    return {"trades": len(r), "skip_first_n": skip_first_n,
            "insufficient_data": False,
            "worst_losing_streak": int(best),
            "worst_n_consecutive_start_r": round(float(sum(worst_tail)), 2),
            "worst_n_r_values": [round(float(x), 2) for x in worst_tail]}
