"""Monte Carlo resampling of trade sequences with randomized execution costs.

Bootstraps the realized trade list (R multiples), optionally perturbing costs,
to estimate the distribution of outcomes: net R percentiles, drawdown
distribution, risk of ruin, losing-streak stress. Every result carries the
seed, so any figure can be reproduced deterministically.

Phase 4 adds:

- CIRCULAR BLOCK BOOTSTRAP (default 10k simulations): resampling whole
  blocks of consecutive trades instead of single trades, preserving the
  short-range dependence that real trade sequences have (regimes cluster
  wins and losses). The iid bootstrap in `simulate()` systematically
  UNDERSTATES drawdown and ruin risk for clustered sequences.
- STRESS SCENARIOS in R units: extra spread cost, entry slippage, entry
  delay (winners capture less), and volatility expansion (losers exceed
  their intended 1R, winners fall short). Presets are documented starting
  points — recalibrate to your broker's fills before believing them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_SIMULATIONS = 2000
DEFAULT_BLOCK_SIMULATIONS = 10_000      # master prompt: 10k default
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


def _longest_loss_streak(sample: np.ndarray) -> int:
    """Longest run of non-winning trades (vectorised: 10k sims × n trades)."""
    padded = np.concatenate(([False], sample <= 0, [False])).astype(np.int8)
    changes = np.diff(padded)
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return int((ends - starts).max()) if len(starts) else 0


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


# ── Phase 4: stress scenarios in R units ──────────────────────────

@dataclass(frozen=True)
class StressScenario:
    """Deterministic execution-cost stress applied to every resampled trade.

    All quantities are in R units and applied in this order:
    flat costs (spread + slippage) first, then the delay haircut on winners,
    then the volatility asymmetry (losers worsen by `vol_adverse`, winners
    shrink by `vol_adverse`/2). Defaults are documented starting points for
    a typical XAUUSD broker — recalibrate from real fills.
    """
    name: str
    extra_spread_r: float = 0.0    # widened spread cost on every trade
    slippage_r: float = 0.0        # adverse entry fill on every trade
    delay_winner_r: float = 0.0    # entry delay: winners capture less
    vol_adverse: float = 0.0       # vol expansion: losers ×(1+v), winners ×(1-v/2)
    note: str = ""


STRESS_PRESETS: dict[str, StressScenario] = {
    "base": StressScenario("base"),
    "spread_widened": StressScenario(
        "spread_widened", extra_spread_r=0.05,
        note="spread roughly doubles in thin liquidity"),
    "slippage_1_point": StressScenario(
        "slippage_1_point", slippage_r=0.03, note="adverse fill ~1 point on gold"),
    "entry_delay_1_bar": StressScenario(
        "entry_delay_1_bar", delay_winner_r=0.10,
        note="one M15 bar late: winners give up part of the move"),
    "vol_expansion_30pct": StressScenario(
        "vol_expansion_30pct", vol_adverse=0.30,
        note="stops slip 30% beyond intended; targets reached early"),
    "combined_worst": StressScenario(
        "combined_worst", extra_spread_r=0.05, slippage_r=0.03,
        delay_winner_r=0.10, vol_adverse=0.30,
        note="all adverse frictions together"),
}


def apply_stress(r_values: np.ndarray, scenario: StressScenario) -> np.ndarray:
    """Apply a stress scenario to an R sequence (pure function)."""
    out = np.asarray(r_values, dtype=float).copy()
    out = out - scenario.extra_spread_r - scenario.slippage_r
    winners = out > 0
    out[winners] -= scenario.delay_winner_r
    if scenario.vol_adverse:
        out[winners] *= (1.0 - scenario.vol_adverse / 2.0)
        out[~winners] *= (1.0 + scenario.vol_adverse)
    return out


# ── Phase 4: circular block bootstrap ─────────────────────────────────

def _block_sample(rng: np.random.Generator, r_values: np.ndarray,
                  block_length: int) -> np.ndarray:
    """Circular block bootstrap: whole consecutive runs, wrapped around."""
    n = len(r_values)
    out = np.empty(n, dtype=float)
    filled = 0
    while filled < n:
        start = rng.integers(0, n)
        take = min(block_length, n - filled)
        idx = (start + np.arange(take)) % n
        out[filled:filled + take] = r_values[idx]
        filled += take
    return out


def block_bootstrap(trades: pd.DataFrame, *,
                    simulations: int = DEFAULT_BLOCK_SIMULATIONS,
                    block_length: int | None = None, seed: int = 11,
                    stress: str | StressScenario | None = None,
                    ruin_dd_r: float = RISK_OF_RUIN_DD_R) -> MonteCarloResult:
    """Block-bootstrap the R sequence under an optional stress scenario.

    Blocks of consecutive trades (default ceil(sqrt(n))) keep the clustered
    win/loss structure regimes produce; the iid bootstrap understates
    drawdown for such sequences. Reproducible from (seed, block_length).
    """
    if simulations < 100:
        raise ValueError("at least 100 simulations are required for stable percentiles")
    realized = trades[trades.r.notna()] if "r" in trades.columns else trades
    r_values = realized.r.to_numpy(dtype=float) if len(realized) else np.array([])
    if len(r_values) < 10:
        return MonteCarloResult(simulations=simulations, seed=seed, net_r_p05=0.0,
                                net_r_p50=0.0, net_r_p95=0.0, max_dd_r_p50=0.0,
                                max_dd_r_p95=0.0, risk_of_ruin=0.0,
                                worst_losing_streak=0, randomized_costs=False,
                                insufficient_data=True)

    if isinstance(stress, str):
        if stress not in STRESS_PRESETS:
            raise ValueError(f"unknown stress preset {stress!r}; "
                             f"choose from {sorted(STRESS_PRESETS)}")
        stress = STRESS_PRESETS[stress]
    if block_length is None:
        block_length = max(2, int(np.ceil(np.sqrt(len(r_values)))))
    block_length = max(1, min(int(block_length), len(r_values)))

    rng = np.random.default_rng(seed)
    nets, drawdowns, streaks = [], [], []
    ruins = 0
    for _ in range(simulations):
        sample = _block_sample(rng, r_values, block_length)
        if stress is not None:
            sample = apply_stress(sample, stress)
        path = _equity_path(sample)
        nets.append(float(path[-1]))
        drawdowns.append(_max_drawdown(path))
        streaks.append(_longest_loss_streak(sample))
        if drawdowns[-1] >= ruin_dd_r:
            ruins += 1

    net, dd = np.array(nets), np.array(drawdowns)
    return MonteCarloResult(
        simulations=simulations, seed=seed,
        net_r_p05=round(float(np.percentile(net, 5)), 2),
        net_r_p50=round(float(np.percentile(net, 50)), 2),
        net_r_p95=round(float(np.percentile(net, 95)), 2),
        max_dd_r_p50=round(float(np.percentile(dd, 50)), 2),
        max_dd_r_p95=round(float(np.percentile(dd, 95)), 2),
        risk_of_ruin=round(ruins / simulations, 4),
        worst_losing_streak=int(max(streaks)),
        randomized_costs=stress is not None,
    )


def stress_table(trades: pd.DataFrame, *, simulations: int = 2000,
                 seed: int = 11) -> dict:
    """One compact result per preset scenario, same seed across rows so the
    columns are directly comparable (base row = the unstressed reference)."""
    return {name: block_bootstrap(trades, simulations=simulations, seed=seed,
                                  stress=name).__dict__
            for name in STRESS_PRESETS}
