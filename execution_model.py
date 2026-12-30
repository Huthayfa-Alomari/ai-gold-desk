"""Realistic backtest execution model (§10, Phase 7 groundwork).

Configurable, scenario-based execution simulation with an explicit
provenance label for every parameter — measured, broker_spec, simulated
or stress — because mixing a measured slippage with an invented
commission in one number is how backtests lie.

- SCENARIOS: conservative / baseline / optimistic presets over the same
  knobs (variable spread, slippage, commission, entry delay in bars,
  entry-price drift, requote and rejection probabilities, stop-level
  floor). The baseline matches the historical run_backtest constants.
- validate(): probabilities in [0,1], costs non-negative, every parameter
  carries a provenance label — invalid models raise, never run silently.
- apply_to_trade(): deterministic (seeded) adjustment of one backtest
  trade — entry drift + delay on the entry side, slippage on both sides,
  requotes turn into worse fills, rejections drop the trade (reported).
- from_demo_records(): estimates the measured slippage distribution from
  REAL demo execution records (requested vs filled price columns). It
  never invents numbers: missing/invalid records raise.

This module never touches the live execution path — it is research only.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

PROVENANCE = ("measured", "broker_spec", "simulated", "stress")


@dataclass(frozen=True)
class CostSpec:
    value: float
    source: str                     # one of PROVENANCE

    def __post_init__(self):
        if self.source not in PROVENANCE:
            raise ValueError(f"cost provenance must be one of {PROVENANCE}")
        if not (math.isfinite(self.value) and self.value >= 0):
            raise ValueError("cost values must be finite and non-negative")


@dataclass(frozen=True)
class ExecutionModel:
    spread: CostSpec
    slippage: CostSpec
    commission: CostSpec
    swap_per_day: CostSpec = CostSpec(0.0, "simulated")
    delay_bars: int = 0                     # entry delayed by N bars
    entry_drift: CostSpec = CostSpec(0.0, "simulated")   # adverse price units
    requote_probability: float = 0.0        # worse fill, extra slippage
    rejection_probability: float = 0.0      # trade not filled at all
    stop_level_floor: CostSpec = CostSpec(0.0, "broker_spec")
    name: str = "custom"

    def __post_init__(self):
        for prob in (self.requote_probability, self.rejection_probability):
            if not (0.0 <= prob <= 1.0):
                raise ValueError("probabilities must be within [0, 1]")
        if self.delay_bars < 0:
            raise ValueError("delay_bars must be >= 0")

    def provenance(self) -> dict[str, str]:
        return {"spread": self.spread.source, "slippage": self.slippage.source,
                "commission": self.commission.source,
                "swap_per_day": self.swap_per_day.source,
                "entry_drift": self.entry_drift.source,
                "stop_level_floor": self.stop_level_floor.source}


# Baseline reproduces the historical run_backtest constants exactly.
SCENARIOS: dict[str, ExecutionModel] = {
    "baseline": ExecutionModel(
        spread=CostSpec(0.30, "broker_spec"),      # median M15 spread (run_backtest)
        slippage=CostSpec(0.05, "simulated"),
        commission=CostSpec(0.07, "simulated"),
        name="baseline"),
    "conservative": ExecutionModel(
        spread=CostSpec(0.45, "stress"),           # widened spread
        slippage=CostSpec(0.15, "stress"),         # 3x slippage
        commission=CostSpec(0.10, "stress"),
        entry_drift=CostSpec(0.10, "stress"),
        requote_probability=0.05,
        rejection_probability=0.05,
        stop_level_floor=CostSpec(0.50, "broker_spec"),
        name="conservative"),
    "optimistic": ExecutionModel(
        spread=CostSpec(0.20, "broker_spec"),
        slippage=CostSpec(0.02, "simulated"),
        commission=CostSpec(0.05, "simulated"),
        name="optimistic"),
}


@dataclass
class SimulatedTrade:
    side: str                      # BUY / SELL
    entry: float
    stop: float
    target: float
    filled: bool = True
    events: list[str] = field(default_factory=list)


def apply_to_trade(trade: SimulatedTrade, model: ExecutionModel,
                   rng: random.Random | None = None) -> SimulatedTrade:
    """Apply the execution model to one planned trade (deterministic under
    a seeded rng). Direction-aware: costs always move against the position."""
    rng = rng or random.Random()
    direction = 1 if trade.side == "BUY" else -1
    if rng.random() < model.rejection_probability:
        trade.filled = False
        trade.events.append("rejected")
        return trade
    # Adverse entry drift + slippage; delay is handled by the caller (the
    # engine shifts the entry bar), recorded here for audit.
    trade.entry += direction * (model.entry_drift.value + model.slippage.value)
    if model.delay_bars:
        trade.events.append(f"delayed_{model.delay_bars}_bars")
    if rng.random() < model.requote_probability:
        trade.entry += direction * model.slippage.value   # worse fill on requote
        trade.events.append("requoted")
    # A stop-level floor pushes stops that are too close to the entry.
    risk = abs(trade.entry - trade.stop)
    if risk < model.stop_level_floor.value:
        trade.stop = trade.entry - direction * model.stop_level_floor.value
        trade.events.append("stop_level_adjusted")
    if not trade.filled:
        return trade
    if (trade.entry - trade.stop) * direction <= 0 or \
            (trade.target - trade.entry) * direction <= 0:
        trade.filled = False
        trade.events.append("invalid_geometry_after_costs")
    return trade


def r_adjustment(entry: float, exit_price: float, stop: float, side: str,
                 model: ExecutionModel) -> float:
    """R contribution of the model's exit-side costs for a closed trade."""
    direction = 1 if side == "BUY" else -1
    risk = abs(entry - stop)
    if risk <= 0:
        return 0.0
    exit_cost = model.slippage.value + model.commission.value
    return -direction * exit_cost / risk if direction else 0.0


def from_demo_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate the measured slippage distribution from REAL demo records.

    Each record needs requested_price and filled_price (and side for sign
    awareness). Never invents: invalid or empty input raises.
    """
    if not records:
        raise ValueError("no demo execution records supplied; refusing to "
                         "estimate slippage from nothing")
    slips = []
    for record in records:
        requested = record.get("requested_price")
        filled = record.get("filled_price")
        side = str(record.get("side", "")).upper()
        if requested is None or filled is None:
            raise ValueError("demo record missing requested/filled price")
        if side not in {"BUY", "SELL"}:
            raise ValueError(f"demo record has unknown side {record.get('side')!r}")
        direction = 1 if side == "BUY" else -1
        slips.append(max(0.0, (filled - requested) * direction))   # adverse only
    slips.sort()
    n = len(slips)

    def quantile(q: float) -> float:
        index = min(n - 1, max(0, int(round(q * (n - 1)))))
        return slips[index]

    return {"sample": n, "median": round(quantile(0.5), 4),
            "p90": round(quantile(0.9), 4), "max": round(slips[-1], 4),
            "mean": round(sum(slips) / n, 4),
            "source": "measured"}


def measured_model(demo_records: list[dict[str, Any]],
                   spread: float = 0.30, commission: float = 0.07) -> ExecutionModel:
    """Build an execution model whose slippage is MEASURED from demo records
    (median, not mean: adverse-tail robustness) with clearly labelled
    broker-spec spread/commission assumptions."""
    measured = from_demo_records(demo_records)
    return ExecutionModel(
        spread=CostSpec(spread, "broker_spec"),
        slippage=CostSpec(measured["median"], "measured"),
        commission=CostSpec(commission, "simulated"),
        name="measured")
