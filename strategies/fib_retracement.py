"""Fibonacci retracement strategy (spec 8B).

D1/H4 directional zones, M15 retracement setups, trend-aligned entries with a
bounce confirmation, stop at the 0.99 invalidation level, targets at the
-0.33 / -0.66 / -0.99 extensions, optional fixed lot and zone alerts.
"""
from __future__ import annotations

from fib import find_setup, last_break
from strategies.base import FibRetracementConfig, StrategyContext, StrategySignal


class FibRetracementStrategy:
    name = "fib_retracement"

    def __init__(self, config: FibRetracementConfig | None = None):
        self.cfg = config or FibRetracementConfig()

    def evaluate(self, ctx: StrategyContext, frames: dict) -> StrategySignal | None:
        m15, h4, d1 = frames.get("M15"), frames.get("H4"), frames.get("D1")
        if m15 is None or h4 is None:
            return None
        setup = find_setup(m15, h4, allow_touched=True)
        if setup is None:
            return None

        if self.cfg.require_d1_alignment and d1 is not None:
            d1_break = last_break(d1)
            if d1_break is not None and d1_break.side != setup.side:
                return None  # against the daily structure: no trade

        buy = setup.side == "BUY"
        first_entry, deep_entry = setup.entries[0], setup.entries[1]
        close = float(m15.close.iloc[-1])
        recent_lows = float(m15.low.tail(12).min())
        recent_highs = float(m15.high.tail(12).max())

        if buy:
            in_zone = deep_entry <= close <= first_entry
            visited = recent_lows <= first_entry
            invalidated = recent_lows <= float(setup.stop)
            bounced = (float(m15.close.iloc[-1]) > float(m15.open.iloc[-1])
                       and close >= first_entry and visited)
        else:
            in_zone = first_entry <= close <= deep_entry
            visited = recent_highs >= first_entry
            invalidated = recent_highs >= float(setup.stop)
            bounced = (float(m15.close.iloc[-1]) < float(m15.open.iloc[-1])
                       and close <= first_entry and visited)

        if invalidated:
            return None  # structure broken through the 0.99 invalidation level

        levels = (round(float(setup.targets[i]), 3) for i in range(3))
        take_profits = tuple(levels)

        if bounced and not self.cfg.zone_alert_only:
            evidence = (
                f"{setup.kind} {setup.side} on M15 aligned with H4"
                + ("" if d1 is None else " and D1"),
                f"retracement zone [{deep_entry:.2f}, {first_entry:.2f}], close {close:.2f}",
                "bounce candle closed back beyond the first entry level",
                f"stop at 0.99 invalidation {float(setup.stop):.2f}",
            )
            return StrategySignal(
                strategy=self.name,
                side=setup.side,
                entry_type="LIMIT",
                entry=round(float(first_entry), 3),
                stop_loss=round(float(setup.stop), 3),
                take_profits=take_profits,
                reason="Fibonacci retracement with bounce confirmation",
                evidence=evidence,
                fixed_lot=self.cfg.fixed_lot,
            )

        if in_zone:
            return StrategySignal(
                strategy=self.name,
                side=setup.side,
                entry_type="LIMIT",
                entry=round(float(first_entry), 3),
                stop_loss=round(float(setup.stop), 3),
                take_profits=take_profits,
                reason="ZONE ALERT: price inside retracement zone, awaiting confirmation",
                evidence=(f"zone [{deep_entry:.2f}, {first_entry:.2f}]",
                          f"close {close:.2f}", "no confirmation candle yet"),
                zone_alert=True,
                fixed_lot=self.cfg.fixed_lot,
            )
        return None
