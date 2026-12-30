"""Inverse FVG zones (§12.C): filled FVG -> IFVG on confirmed CHoCH.

A zone serves the CHoCH direction. Reclaim = wick into the zone with the
close holding the zone side (a clear reclaim, not a mere touch). Zones
die on acceptance beyond the opposite edge or on age.
"""
from __future__ import annotations

from .fvg import TF_SECONDS
from .models import IfvgZone, MgdConfig


class IfvgEngine:
    def __init__(self, config: MgdConfig,
                 tf_seconds: tuple[int, int, int] = TF_SECONDS):
        self.cfg = config
        self.tf_seconds = tuple(tf_seconds)
        self.zones: list[IfvgZone] = [IfvgZone(0, 0, 0.0, 0.0, 0) for _ in range(3)]

    def on_choch(self, engine: int, direction: int, all_records, now_utc: int) -> IfvgZone | None:
        """CHoCH confirmed: the newest FILLED opposite FVG becomes an IFVG.

        Mirrors the EA's FindFilledIdx: newest FF record of this engine in
        the OPPOSITE direction of the CHoCH.
        """
        from .models import FvgState
        for record in reversed(list(all_records)):
            if (record.engine == engine and record.direction == -direction
                    and record.state is FvgState.FF):
                zone = IfvgZone(engine, direction, record.top, record.bottom, now_utc)
                self.zones[engine] = zone
                return zone
        return None

    def update(self, now_utc: int, high: float, low: float, close: float) -> None:
        """Per-confirmed-M1-bar zone lifecycle (expiry/invalidation/reclaim)."""
        for engine, zone in enumerate(self.zones):
            if zone.direction == 0:
                continue
            expiry = zone.t0 + self.cfg.ifvg_max_age_bars * self.tf_seconds[engine]
            if expiry < now_utc:
                self.zones[engine] = IfvgZone(engine, 0, 0.0, 0.0, 0)
                continue
            invalid = (close < zone.bottom) if zone.direction == 1 else (close > zone.top)
            if invalid:
                self.zones[engine] = IfvgZone(engine, 0, 0.0, 0.0, 0)
                continue
            reclaimed = (
                (low <= zone.top and close >= zone.bottom) if zone.direction == 1
                else (high >= zone.bottom and close <= zone.top))
            if reclaimed:
                zone.reclaimed = True

    def serving(self, direction: int, not_before: int) -> tuple[IfvgZone | None, bool]:
        """Zone serving `direction` created at/after `not_before`, plus its
        reclaim flag (EA: brkDir==sweepDir && brkTime>=sweepT0)."""
        for zone in self.zones:
            if zone.direction == direction and zone.t0 >= not_before:
                return zone, zone.reclaimed
        return None, False
