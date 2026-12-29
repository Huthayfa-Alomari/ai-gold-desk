"""Broker timestamp normalization layer (quant-upgrade Phase 1).

MT5 brokers stamp ticks and candles under one of two conventions:

- ``UTC_EPOCH``: stamps are true UTC epoch seconds.
- ``SERVER_WALL_CLOCK``: stamps are the broker server's local wall clock
  rendered as epoch seconds. MetaQuotes-Demo and most EET-style gold brokers
  (UTC+2 winter / UTC+3 summer, EU DST) use this convention. A wall-clock
  stamp compared directly against ``time.time()`` looks ~2h in the FUTURE,
  which is exactly the live-feed failure observed on the user's MetaQuotes
  Demo connection (raw tick age ≈ -7200s; +0.16s after offset correction).

Design rules (master development prompt §3):

1. The convention is DETECTED, never assumed: the freshest observable stamp
   (the live tick) must be a few seconds old, which discriminates between
   the candidate offsets 0 / base / base+3600. Ambiguous or unmatched stamps
   fail closed with full diagnostics ("do not blindly subtract two hours").
2. An explicit ``timestamp_mode`` setting overrides detection but still
   validates freshness (backward compatible default: ``auto``).
3. All freshness, future-time and weekend checks operate on canonical UTC.
   Intraday grid alignment is checked on the RAW server grid (broker clocks
   are whole-minute offsets, so the grid is convention-independent).
4. DST is applied ONLY through the explicit ``server_observes_dst`` flag and
   the EU rule (last Sunday of March 01:00 UTC -> last Sunday of October
   01:00 UTC), evaluated per stamp. XAUUSD never trades during the repeated
   EU fall-back hour (it falls on the weekend closure), so value-based
   per-stamp resolution is exact for this market.
5. D1/W1 keep broker-local calendar semantics: server dates are derived from
   canonical UTC plus the (DST-aware) server offset inside the engine.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from enum import Enum

logger = logging.getLogger(__name__)

UTC = timezone.utc
DST_SHIFT_SECONDS = 3600
DEFAULT_TOLERANCE_SECONDS = 120


class StampMode(str, Enum):
    UTC_EPOCH = "utc_epoch"
    SERVER_WALL_CLOCK = "server_wall_clock"


class TimestampAmbiguity(RuntimeError):
    """Stamp matches no known convention, or several — fail closed."""


def _last_sunday_utc(year: int, month: int) -> datetime:
    """00:00 UTC of the last Sunday of the month."""
    if month == 12:
        following = datetime(year + 1, 1, 1, tzinfo=UTC)
    else:
        following = datetime(year, month + 1, 1, tzinfo=UTC)
    day = following - timedelta(days=1)
    while day.weekday() != 6:          # Monday=0 .. Sunday=6
        day -= timedelta(days=1)
    return day


def eu_dst_active(utc_seconds: float) -> bool:
    """EU daylight-saving state of a UTC instant.

    EU transitions happen at 01:00 UTC: DST starts the last Sunday of March
    and ends the last Sunday of October. EET-style MT5 brokers that follow
    EU DST are at base+3600 during this window.
    """
    moment = datetime.fromtimestamp(float(utc_seconds), tz=UTC)
    year = moment.year
    start = _last_sunday_utc(year, 3).replace(hour=1)
    end = _last_sunday_utc(year, 10).replace(hour=1)
    return start <= moment < end


class BrokerClock:
    """Normalizes broker timestamps into canonical UTC.

    ``base_offset_hours`` mirrors ``settings.server_utc_offset_hours``;
    ``server_observes_dst`` mirrors ``settings.server_observes_dst``;
    ``mode`` mirrors ``settings.timestamp_mode`` (``auto`` detects, the
    explicit values force one interpretation and are still freshness-checked
    by the caller).
    """

    def __init__(self, base_offset_hours: float, server_observes_dst: bool = False,
                 mode: str = "auto", tolerance_seconds: int = DEFAULT_TOLERANCE_SECONDS):
        if mode not in {"auto", "utc_epoch", "server_wall_clock"}:
            raise ValueError(
                f"timestamp_mode must be auto|utc_epoch|server_wall_clock, got {mode!r}")
        self.base = round(float(base_offset_hours) * 3600)
        self.dst = bool(server_observes_dst)
        self.mode = mode
        self.tol = int(tolerance_seconds)

    # ── candidates & detection ─────────────────────────────────────────
    def tick_candidates(self) -> list[tuple[StampMode, int]]:
        """(mode, offset) pairs a live tick could be stamped under."""
        candidates = [(StampMode.UTC_EPOCH, 0)]
        if self.base != 0:
            candidates.append((StampMode.SERVER_WALL_CLOCK, self.base))
        if self.dst:
            candidates.append((StampMode.SERVER_WALL_CLOCK, self.base + DST_SHIFT_SECONDS))
        return candidates

    @staticmethod
    def _age(stamp: float, offset: int, now: float) -> float:
        """Age of a stamp interpreted with `offset` (wall clock = stamp-offset)."""
        return now - (float(stamp) - offset)

    def detect_tick(self, stamp: float, now: float, max_age: float) -> tuple[StampMode, int]:
        """Identify the convention from a live tick.

        The tick of a healthy feed is a few seconds old under exactly one
        candidate offset. Zero matches (wrong offset / system clock / stale
        feed) and multiple matches (absurd max_age) both fail closed.
        """
        if self.mode == "utc_epoch":
            return StampMode.UTC_EPOCH, 0
        if self.mode == "server_wall_clock":
            return StampMode.SERVER_WALL_CLOCK, self.effective_wall_offset(now)
        matches = [
            (mode, offset) for mode, offset in self.tick_candidates()
            if -self.tol <= self._age(stamp, offset, now) <= max_age + self.tol
        ]
        detail = "; ".join(
            f"{mode.value}(offset {offset:+d}s, age {self._age(stamp, offset, now):+.1f}s)"
            for mode, offset in self.tick_candidates())
        if len(matches) == 1:
            return matches[0]
        raw_age = now - float(stamp)
        if not matches:
            raise TimestampAmbiguity(
                f"tick stamp matches no supported convention (raw age {raw_age:+.1f}s "
                f"vs system clock; candidates: {detail}). Check server_utc_offset_hours, "
                f"server_observes_dst and the operating-system clock."
            )
        raise TimestampAmbiguity(
            f"tick stamp matches several conventions (raw age {raw_age:+.1f}s; "
            f"candidates: {detail}); refusing to guess."
        )

    # ── normalization ──────────────────────────────────────────────────
    def effective_wall_offset(self, utc_seconds: float) -> int:
        """Server-wall offset in force at a UTC instant (EU summer adds 3600)."""
        if self.dst and eu_dst_active(utc_seconds):
            return self.base + DST_SHIFT_SECONDS
        return self.base

    def normalize_tick(self, stamp: float, mode: StampMode, now: float) -> float:
        """Canonical UTC seconds of a (fresh) tick stamp."""
        if mode is StampMode.UTC_EPOCH:
            return float(stamp)
        return float(stamp) - self.effective_wall_offset(now)

    def normalize_stamp(self, stamp: float, mode: StampMode) -> float:
        """Canonical UTC seconds of one series (candle) stamp.

        Wall-clock DST state is derived from the stamp VALUE: a stamp is
        summer-time when the summer interpretation of that instant falls in
        the EU DST window. Outside the two transition instants per year this
        is exact; XAUUSD is closed (weekend) during both EU transition hours,
        so the repeated fall-back hour never appears in this market's data.
        """
        if mode is StampMode.UTC_EPOCH:
            return float(stamp)
        summer = self.dst and eu_dst_active(float(stamp) - self.base - DST_SHIFT_SECONDS)
        return float(stamp) - self.base - (DST_SHIFT_SECONDS if summer else 0)

    def normalize_series(self, stamps, mode: StampMode) -> list[int]:
        """Normalize an iterable of raw stamps to whole-second canonical UTC."""
        return [int(round(self.normalize_stamp(float(t), mode))) for t in stamps]
