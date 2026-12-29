"""New York session and day engine (§12.E).

Uses the project's DST-correct IANA timezone layer (timezones.py), NOT the
MQL5 fixed-offset assumptions — per the master prompt the Python port must
rely on the verified broker-time normalization + tz database. All frame
stamps are canonical UTC (Phase 1).
"""
from __future__ import annotations

from datetime import datetime, timezone

from timezones import ny_time


def _ny(bar_utc: int) -> datetime:
    return ny_time(datetime.fromtimestamp(int(bar_utc), tz=timezone.utc))


def ny_day_key(bar_utc: int, anchor_hour: int = 0) -> str:
    """Stable NY trading-day key (anchor-shifted, DST-safe).

    A bar whose NY local time is before the anchor hour belongs to the
    previous NY trading day (the EA's InpAnchorH semantics, default 0).
    """
    from datetime import timedelta
    local = _ny(bar_utc)
    if anchor_hour and local.hour < anchor_hour:
        local -= timedelta(days=1)
    return local.strftime("%Y-%m-%d")


def in_window(bar_utc: int, windows: tuple[tuple[int, int], ...]) -> str | None:
    """Silver Bullet window label containing the bar, or None.

    Window hours are New York local; US DST transitions occur at 01:00-03:00
    and never inside the 03/10/14 windows, so local-hour checks are safe.
    """
    hour = _ny(bar_utc).hour
    for start, end in windows:
        if start <= hour < end:
            return f"{start:02d}:00-{end:02d}:00"
    return None


def in_session(bar_utc: int, session: tuple[int, int]) -> bool:
    """Inside a NY-local session window (handles midnight crossing)."""
    start, end = session
    end = end % 24
    hour = _ny(bar_utc).hour
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end          # crosses midnight
