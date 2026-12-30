"""Timezone and session engine for AI Gold Desk.

Explicitly distinguishes four clocks:
- UTC: all persistence, contracts and inter-agent communication.
- Broker server time: a FIXED configurable UTC offset (settings.server_utc_offset_hours).
  RAW MT5 timestamps (server wall-clock OR true UTC, broker-dependent) are
  normalized to canonical UTC exactly once by broker_time.BrokerClock inside
  MarketData.candles(); everything downstream sees canonical UTC. The helpers
  below convert genuine UTC INSTANTS to/from the broker-local calendar (used
  by the risk engine's broker-day limits) — they must never be applied to
  already-normalized candle timestamps.
- New York time: IANA tz database (zoneinfo/tzdata), DST-correct. Session logic
  MUST use this, never fixed UTC offsets.
- Local Jordan time (Asia/Amman): operator-facing display only.

Silver Bullet windows (spec): 03:00-04:00, 10:00-11:00, 14:00-15:00 New York time.
Trading sessions below are defined in New York local hours; "end <= start" means
the window crosses midnight. Conversion uses ZoneInfo, so spring-forward and
fall-back transitions are handled by the tz database, not by arithmetic offsets.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

UTC = timezone.utc
NEW_YORK = ZoneInfo("America/New_York")
AMMAN = ZoneInfo("Asia/Amman")

# (label, start hour, end hour) in New York local time.
SILVER_BULLET_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("03:00-04:00", 3, 4),
    ("10:00-11:00", 10, 11),
    ("14:00-15:00", 14, 15),
)

# Core sessions in New York local hours. end <= start crosses midnight.
SESSIONS: dict[str, tuple[int, int]] = {
    "asia": (19, 24),      # 19:00 -> 00:00 NY (Asian range)
    "london": (2, 5),      # 02:00 -> 05:00 NY (London kill zone)
    "newyork_am": (7, 11),
    "newyork_pm": (11, 17),
}

# Gold market approximately closes Fri 17:00 NY and reopens Sun 18:00 NY.
MARKET_CLOSE_NY_HOUR = 17
MARKET_OPEN_NY_HOUR = 18


def require_timezone_aware(value: datetime, label: str = "datetime") -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return value


def to_utc(value: datetime) -> datetime:
    return require_timezone_aware(value).astimezone(UTC)


def ny_time(value: datetime) -> datetime:
    return to_utc(value).astimezone(NEW_YORK)


def amman_time(value: datetime) -> datetime:
    return to_utc(value).astimezone(AMMAN)


def server_time(value: datetime, utc_offset_hours: float) -> datetime:
    """Broker server wall clock from a UTC instant (fixed offset, no DST tracking)."""
    return to_utc(value) + timedelta(hours=utc_offset_hours)


def ny_day_key(value: datetime) -> str:
    return ny_time(value).strftime("%Y-%m-%d")


def broker_day_key(value: datetime, utc_offset_hours: float) -> str:
    return server_time(value, utc_offset_hours).strftime("%Y-%m-%d")


def ny_midnight_utc(day: date | datetime) -> datetime:
    """UTC instant of 00:00 New York on the given NY calendar day."""
    if isinstance(day, datetime):
        day = ny_time(day).date()
    return datetime(day.year, day.month, day.day, tzinfo=NEW_YORK).astimezone(UTC)


def broker_day_start_utc(value: datetime, utc_offset_hours: float) -> datetime:
    """UTC instant of the most recent broker-server midnight."""
    wall = server_time(value, utc_offset_hours).replace(tzinfo=None)
    wall = wall.replace(hour=0, minute=0, second=0, microsecond=0)
    return datetime(wall.year, wall.month, wall.day, tzinfo=UTC) - timedelta(hours=utc_offset_hours)


def session_bounds_utc(day: date, start_hour: int, end_hour: int) -> tuple[datetime, datetime]:
    """UTC bounds of a New-York-local window on a given NY calendar day.

    For the spring-forward day, a nonexistent start hour (e.g. 02:00 when clocks
    jump 02:00->03:00) resolves to the first existing local instant, so the UTC
    span is shortened by the skipped hour. For the fall-back day the span grows
    by the repeated hour. This is deliberate tz-database behaviour, not a bug.
    """
    if start_hour < 0 or end_hour < 0 or start_hour > 24 or end_hour > 24:
        raise ValueError("session hours must be within 0..24")
    end_hour = end_hour % 24  # 24 -> 00:00 next day
    end_day = day + timedelta(days=1) if end_hour <= start_hour else day
    start = datetime(day.year, day.month, day.day, start_hour, tzinfo=NEW_YORK).astimezone(UTC)
    end = datetime(end_day.year, end_day.month, end_day.day, end_hour, tzinfo=NEW_YORK).astimezone(UTC)
    if end <= start:
        raise ValueError("session window is not a positive duration")
    return start, end


def session_bounds_utc_for(day: date, session: str) -> tuple[datetime, datetime]:
    if session not in SESSIONS:
        raise ValueError(f"unknown session: {session}")
    start_hour, end_hour = SESSIONS[session]
    return session_bounds_utc(day, start_hour, end_hour)


def in_session(value: datetime, session: str) -> bool:
    """True when the UTC instant falls inside the named New-York-local session.

    Midnight-crossing sessions (end <= start) are checked against both the
    current and the previous NY calendar day.
    """
    if session not in SESSIONS:
        raise ValueError(f"unknown session: {session}")
    start_hour, end_hour = SESSIONS[session]
    crosses_midnight = (end_hour % 24) <= start_hour
    day = ny_time(value).date()
    anchors = (day - timedelta(days=1), day) if crosses_midnight else (day,)
    instant = to_utc(value)
    for anchor in anchors:
        start, end = session_bounds_utc(anchor, start_hour, end_hour)
        if start <= instant < end:
            return True
    return False


def silver_bullet_window(value: datetime) -> str | None:
    """Silver Bullet window label containing the instant, or None.

    The check uses the New York local hour, which is safe across DST because
    US transitions occur at 01:00-03:00, never inside 03/10/14 hour windows.
    """
    local = ny_time(value)
    for label, start_hour, end_hour in SILVER_BULLET_WINDOWS:
        if start_hour <= local.hour < end_hour:
            return label
    return None


def market_closed(ts: float) -> bool:
    """Rough weekend-closure test for a UTC epoch second: gold trades Sun 18:00 NY
    to Fri 17:00 NY. Used to relax candle freshness limits and gap rules on
    weekends; it is a data-quality heuristic, not a trading-hours oracle."""
    local = ny_time(datetime.fromtimestamp(ts, tz=UTC))
    weekday = local.weekday()  # Monday=0 .. Sunday=6
    if weekday in (5, 6):  # Saturday always closed; Sunday opens 18:00 NY
        return weekday == 5 or local.hour < MARKET_OPEN_NY_HOUR
    if weekday == 4 and local.hour >= MARKET_CLOSE_NY_HOUR:  # Friday after close
        return True
    return False
