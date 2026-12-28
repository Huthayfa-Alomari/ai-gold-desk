"""DST and timezone regression tests (spec section 18).

All assertions are computed against the IANA tz database via ZoneInfo, so they
remain valid regardless of the machine's local timezone.
"""
from datetime import date, datetime, timedelta, timezone

import pytest

from timezones import (
    AMMAN,
    NEW_YORK,
    UTC,
    broker_day_key,
    broker_day_start_utc,
    in_session,
    market_closed,
    ny_day_key,
    ny_midnight_utc,
    ny_time,
    server_time,
    session_bounds_utc,
    silver_bullet_window,
    to_utc,
)

UTC = timezone.utc
# 2026 US DST transitions: spring forward 2026-03-08 02:00->03:00,
# fall back 2026-11-01 02:00->01:00.
SPRING = date(2026, 3, 8)
AUTUMN = date(2026, 11, 1)


def test_spring_forward_shortens_london_session_by_one_hour():
    # London 02:00-05:00 NY on the spring-forward day: 02:00 is nonexistent,
    # so the UTC span covers two absolute hours instead of three.
    start, end = session_bounds_utc(SPRING, 2, 5)
    assert (end - start) == timedelta(hours=2)
    assert start.astimezone(NEW_YORK).hour == 3  # first existing local hour
    # A normal Sunday keeps three hours.
    control_start, control_end = session_bounds_utc(date(2026, 3, 15), 2, 5)
    assert (control_end - control_start) == timedelta(hours=3)


def test_fall_back_extends_windows_covering_the_repeated_hour():
    # London 02:00-05:00 starts after the repeated 01:00-02:00 hour, so it stays 3h.
    start, end = session_bounds_utc(AUTUMN, 2, 5)
    assert (end - start) == timedelta(hours=3)
    # A window that covers the repeated hour grows from 5 nominal to 6 absolute hours.
    start, end = session_bounds_utc(AUTUMN, 0, 5)
    assert (end - start) == timedelta(hours=6)
    assert start.astimezone(NEW_YORK).hour == 0


def test_silver_bullet_windows_use_new_york_clock_across_dst():
    # 03:00-04:00 window exists on both transition days.
    spring_am = datetime(2026, 3, 8, 7, 30, tzinfo=UTC)      # 03:30 EDT
    autumn_am = datetime(2026, 11, 1, 8, 30, tzinfo=UTC)    # 03:30 EST
    assert silver_bullet_window(spring_am) == "03:00-04:00"
    assert silver_bullet_window(autumn_am) == "03:00-04:00"
    # 14:00-15:00 window in UTC on a summer vs winter day (EDT vs EST offsets).
    assert silver_bullet_window(datetime(2026, 7, 20, 18, 30, tzinfo=UTC)) == "14:00-15:00"
    assert silver_bullet_window(datetime(2026, 1, 20, 19, 30, tzinfo=UTC)) == "14:00-15:00"
    assert silver_bullet_window(datetime(2026, 7, 20, 2, 30, tzinfo=UTC)) is None


def test_new_york_offsets_flip_with_dst_not_fixed():
    july = datetime(2026, 7, 1, 16, 0, tzinfo=UTC)   # 12:00 EDT
    january = datetime(2026, 1, 1, 17, 0, tzinfo=UTC)  # 12:00 EST
    assert ny_time(july).utcoffset() == timedelta(hours=-4)
    assert ny_time(january).utcoffset() == timedelta(hours=-5)


def test_asia_session_bounded_by_new_york_midnight():
    # Asia is 19:00->00:00 NY: evening and 23:59 are inside; after midnight is out.
    evening = datetime(2026, 6, 10, 1, 0, tzinfo=UTC)      # 21:00 NY June 9
    last_minute = datetime(2026, 6, 10, 3, 59, tzinfo=UTC)  # 23:59 NY June 9
    after_midnight = datetime(2026, 6, 10, 4, 30, tzinfo=UTC)  # 00:30 NY June 10
    noon = datetime(2026, 6, 10, 17, 0, tzinfo=UTC)       # 13:00 NY
    assert in_session(evening, "asia")
    assert in_session(last_minute, "asia")
    assert not in_session(after_midnight, "asia")
    assert not in_session(noon, "asia")
    # A window that truly crosses midnight, e.g. 23:00->02:00 NY, covers both sides.
    late = datetime(2026, 6, 10, 3, 30, tzinfo=UTC)   # 23:30 NY June 9
    early = datetime(2026, 6, 10, 5, 30, tzinfo=UTC)  # 01:30 NY June 10
    bounds = session_bounds_utc(date(2026, 6, 9), 23, 2)
    assert bounds[0] <= late < bounds[1]
    assert bounds[0] <= early < bounds[1]


def test_daily_counter_key_resets_at_new_york_midnight():
    before = ny_time(datetime(2026, 11, 1, 4, 0, tzinfo=UTC))     # 00:00 EDT Nov 1
    just_before = before - timedelta(minutes=10)                   # 23:50 Oct 31 EDT
    just_after = before + timedelta(minutes=5)                     # 00:05 Nov 1
    assert ny_day_key(just_after) == "2026-11-01"
    assert ny_day_key(just_before) == "2026-10-31"
    assert ny_day_key(just_after) != ny_day_key(just_before)
    # Session high/low buckets use the same key, so they reset together.
    assert ny_day_key(ny_time(just_after)) == ny_day_key(just_after)


def test_broker_midnight_and_broker_day_key():
    # Broker server at fixed UTC+2: server midnight = 22:00 UTC previous day.
    instant = datetime(2026, 6, 10, 12, 30, tzinfo=UTC)
    assert broker_day_start_utc(instant, 2) == datetime(2026, 6, 10, 0, 0, tzinfo=UTC) - timedelta(hours=2)
    assert broker_day_start_utc(instant, 2) == datetime(2026, 6, 9, 22, 0, tzinfo=UTC)
    assert broker_day_key(instant, 2) == "2026-06-10"
    assert broker_day_key(datetime(2026, 6, 9, 21, 59, tzinfo=UTC), 2) == "2026-06-09"
    # Fixed offset assumption is documented: a +3 server (EET DST) differs.
    assert broker_day_key(datetime(2026, 6, 9, 21, 30, tzinfo=UTC), 3) == "2026-06-10"


def test_new_york_midnight_utc_flips_offset_across_dst():
    assert ny_midnight_utc(date(2026, 3, 8)) == datetime(2026, 3, 8, 5, 0, tzinfo=UTC)  # 00:00 EST
    assert ny_midnight_utc(date(2026, 7, 1)) == datetime(2026, 7, 1, 4, 0, tzinfo=UTC)  # 00:00 EDT


def test_amman_is_display_only_and_utc_three():
    noon_utc = datetime(2026, 6, 10, 12, 0, tzinfo=UTC)
    local = to_utc(noon_utc).astimezone(AMMAN)
    assert local.hour == 15
    assert (local.utcoffset() - timedelta(hours=3)) == timedelta(0)


def test_server_time_is_fixed_offset_not_dst_tracked():
    july = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    december = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    assert server_time(july, 2).hour == 14
    assert server_time(december, 2).hour == 14


def test_weekend_closure_detection_for_freshness_limits():
    saturday = datetime(2026, 6, 13, 12, 0, tzinfo=UTC).timestamp()
    sunday_open = datetime(2026, 6, 14, 22, 30, tzinfo=UTC).timestamp()  # 18:30 NY Sunday
    sunday_closed = datetime(2026, 6, 14, 20, 0, tzinfo=UTC).timestamp()  # 16:00 NY Sunday
    monday = datetime(2026, 6, 15, 12, 0, tzinfo=UTC).timestamp()
    assert market_closed(saturday) is True
    assert market_closed(sunday_closed) is True
    assert market_closed(sunday_open) is False
    assert market_closed(monday) is False


def test_naive_datetimes_are_rejected():
    with pytest.raises(ValueError):
        to_utc(datetime(2026, 6, 10, 12, 0))
