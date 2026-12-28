"""D1/W1 timeframe-aware continuity validation.

Deterministic fixtures and a fixed clock only — no live market data. The
closure model: weekend + explicitly configured broker holidays
(settings.calendar_holidays, server dates). Unexplained gaps fail closed.
"""
from datetime import date, datetime, timedelta, timezone

import pytest

import market_data_engine as engine
from market_data_engine import DataError, MarketData
from settings import load

UTC = timezone.utc


def bar(t, o=2000.0, h=2001.0, l=1999.0, c=2000.5):
    return {"time": int(t), "open": o, "high": h, "low": l, "close": c, "spread": 20}


class FakeMT5:
    def __init__(self, rates):
        self._rates = rates

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        assert start == 1
        return self._rates


def candles_ok(times, tf, now_ts, **overrides):
    """Inject bars at `times` and run the full pipeline with config overrides."""
    cfg = load()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    market = MarketData(cfg)
    fake = FakeMT5([bar(t) for t in times])
    original = engine.mt5
    engine.mt5 = fake
    try:
        return market.candles(tf, now_ts=now_ts)
    finally:
        engine.mt5 = original


def d1_stamp(day: date, residue: int = 0) -> int:
    """D1/W1 bar timestamp for a server date on a fixed day-grid residue."""
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) - residue % 86400


def business_days(end: date, count: int) -> list[date]:
    """`count` business days ending at (and including) `end`."""
    days, day = [], end
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return list(reversed(days))


def mondays(end: date, count: int) -> list[date]:
    day = end
    while day.weekday() != 0:
        day -= timedelta(days=1)
    return [day - timedelta(weeks=i) for i in range(count - 1, -1, -1)]


WEDNESDAY = date(2026, 6, 10)          # anchor: midweek, market open
NOW = int(datetime(2026, 6, 10, 12, 0, tzinfo=UTC).timestamp())

# ------------------------------------------------------------------- D1


def test_consecutive_daily_candles_with_weekends_are_accepted():
    days = business_days(WEDNESDAY, 240)             # ends on the anchor Wednesday
    df = candles_ok([d1_stamp(d) for d in days], "D1", NOW)
    assert len(df) == 240


def test_missing_weekday_d1_candle_fails_closed():
    days = business_days(WEDNESDAY, 240)
    # Drop one Tuesday: the Wed gap back to Monday is an unexplained weekday.
    tuesday = WEDNESDAY - timedelta(days=8)
    times = [d1_stamp(d) for d in days if d != tuesday]
    with pytest.raises(DataError, match="unexplained non-trading server weekday"):
        candles_ok(times, "D1", NOW)


def test_weekend_closure_between_d1_candles_is_accepted():
    days = business_days(WEDNESDAY, 240)
    friday = WEDNESDAY - timedelta(days=5)
    assert friday.weekday() == 4
    times = [d1_stamp(d) for d in days if d not in {friday + timedelta(days=1),
                                                    friday + timedelta(days=2)}]
    df = candles_ok(times, "D1", NOW)     # Fri -> Mon gap explained by Sat/Sun
    assert len(df) == len(times)


def test_known_holiday_d1_gap_is_accepted_only_when_configured():
    days = business_days(WEDNESDAY, 240)
    holiday = WEDNESDAY - timedelta(days=6)      # a closed midweek day
    times = [d1_stamp(d) for d in days if d != holiday]
    with pytest.raises(DataError, match="not in calendar_holidays"):
        candles_ok(times, "D1", NOW)
    df = candles_ok(times, "D1", NOW, calendar_holidays=[holiday.isoformat()])
    assert len(df) == len(times)


def test_d1_broker_offset_grid_residue_is_supported():
    """A broker whose stamps sit on a non-zero day-grid residue (e.g. true
    EET epochs) must validate with the same session rules."""
    days = business_days(WEDNESDAY, 240)
    residue = 7200  # e.g. stamps at 22:00 of the previous UTC day
    df = candles_ok([d1_stamp(d, residue) for d in days], "D1", NOW)
    assert len(df) == 240


def test_d1_dst_shift_tolerated_only_when_configured():
    days = business_days(WEDNESDAY, 240)
    times = [d1_stamp(d) for d in days]
    # Spring-forward weekend: stamps after the Sunday shift by +3600s.
    friday_index = days.index(WEDNESDAY - timedelta(days=5))
    times = times[:friday_index + 1] + [t + 3600 for t in times[friday_index + 1:]]
    with pytest.raises(DataError, match="Non-aligned"):
        candles_ok(times, "D1", NOW)
    df = candles_ok(times, "D1", NOW, server_observes_dst=True)
    assert len(df) == len(times)


def test_d1_dst_residue_pair_requires_dst_flag():
    days = business_days(WEDNESDAY, 240)
    times = [d1_stamp(d) for d in days]
    split = len(times) // 2
    times = [t if i < split else t + 3600 for i, t in enumerate(times)]
    with pytest.raises(DataError, match="distinct broker-day grid residues"):
        candles_ok(times, "D1", NOW)
    assert len(candles_ok(times, "D1", NOW, server_observes_dst=True)) == len(times)


def test_stale_daily_candle_rejected_while_market_open():
    days = business_days(WEDNESDAY, 240)
    last = d1_stamp(days[-1])            # Wednesday bar
    stale_now = last + 7 * 86400         # next Wednesday: market open, 7d stale
    with pytest.raises(DataError, match="stale"):
        candles_ok([d1_stamp(d) for d in days], "D1", stale_now)


def test_future_daily_candle_rejected():
    days = business_days(WEDNESDAY, 240)
    times = [d1_stamp(d) for d in days]
    times[-1] += 3 * 86400
    with pytest.raises(DataError, match="Future"):
        candles_ok(times, "D1", NOW)


def test_duplicate_daily_candle_rejected():
    days = business_days(WEDNESDAY, 240)
    times = [d1_stamp(d) for d in days]
    times.append(times[-1])
    with pytest.raises(DataError, match="Duplicate"):
        candles_ok(times, "D1", NOW)


def test_misaligned_daily_stamp_rejected():
    days = business_days(WEDNESDAY, 240)
    times = [d1_stamp(d) for d in days]
    times[150] += 17 * 3600              # 17:00 stamp: own residue, not a DST pair
    with pytest.raises(DataError, match="Non-aligned"):
        candles_ok(times, "D1", NOW)


def test_insufficient_daily_history_rejected():
    days = business_days(WEDNESDAY, 100)
    with pytest.raises(DataError, match="Not enough closed"):
        candles_ok([d1_stamp(d) for d in days], "D1", NOW)


# ------------------------------------------------------------------- W1

LAST_MONDAY = date(2026, 6, 8)
W1_NOW = int(datetime(2026, 6, 11, 12, 0, tzinfo=UTC).timestamp())  # Thursday


def test_consecutive_weekly_candles_are_accepted():
    weeks = mondays(LAST_MONDAY, 240)
    df = candles_ok([d1_stamp(w) for w in weeks], "W1", W1_NOW)
    assert len(df) == 240


def test_missing_weekly_candle_fails_closed():
    weeks = mondays(LAST_MONDAY, 240)
    missing = weeks[-2]
    times = [d1_stamp(w) for w in weeks if w != missing]
    with pytest.raises(DataError, match="unexplained trading"):
        candles_ok(times, "W1", W1_NOW)


def test_full_holiday_week_gap_is_accepted_when_configured():
    weeks = mondays(LAST_MONDAY, 240)
    missing = weeks[-2]                       # the skipped week
    times = [d1_stamp(w) for w in weeks if w != missing]
    holidays = [(missing + timedelta(days=i)).isoformat() for i in range(5)]
    df = candles_ok(times, "W1", W1_NOW, calendar_holidays=holidays)
    assert len(df) == len(times)


def test_weekly_dst_shift_tolerated_only_when_configured():
    weeks = mondays(LAST_MONDAY, 240)
    times = [d1_stamp(w) for w in weeks]
    split = len(times) // 2
    times = [t if i < split else t + 3600 for i, t in enumerate(times)]
    with pytest.raises(DataError, match="Non-aligned W1"):
        candles_ok(times, "W1", W1_NOW)
    assert len(candles_ok(times, "W1", W1_NOW, server_observes_dst=True)) == len(times)


def test_weekly_future_candle_rejected():
    weeks = mondays(LAST_MONDAY, 240)
    times = [d1_stamp(w) for w in weeks]
    times[-1] += 7 * 86400
    with pytest.raises(DataError, match="Future"):
        candles_ok(times, "W1", W1_NOW)


def test_holiday_freshness_relaxation_for_daily_candles():
    """A known holiday today: a 7-day-old last bar must not read as stale."""
    days = business_days(WEDNESDAY, 240)
    last = d1_stamp(days[-1])
    holiday_now = last + 7 * 86400       # next Wednesday, market open
    today = datetime.fromtimestamp(holiday_now, tz=UTC).date()
    with pytest.raises(DataError, match="stale"):   # unclassified day fails closed
        candles_ok([d1_stamp(d) for d in days], "D1", holiday_now)
    df = candles_ok([d1_stamp(d) for d in days], "D1", holiday_now,
                    calendar_holidays=[today.isoformat()])
    assert len(df) == 240
