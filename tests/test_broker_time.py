"""Phase 1: broker timestamp normalization (broker_time + engine wiring).

Covers the master-development-prompt §3 required matrix with mocked MT5:
UTC brokers, UTC+2 / UTC+3 broker-wall-clock stamps, DST transitions,
future ticks, stale ticks, wrong system clocks, every timeframe, Sunday-
and Monday-start broker weeks, weekend gaps, missing weekdays, holidays,
and mixed/inconsistent conventions — all deterministic.

Wall-clock stamp semantics used by the fixtures: a bar whose true UTC open
is `u` is stamped `u + server_offset` (the server wall reading rendered as
an epoch). Hence a D1 bar at server midnight of day D is stamped
epoch(D 00:00 UTC) numerically.
"""
from __future__ import annotations

import time as _time
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import market_data_engine as engine
from broker_time import BrokerClock, StampMode, TimestampAmbiguity, eu_dst_active
from market_data_engine import DataError, MarketData
from settings import load

UTC = timezone.utc
OFFSET = 2 * 3600           # settings default: server_utc_offset_hours = 2
WEDNESDAY = date(2026, 6, 10)
NOW = int(datetime(2026, 6, 10, 12, 30, tzinfo=UTC).timestamp())   # fixed clock


def bar(t, o=2000.0, h=2001.0, l=1999.0, c=2000.5):
    return {"time": int(t), "open": o, "high": h, "low": l, "close": c, "spread": 20}


class FakeMT5:
    def __init__(self, rates=None, tick_stamp=None):
        self._rates = rates or []
        self._tick_stamp = tick_stamp

    def symbol_info_tick(self, symbol):
        stamp = self._tick_stamp if self._tick_stamp is not None else _time.time()
        return SimpleNamespace(time=int(stamp), time_msc=0, bid=2000.0, ask=2000.2)

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        assert start == 1
        return self._rates


def make_data(rates=None, tick_stamp=None, **overrides):
    cfg = load()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return MarketData(cfg), FakeMT5(rates, tick_stamp)


def hourly_utc(count, end_open):
    """`count` hourly bars ending (inclusive) at the UTC open `end_open`."""
    return [bar(end_open - (count - 1 - i) * 3600) for i in range(count)]


def wall(stamps, offset=OFFSET):
    """Render true-UTC opens as broker wall-clock stamps."""
    return [bar(int(t) + offset) for t in stamps]


def business_days(end: date, count: int) -> list[date]:
    days, day = [], end
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return list(reversed(days))


def weeks(end: date, count: int, weekday: int) -> list[date]:
    day = end
    while day.weekday() != weekday:
        day -= timedelta(days=1)
    return [day - timedelta(weeks=i) for i in range(count - 1, -1, -1)]


def epoch_day(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


def freeze_now(monkeypatch, now):
    """Freeze the engine's wall clock (tick() and candles() default `now`)."""
    monkeypatch.setattr(engine, "time", SimpleNamespace(time=lambda: float(now)))


# ─────────────────────────── BrokerClock unit level ───────────────────────────

def test_utc_broker_tick_detected():
    clock = BrokerClock(2, server_observes_dst=False)
    now = _time.time()
    mode, offset = clock.detect_tick(now - 0.2, now, 60)
    assert mode is StampMode.UTC_EPOCH and offset == 0
    assert abs(clock.normalize_tick(now - 0.2, mode, now) - (now - 0.2)) < 1e-6


def test_wall_clock_winter_tick_detected_user_case():
    """The exact live failure: MetaQuotes-Demo UTC+2 wall-clock stamps.

    Windows UTC 12:56, tick stamp ~14:55 -> raw age ~-7200s. After
    normalization the true age is ~+0.16s and the feed passes the 60s gate.
    """
    clock = BrokerClock(2, server_observes_dst=False)
    now = datetime(2026, 12, 29, 12, 56, 0, tzinfo=UTC).timestamp()
    stamp = now + OFFSET - 0.16                      # 14:55:59.84 server wall clock
    mode, offset = clock.detect_tick(stamp, now, 60)
    assert mode is StampMode.SERVER_WALL_CLOCK and offset == OFFSET
    assert abs((now - clock.normalize_tick(stamp, mode, now)) - 0.16) < 0.01


def test_wall_clock_summer_tick_detected_with_eu_dst():
    clock = BrokerClock(2, server_observes_dst=True)
    now = datetime(2026, 7, 15, 12, 0, 0, tzinfo=UTC).timestamp()
    stamp = now + OFFSET + 3600 - 5                 # summer server wall clock UTC+3
    mode, offset = clock.detect_tick(stamp, now, 60)
    assert mode is StampMode.SERVER_WALL_CLOCK and offset == OFFSET + 3600
    assert abs(now - clock.normalize_tick(stamp, mode, now) - 5) < 0.01


def test_wrong_offset_fails_closed_with_diagnostics():
    """Broker actually at UTC+3 but configured +2 without DST: no candidate."""
    clock = BrokerClock(2, server_observes_dst=False)
    now = _time.time()
    with pytest.raises(TimestampAmbiguity,
                       match="no supported convention.*server_utc_offset_hours"):
        clock.detect_tick(now + 3 * 3600, now, 60)


def test_ambiguous_multi_match_fails_closed():
    """An absurd max_age makes candidate windows overlap -> refuse to guess."""
    clock = BrokerClock(2, server_observes_dst=False)
    now = _time.time()
    with pytest.raises(TimestampAmbiguity, match="several conventions"):
        clock.detect_tick(now, now, max_age=8000)


def test_tick_far_future_rejected():
    clock = BrokerClock(2, server_observes_dst=True)
    now = _time.time()
    with pytest.raises(TimestampAmbiguity):
        clock.detect_tick(now + 20000, now, 60)


def test_wrong_system_clock_hinted_in_diagnostics():
    """System clock 30 minutes behind the broker: nothing matches."""
    clock = BrokerClock(2, server_observes_dst=False)
    now = _time.time()
    with pytest.raises(TimestampAmbiguity, match="operating-system clock"):
        clock.detect_tick(now + 1800, now, 60)


def test_forced_modes_skip_detection():
    clock = BrokerClock(2, mode="utc_epoch")
    mode, offset = clock.detect_tick(_time.time() + OFFSET, _time.time(), 60)
    assert mode is StampMode.UTC_EPOCH and offset == 0
    clock = BrokerClock(2, mode="server_wall_clock")
    mode, _ = clock.detect_tick(_time.time(), _time.time(), 60)
    assert mode is StampMode.SERVER_WALL_CLOCK


def test_invalid_mode_rejected():
    with pytest.raises(ValueError, match="timestamp_mode"):
        BrokerClock(2, mode="guess")


def test_eu_dst_window_boundaries():
    # 2026: DST starts Sun 2026-03-29 01:00 UTC, ends Sun 2026-10-25 01:00 UTC.
    assert not eu_dst_active(datetime(2026, 3, 29, 0, 59, tzinfo=UTC).timestamp())
    assert eu_dst_active(datetime(2026, 3, 29, 1, 0, tzinfo=UTC).timestamp())
    assert eu_dst_active(datetime(2026, 10, 25, 0, 59, tzinfo=UTC).timestamp())
    assert not eu_dst_active(datetime(2026, 10, 25, 1, 0, tzinfo=UTC).timestamp())
    assert not eu_dst_active(datetime(2026, 1, 1, tzinfo=UTC).timestamp())


def test_normalize_stamp_dst_per_stamp():
    """Wall-clock stamps normalize with the per-stamp EU DST state."""
    clock = BrokerClock(2, server_observes_dst=True)
    winter_utc = datetime(2026, 1, 15, 12, 0, tzinfo=UTC).timestamp()
    summer_utc = datetime(2026, 7, 15, 12, 0, tzinfo=UTC).timestamp()
    assert clock.normalize_stamp(winter_utc + OFFSET,
                                 StampMode.SERVER_WALL_CLOCK) == pytest.approx(winter_utc)
    assert clock.normalize_stamp(summer_utc + OFFSET + 3600,
                                 StampMode.SERVER_WALL_CLOCK) == pytest.approx(summer_utc)


# ─────────────────────────── Engine tick level ───────────────────────────

def test_engine_accepts_wall_clock_tick_and_caches_convention(monkeypatch):
    now = _time.time()
    data, fake = make_data(tick_stamp=now + OFFSET - 1)
    monkeypatch.setattr(engine, "mt5", fake)
    assert data.tick().bid == 2000.0
    assert data._convention is StampMode.SERVER_WALL_CLOCK


def test_engine_rejects_stale_utc_tick_with_stale_message(monkeypatch):
    """Pre-existing behaviour preserved: a genuinely stale UTC tick fails."""
    now = _time.time()
    data, fake = make_data(tick_stamp=now - 3600)
    monkeypatch.setattr(engine, "mt5", fake)
    with pytest.raises(DataError, match="Stale"):
        data.tick()


def test_engine_time_msc_inconsistency_rejected(monkeypatch):
    now = int(_time.time())
    data, fake = make_data()
    fake.symbol_info_tick = lambda symbol: SimpleNamespace(
        time=now, time_msc=int((now - 30) * 1000), bid=2000.0, ask=2000.2)
    monkeypatch.setattr(engine, "mt5", fake)
    with pytest.raises(DataError, match="time_msc"):
        data.tick()


def test_engine_convention_flip_mid_session_fails_closed(monkeypatch):
    now = _time.time()
    data, fake = make_data(tick_stamp=now + OFFSET - 1)
    monkeypatch.setattr(engine, "mt5", fake)
    data.tick()                                     # establishes wall clock
    fake._tick_stamp = now - 1                      # later tick looks UTC-stamped
    with pytest.raises(DataError, match="no longer match"):
        data.tick()


# ─────────────────────────── Engine candle level ───────────────────────────

def test_wall_clock_h1_candles_pass_after_tick_detection(monkeypatch):
    """The user's full scenario: wall-clock broker, tick + candles both pass
    without relaxing the 60-second tick-age requirement."""
    now = _time.time()
    anchor = (int(now) // 3600) * 3600
    stamps = [anchor - i * 3600 for i in range(299, -1, -1)]   # 300 closed bars
    data, fake = make_data(wall(stamps), tick_stamp=now + OFFSET - 2)
    monkeypatch.setattr(engine, "mt5", fake)
    data.tick()                                     # convention established
    df = data.candles("H1")
    assert len(df) >= data.cfg.min_bars
    assert int(df.time.max()) <= now + engine.FUTURE_TOLERANCE_SECONDS
    assert df.time.is_monotonic_increasing


def test_wall_clock_candles_without_tick_autodetect(monkeypatch):
    """Offline wall-clock data: the UTC reading is future -> wall chosen."""
    now = _time.time()
    anchor = (int(now) // 3600) * 3600
    stamps = [anchor - i * 3600 for i in range(299, -1, -1)]
    data, fake = make_data(wall(stamps))
    monkeypatch.setattr(engine, "mt5", fake)
    df = data.candles("H1")
    assert int(df.time.max()) <= now + engine.FUTURE_TOLERANCE_SECONDS


def test_wall_clock_candles_inconsistent_with_tick_fail_closed(monkeypatch):
    """Tick says wall clock, candles stamped UTC -> mixed feed rejected."""
    end_open = datetime(2026, 6, 10, 11, 0, tzinfo=UTC).timestamp()
    rates = hourly_utc(300, end_open)               # UTC-stamped candles
    data, fake = make_data(rates, tick_stamp=NOW + OFFSET - 2)
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, NOW)
    data.tick()
    with pytest.raises(DataError, match="inconsistent with the tick-established"):
        data.candles("H1", now_ts=NOW)


def test_every_timeframe_wall_clock_stamps_pass(monkeypatch):
    now = _time.time()
    for tf, secs in engine.TF_SECONDS.items():
        if tf in {"D1", "W1"}:
            continue
        anchor = (int(now) // secs) * secs
        stamps = [anchor - i * secs for i in range(249, -1, -1)]
        data, fake = make_data(wall(stamps), tick_stamp=now + OFFSET - 2)
        monkeypatch.setattr(engine, "mt5", fake)
        data.tick()
        df = data.candles(tf)
        assert int(df.time.max()) <= now + engine.FUTURE_TOLERANCE_SECONDS, tf


def test_fractional_offset_wall_clock_m15_grid_preserved(monkeypatch):
    """Odd server offsets (+5:30) keep their raw server grid."""
    now = _time.time()
    offset = int(5.5 * 3600)
    anchor = (int(now) // 900) * 900
    stamps = [anchor - i * 900 for i in range(259, -1, -1)]
    data, fake = make_data(wall(stamps, offset), tick_stamp=now + offset - 2,
                           server_utc_offset_hours=5.5)
    monkeypatch.setattr(engine, "mt5", fake)
    data.tick()
    df = data.candles("M15")
    assert (df.time % 900 == 0).all()


# ── D1 / W1 wall-clock calendar semantics ────────────────────────────────

def test_d1_wall_clock_continuity_with_holiday_gap(monkeypatch):
    """Wall-clock D1 bars at server midnight; a configured holiday gap passes."""
    holiday = WEDNESDAY - timedelta(days=7)         # a closed midweek day
    days = [d for d in business_days(WEDNESDAY, 240) if d != holiday]
    rates = [bar(epoch_day(d)) for d in days]       # server-midnight wall stamps
    data, fake = make_data(rates, tick_stamp=NOW + OFFSET - 2,
                           calendar_holidays=[holiday.isoformat()])
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, NOW)
    data.tick()
    df = data.candles("D1", now_ts=NOW)
    assert len(df) == len(days)


def test_d1_wall_clock_unexplained_missing_weekday_fails(monkeypatch):
    holiday = WEDNESDAY - timedelta(days=7)
    days = [d for d in business_days(WEDNESDAY, 240) if d != holiday]
    rates = [bar(epoch_day(d)) for d in days]
    data, fake = make_data(rates, tick_stamp=NOW + OFFSET - 2)
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, NOW)
    data.tick()
    with pytest.raises(DataError, match="unexplained"):
        data.candles("D1", now_ts=NOW)


def test_w1_wall_clock_monday_and_sunday_start_weeks(monkeypatch):
    """Both broker week-start conventions stay single-grid after UTC
    normalization (DST residue pair tolerated via server_observes_dst)."""
    for weekday in (0, 6):                          # Monday start, Sunday start
        days = weeks(WEDNESDAY, 240, weekday)
        rates = [bar(epoch_day(d)) for d in days]
        summer_offset = OFFSET + 3600    # June: EU summer wall clock is UTC+3
        data, fake = make_data(rates, tick_stamp=NOW + summer_offset - 2,
                               server_observes_dst=True)
        monkeypatch.setattr(engine, "mt5", fake)
        freeze_now(monkeypatch, NOW)
        data.tick()
        df = data.candles("W1", now_ts=NOW)
        assert len(df) == len(days), weekday


def test_d1_wall_clock_dst_transitions_accepted(monkeypatch):
    """240 business days span both EU transitions. Wall stamps sit on server
    midnight (constant 24h spacing), so the DST shift appears in the
    NORMALIZED UTC spacings and residues — tolerated with server_observes_dst.
    (The fail-closed no-flag path for shifted grids is covered by the
    UTC-epoch fixtures in test_d1_w1_continuity.py.)"""
    days = business_days(WEDNESDAY, 240)            # ~May 2025 .. Jun 2026
    rates = [bar(epoch_day(d)) for d in days]
    summer_offset = OFFSET + 3600    # June: EU summer wall clock is UTC+3
    data, fake = make_data(rates, tick_stamp=NOW + summer_offset - 2,
                           server_observes_dst=True)
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, NOW)
    data.tick()
    assert len(data.candles("D1", now_ts=NOW)) == len(days)


def test_wall_clock_weekend_gap_intraday_accepted(monkeypatch):
    """H1 gap across the real XAUUSD weekend (Fri 21:00 -> Sun 22:00 UTC in
    June/EDT) in wall-clock stamps: normalized UTC stamps stay closed."""
    friday_last = datetime(2026, 6, 5, 20, 0, tzinfo=UTC).timestamp()
    sunday_first = datetime(2026, 6, 7, 22, 0, tzinfo=UTC).timestamp()
    stamps = [friday_last - i * 3600 for i in range(24, -1, -1)]
    stamps += [sunday_first + i * 3600 for i in range(275)]
    data, fake = make_data(wall(stamps), tick_stamp=stamps[-1] + 600 + OFFSET - 2)
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, stamps[-1] + 600)
    data.tick()
    df = data.candles("H1", now_ts=stamps[-1] + 600)
    assert len(df) == len(stamps)


def test_wall_clock_midweek_intraday_gap_rejected(monkeypatch):
    wednesday = datetime(2026, 6, 10, 11, 0, tzinfo=UTC).timestamp()
    stamps = [wednesday - i * 3600 for i in range(299, -1, -1)]
    stamps.append(wednesday + 2 * 3600)             # one missing H1 bar
    data, fake = make_data(wall(stamps), tick_stamp=stamps[-1] + 600 + OFFSET - 2)
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, stamps[-1] + 600)
    data.tick()
    with pytest.raises(DataError, match="Missing or inconsistent"):
        data.candles("H1", now_ts=stamps[-1] + 600)


def test_utc_candles_still_reject_future_timestamps(monkeypatch):
    """UTC-mode brokers keep the strict future gate (no over-relaxation)."""
    end_open = datetime(2026, 6, 10, 11, 0, tzinfo=UTC).timestamp()
    rates = hourly_utc(300, end_open)
    future_bar = datetime(2026, 6, 10, 13, 0, tzinfo=UTC).timestamp()
    rates.append(bar(future_bar))                   # genuinely future UTC bar
    data, fake = make_data(rates, tick_stamp=NOW - 1)
    monkeypatch.setattr(engine, "mt5", fake)
    freeze_now(monkeypatch, NOW)
    data.tick()                                     # UTC convention established
    with pytest.raises(DataError, match="Future"):
        data.candles("H1", now_ts=NOW)


def test_engine_logging_reports_raw_and_normalized(monkeypatch, caplog):
    """Detection logs raw stamp, normalized UTC, offset and mode (§3.8)."""
    import logging as _logging
    now = _time.time()
    data, fake = make_data(tick_stamp=now + OFFSET - 1)
    monkeypatch.setattr(engine, "mt5", fake)
    with caplog.at_level(_logging.INFO, logger="market_data_engine"):
        data.tick()
    joined = " ".join(rec.getMessage() for rec in caplog.records)
    assert "server_wall_clock" in joined and "convention" in joined
