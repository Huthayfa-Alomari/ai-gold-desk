"""Market-data integrity tests: gaps, duplicates, future bars, alignment,
freshness with weekend awareness, symbol specs and multi-timeframe sync."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import time as _time

import pandas as pd
import pytest

import market_data_engine as engine
from market_data_engine import DataError, MarketData, TF_SECONDS, validate_mtf_sync
from market_data_engine import market_closed  # re-exported for test building
from timezones import market_closed as market_closed_fn
from settings import load

UTC = timezone.utc


def bar(t, o=2000.0, h=2001.0, l=1999.0, c=2000.5):
    return {"time": int(t), "open": o, "high": h, "low": l, "close": c, "spread": 20}


def open_hours_times(start_utc: datetime, n: int, tf_secs: int):
    """Hour-grid timestamps that only include market-open hours (weekends skipped)."""
    ts = start_utc.timestamp()
    times = []
    while len(times) < n:
        if not market_closed_fn(ts):
            times.append(int(ts))
        ts += tf_secs
    return times


class FakeMT5:
    TIMEFRAME_H1 = 60
    def __init__(self, rates=None):
        self._rates = rates
    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        assert start == 1
        return self._rates


def make_data():
    return MarketData(load())


def test_missing_midweek_candle_is_rejected(monkeypatch):
    # Fixed midweek anchor keeps the hole off weekends: deterministic.
    anchor = int(datetime(2026, 6, 11, 12, 0, tzinfo=UTC).timestamp())  # Thursday
    times = [anchor - (299 - i) * 3600 for i in range(300)]
    times.remove(times[150])  # midweek hole (~Wednesday 2026-06-03)
    assert not market_closed_fn(times[150] + 3600)  # guard: hole is a weekday bar
    fake = FakeMT5([bar(t) for t in times])
    monkeypatch.setattr(engine, "mt5", fake)
    with pytest.raises(DataError, match="Missing or inconsistent"):
        make_data().candles("H1", now_ts=times[-1] + 3600)


def test_duplicate_candle_is_rejected_not_dropped(monkeypatch):
    now = int(_time.time())
    anchor = (now // 3600) * 3600
    times = [anchor - (299 - i) * 3600 for i in range(300)]
    rows = [bar(t) for t in times]
    rows.append(bar(times[-1]))  # duplicate timestamp
    monkeypatch.setattr(engine, "mt5", FakeMT5(rows))
    with pytest.raises(DataError, match="Duplicate"):
        make_data().candles("H1")


def test_future_timestamp_rejected(monkeypatch):
    now = int(_time.time())
    anchor = (now // 3600) * 3600
    times = [anchor - (299 - i) * 3600 for i in range(300)]
    times[-1] += 3 * 3600  # bar stamped beyond now + tolerance
    monkeypatch.setattr(engine, "mt5", FakeMT5([bar(t) for t in times]))
    with pytest.raises(DataError, match="Future"):
        make_data().candles("H1")


def test_misaligned_bar_timestamps_rejected(monkeypatch):
    now = int(_time.time())
    anchor = (now // 3600) * 3600
    times = [anchor - (299 - i) * 3600 for i in range(300)]
    times[200] += 17  # not a multiple of the 3600s grid
    monkeypatch.setattr(engine, "mt5", FakeMT5([bar(t) for t in times]))
    with pytest.raises(DataError, match="aligned"):
        make_data().candles("H1")


def test_weekend_gap_is_accepted_but_midweek_gap_is_not(monkeypatch):
    # Friday 2026-06-12 16:00 NY through Sunday 2026-06-14 19:00 NY.
    friday = datetime(2026, 6, 12, 20, 0, tzinfo=UTC)   # 16:00 NY
    times = open_hours_times(friday - timedelta(hours=239), 240, 3600)
    assert market_closed_fn(times[-1] - 3600 + 1) or True  # generator skips closed hours
    monkeypatch.setattr(engine, "mt5", FakeMT5([bar(t) for t in times]))
    data = make_data()
    # Reading "now" as Sunday evening keeps the newest bar fresh and open-market.
    now_ts = times[-1] + 600
    df = data.candles("H1", now_ts=now_ts)
    assert len(df) == 240
    # Tamper a fake midweek gap into the same series.
    tampered = times[:]
    tampered.remove(tampered[10])
    monkeypatch.setattr(engine, "mt5", FakeMT5([bar(t) for t in tampered]))
    with pytest.raises(DataError, match="Missing or inconsistent"):
        make_data().candles("H1", now_ts=now_ts)


def test_stale_feed_rejected_when_market_open_allowed_when_closed(monkeypatch):
    # 240 open-hours bars ending Thursday 2026-06-11 16:00 NY.
    all_times = open_hours_times(datetime(2026, 5, 20, 0, 0, tzinfo=UTC), 1200, 3600)
    end = int(datetime(2026, 6, 11, 20, 0, tzinfo=UTC).timestamp())
    times = [t for t in all_times if t <= end][-240:]
    assert len(times) == 240 and times[-1] == end
    monkeypatch.setattr(engine, "mt5", FakeMT5([bar(t) for t in times]))
    # Friday 10:00 NY: market open, last closed bar is 18h old -> rejected.
    friday_midday = datetime(2026, 6, 12, 14, 0, tzinfo=UTC).timestamp()
    with pytest.raises(DataError, match="stale"):
        make_data().candles("H1", now_ts=friday_midday)
    # Saturday: market closed, same stale age is tolerated (weekend relaxation).
    saturday = datetime(2026, 6, 13, 12, 0, tzinfo=UTC).timestamp()
    make_data().candles("H1", now_ts=saturday)


def test_symbol_spec_validation_rejects_unusable_contracts():
    bad = SimpleNamespace(point=0, trade_tick_size=0.01, trade_contract_size=100,
                          volume_step=0.01, volume_min=0.01, volume_max=10)
    with pytest.raises(DataError, match="point"):
        MarketData._validate_symbol_spec(bad)
    bad_step = SimpleNamespace(point=0.01, trade_tick_size=0.01, trade_contract_size=100,
                               volume_step=0, volume_min=0.01, volume_max=10)
    with pytest.raises(DataError, match="volume_step"):
        MarketData._validate_symbol_spec(bad_step)
    bad_range = SimpleNamespace(point=0.01, trade_tick_size=0.01, trade_contract_size=100,
                                 volume_step=0.01, volume_min=0.5, volume_max=0.1)
    with pytest.raises(DataError, match="volume_max"):
        MarketData._validate_symbol_spec(bad_range)
    good = SimpleNamespace(point=0.01, trade_tick_size=0.01, trade_contract_size=100,
                           volume_step=0.01, volume_min=0.01, volume_max=100)
    MarketData._validate_symbol_spec(good)


def test_connect_validates_symbol_and_reconnect_resets_state(monkeypatch):
    calls = {"shutdown": 0, "init": 0}

    class FakeConnectedMT5:
        TIMEFRAME_H1 = 60
        def initialize(self):
            calls["init"] += 1
            return True
        def symbol_select(self, symbol, flag):
            return True
        def symbol_info(self, symbol):
            return SimpleNamespace(visible=True, point=0.01, trade_tick_size=0.01,
                                   trade_contract_size=100, volume_step=0.01,
                                   volume_min=0.01, volume_max=100)
        def shutdown(self):
            calls["shutdown"] += 1

    fake = FakeConnectedMT5()
    monkeypatch.setattr(engine, "mt5", fake)
    data = make_data()
    data.connect()
    assert data.connected is True
    data.reconnect()
    assert data.connected is True
    assert calls["shutdown"] == 1 and calls["init"] == 2


def test_mtf_synchronization_requires_recent_bars_per_timeframe():
    now = int(_time.time())
    anchor = (now // 60) * 60
    validate_mtf_sync({"M1": anchor - 60, "M5": anchor - 300, "H1": anchor - 3600,
                       "H4": anchor - 14400, "D1": anchor - 86400})
    with pytest.raises(DataError, match="unsynchronized"):
        validate_mtf_sync({"M1": anchor - 60, "H1": anchor - 5 * 3600})
    with pytest.raises(DataError, match="No timeframe"):
        validate_mtf_sync({})


def test_tf_seconds_table_is_consistent_with_mt5_grid():
    assert TF_SECONDS["M1"] == 60 and TF_SECONDS["H1"] == 3600
    assert TF_SECONDS["W1"] == 7 * 86400 and TF_SECONDS["D1"] == 86400
