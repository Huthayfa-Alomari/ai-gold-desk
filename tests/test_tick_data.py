from __future__ import annotations

import pandas as pd
import pytest

from tick_data import TickDataError, TickQuoteStore, audit_tick_frame, prepare_tick_frame


def _quotes(rows):
    return pd.DataFrame(rows, columns=["time_msc", "bid", "ask", "flags"])


def test_prepare_preserves_zero_spread_and_decodes_flags():
    frame = _quotes([
        (1000, 2000.00, 2000.13, 6),
        (1100, 2000.13, 2000.13, 2),
    ])
    result = prepare_tick_frame(frame, 0.01)
    assert result["spread_points"].tolist() == pytest.approx([13.0, 0.0])
    assert result["quote_valid"].tolist() == [True, True]
    assert result["bid_changed"].tolist() == [True, True]
    assert result["ask_changed"].tolist() == [True, False]
    assert str(result["time_utc"].iloc[0]) == "1970-01-01 00:00:01+00:00"


def test_prepare_retains_invalid_empty_book_without_making_quote():
    frame = _quotes([
        (1000, 2000.00, 2000.10, 6),
        (1100, 0.0, 0.0, 6),
    ])
    result = prepare_tick_frame(frame, 0.01)
    assert result["quote_valid"].tolist() == [True, False]
    assert pd.isna(result["spread_points"].iloc[1])


def test_prepare_allows_same_millisecond_and_preserves_input_order():
    frame = _quotes([
        (1000, 2000.00, 2000.10, 6),
        (1000, 2000.00, 2000.12, 4),
    ])
    result = prepare_tick_frame(frame, 0.01)
    assert result["ask"].tolist() == [2000.10, 2000.12]
    report = audit_tick_frame(frame, 0.01)
    assert report["same_millisecond_rows"] == 1


def test_prepare_rejects_decreasing_timestamps_instead_of_sorting():
    frame = _quotes([
        (1100, 2000.00, 2000.10, 6),
        (1000, 2000.00, 2000.12, 4),
    ])
    with pytest.raises(TickDataError, match="not ordered"):
        prepare_tick_frame(frame, 0.01)


def test_prepare_rejects_invalid_time_and_point():
    frame = _quotes([(1000.5, 2000.00, 2000.10, 6)])
    with pytest.raises(TickDataError, match="integer milliseconds"):
        prepare_tick_frame(frame, 0.01)
    with pytest.raises(TickDataError, match="point"):
        prepare_tick_frame(_quotes([(1000, 2000, 2000.1, 6)]), 0)


def test_quote_lookup_is_asof_and_never_looks_forward():
    frame = _quotes([
        (1000, 2000.00, 2000.10, 6),
        (2000, 2001.00, 2001.20, 6),
    ])
    store = TickQuoteStore(frame, 0.01)

    assert store.quote_at_or_before(999, max_age_ms=500) is None
    quote = store.quote_at_or_before(1500, max_age_ms=500)
    assert quote is not None
    assert quote.time_msc == 1000
    assert quote.age_ms == 500
    assert quote.bid == pytest.approx(2000.00)
    assert quote.ask == pytest.approx(2000.10)

    assert store.quote_at_or_before(1501, max_age_ms=500) is None


def test_latest_same_millisecond_event_wins():
    frame = _quotes([
        (1000, 2000.00, 2000.10, 6),
        (1000, 2000.00, 2000.15, 4),
    ])
    store = TickQuoteStore(frame, 0.01)
    quote = store.quote_at_or_before(1000, max_age_ms=0)
    assert quote is not None
    assert quote.ask == pytest.approx(2000.15)


def test_latest_invalid_quote_blocks_stale_fallback():
    frame = _quotes([
        (1000, 2000.00, 2000.10, 6),
        (1100, 0.0, 0.0, 6),
    ])
    store = TickQuoteStore(frame, 0.01)
    assert store.quote_at_or_before(1100, max_age_ms=500) is None


def test_executable_prices_use_correct_side():
    frame = _quotes([(1000, 2000.00, 2000.15, 6)])
    store = TickQuoteStore(frame, 0.01)
    buy = store.execution_price(1000, "BUY", max_age_ms=0)
    sell = store.execution_price(1000, "SELL", max_age_ms=0)
    assert buy is not None and buy[0] == pytest.approx(2000.15)
    assert sell is not None and sell[0] == pytest.approx(2000.00)
    assert buy[1].spread_points == pytest.approx(15.0)
    with pytest.raises(TickDataError, match="BUY or SELL"):
        store.execution_price(1000, "HOLD", max_age_ms=0)


def test_store_requires_complete_dates_and_valid_sha(tmp_path):
    from datetime import date
    from export_ticks import export_day

    class FakeMT5:
        COPY_TICKS_INFO = 1
        def copy_ticks_range(self, symbol, start, end, flag):
            return [{
                "time": 1000, "time_msc": 1_000_000,
                "bid": 2000.0, "ask": 2000.1, "last": 0.0,
                "volume": 0, "volume_real": 0.0, "flags": 6,
            }]
        def last_error(self):
            return (0, "ok")

    root = tmp_path / "ticks"
    export_day(FakeMT5(), "XAUUSD", date(1970, 1, 1), root,
               point=0.01, digits=2)
    store = TickQuoteStore.from_directory(
        root, "XAUUSD", "1970-01-01", "1970-01-01", 0.01
    )
    assert store.quote_at_or_before(1_000_000, max_age_ms=0) is not None

    with pytest.raises(TickDataError, match="missing for"):
        TickQuoteStore.from_directory(
            root, "XAUUSD", "1970-01-01", "1970-01-02", 0.01
        )

    shard = root / "XAUUSD" / "1970-01" / "XAUUSD_1970-01-01.csv.gz"
    shard.write_bytes(shard.read_bytes() + b"tamper")
    with pytest.raises(TickDataError, match="SHA-256"):
        TickQuoteStore.from_directory(
            root, "XAUUSD", "1970-01-01", "1970-01-01", 0.01
        )
