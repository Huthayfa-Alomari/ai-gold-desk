from __future__ import annotations

import json

import pandas as pd
import pytest

from historical_data import HistoricalDataError, audit_dataset, audit_frame, load_timeframe


def _frame(times, spread=None):
    n = len(times)
    return pd.DataFrame({
        "time_raw": times, "open": [100.0] * n, "high": [101.0] * n,
        "low": [99.0] * n, "close": [100.5] * n,
        "tick_volume": [10] * n, "spread": spread if spread is not None else [10] * n,
        "real_volume": [0] * n,
    })


def _dataset(tmp_path, frames):
    root = tmp_path / "dataset"
    root.mkdir()
    metadata = {"symbol": "XAUUSD", "captured_at_utc": "2027-01-01T12:00:00+00:00",
                "symbol_spec": {"point": 0.01}, "timeframes": {}}
    for tf, frame in frames.items():
        frame.to_csv(root / f"XAUUSD_{tf}.csv.gz", index=False, compression="gzip")
        metadata["timeframes"][tf] = {"bars": len(frame)}
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return root


def test_load_preserves_raw_and_utc_epoch(tmp_path):
    root = _dataset(tmp_path, {"M1": _frame([1_700_000_000, 1_700_000_060])})
    loaded = load_timeframe(root, "M1", timestamp_mode="utc_epoch")
    assert loaded.time_raw.tolist() == [1_700_000_000, 1_700_000_060]
    assert loaded.time.tolist() == [1_700_000_000, 1_700_000_060]
    assert str(loaded.time_utc.iloc[0]) == "2023-11-14 22:13:20+00:00"


def test_explicit_wall_clock_mode_applies_offset(tmp_path):
    root = _dataset(tmp_path, {"M1": _frame([1_700_007_200, 1_700_007_260])})
    loaded = load_timeframe(root, "M1", timestamp_mode="server_wall_clock",
                            server_utc_offset_hours=2.0)
    assert loaded.time_raw.tolist() == [1_700_007_200, 1_700_007_260]
    assert loaded.time.tolist() == [1_700_000_000, 1_700_000_060]


def test_audit_prefers_normalized_time_over_raw_time():
    frame = _frame([1_700_007_200, 1_700_007_260])
    frame["time"] = [1_700_000_000, 1_700_000_060]
    report = audit_frame(frame, "M1")
    assert report["coverage"]["first_epoch"] == 1_700_000_000
    assert report["coverage"]["last_epoch"] == 1_700_000_060


def test_audit_reports_gap_and_zero_spread():
    frame = _frame([1_700_000_000, 1_700_000_060, 1_700_000_180], [0, 15, 30])
    report = audit_frame(frame, "M1", expected_bars=3, symbol_point=0.01)
    assert report["integrity_pass"] is True
    assert report["gaps"]["long_gap_count"] == 1
    assert report["gaps"]["missing_expected_bars"] == 1
    assert report["spread"]["zero"] == 1
    assert report["spread"]["zero_with_positive_tick_volume"] == 1
    assert report["spread"]["median_price_units"] == pytest.approx(0.15)


def test_audit_flags_duplicate_order_and_bad_ohlc():
    frame = _frame([1_700_000_000, 1_700_000_060, 1_700_000_060])
    frame.loc[2, "high"] = 98.0
    report = audit_frame(frame, "M1", expected_bars=3)
    assert report["integrity_pass"] is False
    assert report["integrity"]["duplicate_timestamps"] == 1
    assert report["integrity"]["ordering_errors"] == 1
    assert report["integrity"]["invalid_ohlc_rows"] == 1


def test_audit_dataset_common_range_and_missing_file(tmp_path):
    root = _dataset(tmp_path, {"M1": _frame([1_700_000_000, 1_700_000_060]),
                               "M5": _frame([1_700_000_000, 1_700_000_300])})
    report = audit_dataset(root, timeframes=["M1", "M5"])
    assert report["all_integrity_checks_pass"] is True
    assert report["common_range"]["positive_overlap"] is True
    assert report["common_range"]["first_epoch"] == 1_700_000_000
    assert report["common_range"]["last_epoch"] == 1_700_000_060
    with pytest.raises(HistoricalDataError, match="not found"):
        load_timeframe(root, "M15")


def test_load_rejects_auto_timestamp_mode(tmp_path):
    root = _dataset(tmp_path, {"M1": _frame([1_700_000_000])})
    with pytest.raises(HistoricalDataError, match="timestamp_mode"):
        load_timeframe(root, "M1", timestamp_mode="auto")
