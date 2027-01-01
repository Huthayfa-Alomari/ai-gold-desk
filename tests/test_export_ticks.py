from __future__ import annotations

import gzip
import json
from datetime import date, timezone

import pandas as pd
import pytest

from export_ticks import (
    TickExportError, export_day, export_range, normalize_raw_ticks, utc_day_bounds,
)


def _raw_ticks(day_start_ms):
    return [
        {"time": day_start_ms // 1000, "time_msc": day_start_ms + 100,
         "bid": 2000.00, "ask": 2000.15, "last": 0.0,
         "volume": 0, "volume_real": 0.0, "flags": 6},
        {"time": day_start_ms // 1000, "time_msc": day_start_ms + 100,
         "bid": 2000.00, "ask": 2000.10, "last": 0.0,
         "volume": 0, "volume_real": 0.0, "flags": 4},
        {"time": (day_start_ms + 86_400_000) // 1000,
         "time_msc": day_start_ms + 86_400_000,
         "bid": 2000.00, "ask": 2000.20, "last": 0.0,
         "volume": 0, "volume_real": 0.0, "flags": 6},
    ]


def _unordered_ticks(day_start_ms):
    rows = _raw_ticks(day_start_ms)[:2]
    rows[0]["time_msc"] = day_start_ms + 200
    rows[1]["time_msc"] = day_start_ms + 100
    return rows


class FakeMT5:
    COPY_TICKS_INFO = 1
    COPY_TICKS_ALL = 2

    def __init__(self, raw=None):
        self.raw = raw
        self.calls = []
    def copy_ticks_range(self, symbol, start, end, flag):
        self.calls.append((symbol, start, end, flag))
        return self.raw
    def last_error(self):
        return (0, "fake error")


def test_utc_day_bounds_are_aware_and_half_open():
    start, end, start_ms, end_ms = utc_day_bounds(date(2026, 6, 15))
    assert start.tzinfo == timezone.utc
    assert (end - start).total_seconds() == 86400
    assert end_ms - start_ms == 86_400_000
    assert start.isoformat() == "2026-06-15T00:00:00+00:00"


def test_normalize_filters_end_boundary_and_preserves_same_ms_order():
    _, _, start_ms, end_ms = utc_day_bounds(date(2026, 6, 15))
    frame, request = normalize_raw_ticks(
        _raw_ticks(start_ms), 0.01, start_ms, end_ms
    )
    assert len(frame) == 2
    assert request == {"source_rows": 3, "out_of_range_rows": 1}
    assert frame["sequence"].tolist() == [0, 1]
    assert frame["time_msc"].tolist() == [start_ms + 100, start_ms + 100]
    assert frame["spread_points"].tolist() == pytest.approx([15, 10])
    assert frame["time_utc"].iloc[0].endswith("+00:00")


def test_normalize_preserves_invalid_quotes_but_marks_them():
    _, _, start_ms, end_ms = utc_day_bounds(date(2026, 6, 15))
    raw = [{
        "time": start_ms // 1000, "time_msc": start_ms + 1,
        "bid": 0.0, "ask": 0.0, "last": 0.0,
        "volume": 0, "volume_real": 0.0, "flags": 6,
    }]
    frame, _ = normalize_raw_ticks(raw, 0.01, start_ms, end_ms)
    assert len(frame) == 1
    assert bool(frame["quote_valid"].iloc[0]) is False
    assert pd.isna(frame["spread_points"].iloc[0])


def test_normalize_rejects_unordered_or_invalid_time():
    _, _, start_ms, end_ms = utc_day_bounds(date(2026, 6, 15))
    with pytest.raises(TickExportError, match="not ordered"):
        normalize_raw_ticks(_unordered_ticks(start_ms), 0.01, start_ms, end_ms)
    bad = [{"time_msc": start_ms + 0.5, "bid": 1, "ask": 2, "flags": 6}]
    with pytest.raises(TickExportError, match="invalid time_msc"):
        normalize_raw_ticks(bad, 0.01, start_ms, end_ms)


def test_export_day_writes_compressed_shard_metadata_and_resumes(tmp_path):
    day = date(2026, 6, 15)
    _, _, start_ms, _ = utc_day_bounds(day)
    api = FakeMT5(_raw_ticks(start_ms))
    root = tmp_path / "ticks"

    result = export_day(api, "XAUUSD", day, root, point=0.01, digits=2)
    assert result["status"] == "exported"
    assert result["rows"] == 2
    assert result["valid_quote_rows"] == 2
    assert result["same_millisecond_rows"] == 1
    assert len(api.calls) == 1

    shard = root / "XAUUSD" / "2026-06" / "XAUUSD_2026-06-15.csv.gz"
    meta = shard.with_name("XAUUSD_2026-06-15.meta.json")
    with gzip.open(shard, "rt", encoding="utf-8") as stream:
        stored = pd.read_csv(stream)
    assert stored["spread_points"].tolist() == pytest.approx([15, 10])
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    assert metadata["timezone"] == "UTC"
    assert metadata["timestamp_unit"] == "unix_epoch_milliseconds"
    assert metadata["sha256"] == result["sha256"]

    resumed = export_day(api, "XAUUSD", day, root, point=0.01, digits=2)
    assert resumed["status"] == "skipped_existing"
    assert len(api.calls) == 1


def test_export_day_refuses_checksum_mismatch(tmp_path):
    day = date(2026, 6, 15)
    _, _, start_ms, _ = utc_day_bounds(day)
    api = FakeMT5(_raw_ticks(start_ms))
    root = tmp_path / "ticks"
    export_day(api, "XAUUSD", day, root, point=0.01, digits=2)

    shard = root / "XAUUSD" / "2026-06" / "XAUUSD_2026-06-15.csv.gz"
    shard.write_bytes(shard.read_bytes() + b"corrupt")
    with pytest.raises(TickExportError, match="SHA-256"):
        export_day(api, "XAUUSD", day, root, point=0.01, digits=2)


def test_export_day_empty_day_is_a_valid_archived_shard(tmp_path):
    day = date(2026, 6, 14)
    api = FakeMT5([])
    result = export_day(api, "XAUUSD", day, tmp_path, point=0.01, digits=2)
    assert result["rows"] == 0
    assert result["valid_quote_rows"] == 0
    shard = tmp_path / "XAUUSD" / "2026-06" / "XAUUSD_2026-06-14.csv.gz"
    with gzip.open(shard, "rt", encoding="utf-8") as stream:
        assert "time_msc" in stream.readline()


def test_export_day_none_is_api_error_and_unsorted_is_not_repaired(tmp_path):
    day = date(2026, 6, 15)
    _, _, start_ms, _ = utc_day_bounds(day)
    with pytest.raises(TickExportError, match="returned None"):
        export_day(FakeMT5(None), "XAUUSD", day, tmp_path,
                   point=0.01, digits=2)
    with pytest.raises(TickExportError, match="not ordered"):
        export_day(FakeMT5(_unordered_ticks(start_ms)),
                   "XAUUSD", day, tmp_path, point=0.01, digits=2)


def test_export_range_updates_manifest_per_day(tmp_path):
    start_day = date(2026, 6, 15)
    _, _, start_ms, _ = utc_day_bounds(start_day)
    api = FakeMT5(_raw_ticks(start_ms))
    result = export_range(
        api, "XAUUSD", start_day, start_day, tmp_path,
        point=0.01, digits=2,
    )
    manifest_path = tmp_path / "XAUUSD" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "2026-06-15" in manifest["days"]
    assert result["mode"] == "info"
    assert manifest["days"]["2026-06-15"]["rows"] == 2


def test_export_range_rejects_manifest_mode_change(tmp_path):
    start_day = date(2026, 6, 15)
    _, _, start_ms, _ = utc_day_bounds(start_day)
    api = FakeMT5(_raw_ticks(start_ms))
    export_range(api, "XAUUSD", start_day, start_day, tmp_path,
                 point=0.01, digits=2)
    with pytest.raises(TickExportError, match="differs"):
        export_range(api, "XAUUSD", start_day, start_day, tmp_path,
                     point=0.01, digits=2, mode="all")
