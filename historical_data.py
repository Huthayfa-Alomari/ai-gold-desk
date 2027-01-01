"""Read-only historical MT5 dataset loader and integrity auditor.

Raw timestamps are preserved in ``time_raw``. The ``time`` field is canonical
UTC epoch seconds under an explicit timestamp policy. No bars are filled,
dropped, sorted, or silently repaired. Gap observations remain unclassified
until a broker-specific calendar is applied.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from broker_time import BrokerClock, StampMode

TIMEFRAMES = {"M1": 60, "M5": 300, "M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
REQUIRED = ("time_raw", "open", "high", "low", "close")
TIMESTAMP_MODES = ("utc_epoch", "server_wall_clock")


class HistoricalDataError(ValueError):
    """Historical dataset is missing or ambiguous."""


def _root(path: str | Path) -> Path:
    root = Path(path).expanduser()
    if not root.is_dir():
        raise HistoricalDataError(f"Dataset directory does not exist: {root}")
    if not (root / "metadata.json").is_file():
        raise HistoricalDataError(f"metadata.json not found in {root}")
    return root


def read_metadata(dataset_dir: str | Path) -> dict[str, Any]:
    root = _root(dataset_dir)
    try:
        data = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HistoricalDataError(f"Could not read metadata.json: {exc}") from exc
    if not isinstance(data, dict):
        raise HistoricalDataError("metadata.json must contain a JSON object")
    return data


def load_timeframe(dataset_dir: str | Path, timeframe: str, *,
                   timestamp_mode: str = "utc_epoch",
                   server_utc_offset_hours: float = 2.0,
                   server_observes_dst: bool = False) -> pd.DataFrame:
    """Load one timeframe, retaining raw timestamps and source rows.

    UTC is the default for MT5 Python historical-bar exports. The explicit
    server_wall_clock option is available for a separately verified export;
    it never infers a mode from a possibly stale live tick.
    """
    tf = str(timeframe).upper()
    if tf not in TIMEFRAMES:
        raise HistoricalDataError(f"Unsupported timeframe {timeframe!r}")
    if timestamp_mode not in TIMESTAMP_MODES:
        raise HistoricalDataError(f"timestamp_mode must be one of {TIMESTAMP_MODES}")
    root = _root(dataset_dir)
    path = root / f"XAUUSD_{tf}.csv.gz"
    if not path.is_file():
        raise HistoricalDataError(f"Historical file not found: {path}")
    try:
        frame = pd.read_csv(path, compression="gzip")
    except Exception as exc:
        raise HistoricalDataError(f"Could not read {path.name}: {exc}") from exc

    if "time_raw" not in frame.columns and "time" in frame.columns:
        frame = frame.rename(columns={"time": "time_raw"})
    missing = [name for name in REQUIRED if name not in frame.columns]
    if missing:
        raise HistoricalDataError(f"{path.name} missing columns: {missing}")
    raw = pd.to_numeric(frame["time_raw"], errors="coerce")
    values = raw.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise HistoricalDataError(f"{path.name} contains invalid time_raw values")
    raw_seconds = raw.astype("int64").to_numpy()
    frame["time_raw"] = raw_seconds

    if timestamp_mode == "utc_epoch":
        canonical = raw_seconds.copy()
    else:
        clock = BrokerClock(base_offset_hours=server_utc_offset_hours,
                            server_observes_dst=server_observes_dst,
                            mode="server_wall_clock")
        canonical = np.asarray(clock.normalize_series(
            raw_seconds.tolist(), StampMode.SERVER_WALL_CLOCK), dtype="int64")
    frame["time"] = canonical
    frame["time_utc"] = pd.to_datetime(canonical, unit="s", utc=True)
    frame.attrs.update({
        "dataset_dir": str(root.resolve()), "source_file": str(path.resolve()),
        "timeframe": tf, "timestamp_mode": timestamp_mode,
        "server_utc_offset_hours": float(server_utc_offset_hours),
        "server_observes_dst": bool(server_observes_dst),
    })
    return frame


def _iso(epoch: int) -> str:
    return pd.to_datetime(int(epoch), unit="s", utc=True).isoformat()


def audit_frame(frame: pd.DataFrame, timeframe: str, *,
                expected_bars: int | None = None,
                symbol_point: float | None = None,
                top_gap_examples: int = 8) -> dict[str, Any]:
    """Report OHLC/time integrity, gaps, coverage, and spread diagnostics."""
    tf = str(timeframe).upper()
    if tf not in TIMEFRAMES:
        raise HistoricalDataError(f"Unsupported timeframe {timeframe!r}")
    if top_gap_examples < 0:
        raise ValueError("top_gap_examples must be >= 0")
    # Prefer canonical UTC time produced by load_timeframe(). For callers
    # auditing a raw MT5 frame directly, fall back to its preserved time_raw.
    timestamp_column = ("time" if "time" in frame.columns else
                        "time_raw" if "time_raw" in frame.columns else None)
    missing = [name for name in ("open", "high", "low", "close")
               if name not in frame.columns]
    if timestamp_column is None:
        missing.insert(0, "time or time_raw")
    if missing:
        raise HistoricalDataError(f"Frame missing columns: {missing}")

    raw_time = pd.to_numeric(frame[timestamp_column], errors="coerce").to_numpy(dtype=float)
    time_invalid = int((~np.isfinite(raw_time)).sum())
    finite = raw_time[np.isfinite(raw_time)]
    non_integer = int((finite != np.floor(finite)).sum())
    valid_time = finite[finite == np.floor(finite)].astype("int64")
    duplicate_count = int(pd.Series(valid_time).duplicated().sum())
    diffs = np.diff(valid_time) if len(valid_time) > 1 else np.array([], dtype=np.int64)
    ordering_errors = int((diffs <= 0).sum())

    seconds = TIMEFRAMES[tf]
    gap_indices = np.flatnonzero(diffs > seconds)
    off_grid = [int(i) for i in gap_indices if int(diffs[i]) % seconds != 0]
    gap_counts = Counter(int(diffs[i]) for i in gap_indices)
    missing_bars = sum(int(diffs[i]) // seconds - 1 for i in gap_indices
                       if int(diffs[i]) % seconds == 0)

    prices = {name: pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
              for name in ("open", "high", "low", "close")}
    o, h, l, c = (prices[name] for name in ("open", "high", "low", "close"))
    matrix = np.column_stack([o, h, l, c])
    missing_ohlc = int((~np.isfinite(matrix).all(axis=1)).sum())
    valid_ohlc = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        & (o > 0) & (h > 0) & (l > 0) & (c > 0)
        & (h >= np.maximum.reduce([o, c, l]))
        & (l <= np.minimum.reduce([o, c, h]))
    )
    invalid_ohlc = int((~valid_ohlc).sum())

    if "spread" not in frame.columns:
        spread_report: dict[str, Any] = {"available": False}
    else:
        spread = pd.to_numeric(frame["spread"], errors="coerce").to_numpy(dtype=float)
        finite_spread = spread[np.isfinite(spread)]
        zero_mask = np.isfinite(spread) & (spread == 0)
        spread_report = {
            "available": True, "missing": int((~np.isfinite(spread)).sum()),
            "negative": int((np.isfinite(spread) & (spread < 0)).sum()),
            "zero": int(zero_mask.sum()),
            "zero_pct": round(float(zero_mask.mean() * 100), 4) if len(zero_mask) else None,
            "median_points": float(np.median(finite_spread)) if len(finite_spread) else None,
            "p90_points": float(np.quantile(finite_spread, .90)) if len(finite_spread) else None,
            "p95_points": float(np.quantile(finite_spread, .95)) if len(finite_spread) else None,
            "p99_points": float(np.quantile(finite_spread, .99)) if len(finite_spread) else None,
            "max_points": float(np.max(finite_spread)) if len(finite_spread) else None,
            "zero_with_positive_tick_volume": None,
        }
        if "tick_volume" in frame.columns:
            volume = pd.to_numeric(frame["tick_volume"], errors="coerce").to_numpy(dtype=float)
            spread_report["zero_with_positive_tick_volume"] = int(
                (zero_mask & np.isfinite(volume) & (volume > 0)).sum())
        if symbol_point is not None and symbol_point > 0:
            for key in ("median", "p95"):
                value = spread_report.get(f"{key}_points")
                spread_report[f"{key}_price_units"] = None if value is None else value * float(symbol_point)

    first = int(valid_time[0]) if len(valid_time) else None
    last = int(valid_time[-1]) if len(valid_time) else None
    examples = []
    for i in sorted(gap_indices.tolist(), key=lambda x: int(diffs[x]), reverse=True)[:top_gap_examples]:
        interval = int(diffs[i])
        examples.append({
            "before_utc": _iso(valid_time[i]), "after_utc": _iso(valid_time[i + 1]),
            "interval_seconds": interval,
            "missing_expected_bars": interval // seconds - 1 if interval % seconds == 0 else None,
        })

    actual_bars = int(len(frame))
    integrity = {
        "time_invalid": time_invalid, "time_non_integer": non_integer,
        "duplicate_timestamps": duplicate_count, "ordering_errors": ordering_errors,
        "missing_ohlc_rows": missing_ohlc, "invalid_ohlc_rows": invalid_ohlc,
        "expected_bars": expected_bars, "actual_bars": actual_bars,
        "metadata_bar_count_matches": None if expected_bars is None else actual_bars == int(expected_bars),
    }
    integrity_pass = (
        time_invalid == 0 and non_integer == 0 and duplicate_count == 0
        and ordering_errors == 0 and missing_ohlc == 0 and invalid_ohlc == 0
        and (expected_bars is None or actual_bars == int(expected_bars))
    )
    return {
        "timeframe": tf, "bars": actual_bars,
        "coverage": {"first_utc": None if first is None else _iso(first),
                      "last_utc": None if last is None else _iso(last),
                      "first_epoch": first, "last_epoch": last},
        "integrity": integrity, "integrity_pass": bool(integrity_pass),
        "gaps": {
            "long_gap_count": int(len(gap_indices)),
            "missing_expected_bars": int(missing_bars),
            "off_grid_gap_count": len(off_grid),
            "most_common_intervals_seconds": [
                {"seconds": k, "count": v} for k, v in gap_counts.most_common(12)],
            "largest_examples": examples,
            "classification": "UNCLASSIFIED_REQUIRES_BROKER_CALENDAR",
        },
        "spread": spread_report,
    }


def audit_dataset(dataset_dir: str | Path, *,
                  timeframes: tuple[str, ...] | list[str] | None = None,
                  timestamp_mode: str = "utc_epoch",
                  server_utc_offset_hours: float = 2.0,
                  server_observes_dst: bool = False) -> dict[str, Any]:
    """Audit selected files one at a time and report their common range."""
    root = _root(dataset_dir)
    metadata = read_metadata(root)
    selected = [str(tf).upper() for tf in (timeframes or tuple(TIMEFRAMES))]
    if len(set(selected)) != len(selected):
        raise HistoricalDataError("Duplicate timeframe requested")
    try:
        point = float(metadata.get("symbol_spec", {}).get("point"))
    except (TypeError, ValueError):
        point = None
    reports: dict[str, Any] = {}
    ranges = []
    for tf in selected:
        entry = (metadata.get("timeframes") or {}).get(tf, {})
        expected = int(entry["bars"]) if isinstance(entry, dict) and entry.get("bars") is not None else None
        frame = load_timeframe(root, tf, timestamp_mode=timestamp_mode,
                                server_utc_offset_hours=server_utc_offset_hours,
                                server_observes_dst=server_observes_dst)
        report = audit_frame(frame, tf, expected_bars=expected, symbol_point=point)
        reports[tf] = report
        first, last = report["coverage"]["first_epoch"], report["coverage"]["last_epoch"]
        if first is not None and last is not None:
            ranges.append((first, last))
    common = None
    if ranges:
        start, end = max(x[0] for x in ranges), min(x[1] for x in ranges)
        common = {"first_utc": _iso(start), "last_utc": _iso(end),
                  "first_epoch": start, "last_epoch": end,
                  "positive_overlap": start <= end}
    return {
        "dataset_dir": str(root.resolve()), "symbol": metadata.get("symbol", "XAUUSD"),
        "captured_at_utc": metadata.get("captured_at_utc"),
        "timestamp_mode": timestamp_mode,
        "timestamp_policy": (
            "Source epoch timestamps interpreted as UTC; no broker offset applied."
            if timestamp_mode == "utc_epoch" else
            "Source epoch timestamps normalized using explicit BrokerClock offset/DST."),
        "server_utc_offset_hours": float(server_utc_offset_hours),
        "server_observes_dst": bool(server_observes_dst), "symbol_point": point,
        "timeframes": reports, "common_range": common,
        "all_integrity_checks_pass": all(x["integrity_pass"] for x in reports.values()),
        "calendar_note": "Gap counts are descriptive only; gaps are not filled or automatically classified.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only audit of exported MT5 history")
    parser.add_argument("dataset_dir")
    parser.add_argument("--timeframes", nargs="+", choices=sorted(TIMEFRAMES), default=list(TIMEFRAMES))
    parser.add_argument("--timestamp-mode", choices=TIMESTAMP_MODES, default="utc_epoch")
    parser.add_argument("--server-utc-offset-hours", type=float, default=2.0)
    parser.add_argument("--server-observes-dst", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = audit_dataset(args.dataset_dir, timeframes=args.timeframes,
                           timestamp_mode=args.timestamp_mode,
                           server_utc_offset_hours=args.server_utc_offset_hours,
                           server_observes_dst=args.server_observes_dst)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        print(f"Audit report saved: {out.resolve()}")
    summary = {
        "all_integrity_checks_pass": report["all_integrity_checks_pass"],
        "common_range": report["common_range"],
        "timeframes": {tf: {"bars": item["bars"],
                               "integrity_pass": item["integrity_pass"],
                               "long_gap_count": item["gaps"]["long_gap_count"],
                               "spread_available": item["spread"]["available"]}
                       for tf, item in report["timeframes"].items()},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["all_integrity_checks_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
