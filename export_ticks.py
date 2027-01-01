"""Chunked, resumable MT5 historical tick exporter.

Exports one UTC calendar day per compressed shard. The default INFO mode
stores Bid/Ask quote changes (with full quote snapshots); ALL is available
when the complete terminal tick stream is required. No login, order, or
trading operation is performed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tick_data import day_metadata_path, day_shard_path

UTC = timezone.utc
EXPORT_COLUMNS = (
    "sequence", "time_msc", "time_utc", "time", "bid", "ask", "last",
    "volume", "volume_real", "flags", "spread_points", "quote_valid",
    "bid_changed", "ask_changed",
)


class TickExportError(RuntimeError):
    """MT5 export failed or an existing archive is inconsistent."""


def parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected ISO date YYYY-MM-DD, got {value!r}"
        ) from exc


def utc_day_bounds(day: date) -> tuple[datetime, datetime, int, int]:
    """Return UTC-aware [start, end) boundaries in datetime and epoch ms."""
    start = datetime.combine(day, time.min, tzinfo=UTC)
    end = start + timedelta(days=1)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    return start, end, start_ms, end_ms


def normalize_raw_ticks(
    raw: Any, point: float, start_ms: int, end_ms: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convert MT5 named tick records into a stable, validated daily schema.

    Records outside [start_ms, end_ms) are excluded because MT5 range requests
    include boundary values. Source ordering is preserved; equal milliseconds
    are allowed, decreasing timestamps are not.
    """
    if not np.isfinite(float(point)) or float(point) <= 0:
        raise TickExportError("symbol point must be positive and finite")
    if raw is None:
        raise TickExportError("MT5 returned None; inspect mt5.last_error()")

    frame = pd.DataFrame(raw)
    source_rows = int(len(frame))
    if source_rows == 0:
        empty = pd.DataFrame(columns=EXPORT_COLUMNS)
        for column, dtype in (
            ("sequence", "int64"), ("time_msc", "int64"), ("time", "int64"),
            ("bid", "float64"), ("ask", "float64"), ("last", "float64"),
            ("volume", "float64"), ("volume_real", "float64"),
            ("flags", "int64"), ("spread_points", "float64"),
            ("quote_valid", "bool"), ("bid_changed", "bool"),
            ("ask_changed", "bool"),
        ):
            empty[column] = empty[column].astype(dtype)
        return empty, {"source_rows": 0, "out_of_range_rows": 0}

    if "time_msc" not in frame.columns:
        if "time" not in frame.columns:
            raise TickExportError("MT5 tick records have neither time_msc nor time")
        seconds = pd.to_numeric(frame["time"], errors="coerce")
        frame["time_msc"] = seconds * 1000

    times = pd.to_numeric(frame["time_msc"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(times).all() or (times < 0).any() or (times != np.floor(times)).any():
        raise TickExportError("MT5 returned invalid time_msc values")
    times = times.astype("int64")
    if len(times) > 1 and (np.diff(times) < 0).any():
        raise TickExportError("MT5 tick history is not ordered; refusing to sort")

    mask = (times >= int(start_ms)) & (times < int(end_ms))
    out_of_range = int((~mask).sum())
    frame = frame.loc[mask].copy()
    times = times[mask]

    for column in ("bid", "ask", "last", "volume", "volume_real", "flags"):
        if column not in frame.columns:
            frame[column] = 0
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame["flags"].isna().any() or (
        (frame["flags"] < 0) | (frame["flags"] % 1 != 0)
    ).any():
        raise TickExportError("MT5 returned invalid tick flags")

    bid = frame["bid"].to_numpy(dtype=float)
    ask = frame["ask"].to_numpy(dtype=float)
    valid = (
        np.isfinite(bid) & np.isfinite(ask)
        & (bid > 0) & (ask > 0) & (ask >= bid)
    )
    spread = np.full(len(frame), np.nan, dtype=float)
    spread[valid] = (ask[valid] - bid[valid]) / float(point)
    flags = frame["flags"].to_numpy(dtype="int64")

    frame["sequence"] = np.arange(len(frame), dtype="int64")
    frame["time_msc"] = times
    frame["time"] = times // 1000
    frame["time_utc"] = [
        datetime.fromtimestamp(int(value) / 1000, tz=UTC).isoformat(timespec="milliseconds")
        for value in times
    ]
    frame["flags"] = flags
    frame["spread_points"] = spread
    frame["quote_valid"] = valid
    frame["bid_changed"] = (flags & 2) != 0
    frame["ask_changed"] = (flags & 4) != 0

    result = frame.loc[:, EXPORT_COLUMNS].reset_index(drop=True)
    return result, {
        "source_rows": source_rows,
        "out_of_range_rows": out_of_range,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".partial")
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.write_text(rendered + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _stats(frame: pd.DataFrame) -> dict:
    valid = frame.loc[frame["quote_valid"], "spread_points"].to_numpy(dtype=float)
    times = frame["time_msc"].to_numpy(dtype="int64")
    return {
        "rows": int(len(frame)),
        "valid_quote_rows": int(frame["quote_valid"].sum()),
        "invalid_quote_rows": int((~frame["quote_valid"]).sum()),
        "zero_spread_rows": int((valid == 0).sum()),
        "first_time_msc": None if not len(times) else int(times[0]),
        "last_time_msc": None if not len(times) else int(times[-1]),
        "same_millisecond_rows": int(len(times) - len(np.unique(times))),
        "spread_points": {
            "min": None if not len(valid) else float(np.min(valid)),
            "median": None if not len(valid) else float(np.median(valid)),
            "p95": None if not len(valid) else float(np.quantile(valid, 0.95)),
            "max": None if not len(valid) else float(np.max(valid)),
        },
    }


def _load_existing_shard(path: Path) -> dict | None:
    meta_path = day_metadata_path(path)
    if not path.exists() and not meta_path.exists():
        return None
    if not path.is_file() or not meta_path.is_file():
        raise TickExportError(
            f"incomplete existing shard {path}; rerun with --overwrite to replace it"
        )
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TickExportError(f"invalid metadata for {path.name}: {exc}") from exc
    if metadata.get("sha256") != _sha256(path):
        raise TickExportError(f"SHA-256 mismatch for existing shard {path.name}")
    return metadata


def export_day(
    mt5_api: Any, symbol: str, day: date, output_root: str | Path, *,
    point: float, digits: int, mode: str = "info", overwrite: bool = False,
    terminal_version: Any = None, terminal_name: str | None = None,
) -> dict:
    """Export one UTC day to an atomic compressed shard; existing files resume."""
    if mode not in {"info", "all"}:
        raise TickExportError("mode must be info or all")
    point = float(point)
    if not np.isfinite(point) or point <= 0:
        raise TickExportError("symbol point must be positive and finite")

    path = day_shard_path(output_root, symbol, day)
    meta_path = day_metadata_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = _load_existing_shard(path)
    if existing is not None and not overwrite:
        if existing.get("symbol") != symbol or existing.get("date") != day.isoformat():
            raise TickExportError(f"existing shard metadata mismatch: {path.name}")
        if existing.get("mode") != mode:
            raise TickExportError(
                f"{path.name} was exported in mode={existing.get('mode')}; "
                "use --overwrite to change the tick mode"
            )
        if not np.isclose(float(existing.get("point", -1)), point, rtol=0, atol=1e-12):
            raise TickExportError(f"{path.name} was exported with a different point size")
        return {**existing, "status": "skipped_existing"}

    temporary = path.with_name(path.name + ".partial")
    temporary_meta = meta_path.with_name(meta_path.name + ".partial")
    if not overwrite and (temporary.exists() or temporary_meta.exists()):
        raise TickExportError(
            f"interrupted partial export exists for {path.name}; use --overwrite to restart"
        )

    start, end, start_ms, end_ms = utc_day_bounds(day)
    api_flag = (
        mt5_api.COPY_TICKS_INFO if mode == "info" else mt5_api.COPY_TICKS_ALL
    )
    raw = mt5_api.copy_ticks_range(symbol, start, end, api_flag)
    if raw is None:
        raise TickExportError(
            f"copy_ticks_range failed for {day.isoformat()}: {mt5_api.last_error()}"
        )

    frame, request_stats = normalize_raw_ticks(raw, point, start_ms, end_ms)
    stats = _stats(frame)

    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False, lineterminator="\n")
        checksum = _sha256(temporary)
        metadata = {
            "schema_version": 1,
            "symbol": symbol,
            "date": day.isoformat(),
            "mode": mode,
            "mt5_flag": int(api_flag),
            "point": point,
            "digits": int(digits),
            "timestamp_unit": "unix_epoch_milliseconds",
            "timezone": "UTC",
            "interval": "[day_start, next_day_start)",
            "day_start_utc": start.isoformat(),
            "day_end_utc_exclusive": end.isoformat(),
            "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "terminal_version": terminal_version,
            "terminal_name": terminal_name,
            **request_stats,
            **stats,
            "sha256": checksum,
            "file_bytes": int(temporary.stat().st_size),
        }
        rendered = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
        temporary_meta.write_text(rendered + "\n", encoding="utf-8")
        os.replace(temporary, path)
        os.replace(temporary_meta, meta_path)
    except Exception:
        # Keep .partial files for diagnosis. A later retry must explicitly use
        # --overwrite rather than silently discarding an interrupted export.
        raise

    return {**metadata, "status": "exported"}


def export_range(
    mt5_api: Any, symbol: str, start_date: date, end_date: date,
    output_root: str | Path, *, point: float, digits: int,
    mode: str = "info", overwrite: bool = False,
    terminal_version: Any = None, terminal_name: str | None = None,
) -> dict:
    """Export an inclusive date range, one UTC day at a time, updating manifest."""
    if end_date < start_date:
        raise TickExportError("end_date must be on or after start_date")
    if mode not in {"info", "all"}:
        raise TickExportError("mode must be info or all")

    symbol_root = Path(output_root) / symbol
    symbol_root.mkdir(parents=True, exist_ok=True)
    manifest_path = symbol_root / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TickExportError(f"invalid tick manifest: {exc}") from exc
        if (
            manifest.get("symbol") != symbol
            or manifest.get("mode") != mode
            or not np.isclose(float(manifest.get("point", -1)), float(point),
                              rtol=0, atol=1e-12)
        ):
            raise TickExportError(
                "existing manifest symbol/mode/point differs; use a separate "
                "output directory or explicitly reconcile the archive"
            )
    else:
        manifest = {
            "schema_version": 1,
            "symbol": symbol,
            "mode": mode,
            "point": float(point),
            "digits": int(digits),
            "timestamp_unit": "unix_epoch_milliseconds",
            "timezone": "UTC",
            "days": {},
        }

    current = start_date
    while current <= end_date:
        result = export_day(
            mt5_api, symbol, current, output_root, point=point, digits=digits,
            mode=mode, overwrite=overwrite, terminal_version=terminal_version,
            terminal_name=terminal_name,
        )
        manifest["days"][current.isoformat()] = {
            "status": "complete",
            "file": str(day_shard_path(output_root, symbol, current).relative_to(Path(output_root))),
            "meta_file": str(day_metadata_path(
                day_shard_path(output_root, symbol, current)
            ).relative_to(Path(output_root))),
            "rows": int(result["rows"]),
            "valid_quote_rows": int(result["valid_quote_rows"]),
            "sha256": result["sha256"],
        }
        _atomic_json(manifest_path, manifest)
        print(
            f"{current.isoformat()} rows={result['rows']} "
            f"valid_quotes={result['valid_quote_rows']} status={result['status']}"
        )
        current += timedelta(days=1)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export MT5 Bid/Ask ticks into resumable daily gzip shards"
    )
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--start-date", required=True, type=parse_iso_date)
    parser.add_argument("--end-date", required=True, type=parse_iso_date,
                        help="inclusive UTC calendar date")
    parser.add_argument("--mode", choices=("info", "all"), default="info",
                        help="info=Bid/Ask changes (recommended); all=all ticks")
    parser.add_argument("--output", default="data/ticks")
    parser.add_argument("--terminal-path", default=None)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing daily shards after verification")
    args = parser.parse_args()

    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise SystemExit(
            "MetaTrader5 package is required in the local Windows environment"
        ) from exc

    initialized = (
        mt5.initialize(args.terminal_path)
        if args.terminal_path else mt5.initialize()
    )
    if not initialized:
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        if not mt5.symbol_select(args.symbol, True):
            raise SystemExit(f"symbol_select failed: {mt5.last_error()}")
        info = mt5.symbol_info(args.symbol)
        if info is None or not np.isfinite(float(info.point)) or float(info.point) <= 0:
            raise SystemExit(f"symbol_info unavailable/invalid for {args.symbol}")
        terminal = mt5.terminal_info()
        version = mt5.version()
        export_range(
            mt5, args.symbol, args.start_date, args.end_date, args.output,
            point=float(info.point), digits=int(info.digits), mode=args.mode,
            overwrite=args.overwrite,
            terminal_version=None if version is None else list(version),
            terminal_name=None if terminal is None else str(terminal.name),
        )
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
