"""Historical Bid/Ask tick archive reader and point-in-time quote provider.

The provider is deliberately read-only. It never interpolates, sorts, or
forward-fills quotes. A quote lookup is strictly as-of the requested
millisecond and is rejected when stale or when the latest event is invalid.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

TICK_COLUMNS = (
    "time_msc", "time_utc", "time", "bid", "ask", "last", "volume",
    "volume_real", "flags", "spread_points", "quote_valid",
    "bid_changed", "ask_changed",
)
QUOTE_COLUMNS = ("time_msc", "bid", "ask", "flags")
BID_FLAG = 2
ASK_FLAG = 4


class TickDataError(ValueError):
    """Tick archive is missing, invalid, unordered, or ambiguous."""


@dataclass(frozen=True)
class TickQuote:
    time_msc: int
    bid: float
    ask: float
    spread_points: float
    flags: int
    age_ms: int

    def executable_price(self, order_side: str) -> float:
        """Return the executable side of the quote: BUY at ask, SELL at bid."""
        side = str(order_side).upper()
        if side == "BUY":
            return self.ask
        if side == "SELL":
            return self.bid
        raise TickDataError("order_side must be BUY or SELL")


def _positive_point(point: float) -> float:
    try:
        value = float(point)
    except (TypeError, ValueError) as exc:
        raise TickDataError("symbol point must be numeric and positive") from exc
    if not np.isfinite(value) or value <= 0:
        raise TickDataError("symbol point must be numeric and positive")
    return value


def prepare_tick_frame(frame: pd.DataFrame, point: float) -> pd.DataFrame:
    """Validate ordering and add canonical quote diagnostics without dropping rows.

    Equal millisecond timestamps are allowed and retain source order. Multiple
    quote updates can legitimately share one millisecond. Invalid/empty-book
    rows are retained with quote_valid=False so callers can fail closed.
    """
    point_value = _positive_point(point)
    missing = [column for column in QUOTE_COLUMNS if column not in frame.columns]
    if missing:
        raise TickDataError(f"tick frame missing columns: {missing}")

    result = frame.copy()
    time_values = pd.to_numeric(result["time_msc"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(time_values).all():
        raise TickDataError("time_msc contains non-finite or missing values")
    if (time_values < 0).any() or (time_values != np.floor(time_values)).any():
        raise TickDataError("time_msc must contain non-negative integer milliseconds")
    times = time_values.astype("int64")
    if len(times) > 1 and (np.diff(times) < 0).any():
        raise TickDataError("tick timestamps are not ordered; refusing to sort source data")

    for column in ("bid", "ask"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["flags"] = pd.to_numeric(result["flags"], errors="coerce")
    if result["flags"].isna().any():
        raise TickDataError("flags contains missing or non-numeric values")
    if ((result["flags"] < 0) | (result["flags"] % 1 != 0)).any():
        raise TickDataError("flags must contain non-negative integers")

    bid = result["bid"].to_numpy(dtype=float)
    ask = result["ask"].to_numpy(dtype=float)
    valid = (
        np.isfinite(bid) & np.isfinite(ask)
        & (bid > 0) & (ask > 0) & (ask >= bid)
    )

    result["time_msc"] = times
    result["time"] = times // 1000
    result["time_utc"] = pd.to_datetime(times, unit="ms", utc=True)
    result["flags"] = result["flags"].astype("int64")
    result["quote_valid"] = valid
    spread = np.full(len(result), np.nan, dtype=float)
    spread[valid] = (ask[valid] - bid[valid]) / point_value
    result["spread_points"] = spread
    flag_values = result["flags"].to_numpy(dtype="int64")
    result["bid_changed"] = (flag_values & BID_FLAG) != 0
    result["ask_changed"] = (flag_values & ASK_FLAG) != 0
    return result


def audit_tick_frame(frame: pd.DataFrame, point: float) -> dict:
    """Summarize raw tick integrity and quote quality; no rows are repaired."""
    prepared = prepare_tick_frame(frame, point)
    times = prepared["time_msc"].to_numpy(dtype="int64")
    spreads = prepared.loc[prepared["quote_valid"], "spread_points"].to_numpy(dtype=float)
    valid = prepared["quote_valid"].to_numpy(dtype=bool)
    return {
        "rows": int(len(prepared)),
        "time_order_errors": 0,
        "same_millisecond_rows": int(len(times) - len(np.unique(times))),
        "valid_quote_rows": int(valid.sum()),
        "invalid_quote_rows": int((~valid).sum()),
        "zero_spread_rows": int((spreads == 0).sum()),
        "spread_points": {
            "min": None if not len(spreads) else float(np.min(spreads)),
            "median": None if not len(spreads) else float(np.median(spreads)),
            "p95": None if not len(spreads) else float(np.quantile(spreads, 0.95)),
            "max": None if not len(spreads) else float(np.max(spreads)),
        },
        "first_time_msc": None if not len(times) else int(times[0]),
        "last_time_msc": None if not len(times) else int(times[-1]),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def day_shard_path(root: str | Path, symbol: str, day: date) -> Path:
    """Canonical location: ROOT/SYMBOL/YYYY-MM/SYMBOL_YYYY-MM-DD.csv.gz."""
    month = day.strftime("%Y-%m")
    return Path(root) / symbol / month / f"{symbol}_{day.isoformat()}.csv.gz"


def day_metadata_path(shard_path: str | Path) -> Path:
    path = Path(shard_path)
    if not path.name.endswith(".csv.gz"):
        raise TickDataError(f"unexpected tick shard filename: {path.name}")
    return path.with_name(path.name[:-7] + ".meta.json")


class TickQuoteStore:
    """In-memory point-in-time quote window loaded from verified daily shards.

    Load only the date range needed by one research run; do not load the full
    multi-year archive into memory by default.
    """

    def __init__(self, frame: pd.DataFrame, point: float):
        self.point = _positive_point(point)
        self.frame = prepare_tick_frame(frame, self.point)
        self._times = self.frame["time_msc"].to_numpy(dtype="int64")
        self._valid = self.frame["quote_valid"].to_numpy(dtype=bool)
        self._bid = self.frame["bid"].to_numpy(dtype=float)
        self._ask = self.frame["ask"].to_numpy(dtype=float)
        self._spread = self.frame["spread_points"].to_numpy(dtype=float)
        self._flags = self.frame["flags"].to_numpy(dtype="int64")

    @classmethod
    def from_files(
        cls, paths: Iterable[str | Path], point: float, *,
        verify_metadata: bool = True,
    ) -> "TickQuoteStore":
        files = [Path(path) for path in paths]
        if not files:
            raise TickDataError("no tick shard files supplied")
        frames = []
        archive_identity = None
        for path in files:
            if not path.is_file():
                raise TickDataError(f"tick shard not found: {path}")
            metadata = None
            if verify_metadata:
                metadata_path = day_metadata_path(path)
                if not metadata_path.is_file():
                    raise TickDataError(f"tick metadata not found: {metadata_path}")
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise TickDataError(f"could not read {metadata_path}: {exc}") from exc
                if metadata.get("sha256") != _sha256(path):
                    raise TickDataError(f"SHA-256 mismatch for {path.name}")
                identity = (
                    metadata.get("symbol"), metadata.get("mode"),
                    float(metadata.get("point", -1)),
                )
                if archive_identity is None:
                    archive_identity = identity
                elif identity != archive_identity:
                    raise TickDataError("tick shards mix symbols, modes, or point sizes")
                if not np.isclose(identity[2], _positive_point(point), rtol=0, atol=1e-12):
                    raise TickDataError("tick shard point does not match requested point")
            try:
                part = pd.read_csv(path)
            except Exception as exc:
                raise TickDataError(f"could not read {path}: {exc}") from exc
            if metadata is not None and int(metadata.get("rows", -1)) != len(part):
                raise TickDataError(f"row-count mismatch for {path.name}")
            if len(part):
                frames.append(part)
        if not frames:
            empty = pd.DataFrame(columns=list(QUOTE_COLUMNS)).astype({
                "time_msc": "int64", "bid": "float64",
                "ask": "float64", "flags": "int64",
            })
            return cls(empty, point)
        combined = pd.concat(frames, ignore_index=True)
        return cls(combined, point)

    @classmethod
    def from_directory(
        cls, root: str | Path, symbol: str, start_date: str | date,
        end_date: str | date, point: float,
    ) -> "TickQuoteStore":
        """Load an inclusive calendar date range; every daily shard must exist."""
        start = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
        end = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
        if end < start:
            raise TickDataError("end_date must be on or after start_date")
        paths = []
        current = start
        while current <= end:
            path = day_shard_path(root, symbol, current)
            if not path.is_file():
                raise TickDataError(f"tick shard missing for {current}: {path}")
            paths.append(path)
            current += timedelta(days=1)
        return cls.from_files(paths, point, verify_metadata=True)

    def quote_at_or_before(
        self, timestamp_ms: int, *, max_age_ms: int,
    ) -> TickQuote | None:
        """Return the latest quote at/before time; future ticks are never visible.

        A latest invalid quote represents an empty/invalid book and blocks
        fallback to an older quote. A quote older than max_age_ms is stale.
        """
        try:
            target_value = float(timestamp_ms)
            max_age_value = float(max_age_ms)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TickDataError("timestamp_ms and max_age_ms must be integers") from exc
        if (
            not np.isfinite(target_value) or not np.isfinite(max_age_value)
            or target_value != np.floor(target_value)
            or max_age_value != np.floor(max_age_value)
        ):
            raise TickDataError("timestamp_ms and max_age_ms must be integers")
        target, max_age = int(target_value), int(max_age_value)
        if target < 0 or max_age < 0:
            raise TickDataError("timestamp_ms and max_age_ms must be non-negative")
        index = int(np.searchsorted(self._times, target, side="right")) - 1
        if index < 0:
            return None
        age = target - int(self._times[index])
        if age > max_age or not bool(self._valid[index]):
            return None
        return TickQuote(
            time_msc=int(self._times[index]),
            bid=float(self._bid[index]),
            ask=float(self._ask[index]),
            spread_points=float(self._spread[index]),
            flags=int(self._flags[index]),
            age_ms=age,
        )

    def execution_price(
        self, timestamp_ms: int, order_side: str, *, max_age_ms: int,
    ) -> tuple[float, TickQuote] | None:
        """Return (executable price, quote) for a BUY or SELL order."""
        quote = self.quote_at_or_before(timestamp_ms, max_age_ms=max_age_ms)
        if quote is None:
            return None
        return quote.executable_price(order_side), quote
