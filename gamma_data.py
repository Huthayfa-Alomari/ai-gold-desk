"""Strict CSV ingestion for timestamped options-chain snapshots.

This is a file adapter, not a live market-data provider. It fails closed on
stale, mixed-time, incomplete, or undersized snapshots.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from gamma_exposure import GammaDataError, Option, analyze_options, implied_volatility_black76


REQUIRED_COLUMNS = {
    "snapshot_utc", "expiration_utc", "strike", "option_type",
    "open_interest", "multiplier", "dealer_position",
}


class SnapshotError(ValueError):
    """Raised when an options snapshot cannot be trusted for analysis."""


@dataclass(frozen=True)
class SnapshotReport:
    source: str
    snapshot_utc: str
    age_seconds: int
    contract_count: int
    analysis: dict
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "snapshot_utc": self.snapshot_utc,
            "age_seconds": self.age_seconds,
            "contract_count": self.contract_count,
            "analysis": self.analysis,
            "warnings": list(self.warnings),
            "execution_eligible": False,
        }


def _timestamp(value: str, field: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"{field} must be an ISO-8601 timestamp.") from exc
    if dt.tzinfo is None:
        raise SnapshotError(f"{field} must include a timezone.")
    return dt.astimezone(timezone.utc)


def load_snapshot(
    path: str | Path,
    spot: float,
    *,
    now: datetime | None = None,
    max_age_seconds: int = 1800,
    min_contracts: int = 5,
    pricing_model: str = "black76",
) -> SnapshotReport:
    """Load one CSV snapshot and calculate GEX after strict validation."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise SnapshotError("now must be timezone-aware.")
    if max_age_seconds <= 0 or min_contracts < 1:
        raise SnapshotError("max_age_seconds and min_contracts must be positive.")

    file_path = Path(path)
    try:
        with file_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            headers = set(reader.fieldnames or [])
            missing = REQUIRED_COLUMNS - headers
            if missing:
                raise SnapshotError("Missing columns: " + ", ".join(sorted(missing)))
            if "implied_volatility" not in headers and not {"bid_price", "ask_price"}.issubset(headers):
                raise SnapshotError("Provide implied_volatility or both bid_price and ask_price columns.")
            rows = list(reader)
    except OSError as exc:
        raise SnapshotError(f"Cannot read options snapshot: {exc}") from exc

    if not rows:
        raise SnapshotError("Options snapshot contains no contracts.")

    snapshots = {_timestamp(row["snapshot_utc"], "snapshot_utc") for row in rows}
    if len(snapshots) != 1:
        raise SnapshotError("All rows must belong to the same snapshot timestamp.")
    snapshot_time = snapshots.pop()
    age = int((now.astimezone(timezone.utc) - snapshot_time).total_seconds())
    if age < -60:
        raise SnapshotError("Snapshot timestamp is in the future.")
    if age > max_age_seconds:
        raise SnapshotError(
            f"Stale snapshot: {age}s old; maximum allowed is {max_age_seconds}s."
        )

    sources = {row.get("source", "").strip() for row in rows}
    sources.discard("")
    if len(sources) > 1:
        raise SnapshotError("All rows must identify the same source.")
    source = next(iter(sources), "UNSPECIFIED_SOURCE")

    options = []
    for row_number, row in enumerate(rows, start=2):
        try:
            expiry = _timestamp(row["expiration_utc"], "expiration_utc")
            strike = float(row["strike"])
            option_type = row["option_type"].strip().lower()
            open_interest = float(row["open_interest"])
            multiplier = float(row["multiplier"])
            dealer_position = row["dealer_position"].strip().lower()
            rate = float(row.get("risk_free_rate") or 0.0)
            iv_text = (row.get("implied_volatility") or "").strip()
            if iv_text:
                iv = float(iv_text)
            else:
                if pricing_model != "black76":
                    raise SnapshotError("Bid/ask IV inference currently requires pricing_model='black76'.")
                bid, ask = float(row["bid_price"]), float(row["ask_price"])
                if bid < 0 or ask <= 0 or ask < bid:
                    raise SnapshotError("Invalid option bid/ask quote.")
                provisional = Option(expiry, strike, option_type, open_interest, 0.20,
                                     multiplier, dealer_position, rate)
                iv = implied_volatility_black76((bid + ask) / 2.0, spot, provisional, snapshot_time)
            options.append(Option(
                expiration_utc=expiry,
                strike=strike,
                option_type=option_type,
                open_interest=open_interest,
                implied_volatility=iv,
                multiplier=multiplier,
                dealer_position=dealer_position,
                risk_free_rate=rate,
            ))
        except (ValueError, TypeError, KeyError, GammaDataError) as exc:
            raise SnapshotError(f"Invalid contract on CSV row {row_number}: {exc}") from exc

    active = [o for o in options if o.expiration_utc > now and o.open_interest > 0]
    if len(active) < min_contracts:
        raise SnapshotError(
            f"Insufficient active contracts: {len(active)}; minimum is {min_contracts}."
        )

    try:
        result = analyze_options(active, spot, snapshot_time, pricing_model=pricing_model)
    except GammaDataError as exc:
        raise SnapshotError(str(exc)) from exc

    return SnapshotReport(
        source=source,
        snapshot_utc=snapshot_time.isoformat(),
        age_seconds=max(0, age),
        contract_count=len(active),
        analysis=result.to_dict(),
        warnings=(
            "CSV snapshot only; this adapter does not fetch live market data.",
            "Dealer positioning is scenario/input data and is not inferred from open interest.",
            "This report is informational and is never eligible to authorize trade execution.",
        ),
    )
