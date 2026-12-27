"""Read-only adapter for a precomputed, timestamped Gamma Exposure report.

The options CSV/CLI remains the source of analytics. This adapter exposes a
strictly informational subset to the committee and can never authorize orders.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path


class GammaReportError(ValueError):
    """Raised when a GEX report is stale, malformed, or unsafe to consume."""


def load_gamma_report(
    path: str | Path,
    *,
    now: datetime | None = None,
    max_age_seconds: int = 1800,
) -> dict:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise GammaReportError("now must be timezone-aware")
    if max_age_seconds <= 0:
        raise GammaReportError("max_age_seconds must be positive")
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GammaReportError("report cannot be read") from exc
    if not isinstance(report, dict) or report.get("execution_eligible") is not False:
        raise GammaReportError("report must explicitly declare execution_eligible=false")
    try:
        snapshot = datetime.fromisoformat(
            str(report["snapshot_utc"]).replace("Z", "+00:00")
        )
        analysis = report["analysis"]
        count = int(report["contract_count"])
        underlying = float(analysis["underlying_price"])
        net = float(analysis["net_gex_usd_per_1pct"])
        positive = float(analysis["positive_gex_usd_per_1pct"])
        negative = float(analysis["negative_gex_usd_per_1pct"])
        pricing_model = str(analysis["pricing_model"])
        regime = str(analysis["regime"])
        quality = str(analysis["data_quality"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise GammaReportError("report schema is incomplete") from exc
    if snapshot.tzinfo is None:
        raise GammaReportError("snapshot timestamp must include timezone")
    age = (now.astimezone(timezone.utc) - snapshot.astimezone(timezone.utc)).total_seconds()
    if age < -60 or age > max_age_seconds:
        raise GammaReportError("report is future-dated or stale")
    if count < 1 or not all(math.isfinite(x) for x in (underlying, net, positive, negative)):
        raise GammaReportError("report contains invalid numeric values")
    if underlying <= 0 or pricing_model != "black76" or quality != "SCENARIO_BASED":
        raise GammaReportError("report must use scenario-based Black-76 futures analytics")
    if positive < 0 or negative > 0 or abs(net - (positive + negative)) > max(0.01, abs(net) * 1e-6):
        raise GammaReportError("report GEX components are inconsistent")
    if regime not in {"POSITIVE_GAMMA", "NEGATIVE_GAMMA", "NEUTRAL_GAMMA"}:
        raise GammaReportError("unknown gamma regime")

    def optional_level(key: str):
        value = analysis.get(key)
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GammaReportError(f"invalid {key}") from exc
        if not math.isfinite(number) or number <= 0:
            raise GammaReportError(f"invalid {key}")
        return number

    return {
        "available": True,
        "snapshot_utc": snapshot.astimezone(timezone.utc).isoformat(),
        "age_seconds": max(0, int(age)),
        "contract_count": count,
        "underlying_price": underlying,
        "pricing_model": pricing_model,
        "net_gex_usd_per_1pct": net,
        "positive_gex_usd_per_1pct": positive,
        "negative_gex_usd_per_1pct": negative,
        "regime": regime,
        "gamma_flip": optional_level("gamma_flip"),
        "call_wall_strike": optional_level("call_wall_strike"),
        "put_wall_strike": optional_level("put_wall_strike"),
        "data_quality": quality,
        "execution_eligible": False,
        "interpretation": "Scenario-based research evidence only; never an execution signal.",
    }
