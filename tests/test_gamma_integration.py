import json
from datetime import datetime, timedelta, timezone

import pytest

from gamma_integration import GammaReportError, load_gamma_report


UTC = timezone.utc


def report(snapshot):
    return {
        "snapshot_utc": snapshot.isoformat(),
        "contract_count": 12,
        "execution_eligible": False,
        "analysis": {
            "underlying_price": 2650.0,
            "pricing_model": "black76",
            "net_gex_usd_per_1pct": 120000.0,
            "positive_gex_usd_per_1pct": 180000.0,
            "negative_gex_usd_per_1pct": -60000.0,
            "regime": "POSITIVE_GAMMA",
            "gamma_flip": 2600.0,
            "call_wall_strike": 2700.0,
            "put_wall_strike": 2550.0,
            "data_quality": "SCENARIO_BASED",
        },
    }


def write_report(tmp_path, value):
    path = tmp_path / "gex.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_valid_report_is_whitelisted_and_non_executable(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    result = load_gamma_report(write_report(tmp_path, report(now - timedelta(minutes=5))), now=now)
    assert result["available"] is True
    assert result["regime"] == "POSITIVE_GAMMA"
    assert result["execution_eligible"] is False
    assert "source" not in result


def test_stale_report_rejected(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    with pytest.raises(GammaReportError, match="stale"):
        load_gamma_report(write_report(tmp_path, report(now - timedelta(hours=1))), now=now)


def test_future_report_rejected(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    with pytest.raises(GammaReportError, match="future-dated"):
        load_gamma_report(write_report(tmp_path, report(now + timedelta(minutes=5))), now=now)


def test_report_cannot_claim_execution_eligibility(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    value = report(now)
    value["execution_eligible"] = True
    with pytest.raises(GammaReportError, match="execution_eligible=false"):
        load_gamma_report(write_report(tmp_path, value), now=now)


def test_spot_model_not_accepted_for_futures_committee_context(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    value = report(now)
    value["analysis"]["pricing_model"] = "black_scholes"
    with pytest.raises(GammaReportError, match="Black-76"):
        load_gamma_report(write_report(tmp_path, value), now=now)


def test_non_finite_gex_rejected(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    value = report(now)
    value["analysis"]["net_gex_usd_per_1pct"] = float("nan")
    with pytest.raises(GammaReportError, match="numeric"):
        load_gamma_report(write_report(tmp_path, value), now=now)


def test_inconsistent_gex_components_rejected(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    value = report(now)
    value["analysis"]["net_gex_usd_per_1pct"] = 999999.0
    with pytest.raises(GammaReportError, match="inconsistent"):
        load_gamma_report(write_report(tmp_path, value), now=now)


def test_invalid_optional_level_rejected(tmp_path):
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    value = report(now)
    value["analysis"]["call_wall_strike"] = "not-a-number"
    with pytest.raises(GammaReportError, match="call_wall_strike"):
        load_gamma_report(write_report(tmp_path, value), now=now)
