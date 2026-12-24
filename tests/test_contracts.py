from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from contracts import (
    CONTRACT_VERSION,
    AgentReportContract,
    FinalDecision,
    MarketSnapshot,
    RiskDecision,
    SimulationResult,
    TradeProposal,
)


NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def proposal(**overrides):
    values = {
        "proposal_id": "proposal-0001",
        "strategy": "fibonacci",
        "direction": "BUY",
        "created_at": NOW,
        "expires_at": NOW + timedelta(minutes=2),
        "entry": 2500.0,
        "stop_loss": 2495.0,
        "take_profit": [2510.0, 2515.0],
    }
    values.update(overrides)
    return TradeProposal(**values)


def test_contracts_are_versioned_and_reject_unknown_fields():
    snapshot = MarketSnapshot(
        as_of=NOW,
        timeframes={"H1": {"close": 2500.0}},
        macro={"available": True},
    )
    assert snapshot.schema_version == CONTRACT_VERSION
    with pytest.raises(ValidationError):
        MarketSnapshot(as_of=NOW, timeframes={}, unexpected="not allowed")


def test_agent_report_supports_abstention_without_invented_prices():
    report = AgentReportContract(
        agent="fibonacci",
        direction="NONE",
        confidence=25,
        thesis="No confirmed impulse leg",
        abstention_reason="Swing structure is ambiguous",
    )
    assert report.stop_loss is None
    assert report.take_profit == []
    assert report.abstention_reason


def test_trade_proposal_validates_directional_geometry_and_expiry():
    assert proposal().direction == "BUY"
    with pytest.raises(ValidationError):
        proposal(stop_loss=2501.0)
    with pytest.raises(ValidationError):
        proposal(expires_at=NOW)


def test_risk_rejection_requires_machine_readable_reason():
    decision = RiskDecision(approved=False, reasons=["spread_too_wide"], checked_at=NOW)
    assert decision.reasons == ["spread_too_wide"]
    with pytest.raises(ValidationError):
        RiskDecision(approved=False, checked_at=NOW)


def test_insufficient_simulation_data_cannot_publish_probabilities():
    result = SimulationResult(status="INSUFFICIENT_DATA", sample_size=0)
    assert result.probability_tp1_before_sl is None
    with pytest.raises(ValidationError):
        SimulationResult(
            status="INSUFFICIENT_DATA",
            sample_size=0,
            probability_tp1_before_sl=0.72,
        )


def test_final_decision_enforces_red_team_and_risk_vetoes():
    trade = proposal()
    with pytest.raises(ValidationError):
        FinalDecision(
            decision="BUY",
            confidence=80,
            rationale="Setup looks good",
            proposal=trade,
            red_team_blocked=True,
        )
    with pytest.raises(ValidationError):
        FinalDecision(
            decision="SELL",
            confidence=80,
            rationale="Setup looks good",
            proposal=proposal(direction="SELL", entry=2500, stop_loss=2505, take_profit=[2490]),
            risk_approved=False,
        )


def test_executable_decision_requires_proposal():
    with pytest.raises(ValidationError):
        FinalDecision(decision="BUY", confidence=70, rationale="Buy")
    wait = FinalDecision(decision="WAIT", confidence=45, rationale="Wait for confirmation")
    assert wait.proposal is None
