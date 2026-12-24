from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from committee import build_final_decision
from contracts import FinalDecision


def chair(**overrides):
    result = {
        "direction": "BUY",
        "confidence": 82,
        "entry_reference": 2500.0,
        "stop_loss": 2490.0,
        "take_profit": 2520.0,
        "rationale": "Confirmed bullish structure with aligned trend evidence",
        "dissent": "Mean reversion agent prefers waiting",
    }
    result.update(overrides)
    return result


def test_valid_chair_trade_becomes_contract_backed_proposal():
    result = build_final_decision(chair(), {"should_block": False})
    decision = FinalDecision.model_validate(result)

    assert decision.decision == "BUY"
    assert decision.proposal is not None
    assert decision.proposal.direction == "BUY"
    assert decision.proposal.entry == 2500.0
    assert decision.proposal.stop_loss == 2490.0
    assert decision.proposal.take_profit == [2520.0]
    assert decision.proposal.expires_at > decision.proposal.created_at


def test_red_team_block_becomes_wait_without_proposal():
    result = build_final_decision(
        chair(),
        {"should_block": True, "conclusion": "Unresolved data integrity issue"},
    )
    decision = FinalDecision.model_validate(result)

    assert decision.decision == "WAIT"
    assert decision.red_team_blocked is True
    assert decision.proposal is None


def test_invalid_trade_geometry_fails_closed_to_wait():
    result = build_final_decision(chair(stop_loss=2501.0), {"should_block": False})
    decision = FinalDecision.model_validate(result)

    assert decision.decision == "WAIT"
    assert decision.proposal is None
    assert "fail-closed" in decision.rationale


def test_missing_entry_or_target_never_creates_trade_proposal():
    result = build_final_decision(
        chair(entry_reference=0, take_profit=0),
        {"should_block": False},
    )
    decision = FinalDecision.model_validate(result)

    assert decision.decision == "WAIT"
    assert decision.proposal is None


def test_none_direction_maps_to_wait():
    result = build_final_decision(
        chair(direction="NONE", entry_reference=0, stop_loss=0, take_profit=0),
        {"should_block": False},
    )
    decision = FinalDecision.model_validate(result)

    assert decision.decision == "WAIT"
    assert decision.proposal is None
