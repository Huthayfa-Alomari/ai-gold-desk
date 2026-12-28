import pytest

from committee import enforce_red_team_veto


def test_red_team_block_converts_trade_to_non_executable_none():
    chair = {
        "direction": "BUY",
        "confidence": 87,
        "entry_reference": 2500.0,
        "stop_loss": 2490.0,
        "take_profit": 2520.0,
        "rationale": "Bullish structure and momentum",
        "dissent": "",
    }
    red_team = {
        "should_block": True,
        "conclusion": "Stale market data and unresolved event risk",
    }

    effective = enforce_red_team_veto(chair, red_team)

    assert effective["direction"] == "NONE"
    assert effective["entry_reference"] == 0
    assert effective["stop_loss"] == 0
    assert effective["take_profit"] == 0
    assert "RED TEAM VETO" in effective["rationale"]
    # The input remains intact for audit logging.
    assert chair["direction"] == "BUY"
    assert chair["entry_reference"] == 2500.0


def test_no_red_team_block_preserves_chair_verdict():
    chair = {
        "direction": "SELL",
        "confidence": 72,
        "entry_reference": 2500.0,
        "stop_loss": 2510.0,
        "take_profit": 2480.0,
        "rationale": "Bearish structure",
        "dissent": "Trend agent disagrees",
    }

    assert enforce_red_team_veto(chair, {"should_block": False}) == chair


def test_red_team_block_also_keeps_existing_wait_non_executable():
    chair = {
        "direction": "NONE",
        "confidence": 30,
        "entry_reference": 0,
        "stop_loss": 0,
        "take_profit": 0,
        "rationale": "Insufficient evidence",
        "dissent": "",
    }

    effective = enforce_red_team_veto(
        chair, {"should_block": True, "conclusion": "Critical data missing"}
    )

    assert effective["direction"] == "NONE"
    assert effective["entry_reference"] == 0
    assert effective["stop_loss"] == 0
    assert effective["take_profit"] == 0
