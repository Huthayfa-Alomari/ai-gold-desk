"""Regression tests for the current flat-module layout and fail-safe operation."""
from committee import SCHOOLS
from main import facts
from settings import load
from store import Store
import pandas as pd


def test_all_eight_committee_specialists_exist():
    assert {"smc_ict", "fibonacci", "trend", "price_action", "mean_reversion",
            "macro", "news", "quant"} == set(SCHOOLS)


def test_safe_configuration():
    cfg = load()
    assert cfg.mode == "signal_only"
    assert cfg.dry_run and cfg.kill_switch and not cfg.autonomous_enabled


def test_facts_are_derived_from_closed_dataframe():
    close = [2000 + i * 0.1 for i in range(260)]
    frame = pd.DataFrame({"open": close, "high": [x + 1 for x in close],
                          "low": [x - 1 for x in close], "close": close})
    result = facts(frame)
    assert result["trend"]["atr14"] is not None
    assert result["price_action"]["close"] == round(close[-1], 3)


def test_approval_can_only_be_consumed_once(tmp_path):
    store = Store(tmp_path / "approve.db")
    proposal_hash = store.create_approval("sig1", {"direction": "BUY"}, 60)
    assert store.decide_approval("sig1", "APPROVED", "test", proposal_hash) is not None
    assert store.decide_approval("sig1", "REJECTED", "test", proposal_hash) is None
