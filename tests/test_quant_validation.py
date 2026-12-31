"""Phase 4: the assembled validation report and its honest verdicts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_validation import DEFAULT_FOLDS, validate
from tests.test_market_regime import build, trending

T0 = 1_000_000
HOUR = 3600


def edge_trades(n: int = 600, *, win_rate: float = 0.55, seed: int = 3):
    rng = np.random.default_rng(seed)
    opened = T0 + np.arange(n) * HOUR
    r = np.where(rng.random(n) < win_rate, 1.5, -1.0)
    return pd.DataFrame({"opened": opened, "closed": opened + 1800, "r": r})


def test_positive_edge_report_shape():
    report = validate(edge_trades(600), folds=4, simulations=200)
    assert report["hypothetical_research_outcomes"] is True
    assert report["sample"]["trades"] == 600
    assert report["sample"]["wilson_95"][0] > 0
    assert report["assumptions"]["folds"] == 4
    assert len(report["walk_forward"]["folds"]) == 4
    assert set(report["monte_carlo"]) == {"base", "stress_table"}
    assert report["regime_labels"] is False
    assert report["verdict"]["status"] in {"PROVISIONAL", "STRESSED", "REJECTED"}
    assert "research context only" in report["verdict"]["statement"]


def test_with_bars_the_regime_breakdown_appears():
    bars = build(trending(240, 0.5), [3.0] * 240)
    report = validate(edge_trades(200), bars, folds=3, simulations=200)
    assert report["regime_labels"] is True
    folds = report["walk_forward"]["folds"]
    assert all("regime_breakdown" in f for f in folds)
    assert any(f["regime_breakdown"].get("available") for f in folds)


def test_empty_trades_verdict_is_insufficient():
    report = validate(pd.DataFrame({"opened": [], "closed": [], "r": []}))
    assert report["verdict"]["status"] == "INSUFFICIENT_DATA"
    assert report["sample"]["trades"] == 0
    assert "walk_forward" not in report


def test_small_sample_never_publishes_performance():
    report = validate(edge_trades(12), folds=3, simulations=200)
    assert report["gates"]["minimum_sample"]["status"] == "INSUFFICIENT_DATA"
    assert report["verdict"]["status"] == "INSUFFICIENT_DATA"
    assert "no performance claim" in report["verdict"]["statement"]


def test_losing_strategy_is_rejected():
    losers = edge_trades(600, win_rate=0.25, seed=9)
    report = validate(losers, folds=4, simulations=200)
    assert report["verdict"]["status"] == "REJECTED"


def test_deterministic_given_the_same_seed():
    trades = edge_trades(200, seed=5)
    a = validate(trades, folds=3, simulations=200, seed=11)
    b = validate(trades, folds=3, simulations=200, seed=11)
    assert a["monte_carlo"]["base"] == b["monte_carlo"]["base"]
    assert a["walk_forward"]["summary"] == b["walk_forward"]["summary"]


def test_verdicts_are_the_documented_vocabulary():
    trades = edge_trades(200)
    report = validate(trades, folds=3, simulations=200)
    assert report["verdict"]["status"] in {
        "PROVISIONAL", "STRESSED", "REJECTED", "INSUFFICIENT_DATA"}


def test_default_fold_count():
    assert DEFAULT_FOLDS == 6
