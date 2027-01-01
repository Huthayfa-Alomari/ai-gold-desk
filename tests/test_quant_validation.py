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


# ── PR #8 §6: metric suites, ruin semantics, unified defaults ────────

def test_report_carries_metric_suites_for_sample_folds_and_pooled_oos():
    report = validate(edge_trades(300), folds=3, simulations=200)
    # Whole-sample suite: expectancy + PF (with counts) + R drawdown.
    metrics = report["sample"]["metrics"]
    assert metrics["expectancy"]["trades"] == 300
    assert metrics["expectancy"]["profit_factor"]["trades"] == 300
    assert metrics["max_drawdown"]["trades"] == 300
    assert "cumulative R" in metrics["max_drawdown"]["method"]
    # Per-fold suites with their own (smaller) counts.
    folds = report["walk_forward"]["folds"]
    assert all(f["test_metrics"]["expectancy"]["trades"] == f["test_trades"]
               for f in folds)
    # Pooled OOS aggregates exactly the kept test trades.
    pooled = report["walk_forward"]["pooled_oos"]
    assert pooled["trades"] == sum(f["test_trades"] for f in folds)
    assert pooled["expectancy"]["trades"] == pooled["trades"]
    assert pooled["max_drawdown"]["trades"] == pooled["trades"]


def test_monte_carlo_separates_drawdown_threshold_from_risk_of_ruin():
    report = validate(edge_trades(600), folds=3, simulations=200)
    base = report["monte_carlo"]["base"]
    # The threshold crossing probability is labelled for what it is.
    assert base["drawdown_threshold_r"] == 10.0
    assert 0.0 <= base["p_drawdown_threshold"] <= 1.0
    # True ruin is computed ONLY under the explicit model, which is echoed.
    assert base["risk_of_ruin"] is not None
    assert base["ruin_model"] == {"risk_fraction_per_trade": 0.01,
                                  "ruin_equity_fraction": 0.50}
    # §6: 1%-risk compounding makes ruin strictly rarer than a 10R
    # drawdown threshold crossing (10R ≈ 10% of the account, not ruin).
    assert base["risk_of_ruin"] <= base["p_drawdown_threshold"]
    # The verdict statement names the threshold probability, not "ruin".
    assert "P(drawdown >=" in report["verdict"]["statement"]
    assert "ruin probability" not in report["verdict"]["statement"]


def test_simulations_without_ruin_model_report_none():
    report = validate(edge_trades(300), folds=3, simulations=200,
                      ruin_model=None)
    base = report["monte_carlo"]["base"]
    assert base["risk_of_ruin"] is None
    assert base["ruin_model"] is None
    assert base["p_drawdown_threshold"] is not None   # still reported


def test_simulation_count_and_seed_are_stated_in_every_result():
    """The actual simulation count and seed used travel WITH each result —
    no drift between the configured default and what ran."""
    report = validate(edge_trades(300), folds=3, simulations=200, seed=41)
    base = report["monte_carlo"]["base"]
    assert base["simulations"] == 200 and base["seed"] == 41
    for name, row in report["monte_carlo"]["stress_table"].items():
        assert row["simulations"] == 200 and row["seed"] == 41, name
    assert report["assumptions"]["simulations"] == 200


def test_default_simulation_count_unified_with_block_bootstrap():
    """One canonical default: the report's default IS the block bootstrap
    default (10k) — no per-module 2000-vs-10000 drift."""
    import montecarlo
    import quant_validation
    assert quant_validation.DEFAULT_SIMULATIONS == montecarlo.DEFAULT_BLOCK_SIMULATIONS
    assert quant_validation.DEFAULT_SIMULATIONS == 10_000
