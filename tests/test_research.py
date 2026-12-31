"""Walk-forward, Monte Carlo, Time Machine and calibration tests."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from montecarlo import MonteCarloResult, scenario_analysis, simulate
from performance import calibration, performance, session_breakdown, veto_quality
from store import Store
from time_machine import TimeMachine, evaluate_outcome, slice_as_of
from walkforward import (
    chronological_split,
    minimum_sample_gate,
    overfit_assessment,
    parameter_stability,
    walk_forward,
    wilson_ci,
)

UTC = timezone.utc


def trades_frame(r_values, start_ts=1_800_000_000, tf=900):
    return pd.DataFrame({
        "opened": [start_ts + i * tf for i in range(len(r_values))],
        "closed": [start_ts + (i + 1) * tf for i in range(len(r_values))],
        "r": list(r_values),
        "planned_rr": [2.0] * len(r_values),
        "side": ["BUY"] * len(r_values),
    })


WINNING = trades_frame([1.5, -1, 1.8, -1, 2.2, -1, 1.9, -1, 1.7, -1,
                        1.6, -1, 2.0, -1, 1.5, -1, 1.8, -1, 2.1, -1] * 6)  # 120 trades
LOSING = trades_frame([-1] * 60 + [0.5] * 10)


def test_wilson_interval_bounds():
    assert wilson_ci(0, 0) is None
    low, high = wilson_ci(80, 100)
    assert 0.65 < low < 0.80 < high < 0.92
    low, high = wilson_ci(0, 100)
    assert low == 0.0


def test_chronological_split_never_shuffles():
    train, test = chronological_split(WINNING, 0.7)
    assert len(train) == 84 and len(test) == 36
    assert train.opened.max() < test.opened.min()  # strict ordering


def test_walk_forward_folds_are_chronological_and_gated():
    folds = walk_forward(WINNING, folds=4, min_fold_trades=10)
    assert len(folds) == 4
    for k, fold in enumerate(folds, start=1):
        assert fold.fold == k
        assert fold.train_trades >= fold.test_trades  # train grows each fold
        assert fold.sufficient is True
    # Tiny sample degrades to INSUFFICIENT gates.
    tiny = walk_forward(LOSING, folds=3, min_fold_trades=20)
    assert all(not fold.sufficient for fold in tiny)


def test_parameter_stability_and_overfit_detection():
    stable = walk_forward(WINNING, folds=4, min_fold_trades=10)
    stability = parameter_stability(stable)
    assert stability["folds"] == 4
    assert stability["stable"] in {True, False}
    assessment = overfit_assessment(stable)
    assert assessment["folds_compared"] > 0
    # A degenerate sequence: strong IS, terrible OOS -> flagged.
    rigged = [
        type("F", (), {"train_expectancy_r": 1.0, "test_expectancy_r": 0.05})(),
        type("F", (), {"train_expectancy_r": 1.0, "test_expectancy_r": 0.1})(),
        type("F", (), {"train_expectancy_r": 0.9, "test_expectancy_r": 0.0})(),
    ]
    assert overfit_assessment(rigged)["overfit"] is True


def test_minimum_sample_gate():
    assert minimum_sample_gate(5)["status"] == "INSUFFICIENT_DATA"
    assert minimum_sample_gate(50)["status"] == "SUFFICIENT_DATA"


def test_monte_carlo_is_deterministic_with_seed():
    first = simulate(WINNING, simulations=200, seed=42)
    second = simulate(WINNING, simulations=200, seed=42)
    assert first == second
    other = simulate(WINNING, simulations=200, seed=43)
    assert other != first


def test_monte_carlo_percentiles_order_and_ruin():
    result = simulate(WINNING, simulations=500, seed=1)
    assert result.net_r_p05 <= result.net_r_p50 <= result.net_r_p95
    assert result.max_dd_r_p50 <= result.max_dd_r_p95
    # §6: without an account model there is NO ruin claim; the drawdown
    # threshold probability is what the R-unit simulation can honestly say.
    assert result.risk_of_ruin is None and result.ruin_model is None
    assert 0 <= result.p_drawdown_threshold <= 1
    assert result.worst_losing_streak >= 1
    assert result.insufficient_data is False
    # Under an explicit account model, ruin is a probability in [0, 1].
    model = {"risk_fraction_per_trade": 0.01, "ruin_equity_fraction": 0.5}
    modelled = simulate(WINNING, simulations=500, seed=1, ruin_model=model)
    assert modelled.ruin_model == model
    assert 0 <= modelled.risk_of_ruin <= 1
    # A losing sequence drags the median net negative.
    disaster = simulate(LOSING, simulations=300, seed=2, drawdown_threshold_r=5.0)
    assert disaster.net_r_p50 < 0


def test_monte_carlo_insufficient_data_gates_out():
    tiny = trades_frame([1, -1, 2])
    result = simulate(tiny, simulations=200, seed=1)
    assert result.insufficient_data is True


def test_scenario_analysis_tail_and_streak():
    analysis = scenario_analysis(WINNING, skip_first_n=10)
    assert analysis["insufficient_data"] is False
    assert analysis["worst_losing_streak"] >= 1
    assert analysis["worst_n_consecutive_start_r"] <= -1  # dominated by losers


def test_time_machine_slices_only_closed_bars():
    frame = pd.DataFrame({"time": list(range(100, 200, 10)), "close": [2000.0] * 10})
    past = slice_as_of(frame, 150)
    assert past.time.max() < 150
    assert past.time.min() >= 100


def test_time_machine_experiment_and_replay(tmp_path):
    store = Store(tmp_path / "tm.db")
    machine = TimeMachine(store)
    times = list(range(1_800_000_000, 1_800_000_000 + 400 * 900, 900))
    entry = pd.DataFrame({
        "time": times,
        "open": [2000.0] * len(times),
        "high": [2001.0] * len(times),
        "low": [1999.0] * len(times),
        "close": [2000.5] * len(times),
    })
    # After the decision point, price rallies into the take-profit zone.
    as_of = 1_800_000_000 + 300 * 900
    entry.loc[entry.time >= as_of, "high"] = 2010.0
    entry.loc[entry.time >= as_of, "close"] = 2008.0
    entry.loc[entry.time >= as_of, "low"] = 1999.5

    class StubStrategy:
        side = "BUY"
        entry = 2000.5
        stop_loss = 1999.0
        take_profits = (2003.0, 2004.0, 2005.0)
        reason = "stub"

    def strategy(df, higher):
        return StubStrategy() if len(df) > 50 else None

    record = machine.run_experiment("exp-1", entry, entry, strategy, as_of,
                                   horizon_bars=50)
    assert record["decision"]["strategy_said"]["side"] == "BUY"
    assert record["outcome"]["outcome"] == "TP1"
    replayed = machine.replay("exp-1")
    assert replayed["decision"] == record["decision"]
    assert replayed["outcome"] == record["outcome"]
    assert machine.list_experiments(limit=5)[0]["experiment_id"] == "exp-1"


def test_time_machine_no_signal_is_recorded(tmp_path):
    store = Store(tmp_path / "tm2.db")
    machine = TimeMachine(store)
    entry = pd.DataFrame({"time": [1, 2, 3], "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5})
    record = machine.run_experiment("exp-2", entry, entry, lambda df, h: None, 2)
    assert record["decision"]["strategy_said"] is None
    assert record["outcome"] is None


def test_outcome_evaluation_conservative_same_bar():
    class Signal:
        side = "BUY"
        entry = 100.0
        stop_loss = 90.0
        take_profits = (110.0, 120.0, 130.0)
    entry = pd.DataFrame({
        "time": [10, 20, 30],
        "open": [100.0, 100.0, 100.0],
        "high": [100.5, 111.0, 111.0],  # TP hit on bars 2-3
        "low": [99.0, 89.0, 89.0],      # SL also touched on bars 2-3
        "close": [100.0, 100.0, 100.0],
    })
    outcome = evaluate_outcome(entry, Signal, 15, horizon_bars=10)
    assert outcome["outcome"] == "AMBIGUOUS" and outcome["first_touch"] == "stop"


def test_performance_report_requires_sample_for_credibility():
    tiny = performance(trades_frame([1.0, -1.0, 2.0]))
    assert tiny.sufficient is False
    report = performance(WINNING)
    assert report.sufficient is True
    assert report.trades == 120
    assert report.win_rate >= 50
    assert report.net_r > 0
    assert report.win_rate_ci[0] <= report.win_rate <= report.win_rate_ci[1]
    assert report.expectancy_r > 0


def test_session_breakdown_buckets_by_new_york_session():
    trades = trades_frame([1.0, -1.0, 0.5])
    stamps = pd.Series(pd.to_datetime([
        datetime(2026, 6, 10, 13, 0, tzinfo=UTC),  # 09:00 NY -> newyork_am (r=+1)
        datetime(2026, 6, 10, 3, 0, tzinfo=UTC),   # 23:00 NY June 9 -> asia (r=-1)
        datetime(2026, 6, 10, 14, 30, tzinfo=UTC), # 10:30 NY -> newyork_am (r=+0.5)
    ]))
    buckets = session_breakdown(trades, stamps)
    assert buckets
    assert buckets["newyork_am"]["trades"] == 2
    assert buckets["newyork_am"]["net_r"] == pytest.approx(1.5)
    assert "asia" in buckets and buckets["asia"]["trades"] == 1


def test_calibration_brier_and_buckets():
    records = [
        {"agent": "trend", "confidence": 90, "win": True},
        {"agent": "trend", "confidence": 90, "win": True},
        {"agent": "trend", "confidence": 90, "win": False},
        {"agent": "fib", "confidence": 50, "win": True},
        {"agent": "fib", "confidence": 50, "win": False},
    ]
    result = calibration(records)
    assert result["valid"] == 5
    assert result["brier"] is not None and 0 <= result["brier"] <= 1
    labels = {b["label"] for b in result["buckets"]}
    assert "80-100" in labels and "40-60" in labels
    top = [b for b in result["buckets"] if b["label"] == "80-100"][0]
    assert top["count"] == 3
    assert top["realized_win_rate"] == pytest.approx(66.7, abs=0.1)
    # Garbage records are dropped, never crash.
    assert calibration([{"agent": "x"}])["valid"] == 0


def test_veto_quality_measures_red_team_precision():
    records = [
        {"blocked": True, "would_have_lost": True},
        {"blocked": True, "would_have_lost": True},
        {"blocked": True, "would_have_lost": False},  # false positive veto
        {"blocked": False, "would_have_lost": True},
    ]
    quality = veto_quality(records)
    assert quality["records"] == 4
    assert quality["precision"] == pytest.approx(2 / 3, abs=0.001)
    assert quality["false_positive_rate"] == pytest.approx(1 / 3, abs=0.001)
    assert veto_quality([])["precision"] is None
