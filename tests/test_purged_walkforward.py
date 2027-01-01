"""Phase 4: purged walk-forward with embargo over the trade timeline.

Leakage control is the point: a train trade whose holding period crosses
into the test window is purged, test trades inside the embargo gap are
dropped, and every fold reports its test-window regime breakdown.
"""
from __future__ import annotations

import pandas as pd
import pytest

from walkforward import (PurgedFold, minimum_sample_gate, purged_summary,
                         purged_walk_forward)

T0 = 1_000_000
HOUR = 3600


def trades_df(n: int = 200, *, hold_s: int = 1800, win_every: int = 2,
              r_win: float = 1.5, r_loss: float = -1.0) -> pd.DataFrame:
    rows = []
    for i in range(n):
        opened = T0 + i * HOUR
        rows.append({"opened": opened, "closed": opened + hold_s,
                     "r": r_win if i % win_every == 0 else r_loss})
    return pd.DataFrame(rows)


def test_folds_tile_the_timeline_without_overlap():
    folds = purged_walk_forward(trades_df(200), folds=3, min_fold_trades=5)
    assert len(folds) == 3
    for a, b in zip(folds, folds[1:]):
        assert a.test_end == b.test_start          # contiguous, no overlap
        assert a.test_start < a.test_end
    # Test windows never reach into the reserved train span.
    reserve_end = T0 + 0.7 * 199 * HOUR
    assert folds[0].test_start == pytest.approx(reserve_end, abs=HOUR)


def test_purge_removes_train_trades_open_into_test_window():
    df = trades_df(200)
    # A trade opened in train span but closed INSIDE fold-1's test window.
    crossing = pd.DataFrame([{
        "opened": T0 + 139 * HOUR,                 # just before test start
        "closed": T0 + 141 * HOUR,                 # closes inside the test
        "r": 5.0}])
    folds_plain = purged_walk_forward(df, folds=3, min_fold_trades=5)
    folds_cross = purged_walk_forward(
        pd.concat([df, crossing], ignore_index=True), folds=3, min_fold_trades=5)
    assert folds_cross[0].purged_train_trades == folds_plain[0].purged_train_trades + 1
    assert folds_cross[0].train_trades == folds_plain[0].train_trades
    # The crossing trade's fat +5R must NOT inflate fold-1 train expectancy.
    assert folds_cross[0].train_expectancy_r == folds_plain[0].train_expectancy_r


def test_embargo_drops_test_trades_hugging_the_train_boundary():
    folds = purged_walk_forward(trades_df(200), folds=3, embargo_hours=2,
                                min_fold_trades=5)
    assert all(f.embargoed_test_trades == 2 for f in folds)   # hourly trades
    # Zero embargo keeps every test trade (baseline behaviour).
    no_embargo = purged_walk_forward(trades_df(200), folds=3, embargo_hours=0,
                                     min_fold_trades=5)
    assert all(f.embargoed_test_trades == 0 for f in no_embargo)
    assert sum(f.test_trades for f in no_embargo) == \
        sum(f.test_trades + f.embargoed_test_trades for f in folds)


def test_rolling_vs_expanding_train_origins():
    expanding = purged_walk_forward(trades_df(200), folds=3, mode="expanding",
                                    min_fold_trades=5)
    rolling = purged_walk_forward(trades_df(200), folds=3, mode="rolling",
                                  min_fold_trades=5)
    assert all(f.mode == "expanding" for f in expanding)
    assert all(f.mode == "rolling" for f in rolling)
    # Expanding: every fold trains from the very beginning.
    assert all(f.train_start == T0 for f in expanding)
    # Rolling: later folds start later (fixed-length train window).
    assert rolling[-1].train_start > rolling[0].train_start
    # Fold 1 is identical in both modes (full reserved span).
    assert rolling[0].train_start == expanding[0].train_start


def test_regime_breakdown_groups_test_trades():
    df = trades_df(200)
    # Regime labels correlated with outcomes: winners traded in "win_regime".
    df["regime"] = ["win_regime" if r > 0 else "loss_regime" for r in df.r]
    folds = purged_walk_forward(df, folds=3, min_fold_trades=5)
    for fold in folds:
        assert fold.regime_breakdown["available"] is True
        assert set(fold.regime_breakdown) >= {"win_regime", "loss_regime"}
        counted = sum(v["trades"] for k, v in fold.regime_breakdown.items()
                      if k != "available")
        assert counted == fold.test_trades
    # Expectancy per regime is the group mean, not the global mean.
    fold = folds[0]
    assert fold.regime_breakdown["win_regime"]["expectancy_r"] == pytest.approx(1.5)
    assert fold.regime_breakdown["loss_regime"]["expectancy_r"] == pytest.approx(-1.0)


def test_regime_breakdown_unavailable_without_label_column():
    folds = purged_walk_forward(trades_df(200), folds=3, min_fold_trades=5)
    assert folds[0].regime_breakdown == {"available": False}


def test_sufficiency_gate_per_fold():
    folds = purged_walk_forward(trades_df(200), folds=3, min_fold_trades=50)
    assert all(f.sufficient is False for f in folds)   # ~20 test trades/fold
    folds = purged_walk_forward(trades_df(200), folds=3, min_fold_trades=5)
    assert all(f.sufficient is True for f in folds)


def test_summary_aggregates_purges_and_embargoes():
    folds = purged_walk_forward(trades_df(200), folds=3, embargo_hours=2,
                                min_fold_trades=5)
    summary = purged_summary(folds)
    assert summary["folds"] == 3 and summary["insufficient"] is False
    assert summary["embargoed_trades_total"] == 6
    assert summary["test_trades_total"] == sum(f.test_trades for f in folds)
    assert summary["mean_oos_expectancy_r"] is not None
    assert purged_summary([]) == {"folds": 0, "sufficient_folds": 0,
                                  "insufficient": True}


# ── fail-closed contracts ─────────────────────────────────────────────

def test_missing_required_columns_rejected():
    df = trades_df(30).drop(columns=["closed"])
    with pytest.raises(ValueError, match="closed"):
        purged_walk_forward(df, folds=3)


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError, match="at least 2 folds"):
        purged_walk_forward(trades_df(100), folds=1)
    with pytest.raises(ValueError, match="rolling.+expanding"):
        purged_walk_forward(trades_df(100), folds=3, mode="random")
    with pytest.raises(ValueError, match="train_fraction"):
        purged_walk_forward(trades_df(100), folds=3, train_fraction=1.5)


def test_empty_trades_return_no_folds():
    assert purged_walk_forward(pd.DataFrame()) == []


def test_fold_result_is_immutable():
    fold = purged_walk_forward(trades_df(200), folds=3, min_fold_trades=5)[0]
    assert isinstance(fold, PurgedFold)
    with pytest.raises(Exception):
        fold.fold = 99


def test_minimum_sample_gate_contract_unchanged():
    assert minimum_sample_gate(25)["status"] == "SUFFICIENT_DATA"
    assert minimum_sample_gate(19)["status"] == "INSUFFICIENT_DATA"


# ── PR #8 §6: per-fold metric suites + pooled OOS ─────────────────────

def test_folds_carry_metric_suites_with_trade_counts():
    """Every fold reports its expectancy suite (PF with sentinel handling,
    CIs) and R drawdown on COMPLETED trades — per fold AND per train side."""
    folds = purged_walk_forward(trades_df(200), folds=3, min_fold_trades=5)
    for f in folds:
        assert f.test_metrics["trades"] == f.test_trades
        assert f.train_metrics["trades"] == f.train_trades
        assert f.test_metrics["expectancy"]["trades"] == f.test_trades
        assert f.test_metrics["max_drawdown"]["trades"] == f.test_trades
        # Fixture pays 1.5R per win and -1R per loss, so PF must equal
        # 1.5 * (wins/losses) of THAT window — verified against the fold's
        # own counts, whatever the window's phase.
        pf = f.test_metrics["expectancy"]["profit_factor"]
        assert pf["value"] == pytest.approx(
            1.5 * pf["winning_trades"] / max(1, pf["losing_trades"]), abs=0.01)
        assert "cumulative R" in f.test_metrics["max_drawdown"]["method"]


def test_pooled_oos_matches_union_of_fold_test_trades():
    """Pooled OOS aggregates exactly the kept test trades of every fold,
    with the honest pooled sample size per-fold windows cannot show."""
    from walkforward import pooled_oos
    df = trades_df(200, win_every=2)
    folds = purged_walk_forward(df, folds=3, embargo_hours=2, min_fold_trades=5)
    pooled = pooled_oos(df, folds, embargo_hours=2)
    assert pooled["trades"] == sum(f.test_trades for f in folds)
    assert pooled["folds"] == 3
    assert pooled["expectancy"]["trades"] == pooled["trades"]
    assert pooled["max_drawdown"]["trades"] == pooled["trades"]
    # Expectancy of the pooled window matches the same alternation.
    assert pooled["expectancy"]["expectancy_r"] == pytest.approx(0.25, abs=0.05)


def test_pooled_oos_empty_inputs_claim_nothing():
    from walkforward import pooled_oos
    assert pooled_oos(pd.DataFrame(), [], )["trades"] == 0
