"""PR #8 §6: profit factor, R drawdown and the expectancy suite.

Every metric ships with its trade count; undefined quantities are
sentinels (never infinity, never fabricated); drawdown timing (duration,
recovery) is counted in trades on the documented additive-R equity curve.
"""
from __future__ import annotations

import math

import pytest

from risk_metrics import (UNDEFINED_NO_GROSS_LOSS, expectancy_suite,
                          max_drawdown_r, profit_factor)


# ── profit factor ─────────────────────────────────────────────────────

def test_profit_factor_basic_with_counts():
    pf = profit_factor([2.0, 2.0, -1.0, -1.0])
    assert pf["value"] == 2.0                       # 4 gross win / 2 gross loss
    assert pf["trades"] == 4
    assert pf["winning_trades"] == 2 and pf["losing_trades"] == 2
    assert pf["gross_win_r"] == 4.0 and pf["gross_loss_r"] == 2.0


def test_profit_factor_no_gross_loss_is_sentinel_not_infinity():
    """All winners: the ratio is UNDEFINED (zero denominator) — the sentinel
    is returned with the counts, never an infinity or a made-up number."""
    pf = profit_factor([1.0, 2.0, 3.0])
    assert pf["value"] == UNDEFINED_NO_GROSS_LOSS
    assert pf["winning_trades"] == 3 and pf["losing_trades"] == 0
    assert pf["gross_loss_r"] == 0.0


def test_profit_factor_empty_sample():
    pf = profit_factor([])
    assert pf["trades"] == 0 and pf["value"] is None


# ── max drawdown on the R equity curve ────────────────────────────────

def test_max_drawdown_magnitude_duration_and_recovery():
    """r = [1, 1, -2, 1, -1, 3]: equity 1,2,0,1,0,3 — the worst peak-to-
    trough is 2R (peak at trade 1, trough at trade 2), recovered at trade 5."""
    dd = max_drawdown_r([1.0, 1.0, -2.0, 1.0, -1.0, 3.0])
    assert dd["max_dd_r"] == 2.0
    assert dd["peak_trade"] == 1 and dd["trough_trade"] == 2
    assert dd["duration_trades"] == 1               # peak -> trough
    assert dd["recovery_trades"] == 3               # trough -> new high (trade 5)
    assert dd["recovered"] is True
    assert dd["underwater_at_end"] is False
    assert "cumulative R" in dd["method"]           # documented method


def test_max_drawdown_unrecovered_curve_is_flagged():
    """r = [1, -2, 1]: equity 1,-1,0 — the 2R drawdown never recovers."""
    dd = max_drawdown_r([1.0, -2.0, 1.0])
    assert dd["max_dd_r"] == 2.0
    assert dd["recovered"] is False
    assert dd["recovery_trades"] is None
    assert dd["underwater_at_end"] is True


def test_max_drawdown_flat_or_rising_curve_has_zero_dd():
    dd = max_drawdown_r([1.0, -0.0, 2.0, 1.0])
    assert dd["max_dd_r"] == 0.0
    assert dd["recovered"] is True                  # nothing to recover from
    assert dd["duration_trades"] == 0


def test_max_drawdown_empty_sample():
    dd = max_drawdown_r([])
    assert dd["trades"] == 0 and dd["max_dd_r"] == 0.0
    assert dd["recovered"] is None


# ── expectancy suite ──────────────────────────────────────────────────

def test_expectancy_suite_full_payload_with_sample_size():
    suite = expectancy_suite([2.0, -1.0, 2.0, -1.0])
    assert suite["trades"] == 4
    assert suite["expectancy_r"] == 0.5
    assert suite["win_rate"] == 0.5
    assert suite["net_r"] == 2.0
    assert suite["profit_factor"]["value"] == 2.0
    assert suite["payoff_ratio"] == 2.0
    assert suite["win_rate_wilson_95"] is not None
    # Small sample -> Student-t CI (wide), containing the mean.
    # std([2,-1,2,-1], ddof=1) = sqrt(3); t(df=3, 95%) = 3.182.
    std = math.sqrt(3.0)
    half = 3.182 * std / 2
    assert suite["expectancy_ci95"] == pytest.approx(
        (round(0.5 - half, 3), round(0.5 + half, 3)))


def test_expectancy_suite_empty_sample_claims_nothing():
    suite = expectancy_suite([])
    assert suite["trades"] == 0
    assert suite["expectancy_r"] is None and suite["win_rate"] is None
    assert suite["expectancy_ci95"] is None
    assert suite["profit_factor"]["value"] is None


def test_max_drawdown_includes_initial_equity_before_first_loss():
    dd = max_drawdown_r([-1.0, -1.0])
    assert dd["max_dd_r"] == 2.0
    assert dd["peak_trade"] == -1
    assert dd["trough_trade"] == 1
    assert dd["duration_trades"] == 2
    assert dd["recovered"] is False


def test_break_even_trade_is_flat_not_a_loser():
    pf = profit_factor([2.0, 0.0, -1.0])
    assert pf["trades"] == 3
    assert pf["winning_trades"] == 1
    assert pf["losing_trades"] == 1
    assert pf["flat_trades"] == 1
    assert pf["value"] == 2.0

    suite = expectancy_suite([2.0, 0.0, -1.0])
    assert suite["winning_trades"] == 1
    assert suite["losing_trades"] == 1
    assert suite["flat_trades"] == 1
    assert suite["average_win_r"] == 2.0
    assert suite["average_loss_r"] == -1.0
    assert suite["payoff_ratio"] == 2.0
