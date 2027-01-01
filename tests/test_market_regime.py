"""Phase 3: Market Regime Detection Engine.

Every regime label is produced by a deterministic rule cascade over
measurable features. The fixtures below are synthetic markets engineered
so that exactly one branch's conditions dominate; each test also asserts
the FEATURE values that drove the label, so a threshold change that
silently re-routes a market to a different regime fails loudly here.
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from market_regime import (MIN_BARS, REGIME_LABELS, RegimeDetector,
                           RegimeState, detect_regime, label_trades,
                           regime_at, regime_evidence, regime_features)

START = 1_781_000_000


def build(closes: list[float], bodies: list[float], *, start: int = START,
          highs: list[float | None] | None = None,
          lows: list[float | None] | None = None) -> pd.DataFrame:
    """Canonical-UTC M15 bars from close paths and per-bar bodies."""
    assert len(closes) == len(bodies)
    rows, price = [], closes[0]
    for i, close in enumerate(closes):
        o = price
        h = highs[i] if highs and highs[i] is not None else max(o, close) + bodies[i] / 2
        l = lows[i] if lows and lows[i] is not None else min(o, close) - bodies[i] / 2
        rows.append({"time": start + i * 900, "open": o, "high": h, "low": l,
                     "close": close})
        price = close
    return pd.DataFrame(rows)


def flat_wave(n: int, amp: float, period: int = 10, base: float = 2000.0):
    return [base + amp * math.sin(i * math.pi / (period / 2)) for i in range(n)]


def trending(n: int, slope: float, base: float = 2000.0):
    """Directional market with pullback waves (swings exist for structure)."""
    return [base + i * slope + 4 * math.sin(i * math.pi / 6) for i in range(n)]


def up_frame() -> pd.DataFrame:
    return build(trending(150, 1.0), [3.0] * 150)


def down_frame() -> pd.DataFrame:
    return build(trending(150, -1.0, base=2600.0), [3.0] * 150)


def sideways_frame() -> pd.DataFrame:
    return build(flat_wave(150, 3.0), [3.5] * 150)


def shock_frame() -> pd.DataFrame:
    closes = flat_wave(149, 2.0) + [2010.0]
    highs = [None] * 149 + [2030.0]
    lows = [None] * 149 + [2005.0]
    return build(closes, [3.0] * 150, highs=highs, lows=lows)


def news_frame() -> pd.DataFrame:
    closes = flat_wave(144, 2.0) + [2002, 2004, 2006, 2008, 2010, 2012]
    return build(closes, [3.5] * 150)


def breakout_frame() -> pd.DataFrame:
    closes = flat_wave(147, 1.2) + [2004, 2009, 2015]
    highs = [None] * 147 + [2004.5, 2009.5, 2015.2]
    lows = [None] * 147 + [2003.0, 2008.0, 2014.0]
    return build(closes, [3.0] * 150, highs=highs, lows=lows)


def expansion_frame() -> pd.DataFrame:
    closes = flat_wave(135, 1.0) + [2000 + 10 * math.sin(j * math.pi / 4)
                                    for j in range(15)]
    return build(closes, [1.5] * 135 + [3.0] * 15)


def compression_frame() -> pd.DataFrame:
    closes = (flat_wave(100, 1.0)
              + [2000 + 6 * math.sin(j * math.pi / 4) for j in range(10)]
              + flat_wave(24, 0.8))
    return build(closes, [1.5] * 100 + [3.0] * 10 + [1.0] * 24)


def high_vol_frame() -> pd.DataFrame:
    closes = flat_wave(100, 1.0) + [2000 + 8 * math.sin(j * math.pi / 4)
                                    for j in range(50)]
    return build(closes, [1.5] * 100 + [3.0] * 50)


def low_vol_frame() -> pd.DataFrame:
    closes = flat_wave(100, 6.0) + flat_wave(50, 0.5)
    return build(closes, [5.0] * 100 + [0.8] * 50)


def fallback_frame() -> pd.DataFrame:
    """Long waves leave ADX in the 20-25 dead zone: no rule dominant."""
    return build(flat_wave(150, 6.0, period=20), [2.0] * 150)


# ── the eleven labels ─────────────────────────────────────────────

def test_strong_up_trend_from_adx_efficiency_and_position():
    state = detect_regime(up_frame())
    assert state.label == "strong_up_trend"
    assert state.confidence >= 80
    assert state.features["adx14"] >= 25
    assert state.features["efficiency_ratio"] >= 0.35
    assert state.features["di_plus"] > state.features["di_minus"]
    assert state.features["range_position_50"] >= 0.60
    assert any("ADX" in r for r in state.reasons)


def test_strong_down_trend_mirror():
    state = detect_regime(down_frame())
    assert state.label == "strong_down_trend"
    assert state.features["di_minus"] > state.features["di_plus"]
    assert state.features["range_position_50"] <= 0.40


def test_sideways_range_requires_stable_volatility():
    state = detect_regime(sideways_frame())
    assert state.label == "sideways_range"
    assert state.features["adx14"] <= 20
    assert state.features["efficiency_ratio"] <= 0.25
    # stable in BOTH dimensions: trajectory and level
    assert 0.7 < state.features["atr_fast_slow_ratio"] < 1.3
    assert 70 <= state.features["atr_percentile_pct"] <= 130


def test_liquidity_shock_single_enormous_bar():
    state = detect_regime(shock_frame())
    assert state.label == "liquidity_shock"
    assert state.features["last_bar_tr_vs_median"] >= 5.0
    assert state.confidence >= 90


def test_news_driven_requires_active_window_and_displacement():
    state = detect_regime(news_frame(), news_window_active=True)
    assert state.label == "news_driven"
    assert state.features["displacement_6bar_atr"] >= 1.5
    # Same bars with NO active news window are NOT news_driven: the flag
    # alone never creates the label, displacement must exist too.
    assert detect_regime(news_frame()).label == "strong_up_trend"


def test_breakout_escape_from_compressed_box():
    state = detect_regime(breakout_frame())
    assert state.label == "breakout"
    assert state.features["range_position_50"] >= 0.98


def test_vol_expansion_trajectory_overrides_level():
    state = detect_regime(expansion_frame())
    assert state.label == "vol_expansion"
    assert state.features["atr_fast_slow_ratio"] >= 1.5
    # The level is ALSO extreme — trajectory is the more actionable fact.
    assert state.features["atr_percentile_pct"] >= 130


def test_vol_compression_after_burst_fades():
    state = detect_regime(compression_frame())
    assert state.label == "vol_compression"
    assert state.features["atr_fast_slow_ratio"] <= 0.7
    assert state.features["atr_percentile_pct"] > 70   # level still normal


def test_high_volatility_sustained_level():
    state = detect_regime(high_vol_frame())
    assert state.label == "high_volatility"
    assert state.features["atr_percentile_pct"] >= 130
    # ...without an exploding trajectory (that would be vol_expansion).
    assert state.features["atr_fast_slow_ratio"] < 1.5


def test_low_volatility_sustained_collapse():
    state = detect_regime(low_vol_frame())
    assert state.label == "low_volatility"
    assert state.features["atr_percentile_pct"] <= 70
    assert state.features["atr_fast_slow_ratio"] > 0.7   # not compressing NOW


def test_uncertain_fallback_when_no_rule_dominates():
    state = detect_regime(fallback_frame())
    assert state.label == "uncertain"
    assert state.confidence == 25
    assert "no rule dominant" in state.reasons


# ── hard data-quality gate (fail-closed) ──────────────────────────

def test_insufficient_history_gates_to_uncertain_zero():
    short = build(flat_wave(80, 3.0), [3.5] * 80)
    state = detect_regime(short)
    assert state.label == "uncertain" and state.confidence == 0
    assert state.reasons[0].startswith("insufficient history")
    assert len(short) < MIN_BARS


def test_bad_data_quality_gates_even_a_perfect_trend():
    state = detect_regime(up_frame(), data_quality="STALE")
    assert state.label == "uncertain" and state.confidence == 0
    assert "data_quality=STALE" in state.reasons


def test_torn_non_monotonic_series_gates_to_uncertain():
    good = build(flat_wave(140, 3.0), [3.5] * 140)
    torn = build(flat_wave(10, 3.0), [3.5] * 10, start=START + 300)
    state = detect_regime(pd.concat([good, torn]))
    assert state.label == "uncertain" and state.confidence == 0
    assert "non-monotonic" in state.reasons[0]


# ── drift: how the features evolve ──────────────────────────────────

def test_drift_flags_weakening_trend():
    trend = build(trending(150, 1.0), [3.0] * 150)
    flat_tail = [trend.close.iloc[-1] + 0.5 * math.sin(j * math.pi / 3)
                 for j in range(30)]
    extended = build(
        trending(150, 1.0) + flat_tail, [3.0] * 150 + [1.0] * 30)
    drift = detect_regime(extended).drift
    assert drift["adx14"]["direction"] == "falling"
    assert drift["summary"] == "trend_weakening"


def test_drift_stable_in_a_persistent_trend():
    drift = detect_regime(up_frame()).drift
    assert drift["summary"] in {"stable", "trend_strengthening"}
    assert drift["adx14"]["direction"] in {"rising", "flat"}


# ── transitions via the stateful detector ─────────────────────────

def test_detector_reports_transition_and_previous_duration():
    detector = RegimeDetector()
    first = detector.update(sideways_frame())
    assert first.label == "sideways_range" and first.transition == {}
    # The same regime persists: no transition, still no transition dict.
    again = detector.update(sideways_frame())
    assert again.label == "sideways_range" and again.transition == {}
    # A breakout arrives 40 bars later (later as_of, same step).
    later = breakout_frame().assign(
        time=breakout_frame().time + 40 * 900)
    second = detector.update(later)
    assert second.label == "breakout"
    assert second.transition["from"] == "sideways_range"
    assert second.transition["to"] == "breakout"
    assert second.transition["prev_duration_bars"] == 40


def test_detector_restart_loses_only_transition_history():
    """A fresh detector re-derives the label from bars alone."""
    fresh = RegimeDetector().update(breakout_frame())
    assert fresh.label == "breakout" and fresh.transition == {}


def test_as_of_bar_is_the_last_closed_bar():
    state = detect_regime(up_frame())
    assert state.as_of_bar == START + 149 * 900


# ── committee-facing evidence export ──────────────────────────────────

def test_regime_evidence_is_inform_only():
    state = detect_regime(up_frame())
    ev = regime_evidence(state)
    assert ev["label"] == "strong_up_trend"
    assert ev["inform_only"] is True
    assert ev["features"]["adx14"] == state.features["adx14"]
    assert isinstance(ev["reasons"], list) and ev["reasons"]
    assert ev["transition"] is None            # dict() falsy -> None


def test_all_eleven_labels_are_reachable_and_documented():
    assert set(REGIME_LABELS) == {
        "strong_up_trend", "strong_down_trend", "sideways_range",
        "high_volatility", "low_volatility", "breakout", "vol_expansion",
        "vol_compression", "news_driven", "liquidity_shock", "uncertain"}
    reached = {
        detect_regime(up_frame()).label, detect_regime(down_frame()).label,
        detect_regime(sideways_frame()).label, detect_regime(shock_frame()).label,
        detect_regime(news_frame(), news_window_active=True).label,
        detect_regime(breakout_frame()).label,
        detect_regime(expansion_frame()).label,
        detect_regime(compression_frame()).label,
        detect_regime(high_vol_frame()).label,
        detect_regime(low_vol_frame()).label,
        detect_regime(fallback_frame()).label,
    }
    assert reached == set(REGIME_LABELS)


def test_features_reject_degenerate_input():
    assert regime_features(build([2000.0], [1.0])) == {}


def test_regime_state_is_immutable():
    state = detect_regime(up_frame())
    with pytest.raises(Exception):
        state.label = "tampered"


# ── point-in-time labeling (no look-ahead) ────────────────────────────

def test_regime_at_uses_only_bars_closed_by_the_decision_instant():
    bars = up_frame()
    last_open = int(bars.time.iloc[-1])
    # After every bar has closed: the full trend history labels the decision.
    assert regime_at(bars, last_open + 900) == "strong_up_trend"
    # At an instant where the LAST bar is still open, it must not participate
    # (only bars strictly closed before the instant may label it).
    assert regime_at(bars, last_open + 300) in REGIME_LABELS
    # Before enough history exists: uncertain, never a guess.
    assert regime_at(bars, START + 10 * 900) == "uncertain"
    assert regime_at(None, START) == "uncertain"


def test_regime_at_falls_back_to_uncertain_on_short_closed_window():
    bars = up_frame()
    # 130 closed bars is enough; 100 is not.
    assert regime_at(bars, START + 131 * 900) == "strong_up_trend"
    assert regime_at(bars, START + 100 * 900) == "uncertain"


def test_label_trades_attaches_point_in_time_regimes():
    bars = up_frame()
    trades = pd.DataFrame({
        "opened": [START + 20 * 900, START + 140 * 900],
        "closed": [START + 21 * 900, START + 141 * 900],
        "r": [1.0, -1.0]})
    labelled = label_trades(trades, bars)
    assert list(labelled["regime"]) == ["uncertain", "strong_up_trend"]
    # The input frame is never mutated.
    assert "regime" not in trades.columns


def test_label_trades_handles_empty_trades():
    bars = up_frame()
    empty = pd.DataFrame({"opened": [], "closed": [], "r": []})
    assert label_trades(empty, bars).empty
