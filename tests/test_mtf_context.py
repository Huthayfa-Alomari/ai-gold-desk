"""Phase 3: Multi-Timeframe Context Engine.

The context aligns per-timeframe structure and regime states into ONE
picture — HTF bias vs LTF bias, explicit confluence, explicit conflicts —
and is strictly informational: `inform_only` is always True and the module
exposes nothing that could be mistaken for a vote or a gate.
"""
from __future__ import annotations

import math

import pandas as pd

from market_regime import detect_regime
from mtf_context import build_mtf_context

STEP = {"D1": 86400, "H4": 14400, "H1": 3600, "M15": 900}
START = 1_781_000_000


def smooth(closes: list[float], wick: float = 1.0) -> pd.DataFrame:
    """Bars whose wicks do not corrupt swing detection: high/low track the
    close path directly, so swing extremes land on the true wave peaks."""
    rows, prev = [], closes[0]
    for i, close in enumerate(closes):
        rows.append({"time": START + i * 900, "open": prev, "high": close + wick,
                     "low": close - wick, "close": close})
        prev = close
    return pd.DataFrame(rows)


def trending(n: int, slope: float, base: float = 2000.0):
    return [base + i * slope + 4 * math.sin(i * math.pi / 6) for i in range(n)]


def expanding_wave(n: int, base: float = 2000.0):
    """Growing amplitude: swing highs rise while swing lows fall — neither
    HH+HL nor LH+LL, i.e. a deterministic 'ranging' structure."""
    return [base + (2 + 4 * i / n) * math.sin(i * math.pi / 5) for i in range(n)]


def frame_for(tf: str, closes: list[float]) -> pd.DataFrame:
    return smooth(closes)


def all_up_frames() -> dict:
    return {tf: frame_for(tf, trending(150, 1.0)) for tf in STEP}


def all_down_frames() -> dict:
    return {tf: frame_for(tf, trending(150, -1.0, base=2600.0)) for tf in STEP}


def regimes_for(frames: dict) -> dict:
    return {tf: detect_regime(df) for tf, df in frames.items()}


def test_full_bullish_alignment_with_regimes():
    frames = all_up_frames()
    ctx = build_mtf_context(frames, regimes_for(frames))
    assert ctx["alignment"] == "ALIGNED_BUY"
    assert ctx["confluence_score"] == 100
    assert ctx["htf_bias"]["direction"] == "bullish"
    assert ctx["ltf_bias"]["direction"] == "bullish"
    assert ctx["conflicts"] == []
    assert ctx["inform_only"] is True
    # Regime evidence rides along, also inform-only.
    assert ctx["regimes"]["H1"]["label"] == "strong_up_trend"
    assert ctx["regimes"]["H1"]["inform_only"] is True
    assert ctx["detail"]["D1"]["weight"] == 4.0
    assert ctx["detail"]["M15"]["structure_trend"] == "bullish"


def test_full_bearish_alignment():
    frames = all_down_frames()
    ctx = build_mtf_context(frames, regimes_for(frames))
    assert ctx["alignment"] == "ALIGNED_SELL"
    assert ctx["htf_bias"]["direction"] == "bearish"


def test_htf_vs_ltf_conflict_is_loud_not_averaged():
    frames = all_up_frames()
    frames["H1"] = frame_for("H1", trending(150, -1.0, base=2400.0))
    frames["M15"] = frame_for("M15", trending(150, -1.0, base=2400.0))
    ctx = build_mtf_context(frames, regimes_for(frames))
    assert ctx["alignment"] == "CONFLICTING"
    assert ctx["htf_bias"]["direction"] == "bullish"
    assert ctx["ltf_bias"]["direction"] == "bearish"
    pairs = {tuple(sorted(c["pair"])) for c in ctx["conflicts"]}
    assert ("D1", "H1") in pairs and ("H4", "M15") in pairs
    # A conflict is reported explicitly, not diluted into the score.
    assert ctx["confluence_score"] < 100
    entry = next(c for c in ctx["conflicts"] if sorted(c["pair"]) == ["D1", "H1"])
    assert entry["H1"] == "bearish" and entry["D1"] == "bullish"


def test_intra_htf_conflict_d1_against_h4():
    frames = all_up_frames()
    frames["D1"] = frame_for("D1", trending(150, -1.0, base=2600.0))
    ctx = build_mtf_context(frames, regimes_for(frames))
    assert ctx["alignment"] == "CONFLICTING"
    pairs = {tuple(sorted(c["pair"])) for c in ctx["conflicts"]}
    assert ("D1", "H4") in pairs


def test_ranging_structures_are_neutral_not_conflicting():
    frames = {tf: frame_for(tf, expanding_wave(150)) for tf in STEP}
    ctx = build_mtf_context(frames, {})
    assert ctx["alignment"] == "NEUTRAL"
    assert ctx["confluence_score"] == 0
    assert ctx["conflicts"] == []
    assert all(d["structure_trend"] == "ranging"
               for d in ctx["detail"].values())


def test_insufficient_timeframes_degrades_to_neutral():
    ctx = build_mtf_context({"M15": frame_for("M15", trending(150, 1.0))},
                            {"M15": detect_regime(frame_for("M15", trending(150, 1.0)))})
    assert ctx["alignment"] == "NEUTRAL"
    assert ctx["reason"] == "insufficient_timeframes"
    assert ctx["inform_only"] is True


def test_missing_regimes_degrade_gracefully():
    ctx = build_mtf_context(all_up_frames(), {})     # no regimes at all
    assert ctx["alignment"] == "ALIGNED_BUY"
    assert all(d["regime"] is None for d in ctx["detail"].values())
    assert ctx["regimes"] == {}
    assert ctx["confidence"] == 0                    # no regime input -> no conf


def test_weights_are_documented_per_timeframe():
    ctx = build_mtf_context(all_up_frames(), {})
    assert {tf: ctx["detail"][tf]["weight"] for tf in STEP} == \
        {"D1": 4.0, "H4": 3.0, "H1": 2.0, "M15": 1.0}


def test_context_never_carries_decision_authority():
    """The export surface exposes no BUY/SELL directive of its own."""
    ctx = build_mtf_context(all_up_frames(), regimes_for(all_up_frames()))
    assert set(ctx) == {"alignment", "htf_bias", "ltf_bias", "confluence_score",
                        "confidence", "conflicts", "detail", "regimes",
                        "inform_only", "note"}
    assert "vote" not in " ".join(ctx).lower()
    assert ctx["inform_only"] is True
