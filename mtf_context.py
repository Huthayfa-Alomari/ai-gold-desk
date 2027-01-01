"""Multi-Timeframe Context Engine (Phase 3).

Builds ONE alignment picture from per-timeframe structure and regime
states: HTF bias (H4/D1) versus LTF (M15/H1), an explicit confluence
score, explicit conflict pairs, and per-TF evidence.

The context is INFORMATION for the committee: it never casts a vote, is
never a gate by itself, and is exported with `inform_only: True` so no
consumer can mistake it for a decision. Conflicting evidence is reported
loudly, not averaged away — "H1 bullish while D1 bearish" must reach the
analysts as a fact, not as a diluted score.
"""
from __future__ import annotations

import logging

import pandas as pd

from features import structure_state
from market_regime import RegimeState, regime_evidence

logger = logging.getLogger(__name__)

TF_WEIGHTS = {"D1": 4.0, "H4": 3.0, "H1": 2.0, "M15": 1.0}
HTF = ("D1", "H4")
LTF = ("H1", "M15")
_GROUP_MIN = 0.25          # |weighted group score| below this = neutral group

_STRUCTURE_DIR = {"bullish": 1, "bearish": -1}


def _direction(trend: str | None) -> int:
    return _STRUCTURE_DIR.get(trend or "", 0)


def build_mtf_context(frames: dict[str, pd.DataFrame],
                      regimes: dict[str, RegimeState]) -> dict:
    """Alignment, confluence and conflicts across timeframes.

    `frames` are canonical-UTC candle frames (any subset; missing TFs are
    skipped, never invented). `regimes` maps TF -> RegimeState from
    market_regime.detect_regime; a missing entry degrades to context-only
    structure alignment rather than failing.
    """
    available = [tf for tf in TF_WEIGHTS if frames.get(tf) is not None]
    detail: dict[str, dict] = {}
    for tf in available:
        structure = structure_state(frames[tf])
        regime = regimes.get(tf)
        detail[tf] = {
            "weight": TF_WEIGHTS[tf],
            "structure_trend": structure["trend"],
            "regime": regime.label if regime else None,
            "regime_confidence": regime.confidence if regime else None,
            "last_event": structure.get("last_event"),
        }

    if len(available) < 2:
        return {"alignment": "NEUTRAL", "confluence_score": 0,
                "reason": "insufficient_timeframes",
                "detail": detail, "conflicts": [], "inform_only": True}

    dirs = {tf: _direction(detail[tf]["structure_trend"]) for tf in available}

    def group_score(group: tuple[str, ...]) -> float:
        members = [tf for tf in group if tf in dirs]
        if not members:
            return 0.0
        total_w = sum(TF_WEIGHTS[tf] for tf in members)
        return sum(TF_WEIGHTS[tf] * dirs[tf] for tf in members) / total_w

    htf_score, ltf_score = group_score(HTF), group_score(LTF)
    htf_dir = 1 if htf_score >= _GROUP_MIN else -1 if htf_score <= -_GROUP_MIN else 0
    ltf_dir = 1 if ltf_score >= _GROUP_MIN else -1 if ltf_score <= -_GROUP_MIN else 0

    conflicts = _conflict_pairs(available, dirs)

    if htf_dir and ltf_dir and htf_dir != ltf_dir:
        alignment = "CONFLICTING"
    elif conflicts and any(_spans_htf(pair) for pair in conflicts):
        alignment = "CONFLICTING"        # HTF internally at war
    elif htf_dir and htf_dir == ltf_dir:
        alignment = "ALIGNED_BUY" if htf_dir > 0 else "ALIGNED_SELL"
    elif htf_dir or ltf_dir:
        alignment = "NEUTRAL"            # one group undecided
    else:
        alignment = "NEUTRAL"

    total_w = sum(TF_WEIGHTS[tf] for tf in available)
    confluence = 100.0 * abs(sum(TF_WEIGHTS[tf] * dirs[tf] for tf in available)) / total_w
    regime_conf = [detail[tf]["regime_confidence"] for tf in available
                   if detail[tf]["regime_confidence"] is not None]
    context = {
        "alignment": alignment,
        "htf_bias": {"direction": ("bullish" if htf_dir > 0 else
                                   "bearish" if htf_dir < 0 else "mixed/neutral"),
                     "score": round(htf_score, 3)},
        "ltf_bias": {"direction": ("bullish" if ltf_dir > 0 else
                                   "bearish" if ltf_dir < 0 else "mixed/neutral"),
                     "score": round(ltf_score, 3)},
        "confluence_score": int(round(confluence)),
        "confidence": int(round(confluence * (sum(regime_conf) / len(regime_conf))
                                / 100)) if regime_conf else 0,
        "conflicts": conflicts,
        "detail": detail,
        "regimes": {tf: regime_evidence(regimes[tf]) for tf in available
                    if tf in regimes},
        # Loud, explicit documentation of the engine's role:
        "inform_only": True,
        "note": "context for analysts; never a vote and never a standalone gate",
    }
    return context


def _conflict_pairs(available: list[str], dirs: dict[str, int]) -> list[dict]:
    """Every pair of timeframes pointing opposite ways, stated plainly."""
    out = []
    for i, a in enumerate(available):
        for b in available[i + 1:]:
            if dirs[a] and dirs[b] and dirs[a] != dirs[b]:
                out.append({"pair": [a, b],
                            a: "bullish" if dirs[a] > 0 else "bearish",
                            b: "bullish" if dirs[b] > 0 else "bearish"})
    return out


def _spans_htf(pair: dict) -> bool:
    both = set(pair["pair"])
    return both <= set(HTF) and len(both) == 2
