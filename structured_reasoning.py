"""Structured Reasoning layer (§20.A): the auditable pre-decision process.

Before any decision is issued, the system must walk a disciplined path —
market context, information quality, competing hypotheses, evidence for
and against each, contradictions, historical comparison, uncertainty —
and the OUTPUT of that walk must be stored as an auditable summary.

This module structures that walk DETERMINISTICALLY over what the committee
and research evidence actually produced. It stores a SUMMARY of the
analysis process — hypotheses, evidence items, contradictions, scores —
and explicitly does NOT claim to store any model's internal chain of
thought (that claim would be dishonest; what we can audit is what went in,
what came out, and the mechanical structure between them).

Every scoring rule is documented and recomputable from the payload.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ── uncertainty contribution weights (documented, deterministic) ──────
W_ANALYST_DISAGREEMENT = 25
W_MTF_CONFLICT = 20
W_MTF_CONFLICT_PAIRS = 10
W_REGIME_CONTRADICTS = 15
W_OPPOSING_EVIDENCE = 10
W_UNRELIABLE_CALIBRATION = 15
W_WEAK_SIMILAR_CASES = 10
W_REGIME_UNCERTAIN = 10

UNCERTAINTY_WAIT_THRESHOLD = 60          # supervisor force-waits at >= this
UNCERTAINTY_DOWNGRADE_THRESHOLD = 30


@dataclass(frozen=True)
class Hypothesis:
    """One competing directional hypothesis with its evidence ledger."""
    direction: str                        # BUY / SELL
    thesis: str
    proponents: tuple[str, ...]
    dissenters: tuple[str, ...]
    supporting: tuple[dict, ...]          # {source, claim}
    opposing: tuple[dict, ...]
    avg_confidence: float

    def audit(self) -> dict:
        return {"direction": self.direction, "thesis": self.thesis[:400],
                "proponents": list(self.proponents),
                "dissenters": list(self.dissenters),
                "supporting": [dict(e) for e in self.supporting],
                "opposing": [dict(e) for e in self.opposing],
                "avg_confidence": self.avg_confidence}


@dataclass(frozen=True)
class ReasoningSummary:
    """The auditable summary of one analysis pass (§20.A / §20.F)."""
    market_context: dict
    information_quality: dict
    hypotheses: tuple[Hypothesis, ...]
    contradictions: tuple[dict, ...]
    historical_comparison: dict | None
    uncertainty: dict
    chosen_direction: str | None

    def audit_payload(self) -> dict:
        """Everything the audit trail needs — and nothing it must not claim."""
        return {
            "market_context": self.market_context,
            "information_quality": self.information_quality,
            "hypotheses": [h.audit() for h in self.hypotheses],
            "contradictions": [dict(c) for c in self.contradictions],
            "historical_comparison": self.historical_comparison,
            "uncertainty": self.uncertainty,
            "chosen_direction": self.chosen_direction,
            "process_note": "structured summary of the analysis process "
                            "(inputs, hypotheses, evidence, contradictions, "
                            "scores); not a model's internal chain of thought",
        }


# ── hypothesis construction ───────────────────────────────────────────

def build_hypotheses(committee: dict) -> list[Hypothesis]:
    """Group the analysts' opening reports into competing hypotheses.

    Every analyst who stated a direction becomes a proponent of that
    hypothesis; their evidence items become the supporting ledger, and the
    opposing side's evidence (plus the debate's strongest counterarguments
    and the Red Team's failure modes) become the opposing ledger.
    """
    initial = committee.get("initial") or {}
    debate = committee.get("debate") or {}
    red_team = committee.get("red_team") or {}

    by_side: dict[str, list[tuple[str, dict]]] = {}
    for role, report in initial.items():
        direction = (report or {}).get("direction")
        if direction in {"BUY", "SELL"}:
            by_side.setdefault(direction, []).append((str(role), report))

    failure_modes = [str(m) for m in (red_team.get("failure_modes") or [])][:8]
    hypotheses: list[Hypothesis] = []
    for direction, members in by_side.items():
        supporting, confidences = [], []
        for role, report in members:
            confidences.append(float(report.get("confidence") or 0))
            for item in (report.get("evidence") or [])[:8]:
                supporting.append({"source": role, "claim": str(item)[:300]})
        # Opposing ledger: the other side's evidence + their debate
        # counterarguments + Red Team failure modes (which oppose ANY trade).
        opposing = [{"source": "red_team", "claim": m} for m in failure_modes]
        other = "SELL" if direction == "BUY" else "BUY"
        for role, report in by_side.get(other, []):
            for item in (report.get("evidence") or [])[:8]:
                opposing.append({"source": role, "claim": str(item)[:300]})
            counter = (debate.get(role) or {}).get("strongest_counterargument")
            if counter:
                opposing.append({"source": f"{role}:debate",
                                 "claim": str(counter)[:300]})
        theses = [str(r.get("thesis") or "") for _, r in members if r.get("thesis")]
        hypotheses.append(Hypothesis(
            direction=direction,
            thesis=(" | ".join(t for t in theses if t))[:1200] or "(no thesis stated)",
            proponents=tuple(role for role, _ in members),
            dissenters=tuple(role for role, _ in by_side.get(other, [])),
            supporting=tuple(supporting[:16]),
            opposing=tuple(opposing[:16]),
            avg_confidence=round(sum(confidences) / len(confidences), 1)
            if confidences else 0.0,
        ))
    # Strongest hypothesis first (evidence count, then headcount).
    hypotheses.sort(key=lambda h: (len(h.supporting), len(h.proponents)),
                    reverse=True)
    return hypotheses


# ── contradictions ────────────────────────────────────────────────────

_REGIME_BEARISH = {"strong_down_trend", "breakout"}   # breakout is directional
_REGIME_BULLISH = {"strong_up_trend", "breakout"}


def find_contradictions(committee: dict, research: dict) -> list[dict]:
    """Every disagreement stated loudly: analysts, timeframes, regime-vs-call."""
    out: list[dict] = []
    initial = committee.get("initial") or {}
    sides = {str(r.get("direction")) for r in initial.values()
             if (r or {}).get("direction") in {"BUY", "SELL"}}
    if len(sides) > 1:
        out.append({"kind": "analyst_disagreement",
                    "detail": f"analysts split across {sorted(sides)}",
                    "severity": "high"})

    mtf = research.get("mtf_context") or {}
    if mtf.get("alignment") == "CONFLICTING" or mtf.get("conflicts"):
        pairs = [c.get("pair") for c in (mtf.get("conflicts") or [])]
        out.append({"kind": "timeframe_conflict",
                    "detail": f"MTF alignment {mtf.get('alignment')}; "
                              f"conflicting pairs: {pairs[:4]}",
                    "severity": "high" if mtf.get("alignment") == "CONFLICTING"
                    else "medium"})

    final_direction = ((committee.get("final_decision") or {})
                       .get("decision"))
    htf = ((mtf.get("htf_bias") or {}).get("direction"))
    if final_direction in {"BUY", "SELL"} and htf in {"bullish", "bearish"}:
        implied = "BUY" if htf == "bullish" else "SELL"
        if implied != final_direction:
            out.append({"kind": "regime_contradicts_call",
                        "detail": f"{final_direction} call against HTF bias "
                                  f"({htf}); confluence "
                                  f"{mtf.get('confluence_score')}",
                        "severity": "high"})

    regime = (research.get("regime") or {}).get("H1") or {}
    if regime.get("label") == "uncertain" and final_direction in {"BUY", "SELL"}:
        out.append({"kind": "regime_uncertain",
                    "detail": "H1 regime unclassifiable while a directional "
                              "call is being made",
                    "severity": "medium"})
    return out


# ── information quality ───────────────────────────────────────────────

def information_quality(research: dict, macro: dict,
                        calibration_state: dict | None) -> dict:
    """What the analysis had to work with, and how trustworthy it was."""
    calibration_state = calibration_state or {}
    similar = ((research.get("learning") or {}).get("similar_cases") or {})
    regime = (research.get("regime") or {}).get("H1") or {}
    return {
        "evidence_domains": sorted(k for k, v in research.items()
                                   if isinstance(v, (dict, list)) and v),
        "macro_evidence_sufficient": bool(macro.get("evidence_sufficient")),
        "macro_available": bool(macro.get("available")),
        "regime_confidence": regime.get("confidence"),
        "calibration_reliable": bool(calibration_state.get("reliable")),
        "calibration_basis": calibration_state.get("basis"),
        # Unified similar-cases contract (PR #8 §5): the win-rate-bearing
        # count is DECISIVE neighbours only; neighbours_used and the
        # sufficiency flag ride along for the audit record.
        "similar_cases_count": (similar.get("decisive_cases") or 0) if similar else 0,
        "similar_neighbors_used": (similar.get("neighbors_used") or 0) if similar else 0,
        "similar_sample_sufficient": bool(similar.get("sample_sufficient")) if similar else False,
        "strategy_signals": len(research.get("strategy_signals") or []),
    }


# ── uncertainty ───────────────────────────────────────────────────────

def assess_uncertainty(hypotheses: list[Hypothesis], contradictions: list[dict],
                       information: dict, chosen_direction: str | None) -> dict:
    """Deterministic uncertainty score; every contribution is listed.

    Bands: < 30 low, 30-59 moderate, >= 60 high (the supervisor force-waits
    at the high band). This is a STRUCTURE score — it measures how contested
    and how well-grounded the analysis is, not a probability of success.
    """
    score = 0
    drivers: list[dict] = []

    def add(weight: int, code: str, detail: str):
        nonlocal score
        score += weight
        drivers.append({"code": code, "weight": weight, "detail": detail})

    kinds = {c["kind"] for c in contradictions}
    if "analyst_disagreement" in kinds:
        add(W_ANALYST_DISAGREEMENT, "analyst_disagreement",
            "analysts split across directions")
    if "timeframe_conflict" in kinds:
        conflicts_high = any(c["kind"] == "timeframe_conflict"
                             and c["severity"] == "high" for c in contradictions)
        add(W_MTF_CONFLICT if conflicts_high else W_MTF_CONFLICT_PAIRS,
            "timeframe_conflict", "timeframes disagree")
    if "regime_contradicts_call" in kinds:
        add(W_REGIME_CONTRADICTS, "regime_contradicts_call",
            "market context opposes the call")
    if "regime_uncertain" in kinds:
        add(W_REGIME_UNCERTAIN, "regime_uncertain",
            "market regime unclassifiable")

    chosen = next((h for h in hypotheses
                   if h.direction == chosen_direction), None)
    if chosen is not None and len(chosen.opposing) > len(chosen.supporting):
        add(W_OPPOSING_EVIDENCE, "opposing_evidence",
            f"{len(chosen.opposing)} opposing vs "
            f"{len(chosen.supporting)} supporting evidence items")
    if not information.get("calibration_reliable", False):
        add(W_UNRELIABLE_CALIBRATION, "unreliable_calibration",
            "stated confidence has no calibrated historical basis")
    similar_count = information.get("similar_cases_count") or 0
    if 0 < similar_count < 5:
        add(W_WEAK_SIMILAR_CASES, "weak_similar_cases",
            f"only {similar_count} decisive similar historical cases")

    score = min(100, score)
    band = "low" if score < UNCERTAINTY_DOWNGRADE_THRESHOLD else \
           "moderate" if score < UNCERTAINTY_WAIT_THRESHOLD else "high"
    return {"score": score, "band": band, "drivers": drivers,
            "thresholds": {"downgrade": UNCERTAINTY_DOWNGRADE_THRESHOLD,
                           "force_wait": UNCERTAINTY_WAIT_THRESHOLD}}


# ── the full walk ─────────────────────────────────────────────────────

def build_reasoning_summary(committee: dict, research: dict, macro: dict,
                            calibration_state: dict | None = None) -> ReasoningSummary:
    """Assemble §20.A's eight steps into one auditable summary.

    1 context, 2 information quality, 3-4 hypotheses + evidence ledgers,
    5 contradictions, 6 historical comparison, 7 uncertainty, 8 the chosen
    direction (stated, not justified here — justification is the committee's
    rationale; this layer structures and challenges it).
    """
    hypotheses = build_hypotheses(committee)
    contradictions = find_contradictions(committee, research)
    info = information_quality(research, macro, calibration_state)
    chosen = ((committee.get("final_decision") or {}).get("decision"))
    if chosen not in {"BUY", "SELL"}:
        chosen = None
    mtf = research.get("mtf_context") or {}
    regime = (research.get("regime") or {}).get("H1") or {}
    similar = ((research.get("learning") or {}).get("similar_cases") or {}) or None
    return ReasoningSummary(
        market_context={
            "regime_h1": regime.get("label"),
            "regime_confidence": regime.get("confidence"),
            "mtf_alignment": mtf.get("alignment"),
            "confluence_score": mtf.get("confluence_score"),
            "htf_bias": (mtf.get("htf_bias") or {}).get("direction"),
        },
        information_quality=info,
        hypotheses=tuple(hypotheses),
        contradictions=tuple(contradictions),
        historical_comparison=similar,
        uncertainty=assess_uncertainty(hypotheses, list(contradictions), info,
                                       chosen),
        chosen_direction=chosen,
    )
