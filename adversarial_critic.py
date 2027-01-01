"""Adversarial Critic (§20.B): challenge the analysis before it stands.

An independent reviewer whose entire job is to attack the final analysis.
It asks the six mandated questions and answers them MECHANICALLY from the
structured reasoning summary — no LLM, no discretion, nothing that can be
talked around:

- what could make this hypothesis wrong?
- was contrary evidence ignored?
- are there conflicting indicators?
- is the analysis built on weak or stale data?
- are there unaccounted news / volatility risks?
- does the decision show overfitting or confirmation bias?

And the binding rule: a decision is NOT allowed to pass merely because a
majority of analysts agreed with it — headcount is not evidence. The
critic produces objections; the Research Supervisor decides what happens
to them. High-severity objections cannot be outvoted by anyone.

WHAT THIS IS (PR #8 §9, stated plainly): a DETERMINISTIC CODE-RULE layer,
not an AI model. Every objection it raises is the output of fixed, named
rules over the structured summary — fully reproducible, auditable in
source, and identical on every run for the same inputs. The only AI
models in this engine are the committee's LLM analysts; this layer and
the supervisor exist precisely so their output is challenged by rules
that cannot be talked around. An optional advisory LLM reviewer exists
separately (advisory_reviewer) and can never remove an objection raised
here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from structured_reasoning import ReasoningSummary

HIGH = "high"
MEDIUM = "medium"

# Regimes in which a directional call carries unaccounted volatility risk.
HOSTILE_REGIMES = {"liquidity_shock", "news_driven", "high_volatility"}
# Below this many UNIQUE supporting items, a decision rests on headcount.
MIN_INDEPENDENT_SUPPORT = 2
# Stated confidence at/above this with no calibration basis is overconfident.
UNRELIABLE_CONFIDENCE_FLOOR = 70


@dataclass(frozen=True)
class Objection:
    code: str
    question: str                 # the §B question this objection answers
    severity: str                 # high | medium
    detail: str
    facts: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CriticReport:
    objections: tuple[Objection, ...]
    challenged_direction: str | None

    @property
    def high_severity(self) -> tuple[Objection, ...]:
        return tuple(o for o in self.objections if o.severity == HIGH)

    def audit(self) -> dict:
        return {"challenged_direction": self.challenged_direction,
                "objections": [{"code": o.code, "question": o.question,
                                "severity": o.severity, "detail": o.detail,
                                "facts": o.facts} for o in self.objections],
                "high_severity_count": len(self.high_severity),
                "binding_rule": "a majority vote is not evidence; "
                                "high-severity objections must be addressed, "
                                "not outvoted"}


class AdversarialCritic:
    """Deterministic challenger over one reasoning summary."""

    def critique(self, summary: ReasoningSummary, committee: dict,
                 research: dict) -> CriticReport:
        objections: list[Objection] = []
        chosen = summary.chosen_direction
        hypothesis = next((h for h in summary.hypotheses
                           if h.direction == chosen), None)
        red_team = committee.get("red_team") or {}
        initial = committee.get("initial") or {}

        # 1. What could make this hypothesis wrong? An unfalsifiable
        #    analysis (no invalidation statement anywhere) cannot be
        #    challenged — which is itself the objection.
        invalidations = [str(r.get("invalidation") or "").strip()
                         for r in initial.values()
                         if str(r.get("invalidation") or "").strip()]
        if chosen and not invalidations and not red_team.get("failure_modes"):
            objections.append(Objection(
                "UNFALSIFIABLE_ANALYSIS",
                "what could make this hypothesis wrong?",
                HIGH,
                "no analyst stated an invalidation condition and the Red "
                "Team listed no failure modes; the thesis cannot be "
                "falsified, so it cannot be defended",
                {"invalidation_statements": 0}))

        # 2. Was contrary evidence ignored? The opposing ledger outweighing
        #    the supporting ledger on the CHOSEN side.
        if hypothesis is not None and \
                len(hypothesis.opposing) > len(hypothesis.supporting):
            objections.append(Objection(
                "OPPOSING_EVIDENCE_OUTWEIGHS",
                "was contrary evidence ignored?",
                HIGH,
                f"the chosen {chosen} hypothesis carries "
                f"{len(hypothesis.opposing)} opposing evidence items "
                f"against {len(hypothesis.supporting)} supporting",
                {"opposing": len(hypothesis.opposing),
                 "supporting": len(hypothesis.supporting)}))

        # 3. Conflicting indicators: analysts split and/or timeframes at war.
        kinds = {c["kind"] for c in summary.contradictions}
        if "analyst_disagreement" in kinds or "timeframe_conflict" in kinds:
            details = "; ".join(c["detail"] for c in summary.contradictions
                                if c["kind"] in {"analyst_disagreement",
                                                 "timeframe_conflict"})
            objections.append(Objection(
                "CONFLICTING_INDICATORS",
                "are there conflicting indicators?",
                MEDIUM, details[:400],
                {"contradiction_kinds": sorted(
                    k for k in kinds if k in {"analyst_disagreement",
                                              "timeframe_conflict"})}))

        # 4. Weak or stale data: macro evidence insufficient while being
        #    cited, or a regime the classifier refused to call.
        info = summary.information_quality
        if info.get("macro_available") and \
                not info.get("macro_evidence_sufficient"):
            objections.append(Objection(
                "WEAK_MACRO_EVIDENCE",
                "is the analysis built on weak or stale data?",
                MEDIUM,
                "macro evidence was marked INSUFFICIENT by its own gate; "
                "macro-driven reasoning cannot support this decision",
                {"macro_evidence_sufficient": False}))
        if summary.market_context.get("regime_h1") == "uncertain":
            objections.append(Objection(
                "REGIME_UNCLASSIFIABLE",
                "is the analysis built on weak or stale data?",
                MEDIUM,
                "the H1 regime classifier failed closed to uncertain; the "
                "market state this decision relies on was not measurable",
                {"regime_h1": "uncertain"}))

        # 5. Unaccounted news / volatility risk.
        regime = summary.market_context.get("regime_h1")
        if regime in HOSTILE_REGIMES:
            objections.append(Objection(
                "HOSTILE_MARKET_STATE",
                "are there unaccounted news or volatility risks?",
                HIGH if regime in {"liquidity_shock", "news_driven"} else MEDIUM,
                f"the market is in a {regime} regime; directional calls "
                "carry risks the standard risk model does not price",
                {"regime_h1": regime}))

        # 6. Overfitting / confirmation bias markers: (a) unanimous
        #    agreement with high confidence and no calibration basis is a
        #    herding signature; (b) a decision resting on headcount rather
        #    than independent evidence items.
        if chosen:
            supporters = [r for r in initial.values()
                          if (r or {}).get("direction") == chosen]
            dissenter_count = len(hypothesis.dissenters) if hypothesis else 0
            unanimous = dissenter_count == 0 and len(supporters) >= 3
            overconfident = (committee.get("final_decision") or {}) \
                .get("confidence", 0)
            if unanimous and not info.get("calibration_reliable") \
                    and overconfident >= UNRELIABLE_CONFIDENCE_FLOOR:
                objections.append(Objection(
                    "CONFIRMATION_BIAS_MARKER",
                    "does the decision show overfitting or confirmation bias?",
                    MEDIUM,
                    f"unanimous agreement ({len(supporters)} analysts) at "
                    f"{overconfident}% confidence with no calibrated "
                    "historical basis — a herding signature",
                    {"unanimous": True, "stated_confidence": overconfident}))
            if hypothesis is not None and len(hypothesis.supporting) \
                    < MIN_INDEPENDENT_SUPPORT and len(hypothesis.proponents) >= 3:
                objections.append(Objection(
                    "MAJORITY_ONLY_BASIS",
                    "does the decision show overfitting or confirmation bias?",
                    HIGH,
                    f"{len(hypothesis.proponents)} analysts support {chosen} "
                    f"with fewer than {MIN_INDEPENDENT_SUPPORT} independent "
                    "evidence items; the decision rests on headcount, and a "
                    "majority vote is not evidence",
                    {"proponents": len(hypothesis.proponents),
                     "supporting_items": len(hypothesis.supporting)}))

        # Highest severity first, then code for stable ordering.
        objections.sort(key=lambda o: (o.severity != HIGH, o.code))
        return CriticReport(tuple(objections), chosen)
