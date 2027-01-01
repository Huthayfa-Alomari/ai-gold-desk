"""Research Supervisor (§20.C): the final quality authority before a signal.

Reviews the whole analysis — evidence quality, data reliability, analyst
agreement, timeframe alignment, market state, similar historical outcomes
and the Adversarial Critic's objections — and can, by explicit rule:

    REJECT               the analysis is not usable at all
    FORCE_WAIT           tradeable direction exists but must not be traded now
    DOWNGRADE_CONFIDENCE proceed with reduced, honestly-stated confidence
    APPROVE              proceed as issued

Deterministic cascade, code-level like the macro gate: no LLM discretion
can soften it. The supervisor may ONLY reduce confidence, never inflate
it. High-severity critic objections cannot be outvoted — the only path
past them is the objection being addressed (which, in this engine, means
the decision does not go out this cycle).

WHAT THIS IS (PR #8 §9, stated plainly): a DETERMINISTIC CODE-RULE layer,
not an AI model and not an LLM. Every verdict is the output of a fixed,
ordered rule cascade over the structured summary and critic report —
reproducible, auditable in source, identical on every run. The committee's
LLM analysts produce the analysis; these rule layers decide what may
leave the engine, so no model can talk its way past them. The optional
advisory LLM reviewer (advisory_reviewer) annotates AFTER the verdict and
cannot change it in any way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from adversarial_critic import CriticReport, HIGH
from structured_reasoning import (ReasoningSummary,
                                  UNCERTAINTY_WAIT_THRESHOLD,
                                  UNCERTAINTY_DOWNGRADE_THRESHOLD)

# Calibrated win-probability below this cannot carry a directional signal.
CALIBRATED_FLOOR = 0.40
# When downgrading without a calibrated basis, cap stated confidence here.
DOWNGRADE_CAP = 60
# Similar historical cases must show at least this win rate to count as
# supporting (and only with a minimal sample).
SIMILAR_MIN_SAMPLE = 5
SIMILAR_MIN_WIN_RATE = 0.40

VERDICTS = ("APPROVE", "DOWNGRADE_CONFIDENCE", "FORCE_WAIT", "REJECT")


@dataclass(frozen=True)
class SupervisionVerdict:
    verdict: str
    reasons: tuple[str, ...] = ()
    confidence_cap: int | None = None      # only ever downward
    addressed: tuple[str, ...] = ()        # objection codes handled by rule
    unaddressed: tuple[str, ...] = ()      # objection codes that forced a block

    @property
    def blocks_signal(self) -> bool:
        return self.verdict in {"REJECT", "FORCE_WAIT"}

    def audit(self) -> dict:
        return {"verdict": self.verdict, "reasons": list(self.reasons),
                "confidence_cap": self.confidence_cap,
                "addressed_objections": list(self.addressed),
                "unaddressed_objections": list(self.unaddressed),
                "can_reduce_confidence_only": True}


@dataclass(frozen=True)
class CalibrationState:
    """What the calibration layer actually knows (§20.D input)."""
    reliable: bool
    calibrated_probability: float | None = None    # empirical, 0-1
    basis: dict | None = None                      # bucket / sample facts

    def audit(self) -> dict:
        return {"reliable": self.reliable,
                "calibrated_probability": self.calibrated_probability,
                "basis": self.basis}


class ResearchSupervisor:
    """Deterministic review over summary + critic report + calibration."""

    def review(self, summary: ReasoningSummary, critic: CriticReport,
               stated_confidence: int,
               calibration: CalibrationState | None = None) -> SupervisionVerdict:
        calibration = calibration or CalibrationState(reliable=False)

        # 1. REJECT: the analysis is not usable at all — no measurable
        #    hypothesis for the chosen direction, or no evidence domains.
        if summary.chosen_direction and not summary.hypotheses:
            return SupervisionVerdict(
                "REJECT", ("no testable hypothesis was constructed for the "
                           "chosen direction",))
        if not summary.information_quality.get("evidence_domains"):
            return SupervisionVerdict(
                "REJECT", ("no populated evidence domain was available to "
                           "the committee",))

        # 3. FORCE_WAIT: high-severity objections stand. They cannot be
        #    outvoted — the mandate says so.
        high = critic.high_severity
        if high:
            return SupervisionVerdict(
                "FORCE_WAIT",
                tuple(f"{o.code}: {o.detail}" for o in high),
                unaddressed=tuple(o.code for o in high))

        # 4. FORCE_WAIT: high-band uncertainty.
        if summary.uncertainty["score"] >= UNCERTAINTY_WAIT_THRESHOLD:
            return SupervisionVerdict(
                "FORCE_WAIT",
                (f"uncertainty score {summary.uncertainty['score']} "
                 f"(>= {UNCERTAINTY_WAIT_THRESHOLD}): "
                 + "; ".join(d["code"] for d in summary.uncertainty["drivers"])
                 or "contested analysis",))

        # 5. FORCE_WAIT: calibrated history says the probability is below
        #    the floor — the evidence does not support the call.
        if calibration.reliable and calibration.calibrated_probability is not None \
                and calibration.calibrated_probability < CALIBRATED_FLOOR:
            return SupervisionVerdict(
                "FORCE_WAIT",
                (f"calibrated win probability "
                 f"{calibration.calibrated_probability:.0%} is below the "
                 f"{CALIBRATED_FLOOR:.0%} floor "
                 f"(basis: {calibration.basis})",))

        # 6. DOWNGRADE: medium objections, moderate uncertainty, or an
        #    uncalibrated high confidence — proceed, but honestly weaker.
        medium = tuple(o for o in critic.objections if o.severity != HIGH)
        downgrade_reasons: list[str] = []
        if medium:
            downgrade_reasons += [f"{o.code}: {o.detail}" for o in medium]
        if summary.uncertainty["score"] >= UNCERTAINTY_DOWNGRADE_THRESHOLD:
            downgrade_reasons.append(
                f"uncertainty score {summary.uncertainty['score']} "
                f"(>= {UNCERTAINTY_DOWNGRADE_THRESHOLD})")
        if not calibration.reliable and stated_confidence >= 70:
            downgrade_reasons.append(
                f"stated confidence {stated_confidence}% has no calibrated "
                "historical basis")

        similar = summary.historical_comparison or {}
        if similar:
            # Unified similar-cases contract (PR #8 §5): win_rate is a
            # FRACTION over DECISIVE (TP1/SL) outcomes only, so the sample
            # gate applies to decisive_cases — non-decisive neighbours
            # (AMBIGUOUS/EXPIRED/LIMIT_NOT_FILLED) never inflate it.
            decisive = similar.get("decisive_cases") or 0
            win_rate = similar.get("win_rate")   # fraction 0..1 or None
            unit = similar.get("win_rate_unit")
            if unit == "fraction_0_to_1" and win_rate is not None \
                    and decisive >= SIMILAR_MIN_SAMPLE \
                    and win_rate < SIMILAR_MIN_WIN_RATE:
                downgrade_reasons.append(
                    f"similar historical cases won only {win_rate:.0%} "
                    f"of {decisive} decisive cases")

        if downgrade_reasons:
            cap = DOWNGRADE_CAP
            if calibration.reliable and calibration.calibrated_probability:
                cap = min(cap, int(round(
                    calibration.calibrated_probability * 100)))
            cap = min(cap, stated_confidence)     # never upward
            return SupervisionVerdict(
                "DOWNGRADE_CONFIDENCE", tuple(downgrade_reasons),
                confidence_cap=cap,
                addressed=tuple(o.code for o in medium))

        # 7. APPROVE.
        return SupervisionVerdict("APPROVE", (
            "evidence ledgers populated, no standing objections, uncertainty "
            f"{summary.uncertainty['score']} in the low band",
        ))
