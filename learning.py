"""Four-level learning architecture — Levels 2 and 3 (master prompt §8).

Level 2 — CalibrationAdvisor: turns COMPLETED decision records (from the
Decision Journal) into per-analyst calibration evidence ("you assign 80%
but realised 55% at n=41"), filtered to records that existed BEFORE the
decision being advised (no future information), with minimum-sample gates.
The committee is told the evidence; it is never forced to obey it.

SELECTION BIAS, stated plainly (PR #8 §7): an analyst is graded ONLY on
trades whose traded side they ENDORSED (first-round direction matched the
traded side) — this is COMMITTEE-AGREEMENT calibration, not independent
forecasting skill. Opposing analysts are NOT graded on trades they
opposed (never failed for dissenting); they simply accumulate no evidence
there. The independent per-direction view (dissenters graded against the
realised move) lives in agent_performance.independent_calls.

Level 3 — SimilarCaseMemory: retrieval-based historical market memory.
Every journal decision carries a `features` snapshot (Phase 2); recall()
finds the k most similar past cases — comparing only numeric feature
leaves on a versioned key schema — and reports their realised outcomes
under ONE unified contract (PR #8 §5): ``comparable_cases``,
``neighbors_used``, ``decisive_cases``, ``tp1_count``, ``sl_count``,
``win_rate`` (a FRACTION in [0, 1], ``win_rate_unit`` =
"fraction_0_to_1") and ``sample_sufficient``. ``win_rate`` is computed
on DECISIVE outcomes (TP1/SL) only — OPEN/AMBIGUOUS/EXPIRED/
LIMIT_NOT_FILLED never enter the denominator. Temporal leakage
protection: cases dated at/after the query instant are invisible.
Fewer than min_cases comparable cases → None (no fabricated analogues).

Level 4 (fine-tuning) is deliberately NOT implemented (§8: defer until
Levels 2-3 prove stable out-of-sample gains).

Absolute learning restrictions (§8) hold by construction: this module
only READS the journal and PRODUCES evidence text/dicts for prompts; it
has no access to execution, risk limits, or any safety control.
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

from performance import MIN_SAMPLE_FOR_METRICS

logger = logging.getLogger(__name__)

CALIBRATION_SCHEMA_VERSION = 1
MEMORY_SCHEMA_VERSION = 1
DEFAULT_K = 5
DEFAULT_MIN_CASES = 8
DEFAULT_MIN_DECISIVE = 5              # decisive neighbours needed for win_rate


def _numeric_leaves(value: Any, prefix: str = "") -> dict[str, float]:
    """Flatten a nested payload into {dotted.path: number} leaves."""
    leaves: dict[str, float] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            leaves.update(_numeric_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            leaves[prefix] = float(value)
    return leaves


def feature_schema_hash(leaves: dict[str, float]) -> str:
    """Stable schema fingerprint: WHICH features exist, not their values."""
    return hashlib.sha256("|".join(sorted(leaves)).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Case:
    decision_id: str
    created_at: float
    leaves: dict[str, float]
    outcome: str


class CalibrationAdvisor:
    """Level 2: per-analyst calibration evidence from completed records."""

    def __init__(self, journal, min_sample: int = MIN_SAMPLE_FOR_METRICS):
        self.journal = journal
        self.min_sample = max(1, int(min_sample))

    def agent_records(self, as_of: float) -> dict[str, list[dict[str, Any]]]:
        """(agent, confidence, win) triples from decisions that completed
        BEFORE as_of — the advisor can never see the future of the decision
        it is advising.

        SELECTION: only analysts whose direction matched the traded side
        are graded (committee-agreement view); dissenters are not graded
        on trades they opposed.
        """
        per_agent: dict[str, list[dict[str, Any]]] = {}
        page_size, offset = 500, 0
        while True:
            page = self.journal.completed_decisions(
                as_of=float(as_of), limit=page_size, offset=offset)
            for row in page:
                if float(row["created_at"]) >= float(as_of):
                    continue
                record = self.journal.get_decision(row["decision_id"]) or {}
                if float(record.get("outcome_at") or float("inf")) >= float(as_of):
                    continue
                outcome = (record.get("outcome") or {}).get("outcome")
                if outcome not in {"TP1", "SL"}:
                    continue
                win = outcome == "TP1"
                committee = record.get("committee") or {}
                for role, first in (committee.get("initial") or {}).items():
                    direction = (first or {}).get("direction")
                    if direction not in {"BUY", "SELL"}:
                        continue
                    confidence = first.get("confidence")
                    if not isinstance(confidence, (int, float)):
                        continue
                    side = (record.get("signal") or {}).get("decision") or \
                        (record.get("committee", {}).get("final_decision") or {}).get("decision")
                    if side in {"BUY", "SELL"} and direction != side:
                        continue
                    per_agent.setdefault(str(role), []).append(
                        {"confidence": float(confidence), "win": win})
            if len(page) < page_size:
                break
            offset += page_size
        return per_agent

    def evidence(self, as_of: float) -> dict[str, Any]:
        """Prompt-ready calibration evidence per analyst (empty when the
        sample is below the gate)."""
        from performance import calibration
        payload: dict[str, Any] = {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "as_of": float(as_of),
            "min_sample": self.min_sample,
            "agents": {},
            # §7: what this evidence measures — and what it does not.
            "measurement": {
                "view": "committee_agreement",
                "note": "each analyst is graded only on trades whose traded "
                        "side they endorsed; opposing analysts are not graded "
                        "on trades they opposed (not failed for dissenting)",
            },
        }
        for agent, records in self.agent_records(as_of).items():
            report = calibration(records)
            if report.get("valid", 0) < self.min_sample:
                continue                       # gate: never small-sample shaming
            buckets = [b for b in report.get("buckets", []) if b["count"] >= self.min_sample]
            if not buckets:
                continue
            payload["agents"][agent] = {
                "brier": report.get("brier"),
                "buckets": buckets,
                "note": "historical realised accuracy vs stated confidence "
                        "on endorsed trades; use it to calibrate your "
                        "confidence, not to copy trades",
            }
        return payload


class SimilarCaseMemory:
    """Level 3: retrieval of the most similar past committee cases."""

    # Resolved outcome kinds eligible as comparable neighbours. AMBIGUOUS /
    # EXPIRED / LIMIT_NOT_FILLED are comparable (same schema, resolved) but
    # NON-decisive: they never enter the win_rate denominator.
    COMPARABLE_OUTCOMES = frozenset(
        {"TP1", "SL", "AMBIGUOUS", "EXPIRED", "LIMIT_NOT_FILLED"})
    DECISIVE_OUTCOMES = frozenset({"TP1", "SL"})

    def __init__(self, journal, k: int = DEFAULT_K, min_cases: int = DEFAULT_MIN_CASES,
                 min_decisive: int = DEFAULT_MIN_DECISIVE):
        self.journal = journal
        self.k = max(1, int(k))
        self.min_cases = max(1, int(min_cases))
        self.min_decisive = max(1, int(min_decisive))

    def _load_cases(self, as_of: float, schema: str) -> list[Case]:
        cases: list[Case] = []
        page_size, offset = 500, 0
        while True:
            page = self.journal.completed_decisions(
                as_of=float(as_of), limit=page_size, offset=offset)
            for row in page:
                if float(row["created_at"]) >= float(as_of):
                    continue
                record = self.journal.get_decision(row["decision_id"]) or {}
                if float(record.get("outcome_at") or float("inf")) >= float(as_of):
                    continue
                features = (record.get("snapshots") or {}).get("features")
                if not isinstance(features, dict):
                    continue
                leaves = _numeric_leaves(features)
                if not leaves or feature_schema_hash(leaves) != schema:
                    continue
                outcome = (record.get("outcome") or {}).get("outcome")
                if outcome not in self.COMPARABLE_OUTCOMES:
                    continue
                cases.append(Case(row["decision_id"], float(row["created_at"]),
                                  leaves, str(outcome)))
            if len(page) < page_size:
                break
            offset += page_size
        return cases

    @staticmethod
    def _distance(query: dict[str, float], case: dict[str, float]) -> float:
        """Mean absolute difference over SHARED keys, normalised per key by
        the pair's own magnitude (scale-free). No shared keys -> infinite."""
        shared = set(query) & set(case)
        if not shared:
            return math.inf
        total = 0.0
        for key in shared:
            span = abs(query[key]) + abs(case[key])
            total += abs(query[key] - case[key]) / span if span > 0 else 0.0
        return total / len(shared)

    def recall(self, features: dict[str, Any], as_of: float) -> dict[str, Any] | None:
        """k nearest same-schema cases under the unified contract, or None
        when fewer than min_cases are comparable (no fabricated analogues).

        Unified contract (PR #8 §5) — every consumer reads these keys:

        - ``comparable_cases``: same-schema resolved cases before ``as_of``
        - ``neighbors_used``: how many nearest neighbours were returned
        - ``decisive_cases``: neighbours with a TP1/SL resolution
        - ``tp1_count`` / ``sl_count``: decisive outcome split
        - ``win_rate``: tp1/(tp1+sl) as a FRACTION in [0, 1]
          (``win_rate_unit`` = "fraction_0_to_1"); None when there are no
          decisive neighbours. OPEN/AMBIGUOUS/EXPIRED/LIMIT_NOT_FILLED
          never enter the denominator.
        - ``sample_sufficient``: decisive_cases >= min_decisive
        """
        leaves = _numeric_leaves(features)
        if not leaves:
            return None
        schema = feature_schema_hash(leaves)
        cases = self._load_cases(as_of, schema)
        if len(cases) < self.min_cases:
            return None
        ranked = sorted(
            ((self._distance(leaves, case.leaves), case) for case in cases),
            key=lambda pair: pair[0])[:self.k]
        neighbours = [case for _, case in ranked]
        tp1 = sum(1 for c in neighbours if c.outcome == "TP1")
        sl = sum(1 for c in neighbours if c.outcome == "SL")
        decisive = tp1 + sl
        return {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "as_of": float(as_of),
            "comparable_cases": len(cases),
            "neighbors_used": len(neighbours),
            "decisive_cases": decisive,
            "tp1_count": tp1,
            "sl_count": sl,
            "win_rate": round(tp1 / decisive, 3) if decisive else None,
            "win_rate_unit": "fraction_0_to_1",
            "sample_sufficient": decisive >= self.min_decisive,
            "case_ids": [c.decision_id for c in neighbours],
            "note": "historical analogues with the same feature schema; "
                    "win_rate covers decisive (TP1/SL) outcomes only — "
                    "evidence to weigh, not an instruction to follow",
        }
