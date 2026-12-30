"""Four-level learning architecture — Levels 2 and 3 (master prompt §8).

Level 2 — CalibrationAdvisor: turns COMPLETED decision records (from the
Decision Journal) into per-analyst calibration evidence ("you assign 80%
but realised 55% at n=41"), filtered to records that existed BEFORE the
decision being advised (no future information), with minimum-sample gates.
The committee is told the evidence; it is never forced to obey it.

Level 3 — SimilarCaseMemory: retrieval-based historical market memory.
Every journal decision carries a `features` snapshot (Phase 2); recall()
finds the k most similar past cases — comparing only numeric feature
leaves on a versioned key schema — and reports their realised outcomes
with sample sizes. Temporal leakage protection: cases dated at/after the
query instant are invisible. Fewer than min_cases comparable cases →
None (no fabricated analogues).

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
        it is advising."""
        per_agent: dict[str, list[dict[str, Any]]] = {}
        for row in self.journal.list_decisions(limit=1000):
            if float(row["created_at"]) >= float(as_of) or not row["has_outcome"]:
                continue
            record = self.journal.get_decision(row["decision_id"]) or {}
            outcome = (record.get("outcome") or {}).get("outcome")
            if outcome not in {"TP1", "SL"}:
                continue                       # only decisive outcomes grade a call
            win = outcome == "TP1"
            committee = record.get("committee") or {}
            for role, first in (committee.get("initial") or {}).items():
                direction = first.get("direction")
                if direction not in {"BUY", "SELL"}:
                    continue                   # abstentions carry no calibration data
                confidence = first.get("confidence")
                if not isinstance(confidence, (int, float)):
                    continue
                # An analyst whose direction matched the traded side is graded
                # on that trade; opposing analysts are not graded on it.
                side = (record.get("signal") or {}).get("decision") or \
                    (record.get("committee", {}).get("final_decision") or {}).get("decision")
                if side in {"BUY", "SELL"} and direction != side:
                    continue
                per_agent.setdefault(str(role), []).append(
                    {"confidence": float(confidence), "win": win})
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
                "note": "historical realised accuracy vs stated confidence; "
                        "use it to calibrate your confidence, not to copy trades",
            }
        return payload


class SimilarCaseMemory:
    """Level 3: retrieval of the most similar past committee cases."""

    def __init__(self, journal, k: int = DEFAULT_K, min_cases: int = DEFAULT_MIN_CASES):
        self.journal = journal
        self.k = max(1, int(k))
        self.min_cases = max(1, int(min_cases))

    def _load_cases(self, as_of: float, schema: str) -> list[Case]:
        cases: list[Case] = []
        for row in self.journal.list_decisions(limit=2000):
            if float(row["created_at"]) >= float(as_of) or not row["has_outcome"]:
                continue                       # temporal leakage protection
            record = self.journal.get_decision(row["decision_id"]) or {}
            features = (record.get("snapshots") or {}).get("features")
            if not isinstance(features, dict):
                continue
            leaves = _numeric_leaves(features)
            if not leaves or feature_schema_hash(leaves) != schema:
                continue                       # only same-schema cases compare
            outcome = (record.get("outcome") or {}).get("outcome")
            if outcome not in {"TP1", "SL", "OPEN", "AMBIGUOUS"}:
                continue
            cases.append(Case(row["decision_id"], float(row["created_at"]),
                              leaves, str(outcome)))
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
        """k nearest same-schema cases with realised outcomes, or None when
        fewer than min_cases are comparable (no fabricated analogues)."""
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
        return {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "as_of": float(as_of),
            "n_comparable": len(cases),
            "k": len(neighbours),
            "tp1": tp1,
            "sl": sl,
            "tp1_rate": round(tp1 / max(1, tp1 + sl) * 100, 1) if (tp1 + sl) else None,
            "case_ids": [c.decision_id for c in neighbours],
            "note": "historical analogues with the same feature schema; evidence "
                    "to weigh, not an instruction to follow",
        }
