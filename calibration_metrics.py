"""Calibration metrics (§20.D): LLM confidence is NOT a probability.

An LLM's stated confidence is an opinion. A probability is a frequency.
This module converts the former toward the latter using the ONLY honest
source — qualified historical outcomes — and refuses to produce a number
when the history is too thin:

- reliability_diagram(): confidence buckets with realized win rates,
  Wilson confidence intervals and per-bucket gaps.
- expected_calibration_error(): sample-weighted mean |realized - stated|.
- calibrate_confidence(): map a stated confidence onto the empirical win
  rate of its bucket — None (unreliable) below the minimum sample.
- decision_calibration(): committee-level calibration from the journal —
  what happened to past FINAL decisions stated at this confidence level.

Brier scoring already exists in performance.calibration (per analyst);
this module adds the decision-level view the supervisor consumes.
"""
from __future__ import annotations

from typing import Any

from walkforward import wilson_ci

MIN_BUCKET_SAMPLE = 10          # below this a bucket says nothing
BUCKET_EDGES = (0, 20, 40, 60, 80, 101)
BUCKET_LABELS = ("0-20", "20-40", "40-60", "60-80", "80-100")


def _valid(records: list[dict]) -> list[dict]:
    return [r for r in records
            if isinstance(r.get("confidence"), (int, float))
            and isinstance(r.get("win"), bool)
            and 0 <= r["confidence"] <= 100]


def _bucket_of(confidence: float) -> str:
    for label, lo, hi in zip(BUCKET_LABELS, BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        if lo <= confidence < hi:
            return label
    return BUCKET_LABELS[-1]


def reliability_diagram(records: list[dict],
                        min_bucket_sample: int = MIN_BUCKET_SAMPLE) -> dict:
    """Confidence buckets vs realized win rates, with Wilson intervals."""
    valid = _valid(records)
    diagram = {"records": len(valid), "min_bucket_sample": min_bucket_sample,
               "buckets": []}
    for label, lo, hi in zip(BUCKET_LABELS, BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        group = [r for r in valid if lo <= r["confidence"] < hi]
        if not group:
            continue
        wins = sum(1 for r in group if r["win"])
        rate = wins / len(group)
        ci = wilson_ci(wins, len(group))
        mean_conf = sum(r["confidence"] for r in group) / len(group)
        diagram["buckets"].append({
            "bucket": label, "count": len(group),
            "mean_stated_confidence": round(mean_conf, 1),
            "realized_win_rate": round(rate, 4),
            "wilson_95": [round(c, 4) for c in ci] if ci else None,
            "gap": round(rate * 100 - mean_conf, 1),
            "reliable": len(group) >= min_bucket_sample,
        })
    return diagram


def expected_calibration_error(records: list[dict],
                               min_bucket_sample: int = MIN_BUCKET_SAMPLE) \
        -> float | None:
    """Sample-weighted ECE over buckets that have enough data; None when
    no bucket qualifies (never a fake zero)."""
    diagram = reliability_diagram(records, min_bucket_sample)
    usable = [b for b in diagram["buckets"] if b["reliable"]]
    total = sum(b["count"] for b in usable)
    if not usable or total == 0:
        return None
    weighted = sum(b["count"] * abs(b["gap"]) for b in usable)
    return round(weighted / total, 2)


def calibrate_confidence(stated: float, records: list[dict],
                         min_bucket_sample: int = MIN_BUCKET_SAMPLE) -> dict:
    """Map a stated confidence onto the empirical win rate of its bucket.

    Returns {"reliable": bool, "calibrated_probability": float | None,
    "basis": {...}}. Unreliable means: NOT ENOUGH HISTORY — the stated
    confidence must then be treated as an opinion, not a probability.
    """
    valid = _valid(records)
    bucket = _bucket_of(float(stated))
    group = [r for r in valid if _bucket_of(r["confidence"]) == bucket]
    if len(group) < min_bucket_sample:
        return {"reliable": False, "calibrated_probability": None,
                "basis": {"bucket": bucket, "count": len(group),
                          "min_bucket_sample": min_bucket_sample,
                          "total_records": len(valid)}}
    wins = sum(1 for r in group if r["win"])
    rate = wins / len(group)
    ci = wilson_ci(wins, len(group))
    return {"reliable": True,
            "calibrated_probability": round(rate, 4),
            "basis": {"bucket": bucket, "count": len(group),
                      "wins": wins, "wilson_95":
                      [round(c, 4) for c in ci] if ci else None}}


def decision_records(journal, as_of: float) -> list[dict]:
    """(stated confidence, outcome) for FINAL decisions completed before
    as_of — the committee-level calibration base. Only decisive outcomes
    (TP1/SL) count; OPEN/AMBIGUOUS/expired carry no probability lesson.

    No analyst selection applies here: this grades the COMMITTEE'S OWN
    final decisions (every decisive trade the committee actually took is
    in the base). Per-analyst views — and their agreement-only selection —
    live in learning.CalibrationAdvisor and agent_performance (§7).
    """
    records: list[dict] = []
    page_size, offset = 500, 0
    while True:
        # A decision is not evidence until its outcome was also known.
        page = journal.completed_decisions(
            as_of=float(as_of), limit=page_size, offset=offset)
        for row in page:
            if float(row["created_at"]) >= float(as_of):
                continue
            record = journal.get_decision(row["decision_id"]) or {}
            if float(record.get("outcome_at") or float("inf")) >= float(as_of):
                continue
            outcome = (record.get("outcome") or {}).get("outcome")
            if outcome not in {"TP1", "SL"}:
                continue
            final = (record.get("committee") or {}).get("final_decision") or {}
            signal_decision = (record.get("signal") or {}).get("decision") \
                or final.get("decision")
            if signal_decision not in {"BUY", "SELL"}:
                continue
            confidence = final.get("confidence")
            if not isinstance(confidence, (int, float)):
                continue
            records.append({"confidence": float(confidence),
                            "win": outcome == "TP1"})
        if len(page) < page_size:
            break
        offset += page_size
    return records


def decision_calibration(journal, as_of: float, stated_confidence: float) -> dict:
    """The supervisor's calibration input: what actually happened to past
    final decisions stated at this confidence level."""
    return calibrate_confidence(stated_confidence,
                                decision_records(journal, as_of))
