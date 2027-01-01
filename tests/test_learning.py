"""Phase 5 (§8): calibration evidence + similar-case memory, leak-free."""
from __future__ import annotations

import pytest

from decision_journal import DecisionJournal
from learning import (CalibrationAdvisor, SimilarCaseMemory, _numeric_leaves,
                      feature_schema_hash)


class FakeClock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def journal(tmp_path, monkeypatch):
    import decision_journal as dj
    from types import SimpleNamespace
    clock = FakeClock()
    # The journal stamps created_at from time.time(); a controllable clock
    # lets each test place its records precisely in time.
    monkeypatch.setattr(dj, "time", SimpleNamespace(time=clock))
    journal = DecisionJournal(str(tmp_path / "learn.db"))
    journal.clock = clock
    return journal


def record_case(journal, *, created_at, direction="BUY", confidence=80,
                agent_direction=None, outcome="TP1", features=None, decision_id=None,
                outcome_at=None):
    """One completed journal cycle with an outcome and a features snapshot."""
    journal.clock.now = float(created_at)
    agent_direction = agent_direction or direction
    did = journal.record_cycle(
        symbol="XAUUSD", session="newyork_am", bar_ts=int(created_at),
        data_quality="OK",
        committee={"initial": {"smc_ict": {"direction": agent_direction,
                                           "confidence": confidence,
                                           "thesis": "t", "evidence": [],
                                           "invalidation": "i", "risks": []}},
                   "debate": {}, "red_team": {"should_block": False},
                   "chair_verdict": {},
                   "final_decision": {"decision": direction, "confidence": confidence}},
        signal={"decision": direction},
    )
    journal.attach_snapshot(did, "features", features or {"atr": 10.0, "rsi": 55.0,
                                                          "structure": {"bias": 1}})
    if outcome_at is not None:
        journal.clock.now = float(outcome_at)
    journal.record_outcome(did, {"outcome": outcome})
    return did


# ── numeric leaf flattening ────────────────────────────────────────────

def test_numeric_leaves_flattens_nested_payloads():
    payload = {"atr": 10.5, "nested": {"rsi": 55, "text": "skip"},
               "flag": True, "nan": float("nan"), "list": [1.0, 2.0]}
    leaves = _numeric_leaves(payload)
    assert leaves == {"atr": 10.5, "nested.rsi": 55.0}


def test_feature_schema_hash_depends_on_keys_not_values():
    assert feature_schema_hash({"a": 1.0, "b": 2.0}) == feature_schema_hash({"a": 9.0, "b": 8.0})
    assert feature_schema_hash({"a": 1.0}) != feature_schema_hash({"a": 1.0, "b": 2.0})


# ── Level 2: calibration advisor ───────────────────────────────────────

def test_calibration_evidence_gated_by_minimum_sample(journal):
    advisor = CalibrationAdvisor(journal, min_sample=5)
    for i in range(4):                          # below the gate
        record_case(journal, created_at=1000 + i, confidence=80, outcome="TP1")
    assert advisor.evidence(as_of=999_999)["agents"] == {}
    for i in range(4):                          # now 8 total, gate passes
        record_case(journal, created_at=2000 + i, confidence=80, outcome="SL")
    evidence = advisor.evidence(as_of=999_999)
    agent = evidence["agents"]["smc_ict"]
    assert agent["brier"] is not None
    assert any(b["count"] >= 5 for b in agent["buckets"])
    # Realised accuracy in the 80-100 bucket: 4/8 wins.
    bucket = next(b for b in agent["buckets"] if b["label"] == "80-100")
    assert bucket["realized_win_rate"] == 50.0


def test_calibration_never_sees_records_after_as_of(journal):
    advisor = CalibrationAdvisor(journal, min_sample=3)
    for i in range(5):
        record_case(journal, created_at=1000 + i, confidence=70, outcome="TP1")
    # Everything is in the future of as_of=500 -> no evidence at all.
    assert advisor.evidence(as_of=500)["agents"] == {}
    # as_of=1003 sees exactly the first three records: min_sample met.
    partial = advisor.evidence(as_of=1003)["agents"]
    assert "smc_ict" in partial


def test_calibration_excludes_opposing_analysts(journal):
    advisor = CalibrationAdvisor(journal, min_sample=3)
    for i in range(3):
        record_case(journal, created_at=1000 + i, direction="BUY", confidence=80,
                    agent_direction="SELL", outcome="TP1")   # analyst said SELL
    evidence = advisor.evidence(as_of=999_999)
    # The SMC analyst contradicted every traded side -> not graded on them.
    assert "smc_ict" not in evidence["agents"]


def test_calibration_ignores_undecided_outcomes(journal):
    advisor = CalibrationAdvisor(journal, min_sample=2)
    for i in range(3):
        did = journal.record_cycle(
            symbol="XAUUSD", session="asia", bar_ts=3000 + i, data_quality="OK",
            committee={"initial": {"smc_ict": {"direction": "BUY", "confidence": 80,
                                               "thesis": "t", "evidence": [],
                                               "invalidation": "i", "risks": []}},
                       "debate": {}, "red_team": {}, "chair_verdict": {},
                       "final_decision": {"decision": "BUY"}},
            signal={"decision": "BUY"})
        journal.record_outcome(did, {"outcome": "OPEN"})   # not decisive
    assert advisor.evidence(as_of=999_999)["agents"] == {}


# ── Level 3: similar-case memory ───────────────────────────────────────

def test_memory_returns_nearest_cases_with_outcomes(journal):
    memory = SimilarCaseMemory(journal, k=3, min_cases=3, min_decisive=2)
    features_a = {"atr": 10.0, "rsi": 55.0}
    for i, outcome in enumerate(["TP1", "TP1", "SL", "TP1"]):
        record_case(journal, created_at=1000 + i, outcome=outcome, features=features_a)
    result = memory.recall({"atr": 10.0, "rsi": 55.0}, as_of=999_999)
    # Unified contract (PR #8 §5).
    assert result["comparable_cases"] == 4 and result["neighbors_used"] == 3
    assert result["tp1_count"] + result["sl_count"] == 3
    assert result["decisive_cases"] == 3
    assert result["win_rate"] == round(result["tp1_count"] / 3, 3)
    assert result["win_rate_unit"] == "fraction_0_to_1"
    assert result["sample_sufficient"] is True


def test_memory_win_rate_excludes_non_decisive_neighbours(journal):
    """AMBIGUOUS/EXPIRED/LIMIT_NOT_FILLED neighbours are comparable but never
    enter the win_rate denominator (PR #8 §5)."""
    memory = SimilarCaseMemory(journal, k=5, min_cases=5, min_decisive=2)
    features_a = {"atr": 10.0, "rsi": 55.0}
    outcomes = ["TP1", "SL", "AMBIGUOUS", "EXPIRED", "LIMIT_NOT_FILLED"]
    for i, outcome in enumerate(outcomes):
        record_case(journal, created_at=1000 + i, outcome=outcome, features=features_a)
    result = memory.recall(features_a, as_of=999_999)
    assert result["neighbors_used"] == 5
    assert result["tp1_count"] == 1 and result["sl_count"] == 1
    assert result["decisive_cases"] == 2          # only the TP1/SL neighbours
    assert result["win_rate"] == 0.5              # 1/2, not 1/5
    assert result["sample_sufficient"] is True


def test_memory_win_rate_none_without_decisive_neighbours(journal):
    memory = SimilarCaseMemory(journal, k=5, min_cases=3, min_decisive=2)
    features_a = {"atr": 10.0, "rsi": 55.0}
    for i, outcome in enumerate(["AMBIGUOUS", "EXPIRED", "LIMIT_NOT_FILLED"]):
        record_case(journal, created_at=1000 + i, outcome=outcome, features=features_a)
    result = memory.recall(features_a, as_of=999_999)
    assert result["decisive_cases"] == 0
    assert result["win_rate"] is None             # undefined, never fabricated
    assert result["sample_sufficient"] is False


def test_memory_temporal_leakage_protection(journal):
    memory = SimilarCaseMemory(journal, k=5, min_cases=3)
    features = {"atr": 10.0, "rsi": 55.0}
    for i in range(3):
        record_case(journal, created_at=5000 + i, outcome="TP1",
                    features=features)                             # future cases
    assert memory.recall(features, as_of=1000) is None             # invisible
    for i in range(3):
        record_case(journal, created_at=100 + i, outcome="SL",
                    features=features)                             # past cases
    result = memory.recall(features, as_of=1000)
    assert result is not None and result["sl_count"] == 3 and result["tp1_count"] == 0


def test_memory_requires_schema_compatibility(journal):
    memory = SimilarCaseMemory(journal, k=5, min_cases=3)
    for i in range(3):
        record_case(journal, created_at=100 + i, features={"atr": 10.0, "rsi": 50.0})
    # Different feature schema -> not comparable -> None (no fabricated analogues).
    assert memory.recall({"atr": 10.0, "bias": 1.0}, as_of=999_999) is None
    assert memory.recall({"atr": 10.0, "rsi": 61.0}, as_of=999_999) is not None


def test_memory_below_min_cases_returns_none(journal):
    memory = SimilarCaseMemory(journal, k=5, min_cases=8)
    for i in range(4):
        record_case(journal, created_at=100 + i)
    assert memory.recall({"atr": 10.0}, as_of=999_999) is None


def test_memory_ranks_by_similarity(journal):
    memory = SimilarCaseMemory(journal, k=1, min_cases=2)
    near_id = record_case(journal, created_at=100, features={"atr": 10.0})
    record_case(journal, created_at=101, features={"atr": 90.0})
    result = memory.recall({"atr": 11.0}, as_of=999_999)
    assert result["case_ids"] == [near_id]      # nearest wins


def test_learning_ignores_outcomes_not_yet_known_at_as_of(journal):
    """An old decision is unavailable until its outcome was recorded."""
    features = {"atr": 10.0, "rsi": 55.0}
    record_case(journal, created_at=1000, outcome_at=2000,
                outcome="TP1", features=features)
    advisor = CalibrationAdvisor(journal, min_sample=1)
    memory = SimilarCaseMemory(journal, k=1, min_cases=1, min_decisive=1)
    assert advisor.agent_records(as_of=1500) == {}
    assert memory.recall(features, as_of=1500) is None
    assert "smc_ict" in advisor.agent_records(as_of=2500)
    recalled = memory.recall(features, as_of=2500)
    assert recalled is not None and recalled["tp1_count"] == 1
