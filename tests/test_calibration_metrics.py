"""§20.D: calibration metrics — LLM confidence vs statistical probability."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from calibration_metrics import (MIN_BUCKET_SAMPLE, calibrate_confidence,
                                 decision_calibration, decision_records,
                                 expected_calibration_error,
                                 reliability_diagram)
from decision_journal import DecisionJournal
from tests.test_outcome_tracker import AS_OF, bars_from  # noqa: F401 (fixture)


def records(n_per_bucket: int, win_rate_by_bucket: dict) -> list[dict]:
    """Synthetic (confidence, win) records per bucket label."""
    out = []
    for label, rate in win_rate_by_bucket.items():
        lo = int(label.split("-")[0])
        for i in range(n_per_bucket):
            out.append({"confidence": lo + 5,
                        "win": (i / max(1, n_per_bucket - 1)) < rate})
    return out


# ── reliability diagram ───────────────────────────────────────────────

def test_reliability_diagram_buckets_with_wilson_intervals():
    recs = records(40, {"60-80": 0.5, "80-100": 0.7})
    diagram = reliability_diagram(recs)
    by_bucket = {b["bucket"]: b for b in diagram["buckets"]}
    assert set(by_bucket) == {"60-80", "80-100"}
    b = by_bucket["60-80"]
    assert b["count"] == 40 and b["reliable"] is True
    assert b["realized_win_rate"] == pytest.approx(0.5, abs=0.03)
    assert b["wilson_95"][0] < 0.5 < b["wilson_95"][1]
    # gap = realized% - stated% (65% stated here)
    assert b["gap"] == pytest.approx(50.0 - 65.0, abs=3.0)


def test_thin_buckets_are_marked_unreliable():
    recs = records(3, {"60-80": 1.0})
    diagram = reliability_diagram(recs)
    assert diagram["buckets"][0]["reliable"] is False
    assert diagram["buckets"][0]["count"] == 3


def test_empty_records_give_empty_diagram():
    assert reliability_diagram([])["buckets"] == []


# ── expected calibration error ────────────────────────────────────────

def test_ece_is_sample_weighted_over_reliable_buckets():
    # 60-80 bucket: stated 65, realized 50 (gap -15), 40 records
    # 80-100 bucket: stated 85, realized 70 (gap -15), 10 records
    recs = records(40, {"60-80": 0.5}) + records(10, {"80-100": 0.7})
    ece = expected_calibration_error(recs)
    assert ece == pytest.approx(15.0, abs=0.5)


def test_ece_is_none_without_reliable_buckets():
    assert expected_calibration_error(records(3, {"60-80": 0.5})) is None
    assert expected_calibration_error([]) is None


# ── calibrate_confidence ──────────────────────────────────────────────

def test_stated_confidence_maps_to_bucket_win_rate():
    recs = records(30, {"60-80": 0.45})
    result = calibrate_confidence(72.0, recs)
    assert result["reliable"] is True
    assert result["calibrated_probability"] == pytest.approx(0.45, abs=0.03)
    assert result["basis"]["bucket"] == "60-80"
    assert result["basis"]["count"] == 30


def test_unreliable_when_bucket_sample_below_minimum():
    result = calibrate_confidence(72.0, records(5, {"60-80": 0.9}))
    assert result["reliable"] is False
    assert result["calibrated_probability"] is None
    assert result["basis"]["count"] == 5 < MIN_BUCKET_SAMPLE


def test_perfectly_calibrated_history_returns_true_rate():
    # Stated 85, realized 85% -> calibrated ~0.85, gap ~0.
    recs = [{"confidence": 85, "win": i < 34} for i in range(40)]
    result = calibrate_confidence(85.0, recs)
    assert result["reliable"] is True
    assert result["calibrated_probability"] == pytest.approx(34 / 40, abs=0.01)


# ── decision-level calibration from the journal ───────────────────────

@pytest.fixture()
def journal(tmp_path, monkeypatch):
    import decision_journal as dj
    from types import SimpleNamespace as NS

    class Clock:
        def __init__(self):
            self.now = 1_000.0

        def __call__(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(dj, "time", NS(time=clock))
    j = DecisionJournal(str(tmp_path / "cal.db"))
    j.clock = clock
    return j


def seed_decision(journal, *, confidence, direction="BUY", at, outcome,
                  outcome_at=None):
    """A completed decision: stated confidence + graded outcome."""
    journal.clock.now = at
    did = journal.record_cycle(
        symbol="XAUUSD", session="test", bar_ts=1_000, data_quality="OK",
        committee={"final_decision": {"decision": direction,
                                       "confidence": confidence}},
        signal={"decision": direction, "entry_reference": 2000.0,
                "stop_loss": 1995.0, "take_profit": 2010.0,
                "entry_type": "MARKET", "as_of": 1_000})
    if outcome_at is not None:
        journal.clock.now = outcome_at
    journal.record_outcome(did, {"outcome": outcome,
                                 "hypothetical_research_outcome": True})
    return did


def test_decision_records_only_completed_decisive_outcomes(journal):
    seed_decision(journal, confidence=75, at=1000.0, outcome="TP1")
    seed_decision(journal, confidence=80, at=1001.0, outcome="SL")
    # OPEN outcome -> excluded
    journal.clock.now = 1002.0
    open_did = journal.record_cycle(
        symbol="XAUUSD", session="test", bar_ts=1_000, data_quality="OK",
        committee={"final_decision": {"decision": "BUY", "confidence": 70}},
        signal={"decision": "BUY", "entry_reference": 2000.0,
                "stop_loss": 1995.0, "take_profit": 2010.0})
    records = decision_records(journal, as_of=2000.0)
    # list_decisions returns newest-first; compare as a set.
    assert {(r["confidence"], r["win"]) for r in records} == {(75.0, True),
                                                              (80.0, False)}


def test_decision_records_respect_as_of_no_lookahead(journal):
    seed_decision(journal, confidence=75, at=1000.0, outcome="TP1")
    later = seed_decision(journal, confidence=80, at=2500.0, outcome="SL")
    records = decision_records(journal, as_of=2000.0)
    assert len(records) == 1            # the later decision is invisible
    assert records[0]["confidence"] == 75.0
    assert later


def test_decision_calibration_unreliable_on_thin_history(journal):
    for i in range(5):
        seed_decision(journal, confidence=75, at=1000.0 + i, outcome="TP1")
    result = decision_calibration(journal, as_of=2000.0, stated_confidence=72.0)
    assert result["reliable"] is False
    assert result["calibrated_probability"] is None


def test_decision_calibration_reliable_on_rich_history(journal):
    # 12 wins / 12 losses at stated ~75%: the honest calibrated probability
    # is ~50%, exposing the overconfidence.
    for i in range(24):
        seed_decision(journal, confidence=75, at=1000.0 + i,
                      outcome="TP1" if i % 2 == 0 else "SL")
    result = decision_calibration(journal, as_of=2000.0, stated_confidence=72.0)
    assert result["reliable"] is True
    assert result["calibrated_probability"] == pytest.approx(0.5, abs=0.01)
    assert result["basis"]["bucket"] == "60-80"


def test_decision_records_do_not_use_outcomes_not_known_at_as_of(journal):
    seed_decision(journal, confidence=75, at=1000.0,
                  outcome="TP1", outcome_at=2000.0)
    assert decision_records(journal, as_of=1500.0) == []
    assert decision_records(journal, as_of=2500.0) == [
        {"confidence": 75.0, "win": True}]
