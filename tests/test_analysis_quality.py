"""§20.E: analysis quality — the system learns how well it analyzes."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import decision_journal as dj
from analysis_quality import (analysis_quality_report, analyst_value_added,
                              decisions_as_trades, evidence_usefulness,
                              hypothesis_staleness, lessons_learned,
                              recurring_errors, wait_hindsight)
from decision_journal import DecisionJournal


@pytest.fixture()
def journal(tmp_path, monkeypatch):
    class Clock:
        def __init__(self):
            self.now = 1_000_000.0

        def __call__(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(dj, "time", SimpleNamespace(time=clock))
    j = DecisionJournal(str(tmp_path / "aq.db"))
    j.clock = clock
    return j


def seed(journal, *, at, outcome, direction="BUY", confidence=75,
         analysts=("smc_ict", "trend"), features=None, reasoning=None,
         critic=None, supervisor=None, signal=True):
    """One completed decision with its decision-time evidence."""
    journal.clock.now = at
    committee = {
        "initial": {role: {"direction": direction, "confidence": confidence,
                           "evidence": [f"{role} evidence"],
                           "invalidation": "invalidation"}
                    for role in analysts},
        "debate": {},
        "red_team": {"should_block": False, "failure_modes": [],
                     "conclusion": "ok"},
        "chair_verdict": {},
        "final_decision": {"decision": direction, "confidence": confidence},
    }
    if critic:
        committee["adversarial_critic"] = critic
    if supervisor:
        committee["research_supervisor"] = supervisor
    payload = {"decision": direction, "entry_reference": 2000.0,
               "stop_loss": 1995.0, "take_profit": 2010.0,
               "entry_type": "MARKET", "as_of": int(at)} if signal else \
        {"decision": "WAIT", "reason": "none"}
    did = journal.record_cycle(
        symbol="XAUUSD", session="test", bar_ts=int(at), data_quality="OK",
        committee=committee, signal=payload)
    journal.attach_snapshot(did, "features", features or {})
    if reasoning:
        journal.attach_snapshot(did, "reasoning", reasoning)
    if outcome:
        journal.record_outcome(did, {"outcome": outcome, "mfe_r": 1.2,
                                     "hypothetical_research_outcome": True})
    return did


# ── evidence usefulness ───────────────────────────────────────────────

def test_evidence_usefulness_compares_present_vs_absent(journal):
    # "regime" present in 5 winners; absent in 5 losers.
    for i in range(5):
        seed(journal, at=1000 + i, outcome="TP1",
             features={"regime": {"label": "trend"}, "structure_h1": {"x": 1}})
    for i in range(5):
        seed(journal, at=2000 + i, outcome="SL",
             features={"structure_h1": {"x": 1}})
    report = evidence_usefulness(journal)
    regime = report["domains"]["regime"]
    assert regime["present_n"] == 5 and regime["present_win_rate"] == 1.0
    assert regime["absent_n"] == 5 and regime["absent_win_rate"] == 0.0
    assert regime["useful"] is True
    assert report["domains"]["structure_h1"]["present_n"] == 10


def test_evidence_usefulness_gates_small_samples(journal):
    seed(journal, at=1000, outcome="TP1", features={"regime": {"label": "x"}})
    report = evidence_usefulness(journal)
    assert "present_win_rate" not in report["domains"]["regime"]


# ── analyst value added ───────────────────────────────────────────────

def test_analyst_value_added_beats_base_rate(journal):
    # Base rate 50% (5 TP1 / 5 SL). "smc_ict" agreed with all 5 winners
    # and only 1 loser -> 83% vs base.
    for i in range(5):
        seed(journal, at=1000 + i, outcome="TP1",
             analysts=("smc_ict",))
    for i in range(5):
        seed(journal, at=2000 + i, outcome="SL",
             analysts=("smc_ict",) if i == 0 else ("trend",))
    report = analyst_value_added(journal)
    assert report["base_win_rate"] == 0.5
    smc = report["analysts"]["smc_ict"]
    assert smc["n"] == 6
    assert smc["win_rate"] == pytest.approx(5 / 6, abs=0.01)
    assert smc["value_added_vs_base"] > 0.3
    assert report["analysts"]["trend"]["n"] == 4   # below min -> gated
    assert report["analysts"]["trend"].get("below_min_sample") is True


def test_analyst_value_added_independent_view_grades_dissenters(journal):
    """§7: a dissenter has NO agreement sample (never failed for
    dissenting) but IS graded independently against the realised move."""
    for i, outcome in enumerate(["TP1", "TP1", "TP1", "TP1", "SL", "SL"]):
        journal.clock.now = 1000 + i
        committee = {"initial": {
            "smc_ict": {"direction": "BUY", "confidence": 70,
                        "evidence": [], "invalidation": "i"},
            "bear": {"direction": "SELL", "confidence": 65,
                     "evidence": [], "invalidation": "i"}},
            "debate": {}, "red_team": {"should_block": False},
            "chair_verdict": {},
            "final_decision": {"decision": "BUY", "confidence": 70}}
        did = journal.record_cycle(
            symbol="XAUUSD", session="test", bar_ts=1000 + i,
            data_quality="OK", committee=committee,
            signal={"decision": "BUY"})
        journal.record_outcome(did, {"outcome": outcome})
    report = analyst_value_added(journal)
    # Agreement view: only the endorser is graded.
    smc = report["analysts"]["smc_ict"]
    assert smc["n"] == 6
    bear = report["analysts"]["bear"]
    assert "win_rate" not in bear and "value_added_vs_base" not in bear
    # Independent view: the market graded both. Realised = BUYx4, SELLx2.
    assert bear["independent_n"] == 6
    assert bear["independent_accuracy"] == pytest.approx(2 / 6, abs=0.001)
    assert smc["independent_n"] == 6
    assert smc["independent_accuracy"] == pytest.approx(4 / 6, abs=0.001)
    # The two measurements are labelled so neither is read as the other.
    assert "endorsed" in report["measurement"]["agreement"]
    assert "realised move" in report["measurement"]["independent"]


# ── recurring errors by market context ────────────────────────────────

def test_recurring_errors_groups_by_regime_and_alignment(journal):
    for i in range(6):
        seed(journal, at=1000 + i, outcome="SL",
             reasoning={"market_context": {"regime_h1": "sideways_range",
                                           "mtf_alignment": "CONFLICTING"}})
    for i in range(4):
        seed(journal, at=2000 + i, outcome="TP1",
             reasoning={"market_context": {"regime_h1": "strong_up_trend",
                                           "mtf_alignment": "ALIGNED_BUY"}})
    report = recurring_errors(journal)
    pattern = report["patterns"][0]
    assert pattern["regime_h1"] == "sideways_range"
    assert pattern["mtf_alignment"] == "CONFLICTING"
    assert pattern["sl_share"] == 1.0 and pattern["recurring_error"] is True


def test_recurring_errors_requires_min_group(journal):
    for i in range(3):
        seed(journal, at=1000 + i, outcome="SL",
             reasoning={"market_context": {"regime_h1": "sideways_range",
                                           "mtf_alignment": "NEUTRAL"}})
    assert recurring_errors(journal)["patterns"] == []


# ── WAIT hindsight ────────────────────────────────────────────────────

def test_wait_hindsight_flags_losers_with_decision_time_warnings(journal):
    seed(journal, at=1000, outcome="SL", confidence=80,
         critic={"high_severity_count": 0, "objections": []},
         supervisor={"verdict": "DOWNGRADE_CONFIDENCE"},
         reasoning={"uncertainty": {"score": 45}})
    seed(journal, at=2000, outcome="SL",
         critic={"high_severity_count": 0},
         supervisor={"verdict": "APPROVE"},
         reasoning={"uncertainty": {"score": 10}})
    hindsight = wait_hindsight(journal)
    assert len(hindsight) == 1
    entry = hindsight[0]
    assert "supervisor_downgraded_confidence" in entry["flags"]
    assert "uncertainty_45" in entry["flags"]
    assert entry["stated_confidence"] == 80


def test_wait_hindsight_ignores_winners(journal):
    seed(journal, at=1000, outcome="TP1",
         supervisor={"verdict": "DOWNGRADE_CONFIDENCE"},
         reasoning={"uncertainty": {"score": 45}})
    assert wait_hindsight(journal) == []


# ── staleness ─────────────────────────────────────────────────────────

def test_hypothesis_staleness_by_age(journal):
    seed(journal, at=1_000_000.0, outcome=None)               # 10 days old
    seed(journal, at=1_000_000.0 + 8 * 86400, outcome=None)    # 2 days old
    report = hypothesis_staleness(journal, now_ts=1_000_000.0 + 10 * 86400)
    assert report["pending_directional"] == 2
    assert len(report["stale"]) == 1
    assert report["stale"][0]["age_days"] >= 9


# ── lessons learned (pure, deterministic) ─────────────────────────────

def test_lessons_validated_critic_and_downgrade_on_loss(journal):
    did = seed(journal, at=1000, outcome="SL", confidence=80,
               critic={"high_severity_count": 2},
               supervisor={"verdict": "DOWNGRADE_CONFIDENCE"},
               reasoning={"uncertainty": {"score": 50}})
    record = journal.get_decision(did)
    lessons = lessons_learned(record)
    assert any("objections were valid" in l for l in lessons)
    assert any("downgrade was justified" in l for l in lessons)
    assert any("contested analysis" in l for l in lessons)
    assert any("calibrated basis" in l for l in lessons)


def test_lessons_flag_supervisor_overconservatism_on_win(journal):
    did = seed(journal, at=1000, outcome="TP1",
               supervisor={"verdict": "FORCE_WAIT"})
    lessons = lessons_learned(journal.get_decision(did))
    assert any("over-conservatism" in l for l in lessons)


def test_lessons_ambiguous_is_no_information(journal):
    did = seed(journal, at=1000, outcome="AMBIGUOUS")
    lessons = lessons_learned(journal.get_decision(did))
    assert any("no-information" in l for l in lessons)


def test_lessons_clean_decision_says_so(journal):
    did = seed(journal, at=1000, outcome="TP1", confidence=50,
               critic={"high_severity_count": 0},
               supervisor={"verdict": "APPROVE"},
               reasoning={"uncertainty": {"score": 10}})
    lessons = lessons_learned(journal.get_decision(did))
    assert lessons == ["no process lesson: the decision was clean and the "
                       "outcome decisive"]


def test_lessons_are_deterministic_across_recomputation(journal):
    did = seed(journal, at=1000, outcome="SL", confidence=80,
               critic={"high_severity_count": 1})
    record = journal.get_decision(did)
    assert lessons_learned(record) == lessons_learned(
        journal.get_decision(did))


# ── aggregate report + trades feed ────────────────────────────────────

def test_analysis_quality_report_shape(journal):
    seed(journal, at=1000, outcome="TP1",
         features={"regime": {"label": "t"}},
         reasoning={"market_context": {"regime_h1": "strong_up_trend",
                                       "mtf_alignment": "ALIGNED_BUY"}})
    report = analysis_quality_report(journal, now_ts=1_000_000 + 86400)
    assert report["completed_decisions"] == 1
    assert report["decisive_decisions"] == 1
    for key in ("evidence_usefulness", "analyst_value_added",
                "recurring_errors", "wait_hindsight", "hypothesis_staleness"):
        assert key in report
    assert "free of look-ahead" in report["note"]


def test_decisions_as_trades_feeds_walk_forward(journal):
    for i in range(8):
        seed(journal, at=1000 + i * 3600, outcome="TP1" if i % 2 else "SL")
    trades = decisions_as_trades(journal)
    assert len(trades) == 8
    assert set(trades.columns) >= {"opened", "closed", "r"}
    assert set(trades.r) == {1.0, -1.0}
    from walkforward import purged_walk_forward
    folds = purged_walk_forward(trades, folds=2, min_fold_trades=1)
    assert len(folds) == 2


def test_decisions_as_trades_skips_open_and_wait(journal):
    seed(journal, at=1000, outcome="TP1")
    seed(journal, at=2000, outcome=None)
    seed(journal, at=3000, outcome=None, signal=False)      # WAIT decision
    trades = decisions_as_trades(journal)
    assert len(trades) == 1
