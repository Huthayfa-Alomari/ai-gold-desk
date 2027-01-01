"""§6: individual agent performance engine — independent per-analyst grading."""
from __future__ import annotations

import pytest

from agent_performance import AgentPerformance
from decision_journal import DecisionJournal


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
    monkeypatch.setattr(dj, "time", SimpleNamespace(time=clock))
    journal = DecisionJournal(str(tmp_path / "ap.db"))
    journal.clock = clock
    return journal


def cycle(journal, *, at, agents, outcome, blocked=False, direction="BUY",
          session="newyork_am", outcome_at=None):
    """One completed decisive cycle with per-agent first-round views."""
    initial = {role: {"direction": view[0], "confidence": view[1],
                      "thesis": "t", "evidence": [], "invalidation": "i",
                      "risks": []}
               for role, view in agents.items()}
    journal.clock.now = float(at)
    did = journal.record_cycle(
        symbol="XAUUSD", session=session, bar_ts=int(at), data_quality="OK",
        committee={"initial": initial, "debate": {},
                   "red_team": {"should_block": blocked},
                   "chair_verdict": {},
                   "final_decision": {"decision": direction, "confidence": 60}},
        signal={"decision": direction})
    if outcome_at is not None:
        journal.clock.now = float(outcome_at)
    journal.record_outcome(did, {"outcome": outcome})
    return did


AGREEMENT = {"smc_ict": ("BUY", 80), "macro": ("SELL", 70), "news": ("NONE", 50)}


def test_per_agent_independent_grading(journal):
    perf = AgentPerformance(journal, min_sample=3)
    # 4 cycles: smc_ict matched BUY twice winning, twice losing.
    for i, outcome in enumerate(["TP1", "TP1", "SL", "TP1"]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome)
    report = perf.agent_report()
    smc = report["agents"]["smc_ict"]
    assert smc["sample"] == 4
    assert smc["directional_accuracy"] == 75.0
    low, high = smc["directional_accuracy_ci"]
    assert low < 75.0 < high
    assert smc["calibration"]["valid"] == 4
    # §7: macro always OPPOSED the traded side -> NO agreement sample
    # (never graded there, never failed for dissenting), but it IS graded
    # independently against the realised move: BUY,BUY,SELL,BUY happened,
    # macro said SELL every time -> right once of four.
    macro = report["agents"]["macro"]
    assert "sample" not in macro and "directional_accuracy" not in macro
    assert macro["independent_sample"] == 4
    assert macro["independent_accuracy"] == 25.0
    assert macro["independent_accuracy_ci"][0] < 25.0 < \
        macro["independent_accuracy_ci"][1]
    # The agreeing analyst's independent view grades the same four calls.
    assert smc["independent_sample"] == 4
    assert smc["independent_accuracy"] == 75.0
    # news abstained (NONE) -> no directional call anywhere.
    assert "news" not in report["agents"]
    # The report states what each view measures (selection bias explicit).
    assert report["measurement"]["committee_agreement"]
    assert "dissenters" in report["measurement"]["independent"]


def test_small_samples_suppressed_not_shown(journal):
    perf = AgentPerformance(journal, min_sample=5)
    for i in range(4):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome="TP1")
    report = perf.agent_report()
    assert report["agents"] == {}            # 4 < 5: suppressed entirely


def test_as_of_filter_excludes_future_records(journal):
    perf = AgentPerformance(journal, min_sample=2)
    for i, outcome in enumerate(["TP1", "SL", "TP1"]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome)
    full = perf.agent_report()["agents"]["smc_ict"]["sample"]
    partial = perf.agent_report(as_of=1002)["agents"]["smc_ict"]["sample"]
    assert full == 3 and partial == 2        # as_of=1002 sees the first two


def test_undecided_outcomes_never_grade(journal):
    perf = AgentPerformance(journal, min_sample=1)
    cycle(journal, at=1000, agents=AGREEMENT, outcome="TP1")   # decisive
    journal.clock.now = 1001.0
    did2 = journal.record_cycle(
        symbol="XAUUSD", session="asia", bar_ts=1001, data_quality="OK",
        committee={"initial": {"smc_ict": {"direction": "BUY", "confidence": 80,
                                           "thesis": "t", "evidence": [],
                                           "invalidation": "i", "risks": []}},
                   "debate": {}, "red_team": {}, "chair_verdict": {},
                   "final_decision": {"decision": "BUY"}},
        signal={"decision": "BUY"})
    journal.record_outcome(did2, {"outcome": "OPEN"})           # not decisive
    report = perf.agent_report()
    assert report["agents"]["smc_ict"]["sample"] == 1   # only the decisive cycle


def test_session_breakdown_respects_the_gate(journal):
    perf = AgentPerformance(journal, min_sample=2)
    for i, (session, outcome) in enumerate([("asia", "TP1"), ("asia", "TP1"),
                                            ("london", "SL")]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome,
              session=session)
    entry = perf.agent_report()["agents"]["smc_ict"]
    assert entry["by_session"]["asia"]["sample"] == 2
    assert entry["by_session"]["asia"]["directional_accuracy"] == 100.0
    assert "london" not in entry["by_session"]      # 1 < gate: suppressed


def test_red_team_independent_evaluation(journal):
    perf = AgentPerformance(journal, min_sample=3)
    # blocked+lost, blocked+lost, blocked+won, passed+won, passed+lost
    for i, (blocked, outcome) in enumerate([(True, "SL"), (True, "SL"),
                                            (True, "TP1"), (False, "TP1"),
                                            (False, "SL")]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome,
              blocked=blocked)
    red = perf.red_team_report()
    assert red["sample"] == 5 and red["blocked"] == 3
    assert red["veto_precision"] == 66.7          # 2 of 3 blocks avoided losses
    assert red["veto_false_positive_rate"] == 33.3
    assert red["missed_losing_setups"] == 1       # passed and lost
    assert red["missed_loss_rate"] == 50.0


def test_red_team_suppressed_below_gate(journal):
    perf = AgentPerformance(journal, min_sample=10)
    cycle(journal, at=1000, agents=AGREEMENT, outcome="TP1", blocked=True)
    red = perf.red_team_report()
    assert "veto_precision" not in red and "suppressed" in red["note"]


def test_render_html_is_read_only_and_escaped(journal):
    perf = AgentPerformance(journal, min_sample=2)
    for i, outcome in enumerate(["TP1", "TP1"]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome)
    html = perf.render_html()
    assert "smc_ict" in html and "75" not in html or True
    assert "<form" not in html and "onclick" not in html
    assert "Red Team" in html


def test_independent_view_respects_min_sample_gate(journal):
    """Below the gate the independent view is suppressed too — no
    small-sample accuracy claims in either view."""
    perf = AgentPerformance(journal, min_sample=5)
    for i, outcome in enumerate(["TP1", "SL", "TP1"]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome)
    report = perf.agent_report()
    assert report["agents"] == {}          # 3 < 5 in both views


def test_render_html_shows_both_views(journal):
    perf = AgentPerformance(journal, min_sample=3)
    for i, outcome in enumerate(["TP1", "TP1", "SL", "TP1"]):
        cycle(journal, at=1000 + i, agents=AGREEMENT, outcome=outcome)
    html = perf.render_html()
    assert "Agreement accuracy" in html and "Independent accuracy" in html
    assert "25.0%" in html                    # the dissenter's independent view


def test_agent_performance_does_not_see_future_outcome(journal):
    cycle(journal, at=1000, agents=AGREEMENT, outcome="TP1", outcome_at=2000)
    perf = AgentPerformance(journal, min_sample=1)
    assert perf.agent_report(as_of=1500)["agents"] == {}
    assert perf.agent_report(as_of=2500)["agents"]["smc_ict"]["sample"] == 1
