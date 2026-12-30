"""Phase 4 (§7): historical committee replay + ablation, no look-ahead.

Deterministic fixtures: synthetic M5/H1 frames, injected decision functions
(fakes standing in for the committee/strategies), fixed as_of points. The
grading semantics mirror evaluate_outcome (conservative same-bar).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from committee_replay import ArmResult, CommitteeReplay, ReplayError
from store import Store
from time_machine import TimeMachine


def frames_fixture(bars_m5: int = 600, start: int = 1_781_000_000):
    m5 = pd.DataFrame([
        {"time": start + i * 300, "open": 2000.0, "high": 2001.0 + (i % 3),
         "low": 1999.0 - (i % 2), "close": 2000.5} for i in range(bars_m5)])
    h1 = pd.DataFrame([
        {"time": start + i * 3600, "open": 2000.0, "high": 2006.0,
         "low": 1994.0, "close": 2000.5} for i in range(bars_m5 // 12)])
    return {"M5": m5, "H1": h1}


def decision(direction, entry, sl, tp, extra=None):
    final = {"decision": direction, "confidence": 60, "proposal": None}
    if direction in {"BUY", "SELL"}:
        final["proposal"] = {"entry": entry, "stop_loss": sl, "take_profit": [tp]}
    result = {"initial": {}, "debate": {}, "red_team": {"should_block": False},
              "chair_verdict": {}, "final_decision": final}
    if extra:
        result.update(extra)
    return result


@pytest.fixture()
def replay(tmp_path):
    store = Store(str(tmp_path / "tm.db"))
    return CommitteeReplay(store), str(tmp_path / "tm.db")


def test_replay_passes_only_past_bars_and_blocks_lookahead(replay):
    harness, _ = replay
    frames = frames_fixture()
    as_of = int(frames["M5"].time.iloc[400])
    seen = {}

    def spy(past, as_of_ts):
        seen["max_m5"] = int(past["M5"].time.max())
        seen["max_h1"] = int(past["H1"].time.max())
        seen["bars_m5"] = len(past["M5"])
        seen["as_of"] = as_of_ts
        return decision("BUY", 2000.0, 1995.0, 2010.0)

    record = harness.run_point(experiment_id="x1", arm="committee_only",
                               as_of_ts=as_of, frames=frames, decide=spy)
    assert seen["max_m5"] < as_of and seen["max_h1"] < as_of and seen["as_of"] == as_of
    assert record["decision"]["final_decision"]["decision"] == "BUY"
    assert record["arm"] == "committee_only"

    # The past-window guarantee is structural: exactly the bars with
    # time < as_of reach the decision function (count check), and nothing
    # at or after as_of ever leaks (max check above).
    expected = int((frames["M5"].time < as_of).sum())
    assert seen["bars_m5"] == expected


def test_grading_semantics_tp_sl_ambiguous_none(replay):
    harness, _ = replay
    frames = frames_fixture()
    as_of = int(frames["M5"].time.iloc[10])

    tp = harness.grade(frames["M5"], decision("BUY", 2000.0, 1995.0, 2001.5), as_of)
    assert tp["outcome"] == "TP1"
    sl = harness.grade(frames["M5"], decision("BUY", 2000.0, 1999.5, 2050.0), as_of)
    assert sl["outcome"] == "SL"
    wait = harness.grade(frames["M5"], decision("NONE", 0, 0, 0), as_of)
    assert wait["outcome"] == "NONE"
    amb = harness.grade(frames["M5"], decision("BUY", 2000.0, 2001.5, 2001.5), as_of)
    assert amb["outcome"] in {"AMBIGUOUS", "SL"}          # conservative same-bar


def test_decision_must_return_committee_shape(replay):
    harness, _ = replay
    frames = frames_fixture()
    as_of = int(frames["M5"].time.iloc[10])
    with pytest.raises(ReplayError, match="committee result dict"):
        harness.run_point(experiment_id="x3", arm="rules_only", as_of_ts=as_of,
                          frames=frames, decide=lambda past, t: {"nope": 1})
    with pytest.raises(ReplayError, match="grading timeframe"):
        harness.run_point(experiment_id="x4", arm="rules_only", as_of_ts=as_of,
                          frames={"H1": frames["H1"]}, decide=lambda p, t: decision("NONE", 0, 0, 0))


def test_ablation_three_arms_identical_points(replay):
    harness, db_path = replay
    frames = frames_fixture()
    points = [int(frames["M5"].time.iloc[i]) for i in (100, 200, 300, 400, 500)]

    calls = {"rules": 0, "committee": 0, "combined": 0}

    def rules(past, t):
        calls["rules"] += 1
        return decision("BUY", 2000.0, 1995.0, 2001.5)     # tends to TP1

    def committee(past, t):
        calls["committee"] += 1
        return decision("NONE", 0, 0, 0)                   # abstains everywhere

    def combined(past, t):
        calls["combined"] += 1
        return decision("BUY", 2000.0, 1999.5, 2050.0)     # tends to SL

    summary = harness.run_ablation(points=points, frames=frames,
                                   rules_decide=rules, committee_decide=committee,
                                   combined_decide=combined, experiment_prefix="t")
    assert calls == {"rules": 5, "committee": 5, "combined": 5}   # identical points
    assert summary["rules_only"]["tp1"] == 5 and summary["rules_only"]["tp1_rate"] == 100.0
    assert summary["committee_only"]["tradeable"] == 0
    assert summary["combined"]["sl"] == 5

    # Every experiment is persisted and replayable with its arm identity.
    tm = TimeMachine(Store(db_path))
    stored = tm.replay("t_rules_only_00000")
    assert stored["decision"]["final_decision"]["decision"] == "BUY"
    assert stored["params"]["arm"] == "rules_only"
    assert stored["params"]["kind"] == "committee_replay"


def test_arm_result_rates_and_cis():
    result = ArmResult(arm="x", points=30, tradeable=25, tp1=18, sl=7, open=3,
                       ambiguous=0)
    data = result.as_dict()
    assert data["tp1_rate"] == 72.0
    low, high = data["tp1_rate_ci"]
    assert 50 < low < 72 < high < 90            # Wilson CI brackets the rate


def test_records_are_scrubbed_to_verdicts(replay):
    harness, _ = replay
    frames = frames_fixture()
    as_of = int(frames["M5"].time.iloc[50])
    record = harness.run_point(
        experiment_id="x5", arm="combined", as_of_ts=as_of, frames=frames,
        decide=lambda p, t: decision("BUY", 2000.0, 1995.0, 2010.0,
                                     extra={"raw_prompt": "secret-ish", "evidence": "big"}))
    assert "raw_prompt" not in record["decision"]
    assert record["decision"]["final_decision"]["proposal"]["entry"] == 2000.0
    json.dumps(record["decision"])              # fully serialisable
