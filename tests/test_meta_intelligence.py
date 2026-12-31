"""§20.A/B/C: structured reasoning, adversarial critic, research supervisor."""
from __future__ import annotations

import pytest

from adversarial_critic import AdversarialCritic, CriticReport, HIGH
from research_supervisor import (CalibrationState, ResearchSupervisor,
                                 SupervisionVerdict)
from structured_reasoning import (UNCERTAINTY_WAIT_THRESHOLD,
                                  build_hypotheses, build_reasoning_summary,
                                  find_contradictions, information_quality,
                                  assess_uncertainty)

CRITIC = AdversarialCritic()
SUPERVISOR = ResearchSupervisor()


def committee_buy_majority_thin():
    """Majority BUY with almost no evidence + one SELL dissenter."""
    return {
        "initial": {
            "smc_ict": {"direction": "BUY", "confidence": 80, "thesis": "BOS",
                        "evidence": ["M15 CHoCH"], "invalidation": "loss of 3300",
                        "risks": []},
            "trend": {"direction": "BUY", "confidence": 75, "thesis": "EMAs",
                      "evidence": [], "invalidation": "", "risks": []},
            "price_action": {"direction": "BUY", "confidence": 70, "thesis": "wick",
                             "evidence": [], "invalidation": "", "risks": []},
            "mean_reversion": {"direction": "SELL", "confidence": 60,
                               "thesis": "stretched",
                               "evidence": ["RSI 78"], "invalidation": "",
                               "risks": []},
        },
        "debate": {"mean_reversion":
                   {"strongest_counterargument": "3-bar stretch extreme"}},
        "red_team": {"should_block": False, "failure_modes": [],
                     "conclusion": "ok"},
        "final_decision": {"decision": "BUY", "confidence": 78},
    }


def committee_clean():
    """Evidence-rich BUY with invalidation statements, calm market."""
    return {
        "initial": {
            "smc_ict": {"direction": "BUY", "confidence": 70, "thesis": "BOS + FVG",
                        "evidence": ["H1 BOS", "M15 FVG", "liquidity sweep"],
                        "invalidation": "close below 3300", "risks": []},
            "trend": {"direction": "BUY", "confidence": 68, "thesis": "aligned",
                      "evidence": ["D1 HH/HL"], "invalidation": "LH forms",
                      "risks": []},
        },
        "debate": {},
        "red_team": {"should_block": False, "failure_modes": ["news spike"],
                     "conclusion": "ok"},
        "final_decision": {"decision": "BUY", "confidence": 65},
    }


def research_clean():
    return {
        "structure_h1": {"trend": "bullish"},
        "regime": {"H1": {"label": "strong_up_trend", "confidence": 85}},
        "mtf_context": {"alignment": "ALIGNED_BUY", "confluence_score": 100,
                        "conflicts": [],
                        "htf_bias": {"direction": "bullish"}},
    }


def research_contested():
    return {
        "structure_h1": {"trend": "bullish"},
        "regime": {"H1": {"label": "high_volatility", "confidence": 90}},
        "mtf_context": {"alignment": "CONFLICTING", "confluence_score": 40,
                        "conflicts": [{"pair": ["H1", "D1"]}],
                        "htf_bias": {"direction": "bearish"}},
        "learning": {"similar_cases": {
            # Unified similar-cases contract (PR #8 §5)
            "comparable_cases": 8, "neighbors_used": 5, "decisive_cases": 3,
            "tp1_count": 1, "sl_count": 2, "win_rate": 0.33,
            "win_rate_unit": "fraction_0_to_1", "sample_sufficient": False}},
    }


MACRO_OK = {"available": True, "evidence_sufficient": True}


# ── §20.A structured reasoning ────────────────────────────────────────

def test_hypotheses_group_analysts_by_direction():
    hypotheses = build_hypotheses(committee_buy_majority_thin())
    by_dir = {h.direction: h for h in hypotheses}
    assert set(by_dir) == {"BUY", "SELL"}
    assert by_dir["BUY"].proponents == ("smc_ict", "trend", "price_action")
    assert by_dir["BUY"].dissenters == ("mean_reversion",)
    assert by_dir["BUY"].avg_confidence == 75.0
    # The SELL dissenter's evidence lands in the BUY opposing ledger.
    claims = [e["claim"] for e in by_dir["BUY"].opposing]
    assert "RSI 78" in claims


def test_opposing_ledger_includes_debate_and_red_team():
    committee = committee_buy_majority_thin()
    committee["red_team"]["failure_modes"] = ["CPI surprise"]
    buy = next(h for h in build_hypotheses(committee) if h.direction == "BUY")
    sources = {e["source"] for e in buy.opposing}
    assert "mean_reversion" in sources                    # other side evidence
    assert "mean_reversion:debate" in sources             # counterargument
    assert "red_team" in sources                          # failure modes
    claims = [e["claim"] for e in buy.opposing]
    assert "CPI surprise" in claims


def test_chosen_hypothesis_sort_prefers_evidence_weight():
    committee = committee_buy_majority_thin()
    committee["initial"]["mean_reversion"]["evidence"] = ["RSI 78", "band", "stretch"]
    hypotheses = build_hypotheses(committee)
    # SELL now carries more evidence items than BUY -> listed first.
    assert hypotheses[0].direction == "SELL"


def test_contradictions_covers_all_three_kinds():
    found = find_contradictions(committee_buy_majority_thin(),
                                research_contested())
    kinds = {c["kind"] for c in found}
    assert kinds == {"analyst_disagreement", "timeframe_conflict",
                     "regime_contradicts_call"}
    severities = {c["kind"]: c["severity"] for c in found}
    assert severities["timeframe_conflict"] == "high"    # CONFLICTING alignment


def test_regime_contradiction_requires_opposite_htf_bias():
    research = research_contested()
    research["mtf_context"]["htf_bias"] = {"direction": "bullish"}
    kinds = {c["kind"] for c in
             find_contradictions(committee_buy_majority_thin(), research)}
    assert "regime_contradicts_call" not in kinds


def test_information_quality_reports_what_was_available():
    info = information_quality(research_contested(), MACRO_OK, None)
    assert info["macro_evidence_sufficient"] is True
    assert info["calibration_reliable"] is False
    assert info["similar_cases_count"] == 3
    assert "structure_h1" in info["evidence_domains"]


def test_uncertainty_contributions_are_listed_and_banded():
    summary = build_reasoning_summary(committee_buy_majority_thin(),
                                      research_contested(), MACRO_OK)
    assert summary.uncertainty["score"] >= UNCERTAINTY_WAIT_THRESHOLD
    assert summary.uncertainty["band"] == "high"
    codes = {d["code"] for d in summary.uncertainty["drivers"]}
    assert {"analyst_disagreement", "timeframe_conflict",
            "regime_contradicts_call", "unreliable_calibration"} <= codes
    # Every driver documents its weight — the score is recomputable.
    assert summary.uncertainty["score"] == min(
        100, sum(d["weight"] for d in summary.uncertainty["drivers"]))


def test_audit_payload_disclaims_internal_reasoning():
    summary = build_reasoning_summary(committee_clean(), research_clean(), MACRO_OK)
    payload = summary.audit_payload()
    assert "not a model's internal chain of thought" in payload["process_note"]
    assert payload["chosen_direction"] == "BUY"
    assert payload["market_context"]["mtf_alignment"] == "ALIGNED_BUY"
    assert len(payload["hypotheses"]) == 1
    assert payload["uncertainty"]["score"] < 30


def test_wait_decision_yields_no_chosen_direction():
    committee = committee_clean()
    committee["final_decision"] = {"decision": "WAIT", "confidence": 0}
    summary = build_reasoning_summary(committee, research_clean(), MACRO_OK)
    assert summary.chosen_direction is None


# ── §20.B adversarial critic ──────────────────────────────────────────

def test_majority_only_basis_is_a_high_objection():
    """The binding rule: headcount is not evidence."""
    summary = build_reasoning_summary(committee_buy_majority_thin(),
                                      research_contested(), MACRO_OK)
    report = CRITIC.critique(summary, committee_buy_majority_thin(),
                             research_contested())
    codes = {o.code: o for o in report.objections}
    assert codes["MAJORITY_ONLY_BASIS"].severity == HIGH
    assert "majority vote is not evidence" in codes["MAJORITY_ONLY_BASIS"].detail


def test_opposing_evidence_objection_fires_when_ledger_outweighs():
    summary = build_reasoning_summary(committee_buy_majority_thin(),
                                      research_contested(), MACRO_OK)
    report = CRITIC.critique(summary, committee_buy_majority_thin(),
                             research_contested())
    objection = next(o for o in report.objections
                     if o.code == "OPPOSING_EVIDENCE_OUTWEIGHS")
    assert objection.severity == HIGH
    assert objection.facts["opposing"] > objection.facts["supporting"]


def test_unfalsifiable_analysis_objected():
    committee = committee_clean()
    for report in committee["initial"].values():
        report["invalidation"] = ""
    committee["red_team"]["failure_modes"] = []
    summary = build_reasoning_summary(committee, research_clean(), MACRO_OK)
    report = CRITIC.critique(summary, committee, research_clean())
    assert any(o.code == "UNFALSIFIABLE_ANALYSIS" and o.severity == HIGH
               for o in report.objections)


def test_hostile_regime_severity_ladder():
    for regime, expected in (("liquidity_shock", HIGH), ("news_driven", HIGH),
                             ("high_volatility", "medium")):
        research = research_clean()
        research["regime"]["H1"] = {"label": regime, "confidence": 90}
        committee = committee_clean()
        summary = build_reasoning_summary(committee, research, MACRO_OK)
        report = CRITIC.critique(summary, committee, research)
        objection = next((o for o in report.objections
                          if o.code == "HOSTILE_MARKET_STATE"), None)
        assert objection is not None and objection.severity == expected, regime


def test_weak_macro_evidence_objected():
    research = research_clean()
    committee = committee_clean()
    summary = build_reasoning_summary(committee, research,
                                      {"available": True,
                                       "evidence_sufficient": False})
    report = CRITIC.critique(summary, committee, research)
    assert any(o.code == "WEAK_MACRO_EVIDENCE" for o in report.objections)


def test_confirmation_bias_marker_needs_all_three_ingredients():
    research = research_clean()
    committee = committee_clean()
    # A third agreeing analyst makes the agreement unanimous (>= 3).
    committee["initial"]["macro"] = {"direction": "BUY", "confidence": 72,
                                     "thesis": "real yields falling",
                                     "evidence": ["10y -12bp"],
                                     "invalidation": "yields reverse",
                                     "risks": []}
    committee["final_decision"]["confidence"] = 80
    summary = build_reasoning_summary(committee, research, MACRO_OK)
    # Unreliable calibration + unanimous + high confidence -> marker fires.
    report = CRITIC.critique(summary, committee, research)
    assert any(o.code == "CONFIRMATION_BIAS_MARKER" for o in report.objections)
    # Reliable calibration removes it.
    summary2 = build_reasoning_summary(
        committee, research, MACRO_OK,
        calibration_state={"reliable": True})
    report2 = CRITIC.critique(summary2, committee, research)
    assert not any(o.code == "CONFIRMATION_BIAS_MARKER"
                   for o in report2.objections)


def test_clean_analysis_draws_no_objections():
    summary = build_reasoning_summary(committee_clean(), research_clean(), MACRO_OK)
    report = CRITIC.critique(summary, committee_clean(), research_clean())
    assert report.objections == ()
    assert report.high_severity == ()


def test_critic_report_audit_carries_the_binding_rule():
    summary = build_reasoning_summary(committee_buy_majority_thin(),
                                      research_contested(), MACRO_OK)
    report = CRITIC.critique(summary, committee_buy_majority_thin(),
                             research_contested())
    audit = report.audit()
    assert audit["high_severity_count"] >= 1
    assert "majority vote is not evidence" in audit["binding_rule"]
    assert all("question" in o and "severity" in o for o in audit["objections"])


def test_objections_sorted_high_severity_first():
    summary = build_reasoning_summary(committee_buy_majority_thin(),
                                      research_contested(), MACRO_OK)
    report = CRITIC.critique(summary, committee_buy_majority_thin(),
                             research_contested())
    severities = [o.severity for o in report.objections]
    assert severities == sorted(severities, key=lambda s: s != HIGH)


# ── §20.C research supervisor ─────────────────────────────────────────

def review_contested(calibration=None, confidence=78):
    summary = build_reasoning_summary(committee_buy_majority_thin(),
                                      research_contested(), MACRO_OK)
    critic = CRITIC.critique(summary, committee_buy_majority_thin(),
                             research_contested())
    return SUPERVISOR.review(summary, critic, confidence, calibration)


def test_high_severity_objection_forces_wait_and_cannot_be_outvoted():
    verdict = review_contested()
    assert verdict.verdict == "FORCE_WAIT"
    assert "MAJORITY_ONLY_BASIS" in verdict.unaddressed
    assert verdict.blocks_signal is True


def test_high_band_uncertainty_forces_wait_even_without_objections():
    """Contested but not objectionable: no HIGH objection, yet the analysis
    is too contested to trade — the uncertainty band alone forces WAIT."""
    committee = committee_clean()
    # A SELL dissenter with THIN evidence (BUY support must stay ahead so
    # no OPPOSING_EVIDENCE objection fires).
    committee["initial"]["mean_reversion"] = {
        "direction": "SELL", "confidence": 65, "thesis": "stretched",
        "evidence": ["RSI 78"], "invalidation": "band walk", "risks": []}
    research = research_contested()
    research["regime"]["H1"] = {"label": "uncertain", "confidence": 0}
    research["mtf_context"]["htf_bias"] = {"direction": "bullish"}
    summary = build_reasoning_summary(committee, research, MACRO_OK,
                                      calibration_state={"reliable": True})
    critic = CRITIC.critique(summary, committee, research)
    assert critic.high_severity == ()
    # drivers: disagreement 25 + mtf conflict 20 + regime uncertain 10
    #          + weak similar cases 10 = 65 -> high band.
    assert summary.uncertainty["score"] >= UNCERTAINTY_WAIT_THRESHOLD
    verdict = SUPERVISOR.review(summary, critic, 70,
                                CalibrationState(reliable=True,
                                                 calibrated_probability=0.55))
    assert verdict.verdict == "FORCE_WAIT"
    assert any("uncertainty score" in r for r in verdict.reasons)


def test_reject_when_no_hypothesis_for_chosen_direction():
    committee = committee_clean()
    committee["initial"] = {"macro": {"direction": "NONE", "confidence": 0,
                                      "thesis": "", "evidence": [],
                                      "invalidation": "", "risks": []}}
    summary = build_reasoning_summary(committee, research_clean(), MACRO_OK)
    critic = CRITIC.critique(summary, committee, research_clean())
    verdict = SUPERVISOR.review(summary, critic, 60)
    assert verdict.verdict == "REJECT"


def test_reject_when_no_evidence_domains():
    summary = build_reasoning_summary(committee_clean(), {}, MACRO_OK)
    critic = CRITIC.critique(summary, committee_clean(), {})
    verdict = SUPERVISOR.review(summary, critic, 60)
    assert verdict.verdict == "REJECT"


def test_calibrated_probability_below_floor_forces_wait():
    committee = committee_clean()
    summary = build_reasoning_summary(committee_clean(), research_clean(), MACRO_OK)
    critic = CRITIC.critique(summary, committee, research_clean())
    verdict = SUPERVISOR.review(summary, critic, 65,
                                CalibrationState(
                                    reliable=True, calibrated_probability=0.30,
                                    basis={"bucket": "60-80", "count": 40}))
    assert verdict.verdict == "FORCE_WAIT"
    assert "below the 40% floor" in verdict.reasons[0]


def test_downgrade_caps_confidence_and_never_raises_it():
    """Unclassifiable regime = a medium objection; the signal survives with
    an honestly reduced confidence cap."""
    committee = committee_clean()
    research = research_clean()
    research["regime"]["H1"] = {"label": "uncertain", "confidence": 0}
    summary = build_reasoning_summary(committee, research, MACRO_OK)
    critic = CRITIC.critique(summary, committee, research)
    assert critic.high_severity == ()                 # only medium objections
    verdict = SUPERVISOR.review(summary, critic, 72,
                                CalibrationState(reliable=False))
    assert verdict.verdict == "DOWNGRADE_CONFIDENCE"
    assert verdict.confidence_cap == 60               # the default cap
    assert verdict.confidence_cap <= 72                # downward only
    assert verdict.blocks_signal is False


def test_downgrade_cap_uses_calibrated_probability_when_reliable():
    """With a calibrated basis, the cap IS the empirical probability — never
    the model's stated confidence."""
    committee = committee_clean()
    research = research_clean()
    research["regime"]["H1"] = {"label": "uncertain", "confidence": 0}
    summary = build_reasoning_summary(committee, research, MACRO_OK,
                                      calibration_state={"reliable": True})
    critic = CRITIC.critique(summary, committee, research)
    verdict = SUPERVISOR.review(summary, critic, 90,
                                CalibrationState(reliable=True,
                                                 calibrated_probability=0.52))
    assert verdict.verdict == "DOWNGRADE_CONFIDENCE"
    assert verdict.confidence_cap == 52                # min(60, 0.52*100, 90)


def test_weak_similar_cases_add_downgrade_reason():
    committee = committee_clean()
    research = research_contested()
    research["mtf_context"] = research_clean()["mtf_context"]   # calm MTF
    research["regime"]["H1"] = {"label": "sideways_range", "confidence": 70}
    # Unified contract: win_rate is a fraction over decisive cases only.
    research["learning"] = {"similar_cases": {
        "comparable_cases": 12, "neighbors_used": 8, "decisive_cases": 8,
        "tp1_count": 2, "sl_count": 6, "win_rate": 0.25,
        "win_rate_unit": "fraction_0_to_1", "sample_sufficient": True}}
    summary = build_reasoning_summary(committee, research, MACRO_OK)
    critic = CRITIC.critique(summary, committee, research)
    verdict = SUPERVISOR.review(summary, critic, 65)
    assert verdict.verdict == "DOWNGRADE_CONFIDENCE"
    assert any("similar historical cases won only 25% of 8 decisive cases"
               in r for r in verdict.reasons)


def test_similar_cases_downgrade_gated_on_decisive_sample():
    """Non-decisive neighbours never inflate the gate: 8 neighbours but only
    3 decisive -> below SIMILAR_MIN_SAMPLE -> no downgrade from history."""
    committee = committee_clean()
    research = research_contested()
    research["mtf_context"] = research_clean()["mtf_context"]   # calm MTF
    research["regime"]["H1"] = {"label": "sideways_range", "confidence": 70}
    research["learning"] = {"similar_cases": {
        "comparable_cases": 12, "neighbors_used": 8, "decisive_cases": 3,
        "tp1_count": 0, "sl_count": 3, "win_rate": 0.0,
        "win_rate_unit": "fraction_0_to_1", "sample_sufficient": False}}
    summary = build_reasoning_summary(committee, research, MACRO_OK)
    critic = CRITIC.critique(summary, committee, research)
    verdict = SUPERVISOR.review(summary, critic, 65)
    assert not any("similar historical cases won" in r for r in verdict.reasons)


def test_unreliable_high_confidence_is_downgraded():
    committee = committee_clean()
    committee["final_decision"]["confidence"] = 85
    summary = build_reasoning_summary(committee, research_clean(), MACRO_OK)
    critic = CRITIC.critique(summary, committee, research_clean())
    verdict = SUPERVISOR.review(summary, critic, 85,
                                CalibrationState(reliable=False))
    assert verdict.verdict == "DOWNGRADE_CONFIDENCE"
    assert any("no calibrated historical basis" in r for r in verdict.reasons)


def test_clean_analysis_with_reliable_calibration_approves():
    summary = build_reasoning_summary(committee_clean(), research_clean(),
                                      MACRO_OK,
                                      calibration_state={"reliable": True})
    critic = CRITIC.critique(summary, committee_clean(), research_clean())
    verdict = SUPERVISOR.review(summary, critic, 65,
                                CalibrationState(reliable=True,
                                                 calibrated_probability=0.62))
    assert verdict.verdict == "APPROVE"
    assert verdict.blocks_signal is False
    assert verdict.confidence_cap is None


def test_verdict_audit_states_one_directional_power():
    verdict = review_contested()
    audit = verdict.audit()
    assert audit["can_reduce_confidence_only"] is True
    assert set(audit) == {"verdict", "reasons", "confidence_cap",
                          "addressed_objections", "unaddressed_objections",
                          "can_reduce_confidence_only"}


def test_verdict_is_immutable():
    verdict = review_contested()
    with pytest.raises(Exception):
        verdict.verdict = "APPROVE"


# ── PR #8 §5: real recall() output flows through the layers ──────────

def test_real_recall_output_drives_supervisor_downgrade(tmp_path, monkeypatch):
    """Integration: a REAL SimilarCaseMemory.recall() payload — produced from
    journal records with graded outcomes — flows unchanged through
    structured reasoning into the research supervisor. Weak decisive
    history (1 TP1 / 4 SL) must surface as a supervisor downgrade reason."""
    from types import SimpleNamespace

    import decision_journal as dj
    from decision_journal import DecisionJournal
    from learning import SimilarCaseMemory

    class FakeClock:
        now = 1_000_000.0

        def __call__(self):
            return self.now

    clock = FakeClock()
    monkeypatch.setattr(dj, "time", SimpleNamespace(time=clock))
    journal = DecisionJournal(str(tmp_path / "similar.db"))
    journal.clock = clock

    features = {"atr": 10.0, "rsi": 55.0}
    for i, outcome in enumerate(["TP1", "SL", "SL", "SL", "SL"]):
        clock.now = float(1000 + i)
        did = journal.record_cycle(
            symbol="XAUUSD", session="newyork_am", bar_ts=1000 + i,
            data_quality="OK", committee={}, signal={"decision": "BUY"})
        journal.attach_snapshot(did, "features", features)
        journal.record_outcome(did, {"outcome": outcome})

    memory = SimilarCaseMemory(journal, k=5, min_cases=5, min_decisive=5)
    similar = memory.recall(features, as_of=999_999)
    # The unified contract, computed from real journal data.
    assert similar is not None
    assert similar["comparable_cases"] == 5 and similar["neighbors_used"] == 5
    assert similar["decisive_cases"] == 5
    assert similar["tp1_count"] == 1 and similar["sl_count"] == 4
    assert similar["win_rate"] == 0.2
    assert similar["win_rate_unit"] == "fraction_0_to_1"
    assert similar["sample_sufficient"] is True

    research = research_clean()
    research["learning"] = {"similar_cases": similar}
    committee = committee_clean()
    summary = build_reasoning_summary(committee, research, MACRO_OK)
    assert summary.information_quality["similar_cases_count"] == 5
    assert summary.historical_comparison is similar   # passes through UNCHANGED
    critic = CRITIC.critique(summary, committee, research)
    verdict = SUPERVISOR.review(summary, critic, 70)
    assert verdict.verdict == "DOWNGRADE_CONFIDENCE"
    assert any("won only 20% of 5 decisive cases" in r for r in verdict.reasons)
