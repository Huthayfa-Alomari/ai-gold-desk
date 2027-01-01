"""PR #8 §10: TRUE end-to-end wiring of the research pipeline.

Seventeen steps, every one through the REAL module code — data -> features
-> regime -> MTF -> knowledge -> committee -> reasoning -> critic ->
supervisor -> journal -> signal -> post-decision bars -> outcome ->
single write -> calibration/memory update -> validation -> benchmarking.

The only fakes sit at the two boundaries this sandbox physically lacks:
the MT5 terminal (deterministic synthetic frames instead) and the LLM
provider (scripted clients returning VALID structured report objects).
No engine module is mocked: features, regime, MTF, knowledge store,
keyword fallback, committee orchestration and contracts, reasoning,
critic, supervisor, journal, outcome tracker, calibration advisor,
similar-case memory, quant validation and benchmarking all run their
real code against a temporary journal.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

import main
from advisory_reviewer import advisory_review  # noqa: F401 — §9 import check
from agent_performance import AgentPerformance
from calibration_metrics import decision_calibration
from committee import (AgentReport, ChairVerdict, DebateReport,
                       RedTeamReport, run_committee)
from decision_journal import DecisionJournal
from benchmarking import evaluate_competitor, leaderboard
from learning import CalibrationAdvisor, SimilarCaseMemory
from knowledge_store import KnowledgeStore
from outcome_tracker import OutcomeTracker, register_research_signal
from quant_validation import validate

T0 = 1_800_000_000          # synthetic timeline far from wall clock
M15 = 900


def trending_frame(step: int, n: int = 200, base: float = 2000.0) -> pd.DataFrame:
    """Deterministic uptrend: slope 1/bar with a period-6 oscillation —
    the per-bar shape the structure detector reads as a clean bullish
    trend on EVERY timeframe (structure is bar-based, not time-based)."""
    rows, prev = [], base
    for i in range(n):
        close = base + i + 4 * math.sin(i * math.pi / 6)
        rows.append({"time": T0 + i * step, "open": prev,
                     "high": close + 1.0, "low": close - 1.0,
                     "close": close, "tick_volume": 100})
        prev = close
    return pd.DataFrame(rows)


class ScriptedLLM:
    """External LLM-boundary fake: returns valid structured reports."""

    def __init__(self, responses):
        self.responses = responses
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        outer = self

        class Bound:
            def invoke(self, prompt):
                outer.prompts.append(prompt)
                return outer.responses[schema]

        return Bound()


RICH_AGENT = AgentReport(
    direction="BUY", confidence=72, thesis="Bullish structure with confirmation",
    evidence=["H1 BOS confirmed above 2050", "M15 bullish FVG holding support",
              "liquidity sweep below prior low reclaimed"],
    invalidation="H1 close below 2040", risks=["news spike"])
DEBATE = DebateReport(direction="BUY", confidence=72,
                      strongest_counterargument="stretch is elevated",
                      response_to_peers="structure dominates", changed_mind=False)
RED_TEAM = RedTeamReport(should_block=False, failure_modes=[],
                         missing_evidence=[], conclusion="survives scrutiny")
CHAIR = ChairVerdict(direction="BUY", confidence=75, entry_reference=2060.0,
                     stop_loss=2050.0, take_profit=2085.0,
                     rationale="evidence-backed bullish continuation")


@pytest.fixture()
def journal(tmp_path):
    return DecisionJournal(str(tmp_path / "e2e.db"))


@pytest.fixture()
def wired(monkeypatch, tmp_path, journal):
    """Point main's singletons at a temporary journal + knowledge store."""
    store = KnowledgeStore(str(tmp_path / "k.db"))
    store.ingest_items([SimpleNamespace(
        title="Gold breaks higher in strong uptrend regimes",
        summary="gold strong up trend bullish structure continuation",
        url="https://research.example/gold-trend", published_at="2026-06-01T00:00:00+00:00",
        source="desk")])

    class DeadRAG:                    # the Ollama HTTP boundary, unavailable here
        def __init__(self, *args, **kwargs):
            pass

        def retrieve_with_citations(self, *args, **kwargs):
            raise main.RAGUnavailable("no ollama in sandbox")

    monkeypatch.setattr(main, "JOURNAL", journal)
    monkeypatch.setattr(main, "KNOWLEDGE", store)
    monkeypatch.setattr(main, "_RAG_INDEX", None)
    monkeypatch.setattr(main, "RAGIndex", DeadRAG)
    monkeypatch.setattr(main, "CALIBRATION", CalibrationAdvisor(journal))
    monkeypatch.setattr(main, "CASE_MEMORY", SimilarCaseMemory(journal))
    monkeypatch.setattr(main, "REGIME_DETECTORS", {})
    return SimpleNamespace(store=store, journal=journal)


def test_full_research_pipeline_end_to_end(wired, monkeypatch):
    now = datetime.fromtimestamp(T0 + 199 * 3600, tz=timezone.utc)

    # 1. DATA — deterministic synthetic multi-timeframe frames.
    frames = {"M15": trending_frame(M15),
              "H1": trending_frame(3600),
              "H4": trending_frame(14400),
              "D1": trending_frame(86400)}

    # 2. FEATURES — real scanner facts per timeframe.
    from scanner import facts
    market = {tf: facts(frame) for tf, frame in frames.items()}
    assert market["H1"]["trend"]["atr14"] > 0

    # 3-5. REGIME + MTF + KNOWLEDGE + STRATEGIES via the real evidence
    # pipeline (macro context drives the §8 context-aware query).
    macro = {"available": True, "evidence_sufficient": True, "rating": "BULLISH",
             "confidence": 60, "drivers": ["market_conditions: dollar weakened"]}
    research = main._research_evidence(frames, now, macro)
    assert research["regime"]["H1"]["label"] == "strong_up_trend"
    assert research["mtf_context"]["alignment"] == "ALIGNED_BUY"
    assert research["knowledge"]["retrieval"] == "keyword_fallback"
    assert research["knowledge"]["citations"][0]["url"].startswith("https://")
    assert "gold" in research["knowledge"]["question"]

    # 6. COMMITTEE — real orchestration + contracts; scripted LLM boundary.
    quick = ScriptedLLM({AgentReport: RICH_AGENT, DebateReport: DEBATE})
    deep = ScriptedLLM({RedTeamReport: RED_TEAM, ChairVerdict: CHAIR})
    result = run_committee(market, macro, quick, deep, research=research,
                           architecture="A")
    assert set(result) >= {"initial", "debate", "red_team", "chair_verdict",
                           "verdict", "final_decision"}
    assert result["final_decision"]["decision"] == "BUY"

    # 7-9. REASONING -> CRITIC -> SUPERVISOR through main's real pipeline
    # (journal-backed calibration; advisory LLM OFF by default — §9).
    stated = result["final_decision"]["confidence"]
    supervision, critic, summary, advisory = main._supervise(
        result, research, macro, now, stated)
    assert advisory is None                                  # off by default
    assert summary.hypotheses and critic is not None
    assert supervision.verdict in {"APPROVE", "DOWNGRADE_CONFIDENCE"}
    assert supervision.blocks_signal is False

    # 10. JOURNAL — the full cycle record with snapshots.
    reference_bar_ts = int(frames["M15"].time.iloc[-1])
    decision_id = wired.journal.record_cycle(
        symbol="XAUUSD", session="newyork_am", bar_ts=int(frames["H1"].time.iloc[-1]),
        data_quality="OK",
        committee={"initial": result["initial"], "debate": result["debate"],
                   "red_team": result["red_team"],
                   "chair_verdict": result["chair_verdict"],
                   "final_decision": result["final_decision"],
                   "adversarial_critic": critic.audit(),
                   "research_supervisor": supervision.audit()},
        calendar_context=macro)
    wired.journal.attach_snapshot(decision_id, "market", market)
    wired.journal.attach_snapshot(decision_id, "features", research)
    wired.journal.attach_snapshot(decision_id, "macro", macro)
    wired.journal.attach_snapshot(decision_id, "reasoning",
                                  {**summary.audit_payload()})

    # 11. SIGNAL — the exact payload shape main.meeting journals, with the
    # §2 decision instant separated from the reference bar.
    decision_ts = reference_bar_ts + 450          # issued mid-next-bar
    signal_id = "e2esignal0001"
    wired.journal.finalize_cycle(
        decision_id, risk={"approved": True},
        signal={"decision": "BUY", "signal_id": signal_id, "volume": 0.01,
                "entry_reference": 2060.0, "stop_loss": 2050.0,
                "take_profit": 2085.0, "entry_type": "MARKET",
                "as_of": reference_bar_ts, "decision_ts": decision_ts,
                "reference_bar_ts": reference_bar_ts,
                "supervisor_verdict": supervision.verdict})
    pending = OutcomeTracker(wired.journal).pending()
    assert [s.decision_id for s in pending] == [decision_id]
    assert pending[0].grading_boundary == decision_ts

    # 12-13. POST-DECISION BARS -> OUTCOME: the pre-decision remainder of
    # the reference bar must not grade; the first post-decision bars hit TP.
    base = float(frames["M15"].close.iloc[-1])
    post = pd.DataFrame([
        # Opens BEFORE decision_ts (reference bar itself): SL-looking move
        # that must be ignored entirely.
        {"time": reference_bar_ts, "open": base, "high": base + 0.5,
         "low": base - 30.0, "close": base - 29.0},
        # First bar opening after the decision: quiet.
        {"time": reference_bar_ts + M15, "open": base, "high": base + 2.0,
         "low": base - 2.0, "close": base + 1.0},
        # Second post-decision bar: runs to the target.
        {"time": reference_bar_ts + 2 * M15, "open": base + 1.0,
         "high": base + 40.0, "low": base, "close": base + 39.0},
    ])
    now_ts = float(reference_bar_ts + 3 * M15 + 1)
    tracker = OutcomeTracker(wired.journal)
    counters = tracker.run({"XAUUSD": post}, now_ts=now_ts)
    assert counters["TP1"] == 1 and counters["graded"] == 1

    # 14. SINGLE WRITE — the outcome is append-once, everywhere.
    outcome = wired.journal.get_decision(decision_id)["outcome"]
    assert outcome["outcome"] == "TP1"
    assert outcome["hypothetical_research_outcome"] is True
    assert wired.journal.record_outcome(decision_id, {"outcome": "SL"}) is False
    again = tracker.run({"XAUUSD": post}, now_ts=now_ts)
    assert again["graded"] == 0 and again["still_open"] == 0

    # 15. CALIBRATION + MEMORY UPDATE — the graded outcome is now visible
    # to the learning layers (leak-free: only records before the query).
    calibration_state = decision_calibration(wired.journal, now.timestamp() + 1,
                                             stated)
    assert calibration_state["basis"]["count"] >= 1       # the graded TP1
    perf = AgentPerformance(wired.journal, min_sample=1)
    calls = perf.agent_calls(as_of=now.timestamp() + 1)
    assert calls and calls["smc_ict"][0]["correct"] is True
    # The §5 memory loop on a dedicated simple-schema research signal:
    memory = SimilarCaseMemory(wired.journal, k=5, min_cases=1, min_decisive=1)
    features = {"atr": 10.0, "rsi": 55.0}
    memory_did = register_research_signal(
        wired.journal, symbol="XAUUSD", direction="BUY", entry_type="MARKET",
        entry=2000.0, stop_loss=1995.0, take_profit=2010.0,
        as_of=reference_bar_ts, decision_ts=decision_ts,
        reference_bar_ts=reference_bar_ts)
    wired.journal.attach_snapshot(memory_did, "features", features)
    assert memory.recall(features, as_of=now.timestamp() + 1) is None  # ungraded yet
    OutcomeTracker(wired.journal).run(
        {"XAUUSD": post}, now_ts=now_ts)                    # grades it TP1
    recalled = memory.recall(features, as_of=now.timestamp() + 1)
    assert recalled is not None
    assert recalled["decisive_cases"] == 1 and recalled["tp1_count"] == 1
    assert recalled["win_rate"] == 1.0
    assert recalled["win_rate_unit"] == "fraction_0_to_1"

    # 16. VALIDATION — the real purged walk-forward + block Monte Carlo.
    hour = 3600
    n_trades = 400
    opened = [T0 + i * hour for i in range(n_trades)]
    trades = pd.DataFrame({
        "opened": opened, "closed": [t + 1800 for t in opened],
        "r": [1.5 if i % 3 else -1.0 for i in range(n_trades)]})
    report = validate(trades, folds=3, simulations=200)
    assert report["hypothetical_research_outcomes"] is True
    assert report["sample"]["metrics"]["expectancy"]["trades"] == n_trades
    assert report["walk_forward"]["pooled_oos"]["trades"] > 0
    assert report["monte_carlo"]["base"]["p_drawdown_threshold"] is not None
    assert report["verdict"]["status"] in {"PROVISIONAL", "STRESSED",
                                           "REJECTED", "INSUFFICIENT_DATA"}

    # 17. BENCHMARKING — same pipeline per competitor, ranked, advisory-only.
    weak = pd.DataFrame({
        "opened": opened, "closed": [t + 1800 for t in opened],
        "r": [1.2 if i % 5 == 0 else -1.0 for i in range(n_trades)]})
    board = leaderboard({"engine": trades, "naive": weak},
                        folds=3, simulations=200)
    entries = board["entries"]
    assert {e["name"] for e in entries} == {"engine", "naive"}
    assert all(e["valid"] for e in entries)
    assert [e["rank"] for e in entries] == [1, 2]
    assert entries[0]["name"] == "engine"          # higher OOS expectancy first
    competitor = evaluate_competitor(trades, folds=3, simulations=200)
    assert "overall_pass" in competitor["acceptance"]
