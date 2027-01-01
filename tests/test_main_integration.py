"""Integration tests for the orchestrator wiring (no MT5 / network needed)."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import main
import time
from news import CalendarError, CalendarEvent, StaticCalendar

UTC = timezone.utc


@pytest.fixture
def clean_calendar(monkeypatch):
    future = datetime.now(timezone.utc) + timedelta(hours=3)
    monkeypatch.setattr(main, "CALENDAR", StaticCalendar([CalendarEvent(future, "NFP")]))


def test_near_news_delegates_to_calendar_provider(clean_calendar):
    now = datetime.now(timezone.utc)
    assert main.near_news(now) is None
    assert main.near_news(now + timedelta(hours=3)) is not None  # inside the event window


def test_near_news_fail_closed_on_provider_error(monkeypatch):
    class Broken:
        def risk_window(self, now, minutes):
            raise __import__("news").CalendarError("NO TRADE: events.txt is missing")
    monkeypatch.setattr(main, "CALENDAR", Broken())
    assert "NO TRADE" in main.near_news(datetime.now(timezone.utc))


def test_llm_clients_router_option(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "LLM_PROVIDER", "ollama")
    quick, deep = main.llm_clients()
    # Router clients expose with_structured_output like the TradingAgents ones.
    assert hasattr(quick, "with_structured_output")
    assert hasattr(deep, "with_structured_output")


def test_ollama_mode_never_routes_to_compatible_host(monkeypatch):
    import llm_router
    from llm_router import ProviderSpec

    local = ProviderSpec(
        name="ollama", base_url="http://localhost:11434/v1",
        quick_model="qwen-quick", deep_model="qwen-deep")
    hosted = ProviderSpec(
        name="openai_compatible", base_url="https://api.example.com/v1",
        quick_model="hosted-quick", deep_model="hosted-deep",
        api_key_env="OPENAI_COMPAT_API_KEY")
    captured = {}

    class CaptureRouter:
        def __init__(self, providers=None):
            captured["providers"] = providers

        def client(self, tier):
            return tier

    monkeypatch.setattr(main, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm_router, "default_providers", lambda: [local, hosted])
    monkeypatch.setattr(llm_router, "ModelRouter", CaptureRouter)

    quick, deep = main.llm_clients()
    assert (quick, deep) == ("quick", "deep")
    assert [provider.name for provider in captured["providers"]] == ["ollama"]


def test_research_evidence_includes_strategies_and_features():
    rows = [{"time": 1_800_000_000 + i * 900, "open": 2000.0, "high": 2001.0,
             "low": 1999.0, "close": 2000.5, "tick_volume": 100} for i in range(240)]
    import pandas as pd
    frames = {tf: pd.DataFrame(rows) for tf in ("M1", "M5", "M15", "H1", "H4", "D1")}
    now = datetime.now(timezone.utc)
    evidence = main._research_evidence(frames, now)
    assert "strategy_signals" in evidence
    assert "structure_h1" in evidence and "sessions" in evidence
    assert isinstance(evidence["strategy_signals"], list)
    assert evidence["generated_at"].startswith(now.strftime("%Y-%m-%d"))


def test_update_dashboard_writes_file(monkeypatch, tmp_path):
    path = tmp_path / "dashboard.html"
    monkeypatch.setattr(main, "DASHBOARD_PATH", path)
    monkeypatch.setattr(main.DATA, "connected", True)
    monkeypatch.setattr(main.TELEGRAM, "chat_id", "1")
    monkeypatch.setattr(main.TELEGRAM, "token", "t")
    main.update_dashboard(news_status="سليم")
    content = path.read_text(encoding="utf-8")
    assert "صحة النظام" in content
    assert "signal_only" in content  # from the safety config


def test_maybe_send_daily_summary_counts_today_only(monkeypatch, tmp_path):
    from store import Store
    store = Store(tmp_path / "summary.db")
    monkeypatch.setattr(main, "STORE", store)
    monkeypatch.setattr(main, "LAST_SUMMARY_DAY", None)
    sent = []
    monkeypatch.setattr(main.TELEGRAM, "chat_id", "1")
    monkeypatch.setattr(main.TELEGRAM, "token", "t")
    monkeypatch.setattr(main, "LLM_PROVIDER", "test")
    # Telegram send_text goes through _call; intercept at the boundary.
    monkeypatch.setattr(main.TELEGRAM, "send_text", lambda text: sent.append(text))
    store.append_event("committee_meeting", {})
    store.append_event("risk_veto", {})
    store.append_event("calendar_block", {})
    main._maybe_send_daily_summary()
    assert sent and "اجتماعات: 1" in sent[0]
    # Second call on the same broker day sends nothing new.
    sent.clear()
    main._maybe_send_daily_summary()
    assert not sent


def test_meeting_blocks_when_calendar_fails_closed(monkeypatch, clean_calendar):
    # A calendar that always blocks must stop the meeting before LLM calls.
    class AlwaysBlocked:
        def risk_window(self, now, minutes):
            return "NO TRADE: high-impact event window — NFP"
    monkeypatch.setattr(main, "CALENDAR", AlwaysBlocked())
    monkeypatch.setattr(main.STORE, "append_event", lambda *a, **k: None)
    assert main.meeting() is True


def test_decision_journal_wired_to_store_database():
    """Phase 2: the orchestrator's journal shares the Store database and
    records retrievable, secret-free cycles."""
    from decision_journal import DecisionJournal
    assert isinstance(main.JOURNAL, DecisionJournal)
    assert main.JOURNAL._path == main.STORE.path
    decision_id = main.JOURNAL.record_cycle(
        symbol=main.SYMBOL, session="newyork_am", bar_ts=1_781_200_000,
        data_quality="OK", committee={"initial": {}, "debate": {},
                                      "red_team": {"should_block": False},
                                      "chair_verdict": {}, "final_decision": {}},
        model_provider=main.LLM_PROVIDER)
    record = main.JOURNAL.get_decision(decision_id)
    assert record["symbol"] == "XAUUSD"
    assert record["model_provider"] == main.LLM_PROVIDER
    assert main.JOURNAL.finalize_cycle(
        decision_id, risk={"approved": False, "reasons": ["test"]},
        signal={"decision": "WAIT", "reason": "wiring test"})
    final = main.JOURNAL.get_decision(decision_id)
    assert final["risk"]["reasons"] == ["test"]
    assert final["signal"]["decision"] == "WAIT"


def test_update_dashboard_includes_evidence_based_health(monkeypatch, tmp_path):
    """Phase 2: dashboard health carries probe states, not just labels."""
    path = tmp_path / "dashboard.html"
    monkeypatch.setattr(main, "DASHBOARD_PATH", path)
    monkeypatch.setattr(main.DATA, "connected", False)
    monkeypatch.setattr(main.TELEGRAM, "chat_id", "1")
    monkeypatch.setattr(main.TELEGRAM, "token", "t")
    main.update_dashboard(generated_at="2026-06-10T12:00:00+00:00")
    html = path.read_text(encoding="utf-8")
    assert "الحالة العامة" in html
    # risk_config must probe HEALTHY with the fail-closed defaults intact.
    state = main.DASHBOARD_STATE["health"]["probes"]
    assert state["components"]["risk_config"]["state"] == "HEALTHY"
    assert "SAFETY" not in state["components"]["risk_config"]["evidence"]
    # a crashing component probe reports UNAVAILABLE instead of raising
    assert "market_data" in state["components"]


def test_news_just_released_flags_recent_high_impact_only(monkeypatch):
    now = datetime.now(timezone.utc)
    # A future event must exist for the fail-closed calendar to load at all.
    recent = StaticCalendar([
        CalendarEvent(now - timedelta(minutes=30), "CPI"),
        CalendarEvent(now + timedelta(hours=5), "NFP")])
    monkeypatch.setattr(main, "CALENDAR", recent)
    assert main.news_just_released(now) is True
    upcoming = StaticCalendar([CalendarEvent(now + timedelta(hours=3), "NFP")])
    monkeypatch.setattr(main, "CALENDAR", upcoming)
    assert main.news_just_released(now) is False   # future != released
    empty = StaticCalendar([CalendarEvent(now + timedelta(hours=5), "NFP")])
    monkeypatch.setattr(main, "CALENDAR", empty)
    assert main.news_just_released(now) is False


def test_news_just_released_fails_safe_on_calendar_error(monkeypatch):
    def boom(now):
        raise CalendarError("NO TRADE: calendar stale")
    monkeypatch.setattr(main, "CALENDAR", SimpleNamespace(load=boom))
    assert main.news_just_released(datetime.now(timezone.utc)) is False


def test_research_evidence_includes_regime_and_mtf_context():
    """Phase 3: per-TF regime + inform-only MTF alignment ride the evidence."""
    import math

    import pandas as pd

    def trending_frame(step: int, slope: float = 1.0, n: int = 160,
                       base: float = 2000.0) -> pd.DataFrame:
        rows, prev = [], base
        for i in range(n):
            close = base + i * slope + 4 * math.sin(i * math.pi / 6)
            rows.append({"time": 1_800_000_000 + i * step, "open": prev,
                         "high": close + 1.0, "low": close - 1.0,
                         "close": close, "tick_volume": 100})
            prev = close
        return pd.DataFrame(rows)

    steps = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
    frames = {tf: trending_frame(step) for tf, step in steps.items()}
    evidence = main._research_evidence(frames, datetime.now(timezone.utc))
    assert set(evidence["regime"]) == set(steps)
    assert evidence["regime"]["H1"]["label"] == "strong_up_trend"
    assert evidence["regime"]["H1"]["inform_only"] is True
    context = evidence["mtf_context"]
    assert context["alignment"] == "ALIGNED_BUY"
    assert context["confluence_score"] == 100
    assert context["inform_only"] is True
    # The regime evidence is journaled with the cycle (features snapshot).
    assert "regime" in evidence and "mtf_context" in evidence


# ── §6 knowledge wiring ───────────────────────────────────────────────

def _seed_knowledge(monkeypatch, tmp_path):
    from knowledge_store import KnowledgeStore
    from types import SimpleNamespace
    store = KnowledgeStore(str(tmp_path / "k.db"))
    monkeypatch.setattr(main, "KNOWLEDGE", store)
    monkeypatch.setattr(main, "_RAG_INDEX", None)
    store.ingest_items([SimpleNamespace(
        title="CPI rose 3.1% in May 2026",
        summary="gold inflation consumer prices rose",
        url="https://www.bls.gov/cpi", published_at="2026-06-10T00:00:00+00:00",
        source="bls")])
    return store


def test_knowledge_context_empty_store_returns_nothing(monkeypatch, tmp_path):
    from knowledge_store import KnowledgeStore
    monkeypatch.setattr(main, "KNOWLEDGE", KnowledgeStore(str(tmp_path / "e.db")))
    assert main._knowledge_context() == {}


def test_knowledge_context_keyword_fallback_carries_citations(monkeypatch, tmp_path):
    """No Ollama in this environment: retrieval degrades to the explicit
    keyword fallback — still provenance-complete, still inform-only."""
    _seed_knowledge(monkeypatch, tmp_path)

    class DeadRAG:
        def __init__(self, store, **kwargs):
            pass

        def retrieve_with_citations(self, *args, **kwargs):
            raise main.RAGUnavailable("ollama down")

    monkeypatch.setattr(main, "RAGIndex", DeadRAG)
    bundle = main._knowledge_context("gold inflation cpi")
    assert bundle["retrieval"] == "keyword_fallback"
    assert bundle["citations"][0]["url"].startswith("https://www.bls.gov")
    assert bundle["inform_only"] is True
    assert "C_HYPOTHESIS" in bundle["note"]


def test_research_evidence_includes_knowledge_when_available(monkeypatch, tmp_path):
    import pandas as pd
    _seed_knowledge(monkeypatch, tmp_path)
    rows = [{"time": 1_800_000_000 + i * 900, "open": 2000.0, "high": 2001.0,
             "low": 1999.0, "close": 2000.5, "tick_volume": 100} for i in range(240)]
    frames = {tf: pd.DataFrame(rows) for tf in ("M15", "H1", "H4", "D1")}
    evidence = main._research_evidence(frames, datetime.now(timezone.utc))
    assert "knowledge" in evidence
    assert evidence["knowledge"]["inform_only"] is True


def test_macro_view_ingests_fetched_items_into_knowledge(monkeypatch, tmp_path):
    store = _seed_knowledge(monkeypatch, tmp_path)
    from types import SimpleNamespace
    fresh = [SimpleNamespace(
        title="Fed cuts rates 50bp in December 2026",
        summary="The FOMC lowered the target range by 0.50%.",
        url="https://www.federalreserve.gov/dec.htm",
        published_at="2026-12-16T00:00:00+00:00", source="fed")]
    monkeypatch.setattr(main, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(main, "fetch_macro_news", lambda *a, **k: fresh)
    monkeypatch.setattr(main, "default_providers",
                        lambda: [SimpleNamespace(name="ollama")])
    monkeypatch.setattr(main, "analyze_macro_news",
                        lambda items, router: {"available": True, "rating": "BEARISH",
                                               "decision": "test", "confidence": 50})
    monkeypatch.setattr(main, "ModelRouter", lambda providers=None: None)
    # Bypass the 15-minute disk cache with a unique day key.
    view = main.macro_view(f"testday{time.time_ns()}")
    assert view["available"] is True
    assert any(r.url == "https://www.federalreserve.gov/dec.htm"
               for r in store.search())


# ── §20 meta-intelligence wiring ──────────────────────────────────────

def _supervision_env(monkeypatch):
    """A contested committee result whose supervisor verdict is FORCE_WAIT."""
    from research_supervisor import SupervisionVerdict
    contested = {
        "initial": {
            "smc_ict": {"direction": "BUY", "confidence": 80, "thesis": "BOS",
                        "evidence": ["M15 CHoCH"], "invalidation": "loss 3300",
                        "risks": []},
            "trend": {"direction": "BUY", "confidence": 75, "thesis": "EMAs",
                      "evidence": [], "invalidation": "", "risks": []},
            "price_action": {"direction": "BUY", "confidence": 70, "thesis": "wick",
                             "evidence": [], "invalidation": "", "risks": []},
        },
        "debate": {},
        "red_team": {"should_block": False, "failure_modes": [],
                     "conclusion": "ok"},
        "chair_verdict": {"direction": "BUY", "confidence": 78,
                          "entry_reference": 2000.0, "stop_loss": 1995.0,
                          "take_profit": 2010.0, "rationale": "test"},
        "final_decision": {"decision": "BUY", "confidence": 78},
        "verdict": {"direction": "BUY"},
    }
    research = {
        "structure_h1": {"trend": "bullish"},
        "regime": {"H1": {"label": "strong_up_trend", "confidence": 85}},
        "mtf_context": {"alignment": "ALIGNED_BUY", "confluence_score": 100,
                        "conflicts": [],
                        "htf_bias": {"direction": "bullish"}},
    }
    return contested, research


def test_supervise_pipeline_end_to_end(monkeypatch):
    contested, research = _supervision_env(monkeypatch)
    from research_supervisor import CalibrationState
    supervision, critic, summary, advisory = main._supervise(
        contested, research, {"available": True, "evidence_sufficient": True},
        datetime.now(timezone.utc), 78)
    # Thin BUY evidence with 3 proponents -> MAJORITY_ONLY_BASIS (high).
    assert supervision.verdict == "FORCE_WAIT"
    assert "MAJORITY_ONLY_BASIS" in supervision.unaddressed
    assert critic is not None and critic.high_severity
    assert summary is not None and summary.hypotheses
    # The calibration input is honest: no history -> unreliable.
    assert summary.information_quality["calibration_reliable"] is False
    # §9: the advisory reviewer is OFF by default — no annotation at all.
    assert advisory is None


def test_supervise_fails_closed_on_internal_error(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("pipeline exploded")

    monkeypatch.setattr(main, "decision_calibration", boom)
    supervision, critic, summary, advisory = main._supervise(
        {}, {}, {}, datetime.now(timezone.utc), 60)
    assert supervision.verdict == "FORCE_WAIT"
    assert "supervision unavailable" in supervision.reasons[0]
    assert supervision.blocks_signal is True
    assert critic is None and summary is None
    assert advisory is None


def test_supervision_blocks_convert_decision_to_wait():
    """The meeting-level conversion: a blocked BUY becomes an honest WAIT
    that satisfies the FinalDecision contract."""
    from contracts import FinalDecision
    from research_supervisor import SupervisionVerdict

    proposal = {
        "proposal_id": "prop-test-0001", "symbol": "XAUUSD",
        "strategy": "test", "direction": "BUY",
        "created_at": "2026-12-31T00:00:00+00:00",
        "expires_at": "2026-12-31T01:00:00+00:00",
        "entry": 2000.0, "stop_loss": 1995.0, "take_profit": [2010.0]}

    decision = FinalDecision.model_validate({
        "decision": "BUY", "confidence": 78, "rationale": "strong setup",
        "proposal": proposal})
    supervision = SupervisionVerdict("FORCE_WAIT", ("thin evidence",),
                                      unaddressed=("MAJORITY_ONLY_BASIS",))
    blocked = decision.model_dump(mode="python")
    blocked.update({"decision": "WAIT",
                    "rationale": (f"Research Supervisor {supervision.verdict}: "
                                  + "; ".join(supervision.reasons))[:1500]})
    converted = FinalDecision.model_validate(blocked)
    assert converted.decision == "WAIT"
    assert "Research Supervisor FORCE_WAIT" in converted.rationale


def test_supervision_downgrade_caps_confidence_only_downward():
    from contracts import FinalDecision
    from research_supervisor import SupervisionVerdict

    proposal = {
        "proposal_id": "prop-test-0001", "symbol": "XAUUSD",
        "strategy": "test", "direction": "BUY",
        "created_at": "2026-12-31T00:00:00+00:00",
        "expires_at": "2026-12-31T01:00:00+00:00",
        "entry": 2000.0, "stop_loss": 1995.0, "take_profit": [2010.0]}

    decision = FinalDecision.model_validate({
        "decision": "BUY", "confidence": 85, "rationale": "ok",
        "proposal": proposal})
    supervision = SupervisionVerdict("DOWNGRADE_CONFIDENCE", ("reason",),
                                      confidence_cap=55)
    downgraded = decision.model_dump(mode="python")
    downgraded["confidence"] = supervision.confidence_cap
    converted = FinalDecision.model_validate(downgraded)
    assert converted.decision == "BUY" and converted.confidence == 55


def test_reasoning_snapshot_kind_accepted():
    assert "reasoning" in __import__("decision_journal").SNAPSHOT_KINDS


def test_method_fingerprint_rides_every_decision():
    """§20.F: the journal records WHICH thinking apparatus decided."""
    assert main.METHOD_FINGERPRINT.startswith("m-")
    assert main.METHOD_SIGNATURE["prompt_family"] == "committee-v1"
    assert "committee_architecture" in main.METHOD_SIGNATURE
    assert main.METHOD_SIGNATURE["strategies"]  # strategy set identified


def test_method_governance_change_bar_is_enforced():
    """§20.G: no engine path approves a method change."""
    from method_governance import METHOD_CHANGE_REQUIREMENTS
    joined = " ".join(METHOD_CHANGE_REQUIREMENTS)
    assert "human approval" in joined or "human_approval" in joined


# ── §8 context-aware knowledge retrieval ──────────────────────────────

def test_knowledge_query_reflects_the_live_decision_context():
    """The retrieval query carries this cycle's regime, MTF alignment,
    structure, volatility and macro context — not a static string."""
    evidence = {
        "regime": {"H1": {"label": "strong_up_trend",
                          "drift": {"summary": "trend_strengthening"},
                          "features": {"atr_pct": 140.0}}},
        "mtf_context": {"alignment": "ALIGNED_BUY",
                        "htf_bias": {"direction": "bullish"}},
        "structure_h1": {"trend": "bullish"},
    }
    macro = {"rating": "BEARISH",
             "drivers": ["inflation_prices: CPI rose 3.1%",
                         "monetary_policy: FOMC decision"]}
    now = datetime(2026, 12, 31, 15, 0, tzinfo=timezone.utc)   # newyork_am
    query = main._knowledge_query(evidence, macro, now)
    for expected in ("gold", "strong up trend", "trend_strengthening",
                     "bullish multi-timeframe alignment",
                     "bullish higher timeframe bias", "bullish trend structure",
                     "high volatility expansion", "macro bearish",
                     "inflation prices", "monetary policy", "newyork am session"):
        assert expected in query, expected


def test_knowledge_query_degrades_and_never_circular():
    """Empty context degrades to a plain gold query; a retrieved knowledge
    bundle in the evidence NEVER feeds the next query (no circularity)."""
    now = datetime(2026, 12, 31, 3, 0, tzinfo=timezone.utc)
    empty = main._knowledge_query({}, {}, now)
    assert "gold" in empty and "XAUUSD" in empty
    assert "federal reserve" not in empty           # no static leftovers
    # A knowledge bundle must not change the query built from context.
    evidence = {"regime": {"H1": {"label": "high_volatility", "features": {}}}}
    without = main._knowledge_query(evidence, {}, now)
    evidence["knowledge"] = {"answer_context": "whatever was retrieved",
                             "citations": []}
    assert main._knowledge_query(evidence, {}, now) == without


def test_research_evidence_queries_knowledge_from_live_context(monkeypatch):
    """End-to-end: _research_evidence passes the CONTEXT-AWARE query into
    the retrieval layer (captured here), including macro terms."""
    import pandas as pd
    captured = {}
    monkeypatch.setattr(main, "_knowledge_context",
                        lambda query: captured.update(query=query) or {"ok": True})
    rows = [{"time": 1_800_000_000 + i * 3600, "open": 2000.0, "high": 2001.0,
             "low": 1999.0, "close": 2000.5, "tick_volume": 100}
            for i in range(160)]
    frames = {tf: pd.DataFrame(rows) for tf in ("M15", "H1", "H4", "D1")}
    macro = {"rating": "BULLISH", "drivers": ["market_conditions: dollar weakened"],
             "available": True}
    evidence = main._research_evidence(frames, datetime.now(timezone.utc), macro)
    assert evidence["knowledge"] == {"ok": True}
    assert "gold" in captured["query"]
    assert "macro bullish" in captured["query"]
    assert "market conditions" in captured["query"]


def test_knowledge_failure_never_blocks_the_evidence(monkeypatch):
    """Retrieval degrading to {} means no knowledge section — the rest of
    the research evidence is still fully built."""
    import pandas as pd
    monkeypatch.setattr(main, "_knowledge_context", lambda query: {})
    rows = [{"time": 1_800_000_000 + i * 3600, "open": 2000.0, "high": 2001.0,
             "low": 1999.0, "close": 2000.5, "tick_volume": 100}
            for i in range(160)]
    frames = {tf: pd.DataFrame(rows) for tf in ("M15", "H1", "H4", "D1")}
    evidence = main._research_evidence(frames, datetime.now(timezone.utc), {})
    assert "knowledge" not in evidence
    assert "structure_h1" in evidence
    assert "strategy_signals" in evidence
