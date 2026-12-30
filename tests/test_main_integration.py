"""Integration tests for the orchestrator wiring (no MT5 / network needed)."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import main
from news import CalendarEvent, StaticCalendar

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
