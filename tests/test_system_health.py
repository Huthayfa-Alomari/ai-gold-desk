"""Phase 2: evidence-based system health monitoring (§12)."""
from types import SimpleNamespace

import pytest

import health
from health import (HealthState, check_calendar, check_database,
                    check_decision_journal, check_llm_router, check_market_data,
                    check_risk_config, collect, render_health_html, worst_state)
from settings import load


def test_database_probe(tmp_path):
    fresh = check_database(str(tmp_path / "h.db"))
    assert fresh.state is HealthState.DEGRADED      # journal tables not yet created
    assert "journal=absent" in fresh.evidence
    from decision_journal import DecisionJournal
    DecisionJournal(str(tmp_path / "h.db"))
    ok = check_database(str(tmp_path / "h.db"))
    assert ok.state is HealthState.HEALTHY and "journal=present" in ok.evidence


def test_database_unavailable_on_locked_path():
    bad = check_database("/proc/definitely/not/writable.db")
    assert bad.state is HealthState.UNAVAILABLE
    assert "sqlite error" in bad.evidence


def test_risk_config_intact_defaults():
    ok = check_risk_config(load())
    assert ok.state is HealthState.HEALTHY
    assert "signal_only" in ok.evidence


def test_risk_config_blocked_on_any_invariant_violation():
    cfg = load()
    cfg.kill_switch = False
    result = check_risk_config(cfg)
    assert result.state is HealthState.BLOCKED
    assert "kill_switch off" in result.evidence


def test_market_data_states():
    offline = SimpleNamespace(connected=False)
    assert check_market_data(offline).state is HealthState.NOT_CONFIGURED

    class FakeTick:
        time = 0
        time_msc = 0
        bid = 2000.0
        ask = 2000.2

    import time as _t
    from broker_time import StampMode
    fresh = SimpleNamespace(connected=True, tick=lambda: FakeTick(),
                            _clock=SimpleNamespace(base=7200),
                            _convention=StampMode.SERVER_WALL_CLOCK)
    FakeTick.time = int(_t.time())
    result = check_market_data(fresh)
    assert result.state is HealthState.HEALTHY
    assert "convention=server_wall_clock" in result.evidence
    FakeTick.time = int(_t.time()) - 3600
    assert check_market_data(fresh).state is HealthState.DEGRADED
    broken = SimpleNamespace(connected=True, tick=lambda: (_ for _ in ()).throw(RuntimeError("no tick")))
    assert check_market_data(broken).state is HealthState.UNAVAILABLE


def test_calendar_states():
    class Fresh:
        def risk_window(self, now, minutes):
            return SimpleNamespace(window=("2026-06-10", "14:30"))
    ok = check_calendar(Fresh())
    assert ok.state is HealthState.HEALTHY

    class FailClosed:
        def risk_window(self, now, minutes):
            raise RuntimeError("calendar stale: no future event")
    stale = check_calendar(FailClosed())
    assert stale.state is HealthState.UNAVAILABLE or stale.state is HealthState.DEGRADED


def test_llm_router_states():
    assert check_llm_router(SimpleNamespace()).state is HealthState.NOT_CONFIGURED
    ok = check_llm_router(SimpleNamespace(provider_name="ollama",
                                          last_error=None, last_latency_ms=1500))
    assert ok.state is HealthState.HEALTHY and "1500ms" in ok.evidence
    bad = check_llm_router(SimpleNamespace(provider_name="ollama",
                                           last_error="connection refused"))
    assert bad.state is HealthState.DEGRADED and "connection refused" in bad.evidence


def test_decision_journal_probe(tmp_path):
    from decision_journal import DecisionJournal
    journal = DecisionJournal(str(tmp_path / "j.db"))
    assert check_decision_journal(journal).state is HealthState.HEALTHY
    broken = SimpleNamespace(list_decisions=lambda **k: (_ for _ in ()).throw(ValueError("db gone")))
    assert check_decision_journal(broken).state is HealthState.UNAVAILABLE


def test_collect_crashing_probe_reports_unavailable():
    def boom():
        raise RuntimeError("probe bug")
    report = collect({"good": lambda: health.ComponentHealth(
        "good", HealthState.HEALTHY, "fine"), "bad": boom})
    assert report["overall"] == "UNAVAILABLE"
    assert report["components"]["bad"]["state"] == "UNAVAILABLE"
    assert "probe crashed" in report["components"]["bad"]["evidence"]
    assert report["components"]["good"]["state"] == "HEALTHY"


def test_worst_state_severity_order():
    assert worst_state([HealthState.HEALTHY, HealthState.DEGRADED]) is HealthState.DEGRADED
    assert worst_state([HealthState.DEGRADED, HealthState.BLOCKED]) is HealthState.BLOCKED
    assert worst_state([]) is HealthState.UNAVAILABLE


def test_render_health_html_escapes_and_is_read_only():
    report = {"overall": "DEGRADED", "components": {
        "risk_config": {"state": "HEALTHY", "evidence": "intact", "checked_at": 1.0},
        "calendar": {"state": "DEGRADED", "evidence": "<script>alert(1)</script>",
                     "checked_at": 1.0}}}
    html = render_health_html(report)
    assert "System health: DEGRADED" in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<form" not in html and "onclick" not in html   # read-only, no controls
