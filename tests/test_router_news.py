"""Model routing and news-calendar provider tests (offline, no network)."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from llm_router import ModelRouter, ProviderSpec
from news import CalendarError, CalendarEvent, ManualFileCalendar, StaticCalendar

UTC = timezone.utc
NOW = datetime(2026, 6, 10, 12, 0, tzinfo=UTC)


@dataclass
class Reply:
    status: int
    body: str


class ScriptedTransport:
    """Replays canned HTTP responses per (provider, attempt) without network."""

    def __init__(self, script):
        # script: {(provider_name, url_suffix): [Reply, Reply, ...]}
        self.script = script
        self.calls = []

    def __call__(self, session, method, url, headers, payload, timeout):
        provider = "ollama" if "11434" in url else "openai_compatible"
        suffix = "/models" if url.endswith("/models") else "/chat/completions"
        replies = self.script.get((provider, suffix), [])
        self.calls.append((method, url, payload))
        if not replies:
            raise OSError("connection refused")
        reply = replies.pop(0)
        return reply.status, reply.body


def body(content):
    import json
    return json.dumps({"choices": [{"message": {"content": content}}]})


class Verdict(BaseModel):
    direction: str
    confidence: int = Field(ge=0, le=100)


SPECS = [
    ProviderSpec(name="ollama", base_url="http://localhost:11434/v1",
                 quick_model="q1", deep_model="d1"),
    ProviderSpec(name="openai_compatible", base_url="https://api.example.com/v1",
                 quick_model="q2", deep_model="d2", api_key_env="TEST_KEY"),
]


def test_health_check_reports_each_provider():
    transport = ScriptedTransport({
        ("ollama", "/models"): [Reply(200, "{}")],
        ("openai_compatible", "/models"): [Reply(500, "{}")],
    })
    router = ModelRouter(SPECS, transport=transport, sleep=lambda _s: None)
    health = router.health()
    assert health == {"ollama": True, "openai_compatible": False}


def test_structured_invoke_parses_json_reply():
    transport = ScriptedTransport({
        ("ollama", "/chat/completions"): [Reply(200, body('{"direction": "BUY", "confidence": 80}'))],
    })
    router = ModelRouter(SPECS[:1], transport=transport, sleep=lambda _s: None)
    runner = router.client("quick").with_structured_output(Verdict)
    verdict = runner.invoke("Analyse gold")
    assert verdict.direction == "BUY" and verdict.confidence == 80
    request = transport.calls[0][2]
    assert request["model"] == "q1"


def test_structured_invoke_unwraps_markdown_fences():
    fenced = '```json\n{"direction": "SELL", "confidence": 55}\n```'
    transport = ScriptedTransport({
        ("ollama", "/chat/completions"): [Reply(200, body(fenced))],
    })
    router = ModelRouter(SPECS[:1], transport=transport, sleep=lambda _s: None)
    verdict = router.client("deep").with_structured_output(Verdict).invoke("Analyse")
    assert verdict.direction == "SELL"


def test_retries_then_falls_back_to_second_provider():
    transport = ScriptedTransport({
        ("ollama", "/chat/completions"): [Reply(500, "err"), Reply(500, "err"), Reply(500, "err")],
        ("openai_compatible", "/chat/completions"): [
            Reply(200, body('{"direction": "WAIT", "confidence": 10}'))],
    })
    router = ModelRouter(SPECS, transport=transport, sleep=lambda _s: None)
    verdict = router.client("quick").with_structured_output(Verdict).invoke("Analyse")
    assert verdict.direction == "WAIT"
    # The fallback provider served the request with its own quick model.
    assert transport.calls[-1][2]["model"] == "q2"


def test_client_4xx_does_not_retry_but_falls_back():
    transport = ScriptedTransport({
        ("ollama", "/chat/completions"): [Reply(401, "bad key")],
        ("openai_compatible", "/chat/completions"): [
            Reply(200, body('{"direction": "BUY", "confidence": 70}'))],
    })
    router = ModelRouter(SPECS, transport=transport, sleep=lambda _s: None)
    verdict = router.client("quick").with_structured_output(Verdict).invoke("Analyse")
    assert verdict.confidence == 70
    # Only one attempt hit ollama: 4xx is final for that provider.
    assert sum("11434" in url for _, url, _ in transport.calls) == 1


def test_all_providers_down_raises_runtime_error():
    router = ModelRouter(SPECS, transport=ScriptedTransport({}), sleep=lambda _s: None)
    with pytest.raises(RuntimeError, match="no provider"):
        router.client("quick").with_structured_output(Verdict).invoke("Analyse")


def test_invalid_tier_rejected():
    router = ModelRouter(SPECS[:1], transport=ScriptedTransport({}), sleep=lambda _s: None)
    with pytest.raises(ValueError):
        router.client("middle")


def test_api_key_headers_resolve_from_env(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret-token")
    spec = SPECS[1]
    headers = spec.resolved_headers()
    assert headers["Authorization"] == "Bearer secret-token"
    assert "secret-token" not in repr(spec)  # secrets never appear in specs


def test_manual_calendar_loads_and_validates_freshness(tmp_path):
    future = NOW + timedelta(hours=2)
    lines = ["# comment\n",
             f"{future:%Y-%m-%d %H:%M} FOMC statement",
             f"{future + timedelta(hours=3):%Y-%m-%d %H:%M} NFP"]
    path = tmp_path / "events.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    calendar = ManualFileCalendar(path, max_age_hours=48)
    events = calendar.load(NOW)
    assert len(events) == 2
    assert events[0].name == "FOMC statement"
    assert events[0].time_utc == future
    assert calendar.risk_window(NOW, blackout_minutes=45) is None


def test_manual_calendar_blocks_inside_event_window(tmp_path):
    event_time = NOW + timedelta(minutes=30)
    path = tmp_path / "events.txt"
    path.write_text(f"{event_time:%Y-%m-%d %H:%M} NFP", encoding="utf-8")
    calendar = ManualFileCalendar(path, max_age_hours=48)
    reason = calendar.risk_window(NOW, blackout_minutes=45)
    assert reason and "NFP" in reason


def test_manual_calendar_fail_closed_modes(tmp_path):
    # Missing file.
    with pytest.raises(CalendarError, match="missing"):
        ManualFileCalendar(tmp_path / "absent.txt").load(NOW)
    # Stale file.
    stale = tmp_path / "stale.txt"
    stale.write_text(f"{NOW + timedelta(hours=2):%Y-%m-%d %H:%M} NFP\n", encoding="utf-8")
    import os
    old = datetime.now(UTC).timestamp() - 72 * 3600
    os.utime(stale, (old, old))
    with pytest.raises(CalendarError, match="stale"):
        ManualFileCalendar(stale, max_age_hours=48).load(NOW)
    # No future events.
    empty_future = tmp_path / "past.txt"
    empty_future.write_text(f"{NOW - timedelta(hours=2):%Y-%m-%d %H:%M} CPI\n", encoding="utf-8")
    with pytest.raises(CalendarError, match="no future events"):
        ManualFileCalendar(empty_future, max_age_hours=48).load(NOW)
    # Duplicate entries are rejected.
    dup = tmp_path / "dup.txt"
    dup.write_text(f"{NOW + timedelta(hours=2):%Y-%m-%d %H:%M} NFP\n"
                   f"{NOW + timedelta(hours=2):%Y-%m-%d %H:%M} NFP\n", encoding="utf-8")
    with pytest.raises(CalendarError, match="duplicate"):
        ManualFileCalendar(dup, max_age_hours=48).load(NOW)
    # Malformed line.
    bad = tmp_path / "bad.txt"
    bad.write_text("not-a-timestamp at all\n", encoding="utf-8")
    with pytest.raises(CalendarError, match="invalid calendar line"):
        ManualFileCalendar(bad, max_age_hours=48).load(NOW)


def test_static_calendar_for_deterministic_runs():
    events = [CalendarEvent(NOW + timedelta(hours=1), "CPI"),
              CalendarEvent(NOW + timedelta(hours=4), "FOMC")]
    calendar = StaticCalendar(events)
    assert len(calendar.load(NOW)) == 2
    assert calendar.risk_window(NOW + timedelta(hours=1)) is not None
    with pytest.raises(CalendarError, match="empty calendar"):
        StaticCalendar([]).load(NOW)
    with pytest.raises(CalendarError, match="duplicate"):
        StaticCalendar([CalendarEvent(NOW + timedelta(hours=1), "CPI"),
                       CalendarEvent(NOW + timedelta(hours=1), "cpi")]).load(NOW)
