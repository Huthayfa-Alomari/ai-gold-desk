"""Phase 6: economic-calendar provider architecture, fail-closed everywhere."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from news import (CalendarError, JsonFileCalendar, ManualFileCalendar,
                  MT5CalendarProvider, StaticCalendar, build_calendar)

UTC = timezone.utc


def write_calendar(path, events, updated_at=None, source="test"):
    payload = {"updated_at": updated_at or datetime.now(UTC).isoformat(),
               "source": source,
               "events": [{"time_utc": t, "name": n, "impact": i or "high",
                           "country": "US"} for t, n, i in events]}
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_json_provider_happy_path(tmp_path):
    path = tmp_path / "calendar.json"
    future = (datetime.now(UTC) + timedelta(hours=3)).isoformat()
    write_calendar(path, [(future, "NFP", "high")])
    calendar = JsonFileCalendar(path)
    events = calendar.load()
    assert events[0].name == "NFP" and events[0].impact == "high"
    assert calendar.risk_window(datetime.now(UTC)) is None
    inside = datetime.fromisoformat(future) - timedelta(minutes=10)
    assert "NFP" in calendar.risk_window(inside)


def test_json_provider_stale_update_fails_closed(tmp_path):
    path = tmp_path / "calendar.json"
    future = (datetime.now(UTC) + timedelta(hours=3)).isoformat()
    stale = (datetime.now(UTC) - timedelta(hours=50)).isoformat()
    write_calendar(path, [(future, "NFP", "high")], updated_at=stale)
    with pytest.raises(CalendarError, match="stale"):
        JsonFileCalendar(path).load()


def test_json_provider_no_future_events_fails_closed(tmp_path):
    path = tmp_path / "calendar.json"
    past = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
    write_calendar(path, [(past, "Old news", "high")])
    with pytest.raises(CalendarError, match="no future events"):
        JsonFileCalendar(path).load()


def test_json_provider_corrupt_duplicate_and_missing_fail_closed(tmp_path):
    path = tmp_path / "calendar.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CalendarError, match="unreadable"):
        JsonFileCalendar(path).load()
    future = (datetime.now(UTC) + timedelta(hours=3)).isoformat()
    write_calendar(path, [(future, "NFP", "high"), (future, "nfp", "high")])
    with pytest.raises(CalendarError, match="duplicate"):
        JsonFileCalendar(path).load()
    write_calendar(path, [(future, "", "high")])
    with pytest.raises(CalendarError, match="without a name"):
        JsonFileCalendar(path).load()
    payload = {"events": []}                     # updated_at missing entirely
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CalendarError, match="updated_at"):
        JsonFileCalendar(path).load()


def test_mt5_provider_fails_closed_without_terminal():
    """On any machine without a connected MT5 terminal the provider refuses
    to trade — it never fabricates events."""
    provider = MT5CalendarProvider()
    with pytest.raises(CalendarError):
        provider.load()


def test_provider_factory_and_unknown_rejected(tmp_path):
    assert isinstance(build_calendar("manual"), ManualFileCalendar)
    assert isinstance(build_calendar("json", path=tmp_path / "c.json"),
                      JsonFileCalendar)
    assert isinstance(build_calendar("mt5"), MT5CalendarProvider)
    with pytest.raises(CalendarError, match="unknown calendar provider"):
        build_calendar("psychic")


def test_manual_calendar_still_the_documented_fallback(tmp_path):
    events = tmp_path / "events.txt"
    future = datetime.now(UTC) + timedelta(hours=3)
    events.write_text(future.strftime("%Y-%m-%d %H:%M") + " NFP\n",
                      encoding="utf-8")
    calendar = ManualFileCalendar(events)
    assert calendar.risk_window(datetime.now(UTC)) is None
    assert "NFP" in calendar.risk_window(future - timedelta(minutes=5))


def test_static_calendar_unchanged_for_deterministic_runs():
    from news import CalendarEvent
    future = datetime.now(UTC) + timedelta(hours=3)
    calendar = StaticCalendar([CalendarEvent(future, "NFP")])
    assert calendar.load() and calendar.risk_window(datetime.now(UTC)) is None


def test_mt5_provider_reuses_existing_terminal_without_shutdown(monkeypatch):
    """The calendar must not tear down the MT5 session owned by MarketData."""
    import sys
    from types import SimpleNamespace

    future = datetime.now(UTC) + timedelta(hours=3)
    calls = {"shutdown": 0, "fetch": 0}

    def fetch(**kwargs):
        calls["fetch"] += 1
        return [SimpleNamespace(name="NFP", time=future.timestamp())]

    fake_mt5 = SimpleNamespace(
        terminal_info=lambda: object(),
        economic_calendar_events=fetch,
        shutdown=lambda: calls.__setitem__("shutdown", calls["shutdown"] + 1),
    )
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_mt5)
    events = MT5CalendarProvider().load()
    assert events[0].name == "NFP"
    assert calls == {"shutdown": 0, "fetch": 1}


def test_calendar_provider_settings_are_validated():
    from settings import Settings

    assert Settings().calendar_provider == "manual"
    assert Settings(calendar_provider="json",
                    calendar_json_path="data/calendar.json").calendar_json_path == "data/calendar.json"
    with pytest.raises(ValueError):
        Settings(calendar_provider="unknown")
