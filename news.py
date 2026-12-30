"""Economic-calendar providers with fail-closed freshness windows.

The default provider is the manually maintained events.txt (UTC timestamps).
Providers implement the same interface so a live calendar API can be plugged in
later without touching the committee. All events carry an explicit timezone
and duplicate detection; a stale, missing or empty calendar blocks trading.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_CALENDAR_AGE_HOURS = 48


@dataclass(frozen=True)
class CalendarEvent:
    time_utc: datetime
    name: str
    impact: str = "high"

    def within_window(self, now: datetime, minutes: int) -> bool:
        return abs(now - self.time_utc) <= timedelta(minutes=minutes)


class CalendarError(RuntimeError):
    pass


class ManualFileCalendar:
    """events.txt: one event per line, 'YYYY-MM-DD HH:MM Event name' in UTC."""

    def __init__(self, path: Path | str = "events.txt",
                 max_age_hours: int = MAX_CALENDAR_AGE_HOURS):
        self.path = Path(path)
        self.max_age_hours = max_age_hours

    def load(self, now: datetime | None = None) -> list[CalendarEvent]:
        now = now or datetime.now(timezone.utc)
        if not self.path.exists():
            raise CalendarError(f"NO TRADE: {self.path.name} is missing")
        # File freshness is judged against the real wall clock (maintenance
        # cadence), while event windows below use the supplied `now`.
        age_hours = (datetime.now(timezone.utc).timestamp() - self.path.stat().st_mtime) / 3600
        if age_hours > self.max_age_hours or age_hours < -1:
            raise CalendarError(
                f"NO TRADE: news calendar is stale ({age_hours:.1f} hours old)")
        events, seen = [], set()
        for line in self.path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                stamp, name = line[:16], line[17:].strip()
                event = CalendarEvent(
                    time_utc=datetime.strptime(stamp, "%Y-%m-%d %H:%M").replace(
                        tzinfo=timezone.utc),
                    name=name,
                )
            except ValueError as exc:
                raise CalendarError(f"NO TRADE: invalid calendar line ({exc})") from exc
            key = (event.time_utc, event.name.lower())
            if key in seen:  # duplicate event lines are rejected, not merged
                raise CalendarError(
                    f"NO TRADE: duplicate calendar event '{event.name}' at {stamp}")
            seen.add(key)
            events.append(event)
        if not any(event.time_utc > now for event in events):
            raise CalendarError("NO TRADE: no future events in maintained calendar")
        return events

    def risk_window(self, now: datetime | None = None,
                    blackout_minutes: int = 45) -> str | None:
        """Blocking reason inside pre/post-event windows, or None when safe."""
        now = now or datetime.now(timezone.utc)
        events = self.load(now)
        for event in events:
            if event.within_window(now, blackout_minutes):
                return f"NO TRADE: high-impact event window — {event.name}"
        return None


class StaticCalendar:
    """In-memory calendar for tests and deterministic offline runs."""

    def __init__(self, events: list[CalendarEvent]):
        self.events = events

    def load(self, now: datetime | None = None) -> list[CalendarEvent]:
        now = now or datetime.now(timezone.utc)
        if not self.events:
            raise CalendarError("NO TRADE: empty calendar")
        if not any(event.time_utc > now for event in self.events):
            raise CalendarError("NO TRADE: no future events in calendar")
        keys = [(e.time_utc, e.name.lower()) for e in self.events]
        if len(set(keys)) != len(keys):
            raise CalendarError("NO TRADE: duplicate calendar event")
        return list(self.events)

    def risk_window(self, now: datetime | None = None,
                    blackout_minutes: int = 45) -> str | None:
        now = now or datetime.now(timezone.utc)
        for event in self.load(now):
            if event.within_window(now, blackout_minutes):
                return f"NO TRADE: high-impact event window — {event.name}"
        return None


class JsonFileCalendar:
    """External-provider adapter: a JSON file an operator-side job (or a
    future API integration) writes. Fail-closed like the manual calendar.

    File format: {"updated_at": "ISO-8601-UTC", "source": "name",
                  "events": [{"time_utc": "YYYY-MM-DDTHH:MM:SSZ",
                              "name": "...", "impact": "high",
                              "country": "US"}, ...]}
    """

    def __init__(self, path: Path | str = "calendar.json",
                 max_age_hours: int = MAX_CALENDAR_AGE_HOURS):
        self.path = Path(path)
        self.max_age_hours = max_age_hours

    def load(self, now: datetime | None = None) -> list[CalendarEvent]:
        import json as _json
        now = now or datetime.now(timezone.utc)
        if not self.path.exists():
            raise CalendarError(f"NO TRADE: {self.path.name} is missing")
        try:
            payload = _json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise CalendarError(f"NO TRADE: calendar file unreadable ({exc})") from exc
        updated_at = payload.get("updated_at")
        try:
            updated = datetime.fromisoformat(str(updated_at))
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            updated = updated.astimezone(timezone.utc)
        except (TypeError, ValueError):
            raise CalendarError("NO TRADE: calendar updated_at missing or invalid")
        age_hours = (datetime.now(timezone.utc) - updated).total_seconds() / 3600
        if age_hours > self.max_age_hours or age_hours < -1:
            raise CalendarError(
                f"NO TRADE: provider calendar is stale ({age_hours:.1f} hours old)")
        events, seen = [], set()
        for raw in payload.get("events") or []:
            try:
                stamp = datetime.fromisoformat(str(raw["time_utc"])
                                               .replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                event = CalendarEvent(time_utc=stamp.astimezone(timezone.utc),
                                      name=str(raw["name"]).strip(),
                                      impact=str(raw.get("impact", "high")).lower())
            except (KeyError, TypeError, ValueError) as exc:
                raise CalendarError(f"NO TRADE: invalid provider event ({exc})") from exc
            if not event.name:
                raise CalendarError("NO TRADE: provider event without a name")
            key = (event.time_utc, event.name.lower())
            if key in seen:
                raise CalendarError(
                    f"NO TRADE: duplicate calendar event '{event.name}'")
            seen.add(key)
            events.append(event)
        if not any(event.time_utc > now for event in events):
            raise CalendarError("NO TRADE: no future events in provider calendar")
        return events

    def risk_window(self, now: datetime | None = None,
                    blackout_minutes: int = 45) -> str | None:
        now = now or datetime.now(timezone.utc)
        for event in self.load(now):
            if event.within_window(now, blackout_minutes):
                return f"NO TRADE: high-impact event window — {event.name}"
        return None


class MT5CalendarProvider:
    """MT5 built-in economic calendar (when the terminal exposes it).

    The official MetaTrader5 Python package exposes calendar functions only
    in some builds/terminals; this provider PROBES availability and fails
    closed with an explicit reason when they are absent — it never invents
    events and never relaxes the freshness requirement.
    """

    def __init__(self, max_age_hours: int = MAX_CALENDAR_AGE_HOURS):
        self.max_age_hours = max_age_hours

    def _fetch_events(self, now: datetime) -> list[CalendarEvent]:
        try:
            import MetaTrader5 as mt5            # unavailable on Linux CI
        except ImportError:
            raise CalendarError(
                "NO TRADE: MT5 calendar provider requires the MetaTrader5 "
                "package (Windows with a connected terminal)")
        # The application owns the MT5 session through MarketData. Never call
        # initialize()/shutdown() here: shutdown would disconnect the shared
        # terminal and break the quote/candle pipeline.
        terminal_info = getattr(mt5, "terminal_info", None)
        if terminal_info is None or terminal_info() is None:
            raise CalendarError("NO TRADE: MT5 terminal is not already connected")
        fetch = getattr(mt5, "economic_calendar_events", None)
        if fetch is None:
            raise CalendarError(
                "NO TRADE: this MetaTrader5 Python build exposes no economic "
                "calendar API; configure manual or json calendar provider")
        from_time = now - timedelta(hours=self.max_age_hours)
        rows = fetch(_from=from_time, _to=now + timedelta(days=7)) or []
        events = []
        for row in rows:
            name = str(getattr(row, "name", "") or "").strip()
            stamp = getattr(row, "time", None)
            if not name or stamp is None:
                continue
            moment = datetime.fromtimestamp(float(stamp), tz=timezone.utc)
            events.append(CalendarEvent(time_utc=moment, name=name,
                                        impact="high"))
        return events

    def load(self, now: datetime | None = None) -> list[CalendarEvent]:
        now = now or datetime.now(timezone.utc)
        events = self._fetch_events(now)
        if not events:
            raise CalendarError("NO TRADE: MT5 calendar returned no events")
        if not any(event.time_utc > now for event in events):
            raise CalendarError("NO TRADE: no future events in MT5 calendar")
        return events

    def risk_window(self, now: datetime | None = None,
                    blackout_minutes: int = 45) -> str | None:
        now = now or datetime.now(timezone.utc)
        for event in self.load(now):
            if event.within_window(now, blackout_minutes):
                return f"NO TRADE: high-impact event window — {event.name}"
        return None


def build_calendar(provider: str = "manual", **kwargs):
    """Provider factory. manual (events.txt, default) | json | mt5."""
    providers = {"manual": ManualFileCalendar,
                 "json": JsonFileCalendar,
                 "mt5": MT5CalendarProvider}
    if provider not in providers:
        raise CalendarError(f"NO TRADE: unknown calendar provider {provider!r}")
    return providers[provider](**kwargs) if kwargs else providers[provider]()
