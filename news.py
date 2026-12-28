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
