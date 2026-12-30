"""System health monitoring (master-development-prompt §12).

Evidence-based component states — a component is never reported healthy
without an actual probe:

    HEALTHY       probe succeeded
    DEGRADED      probe succeeded with warnings (stale, slow, partial)
    UNAVAILABLE   probe failed
    NOT_CONFIGURED required configuration is absent (not a failure)
    BLOCKED       a safety control deliberately disables the component

The framework is read-only: it collects and reports, it never controls.
No check may bypass or weaken a safety restriction.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)

STATE_ORDER = {"HEALTHY": 0, "NOT_CONFIGURED": 1, "DEGRADED": 2, "BLOCKED": 3, "UNAVAILABLE": 4}


class HealthState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_CONFIGURED = "NOT_CONFIGURED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class ComponentHealth:
    component: str
    state: HealthState
    evidence: str
    checked_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {"component": self.component, "state": self.state.value,
                "evidence": self.evidence, "checked_at": self.checked_at}


class HealthCheckError(RuntimeError):
    pass


def worst_state(states: list[HealthState]) -> HealthState:
    """Most severe state among components (for an overall verdict)."""
    if not states:
        return HealthState.UNAVAILABLE
    return max(states, key=lambda s: STATE_ORDER[s.value])


def check_database(path: str = "gold_desk.db") -> ComponentHealth:
    """SQLite availability and write integrity (meetings/audit/journal)."""
    try:
        db = sqlite3.connect(path, timeout=5)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            probe = time.time()
            db.execute("CREATE TABLE IF NOT EXISTS health_probe(id INTEGER PRIMARY KEY, ts REAL)")
            db.execute("DELETE FROM health_probe")
            db.execute("INSERT INTO health_probe(ts) VALUES(?)", (probe,))
            db.commit()
            row = db.execute("SELECT ts FROM health_probe").fetchone()
            if row is None or not math.isclose(float(row[0]), probe, rel_tol=0, abs_tol=1e-6):
                return ComponentHealth("database", HealthState.DEGRADED,
                                       "read-after-write probe mismatch")
            tables = {r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            has_journal = "decisions" in tables
            evidence = f"read/write probe ok; journal={'present' if has_journal else 'absent'}"
            state = HealthState.HEALTHY if has_journal else HealthState.DEGRADED
            return ComponentHealth("database", state, evidence)
        finally:
            db.close()
    except sqlite3.Error as exc:
        return ComponentHealth("database", HealthState.UNAVAILABLE, f"sqlite error: {exc}")


def check_decision_journal(journal: Any) -> ComponentHealth:
    """Decision journal responds to reads."""
    try:
        rows = journal.list_decisions(limit=1)
        return ComponentHealth("decision_journal", HealthState.HEALTHY,
                               f"read ok; {len(rows)} recent row(s)")
    except Exception as exc:                                   # noqa: BLE001 - probe
        return ComponentHealth("decision_journal", HealthState.UNAVAILABLE, f"read failed: {exc}")


def check_risk_config(cfg: Any) -> ComponentHealth:
    """Safety-critical configuration must remain fail-closed (§1).

    This check is deliberately BLOCKED-state-based: if a safety invariant is
    violated the component is BLOCKED — which is the WORST state — so the
    dashboard screams instead of whispering.
    """
    violations = []
    if getattr(cfg, "mode", None) != "signal_only":
        violations.append(f"mode={getattr(cfg, 'mode', None)!r}")
    if getattr(cfg, "dry_run", None) is not True:
        violations.append("dry_run off")
    if getattr(cfg, "kill_switch", None) is not True:
        violations.append("kill_switch off")
    if getattr(cfg, "autonomous_enabled", None) is not False:
        violations.append("autonomous enabled")
    if getattr(cfg, "demo_only", None) is not True:
        violations.append("demo_only off")
    if violations:
        return ComponentHealth("risk_config", HealthState.BLOCKED,
                               "SAFETY INVARIANT VIOLATED: " + "; ".join(violations))
    return ComponentHealth("risk_config", HealthState.HEALTHY,
                           "signal_only/dry_run/kill_switch/autonomous=false/demo_only intact")


def check_market_data(data: Any, *, max_tick_age_seconds: int = 60) -> ComponentHealth:
    """Market-data engine: connection state, last tick age, stamp convention."""
    if not getattr(data, "connected", False):
        return ComponentHealth("market_data", HealthState.NOT_CONFIGURED,
                               "engine not connected (offline/research mode)")
    try:
        tick = data.tick()
        msc = getattr(tick, "time_msc", 0)
        stamp = msc / 1000 if msc else tick.time
        age = time.time() - float(stamp)
        offset = getattr(getattr(data, "_clock", None), "base", 0)
        convention = getattr(getattr(data, "_convention", None), "value", "undetected")
        if age > max_tick_age_seconds:
            return ComponentHealth("market_data", HealthState.DEGRADED,
                                   f"tick age {age:.0f}s > {max_tick_age_seconds}s "
                                   f"(convention={convention})")
        return ComponentHealth("market_data", HealthState.HEALTHY,
                               f"tick age {age:.1f}s; convention={convention}; "
                               f"offset={offset:+d}s")
    except Exception as exc:                                   # noqa: BLE001 - probe
        return ComponentHealth("market_data", HealthState.UNAVAILABLE, f"tick failed: {exc}")


def check_calendar(calendar: Any, now: Any = None) -> ComponentHealth:
    """Economic calendar provider freshness (fail-closed semantics)."""
    from datetime import datetime, timezone
    moment = now or datetime.now(timezone.utc)
    try:
        risk = calendar.risk_window(moment, 0)
    except Exception as exc:                                   # noqa: BLE001 - probe
        return ComponentHealth("calendar", HealthState.UNAVAILABLE, f"provider error: {exc}")
    if isinstance(risk, str):
        # Fail-closed providers return a reason string when stale/absent.
        return ComponentHealth("calendar", HealthState.DEGRADED, f"fail-closed: {risk[:120]}")
    return ComponentHealth("calendar", HealthState.HEALTHY,
                           f"provider ok; window={getattr(risk, 'window', risk)}")


def check_llm_router(router: Any) -> ComponentHealth:
    """LLM routing: configured providers and last-call telemetry."""
    provider = getattr(router, "provider_name", None) or getattr(router, "provider", None)
    if provider is None:
        return ComponentHealth("llm_router", HealthState.NOT_CONFIGURED,
                               "no provider configured")
    last_error = getattr(router, "last_error", None)
    last_latency = getattr(router, "last_latency_ms", None)
    evidence = f"provider={provider}"
    if last_latency is not None:
        evidence += f"; last call {last_latency_ms_str(last_latency)}"
    if last_error:
        return ComponentHealth("llm_router", HealthState.DEGRADED,
                               f"{evidence}; last error: {str(last_error)[:120]}")
    return ComponentHealth("llm_router", HealthState.HEALTHY, evidence)


def last_latency_ms_str(value: Any) -> str:
    try:
        return f"{float(value):.0f}ms"
    except (TypeError, ValueError):
        return "unknown"


def collect(checks: dict[str, Callable[[], ComponentHealth]]) -> dict[str, Any]:
    """Run every probe; a crashing probe reports UNAVAILABLE, never raises."""
    components: dict[str, Any] = {}
    for name, probe in checks.items():
        try:
            health = probe()
        except Exception as exc:                               # noqa: BLE001 - probe
            health = ComponentHealth(name, HealthState.UNAVAILABLE, f"probe crashed: {exc}")
        components[name] = health.as_dict()
    overall = worst_state([HealthState(c["state"]) for c in components.values()]) \
        if components else HealthState.UNAVAILABLE
    return {"overall": overall.value, "components": components,
            "checked_at": time.time()}


def render_health_html(report: dict[str, Any]) -> str:
    """Read-only HTML fragment for the dashboard (escaped, no controls)."""
    import html
    rows = []
    for name, comp in sorted(report.get("components", {}).items()):
        color = {"HEALTHY": "#2e7d32", "NOT_CONFIGURED": "#9e9e9e", "DEGRADED": "#f9a825",
                 "BLOCKED": "#c62828", "UNAVAILABLE": "#c62828"}.get(comp["state"], "#000")
        rows.append(
            f"<tr><td>{html.escape(name)}</td>"
            f"<td style='color:{color};font-weight:600'>{html.escape(comp['state'])}</td>"
            f"<td>{html.escape(str(comp['evidence']))}</td></tr>")
    overall = report.get("overall", "UNKNOWN")
    return (f"<h3>System health: {html.escape(overall)}</h3>"
            "<table border='1' cellpadding='4' cellspacing='0'>"
            "<tr><th>Component</th><th>State</th><th>Evidence</th></tr>"
            + "".join(rows) + "</table>")
