"""Nine-state research lifecycle (§12.F).

Deterministic state machine. ARMED is a transient one-bar analytical state
and NEVER means an order was placed or approved. Continuation keys prevent
FVG reuse; one reversal per sweep; per-day and per-window signal budgets.
"""
from __future__ import annotations

from .models import LifecycleState, MgdConfig, PlanDraft, SetupKind


def continuation_key(engine: int, fvg_t0: int, direction: int) -> int:
    """Packs (fvg identity, engine, direction) into one comparable key."""
    return fvg_t0 * 10 + engine * 2 + (1 if direction == 1 else 0)


class StateMachine:
    def __init__(self, config: MgdConfig):
        self.cfg = config
        self.state = LifecycleState.IDLE
        self.plan: PlanDraft | None = None
        self.arm_bar: int = 0                     # M1 bar counter at arming
        self.bars_seen = 0
        self.traded_sweeps: set[int] = set()
        self.used_keys: list[int] = []
        self.day_key = ""
        self.day_count = 0
        self.window_counts: dict[str, int] = {}
        self.tp1_hit = False
        self.tp2_hit = False

    # ── budgets ───────────────────────────────────────────────────────
    def roll_day(self, day_key: str) -> None:
        if day_key != self.day_key:
            self.day_key = day_key
            self.day_count = 0
            self.window_counts = {}

    def budget_ok(self, window_label: str | None) -> bool:
        if self.day_count >= self.cfg.max_signals_per_ny_day:
            return False
        if window_label and self.window_counts.get(window_label, 0) >= \
                self.cfg.max_signals_per_window:
            return False
        return True

    def consume(self, window_label: str | None) -> None:
        self.day_count += 1
        if window_label:
            self.window_counts[window_label] = \
                self.window_counts.get(window_label, 0) + 1

    def mark_used(self, key: int) -> None:
        self.used_keys.append(key)
        while len(self.used_keys) > self.cfg.used_keys_cap:
            self.used_keys.pop(0)

    def is_used(self, key: int) -> bool:
        return key in self.used_keys

    # ── transitions ───────────────────────────────────────────────────
    def to_invalidated(self, reason: str) -> str:
        self.state = LifecycleState.INVALIDATED
        return reason

    def to_expired(self, reason: str) -> str:
        self.state = LifecycleState.EXPIRED
        return reason

    def to_closed(self) -> None:
        self.state = LifecycleState.CLOSED

    def lifecycle_active(self) -> bool:
        return self.state.value >= LifecycleState.ARMED.value \
            and self.state.value <= LifecycleState.RUNNING.value

    def display_state(self, in_scope: bool, progress: bool) -> None:
        """IDLE/SCANNING/BUILDING display states when no lifecycle runs."""
        if self.state.value <= LifecycleState.BUILDING.value:
            self.state = (LifecycleState.BUILDING if progress
                          else LifecycleState.SCANNING) if in_scope \
                else LifecycleState.IDLE
