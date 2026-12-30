"""Silver Bullet MGD engine — faithful per-M1-bar pipeline (§12).

Research-only: consumes CONFIRMED bars (no repaint), reproduces the EA's
ProcessBar ordering (day roll → HOD/LOD snapshot → sweep → sessions/EQ →
HTF engines → FVG states → IFVG → checklists → state machine), and emits
structured MgdSignal objects. It has NO access to any order API; plan
levels are analytical metadata only. Higher-timeframe bars are confirmed
the moment an M1 bar opens at/after their close (strictly closed bars).
"""
from __future__ import annotations

from .fvg import FvgEngine, TF_SECONDS
from .ifvg import IfvgEngine
from .liquidity import LiquidityEngine
from .market_structure import StructureEngine
from .models import (LifecycleState, MgdConfig, MgdSignal, SetupKind,
                     SweepState)
from .sessions import in_window, ny_day_key
from .signals import evaluate_continuation, evaluate_reversal
from .state_machine import StateMachine, continuation_key

WARMUP_M1_BARS = 200                             # structure/FVG/displacement history


class SilverBulletMgdEngine:
    def __init__(self, config: MgdConfig | None = None,
                 tf_seconds: tuple[int, int, int] = TF_SECONDS):
        self.cfg = config or MgdConfig()
        self.tf_secs = tuple(tf_seconds)
        self.liquidity = LiquidityEngine(self.cfg)
        self.structure = [StructureEngine(n) for n in self.cfg.swing_lens]
        self.fvg = FvgEngine(self.cfg, self.tf_secs)
        self.ifvg = IfvgEngine(self.cfg, self.tf_secs)
        self.sm = StateMachine(self.cfg)
        self.sweep = SweepState()
        self._m1: list[tuple[int, float, float, float, float]] = []
        self._tf_confirmed = [0, 0, 0]           # last confirmed tf-bar open
        self._pending_tf: list[list[tuple]] = [[], [], []]
        self._armed = False

    # ── public API ────────────────────────────────────────────────────
    def load_tf_frames(self, frames: dict,
                       engine_map: dict[str, int] | None = None) -> None:
        """Queue higher-timeframe bars for confirmation-time feed.

        M1 bars are streamed via process_bar; higher-TF bars arrive from
        the frames dict and are only revealed to the engines once CLOSED
        (their close time is reached by the streaming M1 clock). engine_map
        overrides the default {"M5": 1, "M15": 2} for research adapters
        that remap engines onto other bar sizes.
        """
        mapping = engine_map or {"M5": 1, "M15": 2}
        for tf, engine in mapping.items():
            frame = frames.get(tf)
            if frame is None:
                continue
            self._pending_tf[engine] = [
                (int(r.time), float(r.open), float(r.high), float(r.low),
                 float(r.close)) for r in frame.itertuples()]

    def process_bar(self, t: int, o: float, h: float, l: float, c: float) -> MgdSignal:
        """Process ONE confirmed M1 bar; returns this bar's structured signal."""
        cfg = self.cfg
        self.sm.bars_seen += 1
        self._m1.append((t, o, h, l, c))

        # 1) New NY trading day: reset context, expire yesterday's pendings.
        day_key = ny_day_key(t)
        is_new_day = day_key != self.sm.day_key and self.sm.day_key != ""
        self.liquidity.on_new_day(t)
        self.sm.roll_day(day_key)
        notes: list[str] = []
        if is_new_day and self.sm.state in (LifecycleState.ARMED, LifecycleState.PENDING):
            notes.append(self.sm.to_expired("pending signal expired at the new NY day"))
        elif is_new_day and self.sm.state.value <= LifecycleState.BUILDING.value:
            self.sm.state = LifecycleState.IDLE

        # 2) HOD/LOD snapshot + session/EQ updates.
        self.liquidity.update(t, h, l, c, self._m1)

        # 3) Multi-source sweep detection on this closed bar.
        self.sweep, new_sweep, sweep_violated = self.liquidity.detect_sweep(
            t, h, l, c, self.sweep)
        if new_sweep:
            notes.append(f"liquidity sweep: {self.sweep.sources}")
            if self.sm.state in (LifecycleState.ARMED, LifecycleState.PENDING):
                notes.append(self.sm.to_invalidated("superseded by a new sweep"))
        if sweep_violated:
            notes.append("sweep violated (close beyond the extreme)")
            if self.sm.state in (LifecycleState.ARMED, LifecycleState.PENDING):
                notes.append(self.sm.to_invalidated("sweep violated before entry"))

        # 4) Confirm due HTF bars (an M1 bar at/after their close confirms).
        for engine in (0, 1, 2):
            if engine == 0:
                confirmed = [(t, o, h, l, c)]
            else:
                due = [b for b in self._pending_tf[engine]
                       if b[0] + self.tf_secs[engine] <= t]
                confirmed = due
            for (bt, bo, bh, bl, bc) in confirmed:
                broke = self.structure[engine].on_completed_bar(bt, bo, bh, bl, bc, t)
                self.fvg.on_completed_bar(engine, bt, bo, bh, bl, bc)
                st = self.structure[engine].state
                if broke and st.last_choch_t == t and st.last_choch_dir != 0:
                    self.ifvg.on_choch(engine, st.last_choch_dir, self.fvg.records, t)

        # 5) FVG state transitions + IFVG lifecycle on this M1 bar.
        self.fvg.update_states(self.tf_secs, t, h, l, c)
        self.ifvg.update(t, h, l, c)

        # 6) Checklists.
        day_start = self._day_start_utc(t)
        rev = evaluate_reversal(cfg, self.liquidity, self.structure, self.fvg,
                                self.ifvg, self.sweep, t, h, l, c)
        cont = evaluate_continuation(cfg, self.structure, self.fvg, self.sweep,
                                     t, h, l, c, day_start, self.sm.is_used)
        rev_sat, rev_missing, rev_draft, rev_reject = rev
        cont_sat, cont_missing, cont_draft, cont_reject, cont_key = cont

        # 7) State machine: ARMED is transient — advance last bar's arming.
        if self.sm.state is LifecycleState.ARMED:
            self.sm.state = LifecycleState.PENDING
        self._advance_pending(t, h, l, c, notes)

        signal = MgdSignal(state=self.sm.state, bar_time=t, notes=notes)
        window = in_window(t, cfg.windows)
        can_arm = (self.sm.bars_seen >= WARMUP_M1_BARS
                   and not self.sm.lifecycle_active())
        rev_arm = (rev_draft is not None and can_arm and rev_sat.get("c2_sweep")
                   and self.sweep.t0 not in self.sm.traded_sweeps
                   and self.sm.budget_ok(window))
        cont_arm = (cont_draft is not None and can_arm and not self.sweep.active
                    and cont_key != 0 and not self.sm.is_used(cont_key)
                    and self.sm.budget_ok(window))
        armed_now = None
        if rev_arm:
            armed_now = rev_draft
            self.sm.traded_sweeps.add(self.sweep.t0)
        elif cont_arm:
            armed_now = cont_draft
            self.sm.mark_used(cont_key)
        if armed_now is not None:
            self.sm.plan = armed_now
            self.sm.state = LifecycleState.ARMED
            self.sm.arm_bar = self.sm.bars_seen
            self.sm.tp1_hit = False
            self.sm.tp2_hit = False
            self.sm.consume(window)
            signal.kind = armed_now.kind
            signal.direction = armed_now.direction
            signal.plan = armed_now
            signal.satisfied = rev_sat if rev_arm else cont_sat
            notes.append(f"ARMED ({armed_now.kind.name}) — analytical only, "
                         "no order exists")
        elif self.sm.state is LifecycleState.PENDING and self.sm.plan is not None:
            signal.kind = self.sm.plan.kind
            signal.direction = self.sm.plan.direction
            signal.plan = self.sm.plan
        else:
            signal.satisfied = rev_sat if self.sweep.active else cont_sat
            signal.missing = rev_missing if self.sweep.active else cont_missing
            if rev_reject:
                notes.append(f"plan rejected: {rev_reject}")
            if cont_reject:
                notes.append(f"plan rejected: {cont_reject}")

        # 8) RUNNING lifecycle management on this closed bar.
        self.advance_running(t, h, l, c, notes)
        signal.state = self.sm.state

        # 9) Display states when no lifecycle is active; terminal states are
        # reported on this bar's signal, then reset for the next bar.
        if not self.sm.lifecycle_active():
            progress = self.sweep.active or bool(rev_sat.get("c3_entry_fvg")) \
                or bool(cont_sat.get("c3_fvg_pullback"))
            in_scope = window is not None or not cfg.require_window_for_continuation
            self.sm.display_state(in_scope, progress)
            if self.sm.state.value >= LifecycleState.CLOSED.value:
                self.sm.state = LifecycleState.IDLE
                self.sm.plan = None
        return signal

    def _day_start_utc(self, now_utc: int) -> int:
        """UTC instant of the current NY day's 00:00 (approximation via key)."""
        from datetime import datetime, timezone
        local = ny_day_key(now_utc)
        year, month, day = (int(x) for x in local.split("-"))
        from timezones import NEW_YORK, UTC
        start = datetime(year, month, day, tzinfo=NEW_YORK).astimezone(UTC)
        return int(start.timestamp())

    def _advance_pending(self, t: int, h: float, l: float, c: float,
                         notes: list[str]) -> None:
        """PENDING lifecycle: expiry, invalidation, analytical fill/close."""
        if self.sm.state is not LifecycleState.PENDING or self.sm.plan is None:
            return
        plan = self.sm.plan
        if self.sm.bars_seen - self.sm.arm_bar > self.cfg.signal_valid_m1_bars:
            notes.append(self.sm.to_expired("signal expired without touching entry"))
            return
        # Entry-zone violation closes the pending setup.
        if plan.direction == 1 and c < plan.zone_bottom:
            notes.append(self.sm.to_invalidated("entry zone violated downward"))
            return
        if plan.direction == -1 and c > plan.zone_top:
            notes.append(self.sm.to_invalidated("entry zone violated upward"))
            return
        # Continuation: an HTF trend flip kills the setup.
        if plan.kind is SetupKind.CONTINUATION:
            if self.structure[plan.engine].state.trend != plan.direction:
                notes.append(self.sm.to_invalidated("HTF trend flipped"))
                return
        # Analytical limit fill: price touches the planned entry.
        touched = l <= plan.entry if plan.direction == 1 else h >= plan.entry
        if touched:
            self.sm.state = LifecycleState.RUNNING
            notes.append("RUNNING (analytical fill at the planned entry)")
            return

    def advance_running(self, t: int, h: float, l: float, c: float,
                        notes: list[str]) -> None:
        """RUNNING lifecycle: TP1/TP2 flags, close on SL or TP3 (analytical)."""
        if self.sm.state is not LifecycleState.RUNNING or self.sm.plan is None:
            return
        plan = self.sm.plan
        if plan.direction == 1:
            if l <= plan.stop_loss:
                notes.append("CLOSED (SL)")
                self.sm.to_closed()
                return
            if not self.sm.tp1_hit and h >= plan.tp1:
                self.sm.tp1_hit = True; notes.append("TP1 reached")
            if not self.sm.tp2_hit and h >= plan.tp2:
                self.sm.tp2_hit = True; notes.append("TP2 reached")
            if h >= plan.tp3:
                notes.append("CLOSED (TP3)"); self.sm.to_closed(); return
        else:
            if h >= plan.stop_loss:
                notes.append("CLOSED (SL)"); self.sm.to_closed(); return
            if not self.sm.tp1_hit and l <= plan.tp1:
                self.sm.tp1_hit = True; notes.append("TP1 reached")
            if not self.sm.tp2_hit and l <= plan.tp2:
                self.sm.tp2_hit = True; notes.append("TP2 reached")
            if l <= plan.tp3:
                notes.append("CLOSED (TP3)"); self.sm.to_closed(); return

    # ── batch/research adapters ───────────────────────────────────────
    def run_history(self, m1_frame, *, emit_all: bool = False) -> list[MgdSignal]:
        """Stream the full M1 history; returns armed signals (or all bars)."""
        out: list[MgdSignal] = []
        for row in m1_frame.itertuples():
            sig = self.process_bar(int(row.time), float(row.open), float(row.high),
                                   float(row.low), float(row.close))
            if emit_all or sig.plan is not None:
                out.append(sig)
        return out

    def evaluate(self, ctx, frames: dict) -> MgdSignal:
        """Strategy-framework adapter: state after streaming full history."""
        self.load_tf_frames(frames)
        signals = self.run_history(frames["M1"])
        latest = signals[-1] if signals else MgdSignal(
            state=self.sm.state, bar_time=int(frames["M1"].time.iloc[-1]))
        latest.notes = list(latest.notes) + [
            f"current state: {self.sm.state.name}",
            f"armed today: {self.sm.day_count}/{self.cfg.max_signals_per_ny_day}",
        ]
        return latest
