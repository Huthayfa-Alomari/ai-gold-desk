"""Research adapters: MGD engine into the existing research pipelines (§12.J).

- ``SilverBulletMgdAdapter`` conforms to the rules/engine backtest protocol
  ``strategy(entry_window, higher_window, offset) -> Signal | None`` so the
  EXISTING run/run_managed/walk-forward/Time-Machine machinery replays it
  with identical data and cost assumptions. A ``kinds`` filter registers
  reversal-only / continuation-only / combined variants — their statistics
  are reported separately, never merged.
- ``evaluate_frames`` produces the structured committee-evidence payload
  (§12.I): the engine's current state, latest armed plan, satisfied and
  missing conditions. The committee may reject it; it can never force a
  trade.

The adapter is research-only: it constructs plain ``Signal`` value objects
and evidence dicts — no order API of any kind.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import SilverBulletMgdEngine, MgdConfig, SetupKind
from .models import MgdSignal

DEFAULT_WARMUP = 260          # bars before the first decision (structure+FVG history)


@dataclass(frozen=True)
class _RulesSignal:
    """Minimal rules-engine protocol: side/stop/target/limit."""
    side: str
    stop: float
    target: float
    limit: float | None = None


class SilverBulletMgdAdapter:
    """Stateful backtest adapter (engine protocol compatible).

    The engine is fed INCREMENTALLY: each call processes only bars newer
    than the last seen, so per-bar evaluation stays O(new bars). The
    backtest window always contains the recent history, so positions that
    resolve within one window are replayed without gaps.
    """

    def __init__(self, config: MgdConfig | None = None,
                 kinds: tuple[str, ...] | None = None,
                 entry_secs: int = 900, higher_secs: int = 14400,
                 warmup: int = DEFAULT_WARMUP):
        self.config = config or MgdConfig(require_ifvg_reclaim=False,
                                          min_sl_distance=0.0)
        self.kinds = tuple(SetupKind[k] for k in kinds) if kinds else None
        self.entry_secs = entry_secs
        self.higher_secs = higher_secs
        self.warmup = warmup
        self.engine = SilverBulletMgdEngine(
            self.config, tf_seconds=(entry_secs, higher_secs, higher_secs))
        self._last_entry_t = 0
        self._last_higher_t = 0
        self._emitted: set[tuple[int, int]] = set()
        self._armed: list[MgdSignal] = []

    def _kind_ok(self, kind: SetupKind) -> bool:
        return self.kinds is None or kind in self.kinds

    def _feed(self, df: pd.DataFrame, higher: pd.DataFrame) -> None:
        for row in df.itertuples():
            if int(row.time) <= self._last_entry_t:
                continue
            sig = self.engine.process_bar(int(row.time), float(row.open),
                                          float(row.high), float(row.low),
                                          float(row.close))
            if sig.plan is not None:
                self._armed.append(sig)
            self._last_entry_t = int(row.time)
        for row in higher.itertuples():
            if int(row.time) <= self._last_higher_t:
                continue
            self.engine._pending_tf[1].append(
                (int(row.time), float(row.open), float(row.high),
                 float(row.low), float(row.close)))
            self._last_higher_t = int(row.time)

    def __call__(self, df: pd.DataFrame, higher: pd.DataFrame, offset: float = 0):
        """Backtest protocol call. Frames carry canonical-UTC stamps
        (Phase 1), so the server offset is intentionally ignored."""
        if len(df) < 3:
            return None
        self._feed(df, higher)
        # Emit the first un-emitted armed plan of a requested kind.
        for index, sig in enumerate(self._armed):
            if sig.plan is None or not self._kind_ok(sig.plan.kind):
                continue
            identity = (sig.plan.key, sig.bar_time)
            if identity in self._emitted:
                continue
            self._emitted.add(identity)
            plan = sig.plan
            return _RulesSignal(
                side="BUY" if plan.direction == 1 else "SELL",
                stop=plan.stop_loss, target=plan.tp1, limit=plan.entry)
        return None


def evaluate_frames(frames: dict, config: MgdConfig | None = None) -> dict | None:
    """Committee-evidence payload (§12.I): replay the available frames and
    report the engine's current analytical state. Rebuilding from full
    history each cycle is deterministic and auditable; the payload is
    evidence only — the committee can always reject it."""
    m1 = frames.get("M1") if frames else None
    if m1 is None or len(m1) < 50:
        return None
    engine = SilverBulletMgdEngine(config or MgdConfig(require_ifvg_reclaim=False,
                                                        min_sl_distance=0.0))
    engine.load_tf_frames(frames)
    last: MgdSignal | None = None
    armed_today = 0
    current_day = ""
    from .sessions import ny_day_key
    for row in m1.itertuples():
        last = engine.process_bar(int(row.time), float(row.open), float(row.high),
                                  float(row.low), float(row.close))
        day = ny_day_key(int(row.time))
        if day != current_day:
            current_day = day
    payload = last.to_dict() if last else None
    if payload is None:
        return None
    payload["note"] = ("Silver Bullet MGD research evidence: analytical setup "
                       "state only. It cannot authorize a trade; weigh it with "
                       "the rest of the evidence.")
    return payload


# §12.J experiments: reversal-only, continuation-only and combined —
# registered into rules.STRATEGIES so the standard runner reports each
# separately under identical data, costs and outcome definitions.
def build_backtest_strategies():
    return {
        "silver_bullet_mgd": SilverBulletMgdAdapter(),
        "silver_bullet_mgd_reversal": SilverBulletMgdAdapter(
            kinds=("REVERSAL",)),
        "silver_bullet_mgd_continuation": SilverBulletMgdAdapter(
            kinds=("CONTINUATION",)),
    }
