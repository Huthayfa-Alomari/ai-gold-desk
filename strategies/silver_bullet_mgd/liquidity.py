"""Multi-source liquidity engine (§12.C: liquidity detection).

Sweep = a breach of a level KNOWN BEFORE the bar, with the close back
inside the range (rejection, not acceptance). Every source is independent
and recorded. Acceptance beyond the level extinguishes it (EQ) or violates
the active sweep context.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import MgdConfig, SweepState
from .sessions import in_session, ny_day_key


@dataclass
class _Range:
    high: float = 0.0
    low: float = 0.0

    @property
    def ready(self) -> bool:
        return self.high > 0.0 and self.low > 0.0


@dataclass
class DayContext:
    """Per-NY-day accumulators (reset once per new trading day)."""
    day_key: str = ""
    hod: float = 0.0
    lod: float = 0.0
    hod_prev: float = 0.0                       # prior-bar snapshot (sweep level)
    lod_prev: float = 0.0
    pdh: float = 0.0
    pdl: float = 0.0
    asia: _Range = field(default_factory=_Range)
    asia_done: bool = False
    asia_was: bool = False
    london: _Range = field(default_factory=_Range)
    london_done: bool = False
    london_was: bool = False
    eqh_ref: float = 0.0
    eqh_level: float = 0.0
    eql_ref: float = 0.0
    eql_level: float = 0.0


class LiquidityEngine:
    """Accumulates daily levels and detects multi-source sweeps per M1 bar."""

    def __init__(self, config: MgdConfig):
        self.cfg = config
        self.day = DayContext()
        self._prior_days: dict[str, _Range] = {}     # ny_day_key -> H/L
        self._m1_history: list[tuple[int, float, float, float, float]] = []

    # ── day roll ──────────────────────────────────────────────────────
    def on_new_day(self, bar_utc: int) -> None:
        """Reset daily context; derive PDH/PDL from the previous NY day."""
        key = ny_day_key(bar_utc)
        if key == self.day.day_key:
            return
        if self.day.day_key and self.day.hod:
            self._prior_days[self.day.day_key] = _Range(self.day.hod, self.day.lod)
        self.day = DayContext(day_key=key)
        prev = None
        for lookback in range(1, 8):             # weekends skip naturally
            candidate = self._shift_key(key, -lookback)
            if candidate in self._prior_days:
                prev = self._prior_days[candidate]
                break
        self.day.pdh = prev.high if prev else 0.0
        self.day.pdl = prev.low if prev else 0.0

    @staticmethod
    def _shift_key(key: str, days: int) -> str:
        from datetime import date, timedelta
        return (date.fromisoformat(key) + timedelta(days=days)).isoformat()

    # ── per-bar updates ───────────────────────────────────────────────
    def update(self, bar_utc: int, high: float, low: float, close: float,
               m1_bars: list[tuple[int, float, float, float, float]]) -> SweepState | None:
        """HOD/LOD snapshot+update, session ranges, EQ pivots, then sweep.

        m1_bars: the most recent CONFIRMED M1 bars (oldest first), used for
        EQ pivot confirmation. Returns a NEW sweep context when one begins.
        """
        cfg = self.cfg
        day = self.day
        # 1) HOD/LOD: snapshot the previous values, then update.
        day.hod_prev, day.lod_prev = day.hod, day.lod
        day.hod = high if day.hod == 0.0 else max(day.hod, high)
        day.lod = low if day.lod == 0.0 else min(day.lod, low)
        # 2) Session ranges (membership by bar time, EA semantics).
        for name, rng, in_sess in (
                ("asia", day.asia, in_session(bar_utc, cfg.asia_session)),
                ("london", day.london, in_session(bar_utc, cfg.london_session))):
            if in_sess:
                if name == "asia":
                    day.asia_was = True
                else:
                    day.london_was = True
                rng.high = high if rng.high == 0.0 else max(rng.high, high)
                rng.low = low if rng.low == 0.0 else min(rng.low, low)
            elif (day.asia_was if name == "asia" else day.london_was):
                if name == "asia":
                    day.asia_done, day.asia_was = True, False
                else:
                    day.london_done, day.london_was = True, False
        # 3) Equal highs/lows (optional).
        if cfg.use_eq:
            self._update_eq(m1_bars, close)
        return None

    def _update_eq(self, m1_bars: list[tuple[int, float, float, float, float]],
                   close: float) -> None:
        cfg = self.cfg
        need = 2 * cfg.eq_pivot_len + 1
        if len(m1_bars) < need:
            return
        window = m1_bars[-need:]
        c = cfg.eq_pivot_len
        candidate = window[c]
        is_ph = all(window[j][2] < candidate[2] for j in range(need) if j != c)
        is_pl = all(window[j][3] > candidate[3] for j in range(need) if j != c)
        tol = close * 0.0005
        if is_ph:
            if self.day.eqh_ref > 0 and abs(candidate[2] - self.day.eqh_ref) <= tol:
                self.day.eqh_level = max(candidate[2], self.day.eqh_ref)
            self.day.eqh_ref = candidate[2]
        if is_pl:
            if self.day.eql_ref > 0 and abs(candidate[3] - self.day.eql_ref) <= tol:
                self.day.eql_level = min(candidate[3], self.day.eql_ref)
            self.day.eql_ref = candidate[3]
        # Acceptance beyond an EQ level extinguishes it.
        if self.day.eqh_level > 0 and close > self.day.eqh_level:
            self.day.eqh_level = 0.0
        if self.day.eql_level > 0 and close < self.day.eql_level:
            self.day.eql_level = 0.0

    # ── sweep detection ───────────────────────────────────────────────
    def detect_sweep(self, bar_utc: int, high: float, low: float, close: float,
                     current: SweepState) -> tuple[SweepState, bool, bool]:
        """Evaluate one confirmed M1 bar against all known-before levels.

        Returns (updated sweep context, new_sweep_started, sweep_violated).
        Levels use the PRIOR snapshot (hod_prev/lod_prev) so a level must
        have existed before the bar — no self-sweeping.
        """
        cfg, day = self.cfg, self.day
        cb = cfg.require_close_back

        up_sources: list[str] = []               # highs swept -> SHORT context
        if cfg.use_hod and day.hod_prev > 0 and high > day.hod_prev:
            if not cb or close < day.hod_prev:
                up_sources.append("HOD")
        if cfg.use_pd and day.pdh > 0 and high > day.pdh:
            if not cb or close < day.pdh:
                up_sources.append("PDH")
        if cfg.use_asia and day.asia_done and day.asia.high > 0 and high > day.asia.high:
            if not cb or close < day.asia.high:
                up_sources.append("ASIA-H")
        if cfg.use_london and day.london_done and day.london.high > 0 and high > day.london.high:
            if not cb or close < day.london.high:
                up_sources.append("LON-H")
        if cfg.use_eq and day.eqh_level > 0 and high > day.eqh_level:
            if not cb or close < day.eqh_level:
                up_sources.append("EQH")

        dn_sources: list[str] = []               # lows swept -> LONG context
        if cfg.use_hod and day.lod_prev > 0 and low < day.lod_prev:
            if not cb or close > day.lod_prev:
                dn_sources.append("LOD")
        if cfg.use_pd and day.pdl > 0 and low < day.pdl:
            if not cb or close > day.pdl:
                dn_sources.append("PDL")
        if cfg.use_asia and day.asia_done and day.asia.low > 0 and low < day.asia.low:
            if not cb or close > day.asia.low:
                dn_sources.append("ASIA-L")
        if cfg.use_london and day.london_done and day.london.low > 0 and low < day.london.low:
            if not cb or close > day.london.low:
                dn_sources.append("LON-L")
        if cfg.use_eq and day.eql_level > 0 and low < day.eql_level:
            if not cb or close > day.eql_level:
                dn_sources.append("EQL")

        state = SweepState(current.direction, current.extreme, current.t0, current.sources)
        new_sweep = False
        if up_sources:
            if state.direction != -1:
                state = SweepState(-1, high, bar_utc, "+".join(up_sources))
                new_sweep = True
            else:                                 # same direction: extend extreme
                state.extreme = max(state.extreme, high)
                for src in up_sources:
                    if src not in state.sources:
                        state.sources += f"+{src}"
        elif dn_sources:
            if state.direction != 1:
                state = SweepState(1, low, bar_utc, "+".join(dn_sources))
                new_sweep = True
            else:
                state.extreme = low if state.extreme == 0.0 else min(state.extreme, low)
                for src in dn_sources:
                    if src not in state.sources:
                        state.sources += f"+{src}"

        # Violation: acceptance beyond the sweep extreme kills the context.
        violated = False
        if state.direction == -1 and state.extreme > 0 and close > state.extreme:
            violated = True
        elif state.direction == 1 and state.extreme > 0 and close < state.extreme:
            violated = True
        if violated:
            state = SweepState(0, 0.0, 0, "")
        return state, new_sweep, violated
