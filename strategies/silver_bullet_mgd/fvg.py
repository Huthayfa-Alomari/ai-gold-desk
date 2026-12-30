"""Displacement Fair Value Gaps (§12.C) + IFVG zones (ifvg semantics).

FVG from three COMPLETED bars of one timeframe: bull gap when the newest
low is above the oldest high; bear gap when the newest high is below the
oldest low. Displacement qualification compares the MIDDLE candle body to
the average body of the 20 completed bars immediately BEFORE it — the
displacement candle itself is never part of its own average (EA rule).
"""
from __future__ import annotations

from .models import FvgRecord, FvgState, MgdConfig

TF_SECONDS = (60, 300, 900)                      # engines 0/1/2 = M1/M5/M15


class FvgEngine:
    """Per-timeframe FVG detection, state tracking and invalidation.

    tf_seconds: seconds per bar of engines 0/1/2 (default M1/M5/M15).
    Research adapters may remap engines onto other bar sizes (e.g. an
    M15/H4 backtest) — the RULES are timeframe-agnostic, only the timing
    and aging arithmetic uses these values.
    """

    def __init__(self, config: MgdConfig,
                 tf_seconds: tuple[int, int, int] = TF_SECONDS):
        self.cfg = config
        self.tf_seconds = tuple(tf_seconds)
        self.records: list[FvgRecord] = []
        self._bars: list[list[tuple[int, float, float, float, float]]] = [[], [], []]

    def on_completed_bar(self, engine: int, t: int, o: float, h: float,
                         l: float, c: float) -> FvgRecord | None:
        """Process one confirmed TF bar; returns a newly created FVG."""
        bars = self._bars[engine]
        bars.append((t, o, h, l, c))
        created = self._detect(engine)
        self._enforce_cap(engine)
        return created

    def _detect(self, engine: int) -> FvgRecord | None:
        bars = self._bars[engine]
        if len(bars) < 3:
            return None
        (t3, _, h3, l3, _), (t2, o2, _, _, c2), (t1, _, h1, l1, _) = bars[-3:]
        # Displacement: middle body vs the 20 completed bars up to and
        # including the pattern's OLDEST candle — the displacement candle
        # (middle) and the newest are excluded (EA DispAvg base+3..base+22).
        displacement = False
        if len(bars) >= 22:
            prior = bars[-22:-2]
            avg = sum(abs(b[4] - b[1]) for b in prior) / len(prior)
            body = abs(c2 - o2)
            displacement = body >= self.cfg.displacement_mult * avg
        if self.cfg.require_displacement and not displacement:
            return None
        # t0 = open time of the OLDEST candle of the pattern (EA: qT[s2]).
        if l1 > h3:                               # bull gap
            record = FvgRecord(engine, 1, top=l1, bottom=h3, t0=t3,
                               displacement=displacement)
            self.records.append(record)
            return record
        if h1 < l3:                               # bear gap
            record = FvgRecord(engine, -1, top=l3, bottom=h1, t0=t3,
                               displacement=displacement)
            self.records.append(record)
            return record
        return None

    def _enforce_cap(self, engine: int) -> None:
        idx = [i for i, r in enumerate(self.records) if r.engine == engine]
        while len(idx) > self.cfg.fvg_per_tf_cap:
            self.records.pop(idx[0])
            idx = idx[1:]

    def update_states(self, engine_secs: tuple[int, int, int], now_utc: int,
                      high: float, low: float, close: float) -> list[FvgRecord]:
        """Per-confirmed-M1-bar state transitions; returns newly FILLED gaps."""
        filled: list[FvgRecord] = []
        for record in self.records:
            if record.state in (FvgState.FF, FvgState.INV):
                continue                          # terminal states
            age_limit = record.t0 + self.cfg.fvg_max_age_bars * engine_secs[record.engine]
            if age_limit < now_utc:
                record.state = FvgState.INV
                continue
            top, bottom = record.top, record.bottom
            closed_inv = (close < bottom) if record.direction == 1 else (close > top)
            wick_filled = (low < bottom) if record.direction == 1 else (high > top)
            if closed_inv:
                record.state = FvgState.INV
            elif wick_filled:
                record.state = FvgState.FF
                filled.append(record)
            else:
                mid = (top + bottom) / 2.0
                touched = (low <= top) if record.direction == 1 else (high >= bottom)
                past_mid = (low <= mid) if record.direction == 1 else (high >= mid)
                if past_mid and record.state.value < FvgState.PF.value:
                    record.state = FvgState.PF
                elif touched and record.state.value < FvgState.TOU.value:
                    record.state = FvgState.TOU
        return filled

    def newest_valid(self, direction: int, *, engine: int | None = None,
                     max_state: FvgState = FvgState.PF,
                     not_before: int = 0, min_tf_secs: int = 0,
                     require_displacement: bool = False) -> FvgRecord | None:
        """Newest matching FVG usable as an entry zone.

        not_before/min_tf_secs encode the EA timing rule: the gap must
        complete at/after the sweep (t0 + own TF >= sweep t0; M1 uses 60s).
        """
        for record in reversed(self.records):
            if record.direction != direction:
                continue
            if engine is not None and record.engine != engine:
                continue
            if record.state.value > max_state.value:
                continue
            if record.t0 + max(min_tf_secs, self.tf_seconds[record.engine]) < not_before:
                continue
            if require_displacement and not record.displacement:
                continue
            return record
        return None
