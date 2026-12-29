"""BOS/CHoCH market-structure engine per timeframe (§12.C).

Confirmed pivots carry a TIME WATERMARK: only newer pivots are accepted
and a consumed pivot can never be revived. Structure breaks confirm on a
closed bar beyond the pivot (CHoCH when the trend flips).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StructureState:
    """Per-engine structure (mirrors the EA's parallel arrays)."""
    swing_high: float = 0.0
    swing_high_t: int = 0                        # pivot time watermark
    swing_low: float = 0.0
    swing_low_t: int = 0
    trend: int = 0                               # +1 bull / -1 bear
    last_break_dir: int = 0
    last_break_t: int = 0                        # confirmation time
    last_choch_dir: int = 0
    last_choch_t: int = 0


class StructureEngine:
    """Feed it completed bars of one timeframe (oldest first)."""

    def __init__(self, swing_len: int):
        self.len = max(1, int(swing_len))
        self.state = StructureState()
        self._bars: list[tuple[int, float, float, float, float]] = []

    def on_completed_bar(self, t: int, o: float, h: float, l: float, c: float,
                         now_utc: int) -> bool:
        """Process one confirmed bar; returns True when a break was confirmed.

        Pivot confirmation is checked BEFORE the break so a fresh pivot and
        its break can occur on the same bar (EA ordering).
        """
        self._bars.append((t, o, h, l, c))
        self._confirm_pivot()
        return self._confirm_break(c, now_utc)

    def _confirm_pivot(self) -> None:
        need = 2 * self.len + 1
        if len(self._bars) < need:
            return
        window = self._bars[-need:]
        c = self.len
        t, _, ph, pl, _ = window[c]
        is_ph = all(window[j][2] < ph for j in range(need) if j != c)
        is_pl = all(window[j][3] > pl for j in range(need) if j != c)
        # Only NEWER pivots accepted; a consumed pivot is never revived.
        if is_ph and t > self.state.swing_high_t:
            self.state.swing_high, self.state.swing_high_t = ph, t
        if is_pl and t > self.state.swing_low_t:
            self.state.swing_low, self.state.swing_low_t = pl, t

    def _confirm_break(self, close: float, now_utc: int) -> bool:
        st = self.state
        broke = False
        if st.swing_high > 0 and close > st.swing_high:
            is_choch = st.trend == -1
            st.trend = 1
            st.last_break_dir, st.last_break_t = 1, now_utc
            if is_choch:
                st.last_choch_dir, st.last_choch_t = 1, now_utc
            st.swing_high = 0.0                  # consumed; watermark remains
            broke = True
        if st.swing_low > 0 and close < st.swing_low:
            is_choch = st.trend == 1
            st.trend = -1
            st.last_break_dir, st.last_break_t = -1, now_utc
            if is_choch:
                st.last_choch_dir, st.last_choch_t = -1, now_utc
            st.swing_low = 0.0
            broke = True
        return broke
