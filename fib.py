"""Fibonacci retracement after BOS/CHoCH. Pure functions on closed candles."""
from dataclasses import dataclass
import pandas as pd

WING = 2                      # candles on each side that confirm a swing
ENTRIES = (0.63, 0.78)
STOP = 0.99
TARGETS = (-0.33, -0.66, -0.99)

@dataclass(frozen=True)
class Break:
    side: str                 # BUY / SELL
    kind: str                 # BOS / CHoCH
    bar: int                  # candle that closed beyond the swing
    swing: int                # index of the broken swing

@dataclass(frozen=True)
class Setup:
    side: str
    kind: str
    zero: float
    one: float
    entries: tuple[float, ...]
    stop: float
    targets: tuple[float, ...]

def level(zero: float, one: float, r: float) -> float:
    return zero - r * (zero - one)

def last_break(df: pd.DataFrame) -> Break | None:
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    high = low = None         # latest unbroken swings
    last = None
    for i in range(2 * WING, len(df)):
        p = i - WING          # becomes a confirmed swing only now
        window = slice(p - WING, i + 1)
        if h[p] == h[window].max():
            high = p
        if l[p] == l[window].min():
            low = p
        side = swing = None
        if high is not None and c[i] > h[high]:
            side, swing, high = "BUY", high, None
        elif low is not None and c[i] < l[low]:
            side, swing, low = "SELL", low, None
        if side:
            kind = "CHoCH" if last and last.side != side else "BOS"
            last = Break(side, kind, i, swing)
    return last

def find_setup(entry_tf: pd.DataFrame, higher_tf: pd.DataFrame, *, allow_touched: bool = False) -> Setup | None:
    """allow_touched=True keeps a setup alive after price has tagged the first
    entry level (zone alert / bounce confirmation use case) without invalidating
    the 0.99 structure rule."""
    brk, bias = last_break(entry_tf), last_break(higher_tf)
    if not brk or not bias or brk.side != bias.side:
        return None
    buy = brk.side == "BUY"
    h, l = entry_tf.high.to_numpy(), entry_tf.low.to_numpy()
    start = brk.swing + (l if buy else h)[brk.swing:brk.bar + 1].argmin() if buy \
        else brk.swing + h[brk.swing:brk.bar + 1].argmax()
    end = start + (h[start:].argmax() if buy else l[start:].argmin())
    if end == start or end > len(entry_tf) - 1 - WING:   # wave not finished
        return None
    one, zero = (l[start], h[end]) if buy else (h[start], l[end])
    entries = tuple(float(level(zero, one, r)) for r in ENTRIES)
    after = l[end + 1:] if buy else h[end + 1:]
    if not allow_touched and ((after.min() <= entries[0]) if buy else (after.max() >= entries[0])):
        return None           # first entry already touched: too late
    return Setup(brk.side, brk.kind, float(zero), float(one), entries,
                 float(level(zero, one, STOP)),
                 tuple(float(level(zero, one, r)) for r in TARGETS))
