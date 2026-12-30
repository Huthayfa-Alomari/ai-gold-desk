"""Every strategy: (entry candles, higher candles, utc_offset) -> Signal | None."""
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import pandas as pd
from fib import find_setup, last_break

@dataclass(frozen=True)
class Signal:
    side: str
    stop: float
    target: float
    limit: float | None = None

def atr(df: pd.DataFrame) -> float:
    prev = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1)
    return float(tr.max(axis=1).tail(14).mean())

def bias(higher: pd.DataFrame) -> int:
    return 1 if higher.close.iloc[-1] > higher.close.ewm(span=50).mean().iloc[-1] else -1

def market(side: int, price: float, risk: float, rr: float = 2) -> Signal:
    return Signal("BUY" if side > 0 else "SELL", price - side * risk, price + side * risk * rr)

def trend(df, higher, offset=0):
    d, c = bias(higher), df.close.iloc[-1]
    broke = c > df.high.iloc[-21:-1].max() if d > 0 else c < df.low.iloc[-21:-1].min()
    return market(d, c, 1.5 * atr(df)) if broke else None

def reversion(df, higher, offset=0):
    d, x = bias(higher), df.iloc[-1]
    mid = df.close.tail(20).mean()
    band = mid - d * 2 * df.close.tail(20).std()
    tip = x.low if d > 0 else x.high
    wick = (min(x.open, x.close) - x.low) if d > 0 else (x.high - max(x.open, x.close))
    if (band - tip) * d < 0 or wick < 0.6 * (x.high - x.low) or (mid - x.close) * d <= 0:
        return None
    stop = tip - d * 0.3 * atr(df)
    if (mid - x.close) / (x.close - stop) < 1:
        return None
    return Signal("BUY" if d > 0 else "SELL", float(stop), float(mid))

def price_action(df, higher, offset=0):
    d, a, b = bias(higher), df.iloc[-2], df.iloc[-1]
    engulf = (a.close - a.open) * d < 0 and (b.close - a.open) * d > 0 and (b.open - a.close) * d <= 0
    tip = min(a.low, b.low) if d > 0 else max(a.high, b.high)
    edge = df.low.tail(20).min() if d > 0 else df.high.tail(20).max()
    if not engulf or tip != edge:
        return None
    return market(d, b.close, abs(b.close - tip) + 0.2 * atr(df))

def fvg(df, side: int, max_age: int = 10):
    h, l = df.high.to_numpy(), df.low.to_numpy()
    for i in range(len(df) - 1, max(1, len(df) - max_age), -1):
        near, far = (l[i], h[i - 2]) if side > 0 else (h[i], l[i - 2])
        after = l[i + 1:] if side > 0 else h[i + 1:]
        if (near - far) * side > 0 and all((x - near) * side > 0 for x in after):
            return float(near), float(far)
    return None

def smc(df, higher, offset=0):
    b, hb = last_break(df), last_break(higher)
    if not b or not hb or b.side != hb.side:
        return None
    d = 1 if b.side == "BUY" else -1
    gap = fvg(df, d)
    if not gap:
        return None
    near, far = gap
    stop = far - d * 0.3 * atr(df)
    return Signal(b.side, stop, near + d * 2 * abs(near - stop), near)

def silver_bullet(df, higher, offset=0):
    """03, 10, 14 New York hour: liquidity sweep then FVG.

    `offset` is accepted solely for the shared rules interface (engine.run
    passes it to every strategy) and is deliberately UNUSED: candle
    timestamps are canonical UTC epoch seconds once they leave
    MarketData.candles() (P0 contract), so subtracting a broker offset here
    would shift the New York window check by 2-3 hours.
    """
    ny = datetime.fromtimestamp(int(df.time.iloc[-1]), timezone.utc).astimezone(
        ZoneInfo("America/New_York"))
    if ny.hour not in (3, 10, 14):
        return None
    d = bias(higher)
    recent, before = df.iloc[-6:], df.iloc[-26:-6]
    swept = recent.low.min() < before.low.min() if d > 0 else recent.high.max() > before.high.max()
    gap = fvg(df, d, 4)
    if not swept or not gap:
        return None
    stop = recent.low.min() if d > 0 else recent.high.max()
    return Signal("BUY" if d > 0 else "SELL", float(stop), gap[0] + 2 * (gap[0] - float(stop)), gap[0])

def fibonacci(entry: int):
    def run(df, higher, offset=0):
        s = find_setup(df, higher)
        return Signal(s.side, s.stop, s.targets[0], s.entries[entry]) if s else None
    return run

STRATEGIES = {"trend": trend, "reversion": reversion, "price_action": price_action,
              "smc": smc, "silver_bullet": silver_bullet,
              "fib_063": fibonacci(0), "fib_078": fibonacci(1)}

# Silver Bullet MGD research variants (§12.J): reversal-only, continuation-
# only and combined — identical data/costs/outcome definitions via the
# standard runner, statistics reported separately (never merged).
try:
    from strategies.silver_bullet_mgd.adapter import build_backtest_strategies
    STRATEGIES.update(build_backtest_strategies())
except ImportError:  # package unavailable (partial installs); keep base set
    pass
