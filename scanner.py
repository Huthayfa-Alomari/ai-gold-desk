"""Deterministic market feature scanner; formulas preserved from the orchestrator."""
from __future__ import annotations

from datetime import datetime
import pandas as pd

from contracts import MarketSnapshot


def facts(df: pd.DataFrame) -> dict:
    """Feature set from fully closed candles only."""
    h, l, o, c = df.high, df.low, df.open, df.close
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    swing_highs = h.iloc[:-2][h.iloc[:-2] == h.rolling(5, center=True).max().iloc[:-2]].tail(5)
    swing_lows = l.iloc[:-2][l.iloc[:-2] == l.rolling(5, center=True).min().iloc[:-2]].tail(5)
    last = df.iloc[-1]
    candle_range = max(float(last.high - last.low), 1e-9)
    close = float(last.close)

    def fmt(value):
        return round(float(value), 3) if pd.notna(value) else None

    return {
        "trend": {
            "close": fmt(close), "ema20": fmt(c.ewm(span=20).mean().iloc[-1]),
            "ema50": fmt(c.ewm(span=50).mean().iloc[-1]),
            "ema200": fmt(c.ewm(span=200).mean().iloc[-1]), "atr14": fmt(atr.iloc[-1]),
            "prior_20_high": fmt(h.iloc[-21:-1].max()), "prior_20_low": fmt(l.iloc[-21:-1].min()),
        },
        "smc": {
            "swing_highs_confirmed": [fmt(x) for x in swing_highs],
            "swing_lows_confirmed": [fmt(x) for x in swing_lows],
            "close_above_last_swing": bool(len(swing_highs) and close > float(swing_highs.iloc[-1])),
            "close_below_last_swing": bool(len(swing_lows) and close < float(swing_lows.iloc[-1])),
            "bull_fvg_3bar": bool(float(df.low.iloc[-1]) > float(df.high.iloc[-3])),
            "bear_fvg_3bar": bool(float(df.high.iloc[-1]) < float(df.low.iloc[-3])),
        },
        "fibonacci": {
            "last_confirmed_swing_high": fmt(swing_highs.iloc[-1]) if len(swing_highs) else None,
            "last_confirmed_swing_low": fmt(swing_lows.iloc[-1]) if len(swing_lows) else None,
            "atr14": fmt(atr.iloc[-1]),
            "note": "Swings are confirmed fractals; impulse direction still requires validation.",
        },
        "price_action": {
            "open": fmt(last.open), "high": fmt(last.high), "low": fmt(last.low), "close": fmt(last.close),
            "body_pct": round(abs(float(last.close - last.open)) / candle_range * 100, 1),
            "upper_wick_pct": round((float(last.high) - max(float(last.open), float(last.close))) / candle_range * 100, 1),
            "lower_wick_pct": round((min(float(last.open), float(last.close)) - float(last.low)) / candle_range * 100, 1),
        },
        "mean_reversion": {
            "bb_upper": fmt(mid.iloc[-1] + 2 * sd.iloc[-1]), "bb_mid": fmt(mid.iloc[-1]),
            "bb_lower": fmt(mid.iloc[-1] - 2 * sd.iloc[-1]), "close": fmt(close), "atr14": fmt(atr.iloc[-1]),
        },
    }


def build_market_snapshot(
    timeframes: dict,
    macro: dict,
    *,
    symbol: str,
    as_of: datetime,
) -> dict:
    """Validate and serialize the point-in-time market feature snapshot."""
    return MarketSnapshot(
        symbol=symbol,
        as_of=as_of,
        timeframes=timeframes,
        macro=macro,
        source="MT5 closed-candle feature scan",
    ).model_dump(mode="json")
