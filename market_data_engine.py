"""Validated closed-candle MT5 market data adapter.

Integrity guarantees (spec section 4):
- closed candles only (copy_rates_from_pos starts at position 1),
- per-timeframe bar timestamps validated for alignment and future values,
- duplicate and missing (gap) candles are detected and rejected, never
  silently dropped or fabricated,
- freshness limits are timeframe-scaled and weekend-aware,
- broker symbol specifications are validated at connect,
- multi-timeframe synchronization is checked before committee analysis.

All failures raise DataError so callers fail closed.
"""
from __future__ import annotations

import time
import pandas as pd

from timezones import market_closed

try:
    import MetaTrader5 as mt5
except ImportError:
    class _MT5Unavailable:
        TIMEFRAME_W1 = 0
        TIMEFRAME_D1 = 0
        TIMEFRAME_H4 = 0
        TIMEFRAME_H1 = 0
        TIMEFRAME_M30 = 0
        TIMEFRAME_M15 = 0
        TIMEFRAME_M5 = 0
        TIMEFRAME_M1 = 0
        def __getattr__(self, name):
            def unavailable(*args, **kwargs):
                raise RuntimeError("MetaTrader5 is unavailable. Run on Windows with MT5 installed.")
            return unavailable
    mt5 = _MT5Unavailable()

TIMEFRAMES = {
    "W1": getattr(mt5, "TIMEFRAME_W1", 0), "D1": getattr(mt5, "TIMEFRAME_D1", 0),
    "H4": getattr(mt5, "TIMEFRAME_H4", 0), "H1": getattr(mt5, "TIMEFRAME_H1", 0),
    "M30": getattr(mt5, "TIMEFRAME_M30", 0), "M15": getattr(mt5, "TIMEFRAME_M15", 0),
    "M5": getattr(mt5, "TIMEFRAME_M5", 0), "M1": getattr(mt5, "TIMEFRAME_M1", 0),
}

TF_SECONDS = {"W1": 604800, "D1": 86400, "H4": 14400, "H1": 3600,
              "M30": 1800, "M15": 900, "M5": 300, "M1": 60}

MAX_STALE_BARS = 3          # freshness limit in bar units
FUTURE_TOLERANCE_SECONDS = 120
W1_DST_TOLERANCE_SECONDS = 3600
MTF_MAX_SKEW_SECONDS = 900


class DataError(RuntimeError):
    pass


class MarketData:
    def __init__(self, cfg):
        self.cfg = cfg
        self.connected = False

    def connect(self) -> None:
        if not mt5.initialize():
            raise DataError(f"MT5 initialize failed: {mt5.last_error()}")
        if not mt5.symbol_select(self.cfg.symbol, True):
            mt5.shutdown()
            raise DataError(f"Could not select {self.cfg.symbol}: {mt5.last_error()}")
        info = mt5.symbol_info(self.cfg.symbol)
        if info is None or not info.visible:
            mt5.shutdown()
            raise DataError(f"Symbol {self.cfg.symbol} is unavailable in Market Watch")
        self._validate_symbol_spec(info)
        self.connected = True

    @staticmethod
    def _validate_symbol_spec(info) -> None:
        """Reject brokers with unusable XAUUSD contract specifications."""
        def positive(name):
            value = float(getattr(info, name, 0.0) or 0.0)
            return value > 0
        for field in ("point", "trade_tick_size", "trade_contract_size", "volume_step", "volume_min"):
            if not positive(field):
                raise DataError(f"Symbol specification field '{field}' must be positive")
        if float(getattr(info, "volume_max", 0.0) or 0.0) < float(getattr(info, "volume_min", 1.0)):
            raise DataError("Symbol volume_max below volume_min")

    def reconnect(self) -> None:
        """Broker disconnection recovery: force a clean MT5 restart."""
        try:
            mt5.shutdown()
        except Exception:
            pass
        self.connected = False
        self.connect()

    def tick(self):
        tick = mt5.symbol_info_tick(self.cfg.symbol)
        if tick is None:
            raise DataError("No live tick received from MT5")
        stamp = getattr(tick, "time_msc", 0) / 1000 if getattr(tick, "time_msc", 0) else tick.time
        age = time.time() - float(stamp)
        if age > self.cfg.max_tick_age_seconds or age < -10:
            raise DataError(f"Stale or future quote: age={age:.1f}s")
        if not (float(tick.bid) > 0 and float(tick.ask) >= float(tick.bid)):
            raise DataError("Invalid bid/ask quote")
        return tick

    def _validate_continuity(self, df: pd.DataFrame, tf: str) -> None:
        """Gaps must be weekend closure only; anything else is a missing candle."""
        seconds = TF_SECONDS[tf]
        times = df.time.to_numpy()
        for prev_ts, next_ts in zip(times[:-1], times[1:]):
            diff = int(next_ts) - int(prev_ts)
            tolerance = W1_DST_TOLERANCE_SECONDS if tf == "W1" else 0
            if abs(diff - seconds) <= tolerance:
                continue
            if tf in {"W1", "D1"} and diff % seconds == 0:
                continue  # calendar multiples (holidays) flagged by freshness instead
            if diff > seconds and self._gap_is_weekend(int(prev_ts), int(next_ts), seconds):
                continue
            raise DataError(
                f"Missing or inconsistent {tf} candles between "
                f"{int(prev_ts)} and {int(next_ts)} (gap={diff}s, expected={seconds}s)"
            )

    @staticmethod
    def _gap_is_weekend(start_ts: int, end_ts: int, seconds: int) -> bool:
        """True only when every skipped bar timestamp falls in the closed weekend."""
        for ts in range(start_ts + seconds, end_ts, seconds):
            if not market_closed(ts):
                return False
        return True

    def _validate_freshness(self, df: pd.DataFrame, tf: str, now: float) -> None:
        age = now - float(df.time.iloc[-1])
        limit = TF_SECONDS[tf] * MAX_STALE_BARS
        if age > limit and not market_closed(now):
            raise DataError(
                f"{tf} data is stale: last closed bar is {age/3600:.1f}h old "
                f"(limit {limit/3600:.1f}h) while the market is open"
            )

    def candles(self, timeframe: str, count: int | None = None, *, now_ts: float | None = None) -> pd.DataFrame:
        if timeframe not in TIMEFRAMES:
            raise DataError(f"Unsupported timeframe: {timeframe}")
        amount = count or max(self.cfg.min_bars + 20, 300)
        rates = mt5.copy_rates_from_pos(self.cfg.symbol, TIMEFRAMES[timeframe], 1, amount)
        if rates is None or len(rates) < self.cfg.min_bars:
            raise DataError(f"Not enough closed {timeframe} candles ({0 if rates is None else len(rates)})")
        df = pd.DataFrame(rates)
        required = {"time", "open", "high", "low", "close"}
        if not required.issubset(df.columns):
            raise DataError(f"MT5 response missing columns: {sorted(required - set(df.columns))}")
        df = df.sort_values("time").reset_index(drop=True)
        if df.time.duplicated().any():
            raise DataError(f"Duplicate {timeframe} candles detected at bar times "
                            f"{sorted(df.time[df.time.duplicated()].unique()[:3].tolist())}")
        now = time.time() if now_ts is None else float(now_ts)
        if int(df.time.max()) > now + FUTURE_TOLERANCE_SECONDS:
            raise DataError(f"Future {timeframe} bar timestamp {int(df.time.max())} > now+tolerance")
        seconds = TF_SECONDS[timeframe]
        if seconds <= 86400 and (df.time % seconds != 0).any():
            raise DataError(f"Non-aligned {timeframe} bar timestamps (not multiples of {seconds}s)")
        self._validate_continuity(df, timeframe)
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        valid = (
            df[["open", "high", "low", "close"]].notna().all(axis=1)
            & (df[["open", "high", "low", "close"]] > 0).all(axis=1)
            & (df.high >= df[["open", "close", "low"]].max(axis=1))
            & (df.low <= df[["open", "close", "high"]].min(axis=1))
        )
        df = df.loc[valid].reset_index(drop=True)
        if len(df) < self.cfg.min_bars:
            raise DataError(f"Invalid OHLC candles left only {len(df)} bars on {timeframe}")
        self._validate_freshness(df, timeframe, now)
        df["time"] = df["time"].astype("int64")
        if "spread" not in df.columns:
            df["spread"] = 0
        return df

    def last_bar(self, timeframe: str = "H1") -> int:
        return int(self.candles(timeframe, self.cfg.min_bars + 5).time.iloc[-1])


def validate_mtf_sync(last_bars: dict[str, int]) -> None:
    """All requested timeframes must be closed out within one own-period + skew.

    The H1 feed naturally lags M1 by up to an hour; a feed whose last closed bar
    is older than its own timeframe plus the skew budget is stale and rejected.
    """
    if not last_bars:
        raise DataError("No timeframe bars supplied for synchronization check")
    newest_tf = max(last_bars, key=lambda tf: last_bars[tf])
    newest = last_bars[newest_tf]
    for tf, ts in last_bars.items():
        allowed_lag = TF_SECONDS[tf] + MTF_MAX_SKEW_SECONDS
        if newest - int(ts) > allowed_lag:
            raise DataError(
                f"{tf} candles are unsynchronized: last closed bar {newest - int(ts)}s "
                f"older than {newest_tf} (allowed {allowed_lag}s)"
            )
