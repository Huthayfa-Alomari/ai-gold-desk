"""Validated closed-candle MT5 market data adapter."""
from __future__ import annotations
import time
import pandas as pd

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
        self.connected = True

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

    def candles(self, timeframe: str, count: int | None = None) -> pd.DataFrame:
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
        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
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
        df["time"] = df["time"].astype("int64")
        if "spread" not in df.columns:
            df["spread"] = 0
        return df

    def last_bar(self, timeframe: str = "H1") -> int:
        return int(self.candles(timeframe, self.cfg.min_bars + 5).time.iloc[-1])
