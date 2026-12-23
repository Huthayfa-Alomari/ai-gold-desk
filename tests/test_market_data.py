import time
from types import SimpleNamespace
import pytest
import market_data_engine as engine
from settings import load

class FakeMT5:
    TIMEFRAME_H1 = 60
    def symbol_info_tick(self, symbol):
        return SimpleNamespace(time=time.time(), time_msc=0, bid=2000.0, ask=2000.2)
    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        assert start == 1
        return [{"time": i + 1, "open": 2000.0, "high": 2001.0, "low": 1999.0,
                 "close": 2000.5, "spread": 20} for i in range(count)]

def test_quote_and_closed_candles(monkeypatch):
    monkeypatch.setattr(engine, "mt5", FakeMT5())
    data = engine.MarketData(load())
    assert data.tick().bid == 2000.0
    candles = data.candles("H1")
    assert len(candles) >= load().min_bars
    assert candles.time.is_monotonic_increasing

def test_stale_quote_rejected(monkeypatch):
    fake = FakeMT5()
    fake.symbol_info_tick = lambda symbol: SimpleNamespace(time=time.time() - 3600, time_msc=0,
                                                            bid=2000.0, ask=2000.2)
    monkeypatch.setattr(engine, "mt5", fake)
    with pytest.raises(engine.DataError, match="Stale"):
        engine.MarketData(load()).tick()

def test_corrupt_ohlc_rejected(monkeypatch):
    fake = FakeMT5()
    fake.copy_rates_from_pos = lambda *args: [
        {"time": i + 1, "open": 2000.0, "high": 1990.0, "low": 1999.0, "close": 2000.5}
        for i in range(300)
    ]
    monkeypatch.setattr(engine, "mt5", fake)
    with pytest.raises(engine.DataError):
        engine.MarketData(load()).candles("H1")
