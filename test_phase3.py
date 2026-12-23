"""Offline tests with a fake MT5. They do not prove behaviour on a real broker."""
import sys, time, types
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

NS = types.SimpleNamespace
fake = types.ModuleType("MetaTrader5")
for name in ("W1", "D1", "H4", "H1", "M30", "M15", "M5", "M1"):
    setattr(fake, f"TIMEFRAME_{name}", name)
sys.modules["MetaTrader5"] = fake
sys.path.insert(0, str(Path(__file__).parents[1]))

import main
from database.store import Store
from market_data.engine import DataError, TIMEFRAMES

def rates(symbol, tf, pos, n):
    assert pos == 1
    return [dict(time=i, open=10.0, high=12.0, low=9.0, close=11.0) for i in range(n)]

def quote(age=0):
    offset = main.CFG.server_utc_offset_hours * 3600
    return NS(bid=10.0, ask=10.1, time=time.time() + offset - age)

@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    fake.copy_rates_from_pos = rates
    fake.symbol_info_tick = lambda s: quote()
    main.DATA._cache.clear()

def test_all_timeframes_load():
    assert all(len(main.DATA.candles(tf)) == 300 for tf in TIMEFRAMES)

def test_corrupt_candles_rejected():
    fake.copy_rates_from_pos = lambda *a: [{**r, "high": 1.0} for r in rates(*a)]
    with pytest.raises(DataError):
        main.DATA.candles("H1")

@pytest.mark.parametrize("tick", [None, "stale"])
def test_bad_quote_stops_before_llm(monkeypatch, tick):
    fake.symbol_info_tick = lambda s: tick and quote(age=3600)
    monkeypatch.setattr(main, "near_news", lambda now: None)
    monkeypatch.setattr(main, "create_tier_client", lambda *a: pytest.fail("LLM called"))
    with pytest.raises(DataError):
        main.meeting()

def test_calendar_is_mandatory():
    now = datetime.now(timezone.utc)
    assert main.near_news(now).startswith("NO TRADE")
    events = Path("events.txt")
    events.write_text("2000-01-01 00:00 old")
    assert main.near_news(now).startswith("NO TRADE")
    events.write_text(f"{now + timedelta(days=1):%Y-%m-%d %H:%M} CPI")
    assert main.near_news(now) is None

def test_bar_runs_once_across_restarts():
    assert Store("a.db").claim("X", 1, 3)
    Store("a.db").done("X", 1)
    assert not Store("a.db").claim("X", 1, 3)

def test_retry_cap():
    s = Store("b.db")
    assert [s.claim("X", 1, 2) for _ in range(3)] == [True, True, False]

def test_reversion_sees_higher_trend(monkeypatch):
    seen = []
    monkeypatch.setattr(main, "near_news", lambda now: None)
    monkeypatch.setattr(main, "create_tier_client", lambda *a: NS(get_llm=lambda: None))
    def ask(llm, schema, prompt):
        seen.append(prompt)
        if len(seen) == 3:
            raise StopIteration
        return main.View(direction="NONE", confidence=0, reason="x")
    monkeypatch.setattr(main, "ask", ask)
    fake.copy_rates_from_pos = lambda s, tf, pos, n: [
        {**r, "high": 12.0 + i % 7, "low": 9.0 - i % 5} for i, r in enumerate(rates(s, tf, pos, n))]
    with pytest.raises(StopIteration):
        main.meeting()
    assert "higher_tf_trend" in seen[2]
