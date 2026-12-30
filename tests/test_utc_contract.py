"""P0 regression tests: the canonical UTC timestamp contract.

Before P0, features.bar_utc_time / session_stats and rules.silver_bullet
subtracted server_utc_offset_hours from candle timestamps that Phase 1 had
ALREADY normalized to canonical UTC inside MarketData.candles() — a double
conversion shifting every New York session boundary by 2-3 hours on
wall-clock brokers (MetaQuotes-Demo). These tests fail on the old code and
lock the new contract:

    raw broker stamps -> BrokerClock normalizes ONCE -> canonical UTC
    -> downstream consumers never subtract the offset again.

All fixtures are deterministic: explicit UTC epochs, fixed NY calendar days,
no machine-local timezone or wall clock.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import market_data_engine as engine
from broker_time import BrokerClock, StampMode
from features import bar_utc_time, canonical_bar_display, session_stats
from market_data_engine import MarketData
from rules import silver_bullet
from settings import load
from strategies.silver_bullet_mgd.sessions import in_window, ny_day_key
from timezones import silver_bullet_window

UTC = timezone.utc
BASE = Path(__file__).resolve().parent.parent

# Fixture: 248 contiguous 15-minute canonical-UTC bars.
# Start = Tue 2026-06-09 04:00 UTC (00:00 NY, EDT). NY-day boundaries at
# bars 96 (Jun 10 00:00 NY) and 192 (Jun 11 00:00 NY); last bar = Jun 11
# 13:45 NY. Prices rise monotonically so every segment extreme is the
# segment's first/last bar — a 2-hour shift changes every assertion.
START = int(datetime(2026, 6, 9, 4, 0, tzinfo=UTC).timestamp())
BARS = 248
# Jan 7, 2026 00:00 New York = 05:00 UTC (EST, broker UTC+2 winter).
WINTER_START = int(datetime(2026, 1, 7, 5, 0, tzinfo=UTC).timestamp())


def canonical_frame(start_ts: int = START) -> pd.DataFrame:
    """Build canonical UTC bars from a deterministic UTC start instant."""
    rows = []
    for i in range(BARS):
        t = int(start_ts) + i * 900
        c = 2000.0 + i * 0.25
        rows.append({"time": t, "open": c - 0.4, "high": c + 0.4,
                     "low": c - 0.5, "close": c, "tick_volume": 100})
    return pd.DataFrame(rows)


class FakeMT5:
    def __init__(self, rates, tick_stamp):
        self._rates = rates
        self._tick_stamp = tick_stamp

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(time=int(self._tick_stamp), time_msc=0,
                               bid=2000.0, ask=2000.2)

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        assert start == 1
        return self._rates


def wall_rates(canonical: pd.DataFrame, offset: int):
    """Render canonical bars as raw server-wall-clock stamps (+offset)."""
    return [{"time": int(r.time) + offset, "open": r.open, "high": r.high,
             "low": r.low, "close": r.close, "spread": 20}
            for r in canonical.itertuples()]


def pipeline_sessions(canonical: pd.DataFrame, *, offset: int, dst: bool,
                      monkeypatch) -> dict:
    """Raw wall stamps -> MarketData.candles (real normalization) ->
    session_stats. `offset` is the BROKER's wall offset, not a config knob
    applied downstream."""
    cfg = load()
    cfg.server_observes_dst = dst
    now = int(canonical.time.iloc[-1]) + 900          # just after last close
    data = MarketData(cfg)
    # Freeze the engine's wall clock: deterministic historical fixture
    # timestamps would otherwise read as absurdly stale.
    monkeypatch.setattr(engine, "time", SimpleNamespace(time=lambda: float(now)))
    monkeypatch.setattr(engine, "mt5", FakeMT5(
        wall_rates(canonical, offset), tick_stamp=now + offset - 2))
    data.tick()                                        # establishes convention
    normalized = data.candles("M15", now_ts=now)
    return normalized, session_stats(normalized)


# ── Test A: canonical UTC interpretation, no offset parameter ────────

def test_bar_utc_time_is_identity_and_rejects_offset():
    ts = int(datetime(2026, 6, 10, 14, 30, tzinfo=UTC).timestamp())
    assert bar_utc_time(ts) == datetime(2026, 6, 10, 14, 30, tzinfo=UTC)
    with pytest.raises(TypeError):
        bar_utc_time(ts, 2.0)               # the defect cannot be reintroduced


# ── Test B: session statistics on canonical UTC (nonzero-offset agnostic)

def test_session_stats_on_canonical_utc_two_ny_days():
    df = canonical_frame()
    stats = session_stats(df)
    assert stats["ny_day"] == "2026-06-11"
    # Prior NY day = Jun 10 (bars 96..191): full-block extremes.
    prior = stats["prior_day"]
    assert prior["high"] == df.high.iloc[96:192].max()
    assert prior["low"] == df.low.iloc[96:192].min()
    # Asia of the current NY day: 19:00 NY Jun 10 -> 00:00 NY Jun 11
    # = 23:00 UTC Jun 10 -> 04:00 UTC Jun 11 = bars 172..191.
    asia = stats["asia_session"]
    assert asia["bars"] == 20
    assert asia["high"] == df.high.iloc[172:192].max()
    assert asia["low"] == df.low.iloc[172:192].min()
    # London: 02:00-05:00 NY = 06:00-09:00 UTC Jun 11 = bars 200..211.
    assert stats["london_session"]["bars"] == 12
    assert stats["london_session"]["high"] == df.high.iloc[200:212].max()
    # New York session from 07:00 NY = 11:00 UTC = bar 220.
    assert stats["newyork_session"]["bars"] == BARS - 220
    # Current-day extremes span bars 192..247.
    current = stats["current_day"]
    assert current["high"] == df.high.iloc[192:].max()
    assert current["low"] == df.low.iloc[192:].min()


# ── Tests C/D/E: raw broker conventions through the REAL pipeline ────

def test_utc_plus2_winter_broker_normalizes_once(monkeypatch):
    # January is genuinely outside the EU DST window: broker UTC+2, not +3.
    canonical = canonical_frame(start_ts=WINTER_START)
    normalized, stats = pipeline_sessions(canonical, offset=2 * 3600,
                                          dst=False, monkeypatch=monkeypatch)
    # Normalized exactly once: stamps equal the canonical series.
    assert list(normalized.time.astype(int)) == list(canonical.time)
    # Downstream session maths matches the direct-canonical result.
    assert stats == session_stats(canonical)
    # Verify New York's winter (EST / UTC-5) session boundaries:
    # Jan 9 NY midnight = 05:00 UTC; London 02:00-05:00 NY = 07:00-10:00 UTC.
    assert stats["ny_day"] == "2026-01-09"
    assert stats["prior_day"]["high"] == canonical.high.iloc[96:192].max()
    assert stats["asia_session"]["bars"] == 20
    assert stats["london_session"]["bars"] == 12
    assert stats["newyork_session"]["bars"] == BARS - 220


def test_utc_plus3_summer_broker_with_eu_dst_normalizes_once(monkeypatch):
    canonical = canonical_frame()
    normalized, stats = pipeline_sessions(canonical, offset=2 * 3600 + 3600,
                                          dst=True, monkeypatch=monkeypatch)
    assert list(normalized.time.astype(int)) == list(canonical.time)
    assert stats == session_stats(canonical)


def test_utc_epoch_broker_unchanged_even_with_nonzero_config(monkeypatch):
    canonical = canonical_frame()
    cfg = load()
    assert cfg.server_utc_offset_hours == 2         # nonzero config...
    now = int(canonical.time.iloc[-1]) + 900
    data = MarketData(cfg)
    rates = [{"time": int(r.time), "open": r.open, "high": r.high,
              "low": r.low, "close": r.close, "spread": 20}
             for r in canonical.itertuples()]
    monkeypatch.setattr(engine, "time", SimpleNamespace(time=lambda: float(now)))
    monkeypatch.setattr(engine, "mt5", FakeMT5(rates, tick_stamp=now - 2))
    data.tick()                                      # ...yet UTC is detected
    normalized = data.candles("M15", now_ts=now)
    assert list(normalized.time.astype(int)) == list(canonical.time)
    assert session_stats(normalized) == session_stats(canonical)


# ── Test F: raw rules.silver_bullet — NY window on canonical UTC ─────

def _sb_frames(last_utc_hour_offset_minutes: int):
    """M15 frame whose final bar sits at 2026-06-10 14:00 UTC + offset."""
    last = int(datetime(2026, 6, 10, 14, 0, tzinfo=UTC).timestamp()) \
        + last_utc_hour_offset_minutes * 60
    rows = []
    for i in range(30):
        t = last - (29 - i) * 900
        if i < 24:                       # gentle decline, then a deep sweep
            c = 2000.0 - i * 0.5
            rows.append({"time": t, "open": c, "high": c + 0.3,
                         "low": c - 0.3, "close": c, "tick_volume": 100})
        elif i == 24:                    # sweep bar: far below prior lows
            rows.append({"time": t, "open": 1989.0, "high": 1990.0,
                         "low": 1985.0, "close": 1989.5, "tick_volume": 100})
        elif i == 27:
            rows.append({"time": t, "open": 1996.0, "high": 1997.0,
                         "low": 1995.5, "close": 1996.5, "tick_volume": 100})
        elif i == 28:
            rows.append({"time": t, "open": 1999.0, "high": 2000.0,
                         "low": 1998.5, "close": 1999.5, "tick_volume": 100})
        else:                            # gap up over bar 27's high (FVG)
            rows.append({"time": t, "open": 2001.0, "high": 2002.5,
                         "low": 2000.5, "close": 2002.0, "tick_volume": 100})
    higher = pd.DataFrame([
        {"time": last - (29 - i) * 14400, "open": 1990.0 + i,
         "high": 1991.0 + i, "low": 1989.0 + i, "close": 1990.5 + i,
         "tick_volume": 100} for i in range(30)])
    return pd.DataFrame(rows), higher


def test_silver_bullet_rule_uses_canonical_utc_window():
    df, higher = _sb_frames(30)                     # last bar 14:30 UTC = 10:30 NY
    in_window_signal = silver_bullet(df, higher, offset=0)
    assert in_window_signal is not None and in_window_signal.side == "BUY"
    # REGRESSION: the legacy offset argument must NOT shift the NY hour.
    # (Pre-P0, offset=2 moved 10:30 NY -> 08:30 NY -> the window check
    # returned None.)
    assert silver_bullet(df, higher, offset=2) == in_window_signal
    assert silver_bullet(df, higher, offset=7) == in_window_signal
    # Outside every Silver Bullet window: 16:30 UTC = 12:30 NY -> None.
    df_out, higher_out = _sb_frames(150)
    assert silver_bullet(df_out, higher_out, offset=0) is None
    assert silver_bullet(df_out, higher_out, offset=2) is None


# ── Test G: MGD sessions and feature session_stats agree ─────────────

def test_mgd_and_feature_sessions_agree_on_canonical_series():
    df = canonical_frame()
    last_ts = int(df.time.iloc[-1])
    # Same NY day key from both engines.
    assert ny_day_key(last_ts) == session_stats(df)["ny_day"] == "2026-06-11"
    # Same Silver Bullet window classification as the timezones engine.
    bar_1430 = int(datetime(2026, 6, 10, 14, 30, tzinfo=UTC).timestamp())
    windows = ((3, 4), (10, 11), (14, 15))
    assert in_window(bar_1430, windows) == "10:00-11:00"
    moment = datetime(2026, 6, 10, 14, 30, tzinfo=UTC)
    assert silver_bullet_window(moment) == "10:00-11:00"
    # A bar 2 hours later (16:30 UTC = 12:30 NY) is in NO window — exactly
    # the misclassification the double-offset defect used to produce.
    assert in_window(bar_1430 + 2 * 3600, windows) is None


# ── Test H: dashboard display of a canonical UTC timestamp ───────────

def test_canonical_bar_display_is_explicit_utc():
    ts = int(datetime(2026, 6, 10, 14, 30, tzinfo=UTC).timestamp())
    assert canonical_bar_display(ts) == "2026-06-10T14:30+00:00"
    # main.py renders the dashboard through this helper and no longer
    # subtracts the broker offset from normalized bar timestamps.
    main_src = (BASE / "main.py").read_text(encoding="utf-8")
    assert "canonical_bar_display(" in main_src
    assert "- CFG.server_utc_offset_hours * 3600" not in main_src


# ── Test I: invariance + static source guard ─────────────────────────

def test_session_stats_invariant_to_broker_convention(monkeypatch):
    """Identical raw data under three broker conventions must produce
    IDENTICAL session statistics after one normalization."""
    canonical = canonical_frame()
    direct = session_stats(canonical)
    for offset, dst in ((2 * 3600, False), (2 * 3600 + 3600, True), (0, False)):
        normalized, stats = pipeline_sessions(
            canonical, offset=offset, dst=dst, monkeypatch=monkeypatch)
        assert stats == direct, f"convention offset={offset}, dst={dst}"


def test_no_downstream_offset_subtraction_remains():
    """Static guard: the defect's source patterns must not reappear in the
    downstream consumers of canonical candle timestamps."""
    for name in ("features.py", "rules.py", "scanner.py", "main.py"):
        source = (BASE / name).read_text(encoding="utf-8")
        assert "- float(server_utc_offset_hours) * 3600" not in source, name
        assert "- offset * 3600" not in source, name
        assert "- CFG.server_utc_offset_hours * 3600" not in source, name


def test_broker_clock_contract_documented_and_preserved():
    """The preserved broker-time helpers convert genuine UTC INSTANTS to the
    broker calendar (risk daily limits) — they never touch candle stamps."""
    from timezones import broker_day_key, server_time
    moment = datetime(2026, 6, 10, 1, 30, tzinfo=UTC)
    assert server_time(moment, 2).hour == 3            # instant -> wall clock
    assert broker_day_key(moment, 2) == "2026-06-10"
    clock = BrokerClock(2, server_observes_dst=True)
    assert clock.effective_wall_offset(moment.timestamp()) == 3 * 3600  # June = EU DST
    assert clock.mode == "auto"
    assert any(mode is StampMode.UTC_EPOCH for mode, _ in clock.tick_candidates())
