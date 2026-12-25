"""Managed lifecycle backtest tests: partial exits, break-even, swap, open positions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from engine import position_totals, run_managed
from rules import Signal


def frame(rows, secs=900):
    return pd.DataFrame([{"time": i * secs, "open": o, "high": h, "low": l, "close": c}
                         for i, (o, h, l, c) in enumerate(rows)])


def higher_frame(n=400, secs=14400):
    df = pd.DataFrame(dict(time=np.arange(n) * secs, open=2600.0, close=2600.0,
                             high=2601.0, low=2599.0))
    # Shift so the searchsorted window covers the entry frame's bar times.
    df["time"] -= 300 * secs
    return df


HIGHER = higher_frame()
NO_COSTS = dict(spread=0.0, slippage=0.0, commission=0.0)


def buy_once(trigger_time, side="BUY", stop=90.0, entry=None):
    """Strategy stub that signals exactly once on the bar after trigger_time."""
    fired = {"done": False}

    def strategy(df, higher, offset=0):
        if not fired["done"] and int(df.time.iloc[-1]) >= trigger_time:
            fired["done"] = True
            return Signal(side, stop, 110.0, entry)
        return None
    return strategy


def test_full_take_profit_path_sums_to_1_7R():
    # BUY at 100 (market), stop 90 -> R=10; TPs at 110/120/130.
    rows = []
    for i in range(302):
        o = h = l = c = 100.0
        if i == 300:  # entry bar
            o, h, l, c = 100.0, 100.5, 99.5, 100.0
        if i == 301:  # TP1 (110), TP2 (120), TP3 (130) all inside one bar
            o, h, l, c = 101.0, 131.0, 100.5, 130.0
        rows.append((o, h, l, c))
    df = frame(rows)
    trades = run_managed(buy_once(df.time.iloc[299]), df, HIGHER, **NO_COSTS)
    assert list(trades.level) == ["tp1", "tp2", "tp3"]
    assert list(trades.fraction) == [0.5, 0.3, 0.2]
    assert trades.r.iloc[0] == pytest.approx(0.5)    # 50% closed at 1R
    assert trades.r.iloc[1] == pytest.approx(0.6)    # 30% closed at 2R
    assert trades.r.iloc[2] == pytest.approx(0.6)    # 20% closed at 3R
    totals = position_totals(trades)
    assert totals.r.iloc[0] == pytest.approx(1.7)


def test_break_even_after_tp1_protects_the_remainder():
    # TP1 hit, then price falls back to entry: the remaining 50% exits at BE.
    rows = []
    for i in range(303):
        o = h = l = c = 100.0
        if i == 300:
            o, h, l, c = 100.0, 100.5, 99.5, 100.0
        if i == 301:  # TP1 at 110
            o, h, l, c = 101.0, 111.0, 100.5, 110.0
        if i == 302:  # falls back to the entry-level BE stop
            o, h, l, c = 105.0, 105.5, 99.0, 100.0
        rows.append((o, h, l, c))
    df = frame(rows)
    trades = run_managed(buy_once(df.time.iloc[299]), df, HIGHER, **NO_COSTS)
    assert list(trades.level) == ["tp1", "be"]
    assert trades.r.iloc[0] == pytest.approx(0.5)
    assert trades.r.iloc[1] == pytest.approx(0.0)   # remaining half exits at entry
    assert position_totals(trades).r.iloc[0] == pytest.approx(0.5)


def test_stop_loss_exits_full_position_at_minus_1R():
    rows = []
    for i in range(302):
        o = h = l = c = 100.0
        if i == 300:
            o, h, l, c = 100.0, 100.5, 99.5, 100.0
        if i == 301:  # gaps straight through the stop
            o, h, l, c = 95.0, 96.0, 89.0, 90.0
        rows.append((o, h, l, c))
    df = frame(rows)
    trades = run_managed(buy_once(df.time.iloc[299]), df, HIGHER, **NO_COSTS)
    assert list(trades.level) == ["sl"]
    assert trades.fraction.iloc[0] == pytest.approx(1.0)
    assert trades.r.iloc[0] == pytest.approx(-1.0)


def test_daily_swap_reduces_position_return():
    # 1-hour bars starting mid-day: exactly one UTC midnight is crossed while
    # the position is open (before TP1), so the swap drag is exactly 0.1R.
    rows = []
    for i in range(340):
        o = h = l = c = 100.0
        if i == 300:
            o, h, l, c = 100.0, 100.5, 99.5, 100.0
        if i == 331:  # TP1 at 110
            o, h, l, c = 101.0, 111.0, 100.5, 110.0
        if 332 <= i < 339:  # hold above the BE stop between TP1 and the spike
            o, h, l, c = 105.0, 105.5, 104.5, 105.0
        if i == 339:  # TP2 and TP3 on a final spike bar
            o, h, l, c = 120.0, 131.0, 119.0, 130.0
        rows.append((o, h, l, c))
    df = frame(rows, secs=3600)
    base_time = 2 * 86400 + 43200
    df["time"] = base_time + df.time
    without_swap = run_managed(buy_once(df.time.iloc[299]), df, HIGHER, **NO_COSTS)
    with_swap = run_managed(buy_once(df.time.iloc[299]), df, HIGHER,
                            swap_per_day=1.0, **NO_COSTS)
    assert without_swap.r.sum() == pytest.approx(1.7)
    # One midnight crossing on the full remaining position: 1.0/10 R of drag.
    assert with_swap.r.sum() == pytest.approx(1.6)


def test_partial_exits_and_costs_shape():
    rows = []
    for i in range(302):
        o = h = l = c = 100.0
        if i == 300:
            o, h, l, c = 100.0, 100.5, 99.5, 100.0
        if i == 301:
            o, h, l, c = 101.0, 131.0, 100.5, 130.0
        rows.append((o, h, l, c))
    df = frame(rows)
    costs = dict(spread=0.0, slippage=0.0, commission=0.07)
    trades = run_managed(buy_once(df.time.iloc[299]), df, HIGHER, **costs)
    assert set(trades.columns) >= {"opened", "closed", "r", "level", "fraction", "planned_rr"}
    assert trades.r.sum() < 1.7  # commissions reduce the total
    totals = position_totals(trades)
    assert totals.levels.iloc[0] == "tp1+tp2+tp3"


def test_open_position_reported_not_realized():
    rows = [(100.0, 100.5, 99.5, 100.0)] * 302
    df = frame(rows)
    trades = run_managed(buy_once(df.time.iloc[299]), df, HIGHER,
                          include_open=True, **NO_COSTS)
    open_rows = trades[trades.level == "OPEN"]
    assert len(open_rows) == 1
    assert pd.isna(open_rows.iloc[0].r)
    assert open_rows.iloc[0].fraction == pytest.approx(1.0)
    assert trades[trades.level != "OPEN"].r.notna().all()


def test_no_future_leak_in_managed_engine():
    rows = []
    for i in range(302):
        o = h = l = c = 100.0
        if i == 300:
            o, h, l, c = 100.0, 100.5, 99.5, 100.0
        if i == 301:
            o, h, l, c = 101.0, 131.0, 100.5, 130.0
        rows.append((o, h, l, c))
    df = frame(rows)
    full = run_managed(buy_once(df.time.iloc[299]), df, HIGHER, **NO_COSTS)
    part = run_managed(buy_once(df.time.iloc[299]), df.iloc[:301], HIGHER, **NO_COSTS)
    assert len(full) == 3
    assert len(part) == 0  # truncated before exits: nothing realized
