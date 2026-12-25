"""Strategy framework tests: Silver Bullet MGD and Fibonacci retracement."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from rules import atr as rules_atr
from strategies import (
    FibRetracementConfig,
    FibRetracementStrategy,
    SilverBulletConfig,
    SilverBulletStrategy,
    StrategyContext,
    build_default_strategies,
)

UTC = timezone.utc


def frame(rows):
    return pd.DataFrame([{"time": int(t), "open": o, "high": h, "low": l, "close": c,
                           "tick_volume": v} for t, o, h, l, c, v in rows])


def rising_zigzag(start_ts, n, base, step, tf):
    """Rising zigzag with fractal peaks every 4th bar (BOS BUY events)."""
    rows = []
    prev = base
    for i in range(n):
        k, phase = divmod(i, 4)
        if phase == 1:
            c = base + k * 4 * step + 2 * step
        elif phase == 3:
            c = base + k * 4 * step - 2 * step
        elif phase == 0:
            c = base + k * 4 * step - step
        else:
            c = base + k * 4 * step
        rows.append((start_ts + i * tf, prev, max(prev, c) + 0.25, min(prev, c) - 0.25, c, 100))
        prev = c
    return frame(rows)


def falling_zigzag(start_ts, n, base, step, tf):
    rows = []
    prev = base
    for i in range(n):
        k, phase = divmod(i, 4)
        if phase == 1:
            c = base - k * 4 * step - 2 * step  # trough
        elif phase == 3:
            c = base - k * 4 * step + 2 * step
        elif phase == 0:
            c = base - k * 4 * step + step
        else:
            c = base - k * 4 * step
        rows.append((start_ts + i * tf, prev, max(prev, c) + 0.25, min(prev, c) - 0.25, c, 100))
        prev = c
    return frame(rows)


def silver_bullet_frames(now_utc, offset_hours=0.0):
    """M1/M5/M15 frames for the current NY day ending inside the 10-11 NY window."""
    # 2026-06-10 14:30 UTC = 10:30 NY: inside the 10:00-11:00 Silver Bullet window.
    day_start = int(datetime(2026, 6, 10, 4, 0, tzinfo=UTC).timestamp())  # 00:00 NY
    m15 = rising_zigzag(day_start, 28, 2000.0, 1.5, 900)
    m5 = rising_zigzag(day_start, 40, 2000.0, 0.8, 300)
    # M1: 120 bars from 08:30 NY (12:30 UTC) to 10:29 NY.
    m1_start = day_start + 8 * 3600 + 30 * 60
    rows = []
    for i in range(60):  # drift down with CONSTANT lows: no spurious sweeps
        c = 1994.0 - i * 0.046
        rows.append((m1_start + i * 60, c + 0.02, c + 0.1, 1990.5, c, 50))
    for i in range(10):  # flat lows near the base
        rows.append((m1_start + (60 + i) * 60, 1991.0, 1991.1, 1990.5, 1991.0, 50))
    # Liquidity sweep: wick far below prior lows, close back above them.
    sweep_time = m1_start + 70 * 60
    rows.append((sweep_time, 1991.0, 1991.6, 1985.0, 1991.2, 200))
    # Bullish displacement candles forming an FVG: bar71 high 1992, bar73 low 1992.5.
    rows.append((m1_start + 71 * 60, 1991.2, 1992.0, 1990.8, 1991.8, 100))
    rows.append((m1_start + 72 * 60, 1991.8, 1996.5, 1991.5, 1996.0, 150))
    rows.append((m1_start + 73 * 60, 1995.5, 1996.8, 1992.5, 1995.8, 100))
    for i in range(44):  # hold above the gap: no fill
        c = 1996.0 + (i % 3) * 0.1
        rows.append((m1_start + (74 + i) * 60, c - 0.1, c + 0.3, c - 0.2, c, 60))
    return {"M1": frame(rows), "M5": m5, "M15": m15, "H4": m15, "D1": m15}


NOW_IN_WINDOW = datetime(2026, 6, 10, 14, 30, tzinfo=UTC)  # 10:30 NY
CFG = SilverBulletConfig(sweep_lookback_bars=60, fvg_lookback_bars=50)


def ctx(now=NOW_IN_WINDOW, trades=0, offset=0.0):
    return StrategyContext(now=now, server_utc_offset_hours=offset, trades_today=trades)


def test_silver_bullet_full_checklist_signal():
    frames = silver_bullet_frames(NOW_IN_WINDOW)
    signal = SilverBulletStrategy(CFG).evaluate(ctx(), frames)
    assert signal is not None
    assert signal.side == "BUY"
    assert signal.entry_type == "LIMIT"
    assert signal.session_window == "10:00-11:00"
    assert signal.entry == 1992.25  # FVG midpoint: (1992.0 + 1992.5)/2
    atr_m1 = rules_atr(frames["M1"])
    expected_stop = 1985.0 - CFG.sl_buffer_atr * atr_m1
    assert signal.stop_loss == pytest.approx(expected_stop, abs=1e-6)
    risk = signal.entry - signal.stop_loss
    assert signal.take_profits[0] == pytest.approx(signal.entry + risk, abs=1e-6)
    assert signal.take_profits[1] == pytest.approx(signal.entry + 2 * risk, abs=1e-6)
    assert signal.take_profits[2] == pytest.approx(signal.entry + 3 * risk, abs=1e-6)
    assert signal.partial_ratios == (0.5, 0.3, 0.2)
    assert signal.break_even_after_tp1 is True
    assert signal.executable is True
    assert signal.r_multiple() == pytest.approx(1.0, abs=1e-6)
    assert any("sweep" in item for item in signal.evidence)


def test_silver_bullet_rejects_out_of_window():
    frames = silver_bullet_frames(NOW_IN_WINDOW)
    outside = datetime(2026, 6, 10, 12, 30, tzinfo=UTC)  # 08:30 NY
    assert SilverBulletStrategy(CFG).evaluate(ctx(now=outside), frames) is None


def test_silver_bullet_respects_daily_trade_cap():
    frames = silver_bullet_frames(NOW_IN_WINDOW)
    assert SilverBulletStrategy(CFG).evaluate(ctx(trades=5), frames) is None
    assert SilverBulletStrategy(CFG).evaluate(ctx(trades=4), frames) is not None


def test_silver_bullet_requires_m15_m5_bias_agreement():
    frames = silver_bullet_frames(NOW_IN_WINDOW)
    frames["M5"] = falling_zigzag(int(frames["M5"].time.iloc[0]), 40, 2100.0, 0.8, 300)
    assert SilverBulletStrategy(CFG).evaluate(ctx(), frames) is None


def test_silver_bullet_requires_unfilled_post_sweep_fvg():
    frames = silver_bullet_frames(NOW_IN_WINDOW)
    # Fill the gap by trading through it AFTER the gap forms (bars 74+ only).
    m1 = frames["M1"]
    fill_from = int(m1.time.iloc[74])
    m1.loc[m1.time >= fill_from, "low"] = 1992.2
    assert SilverBulletStrategy(CFG).evaluate(ctx(), frames) is None


def test_silver_bullet_requires_meaningful_sweep():
    frames = silver_bullet_frames(NOW_IN_WINDOW)
    # Remove the sweep bar's deep wick: gap-only pattern should not trade.
    rows = list(zip(frames["M1"].time, frames["M1"].open, frames["M1"].high,
                    frames["M1"].low, frames["M1"].close, frames["M1"].tick_volume))
    rows[70] = (rows[70][0], 1991.0, 1991.6, 1990.8, 1991.2, 200)
    frames["M1"] = frame(list(rows))
    assert SilverBulletStrategy(CFG).evaluate(ctx(), frames) is None


PATH = [104, 106, 110, 106, 104, 100, 103, 107, 112, 116, 120, 117, 115]


def fib_frame(path, tf=900, start=1_800_000_000):
    return pd.DataFrame([{"time": start + i * tf, "high": p + 0.5, "low": p - 0.5,
                          "open": p - 0.2, "close": p, "tick_volume": 100}
                         for i, p in enumerate(path)])


def test_fib_retracement_bounce_confirmed_signal():
    # Retracement into the zone then a bullish bounce candle closing above 0.63.
    from fib import find_setup
    path = PATH + [110, 108, 106, 105.5, 106.5, 108.2]
    frames = {"M15": fib_frame(path), "H4": fib_frame(PATH), "D1": fib_frame(PATH)}
    signal = FibRetracementStrategy(FibRetracementConfig()).evaluate(ctx(), frames)
    assert signal is not None
    assert signal.side == "BUY"
    assert signal.executable is True
    assert signal.zone_alert is False
    setup = find_setup(fib_frame(path), fib_frame(PATH), allow_touched=True)
    assert signal.entry == pytest.approx(setup.entries[0], abs=0.01)
    assert signal.stop_loss == pytest.approx(setup.stop, abs=0.01)
    assert signal.take_profits[0] > signal.entry
    assert "bounce" in signal.reason.lower()


def test_fib_retracement_zone_alert_without_confirmation():
    from fib import find_setup
    path = PATH + [110, 108, 106.5, 105.6, 106.1]
    frames = {"M15": fib_frame(path), "H4": fib_frame(PATH), "D1": fib_frame(PATH)}
    signal = FibRetracementStrategy(FibRetracementConfig()).evaluate(ctx(), frames)
    assert signal is not None
    assert signal.zone_alert is True
    assert signal.executable is False
    assert "ZONE ALERT" in signal.reason
    setup = find_setup(fib_frame(path), fib_frame(PATH), allow_touched=True)
    assert signal.entry == pytest.approx(setup.entries[0], abs=0.01)


def test_fib_retracement_rejects_against_daily_bias():
    mirror = [220 - p for p in PATH]
    frames = {"M15": fib_frame(mirror + [110, 112, 113.5, 114.4, 113.9]),
              "H4": fib_frame(mirror), "D1": fib_frame(PATH)}  # D1 bullish vs bearish setup
    signal = FibRetracementStrategy(FibRetracementConfig()).evaluate(ctx(), frames)
    assert signal is None


def test_fib_retracement_fixed_lot_option_is_carried():
    path = PATH + [110, 108, 106, 105.5, 106.5, 108.2]
    frames = {"M15": fib_frame(path), "H4": fib_frame(PATH)}
    signal = FibRetracementStrategy(FibRetracementConfig(fixed_lot=0.02)).evaluate(ctx(), frames)
    assert signal is not None
    assert signal.fixed_lot == 0.02


def test_default_registry_builds_both_strategies():
    registry = build_default_strategies()
    assert set(registry) == {"silver_bullet", "fib_retracement"}
    assert registry["silver_bullet"].name == "silver_bullet_mgd"
    assert registry["fib_retracement"].name == "fib_retracement"
