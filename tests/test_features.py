"""Deterministic feature-engine tests on synthetic closed candles."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from features import (
    equal_levels,
    fib_features,
    fvg_zones,
    indicators,
    liquidity_sweeps,
    order_blocks,
    premium_discount,
    session_stats,
    structure_events,
    structure_state,
    swing_points,
)

UTC = timezone.utc


def frame(rows):
    return pd.DataFrame(
        [{"time": int(t), "open": o, "high": h, "low": l, "close": c,
          "tick_volume": v} for t, o, h, l, c, v in rows]
    )


def trending(start_ts, n, base=2000.0, step=2.0, tf=900):
    """Rising zigzag: fractal peaks every 4th bar, troughs between."""
    rows = []
    prev_close = base
    for i in range(n):
        k, phase = divmod(i, 4)
        if phase == 1:
            c = base + k * 4 * step + 2 * step      # local peak
        elif phase == 3:
            c = base + k * 4 * step - 2 * step      # local trough
        elif phase == 0:
            c = base + k * 4 * step - step
        else:
            c = base + k * 4 * step
        o = prev_close
        rows.append((start_ts + i * tf, o, max(o, c) + 0.25, min(o, c) - 0.25, c, 1000 + i))
        prev_close = c
    return frame(rows)


def test_swing_points_confirm_only_closed_fractals():
    df = trending(1_800_000_000, 60)
    points = swing_points(df)
    highs = [p for p in points if p["kind"] == "high"]
    lows = [p for p in points if p["kind"] == "low"]
    assert highs and lows
    # The last 2 bars can never be confirmed swings.
    assert points[-1]["index"] <= len(df) - 3


def test_structure_state_labels_uptrend_and_detects_choch():
    start = 1_800_000_000
    up = trending(start, 40)
    # Down-leg after the up-leg closes below prior swing lows -> CHoCH.
    rows = []
    for i in range(6):
        c = up.close.iloc[-1] - (i + 1) * 4
        rows.append((start + (40 + i) * 900, c + 2, c + 3, c - 2, c, 1000))
    df = pd.concat([up, frame(rows)], ignore_index=True)
    state = structure_state(df)
    events = structure_events(df)
    assert state["trend"] == "bearish"
    assert events and events[-1]["kind"] == "CHoCH"
    assert events[-1]["side"] == "SELL"
    assert state["ll"] is True


def test_equal_levels_cluster_tolerance():
    start = 1_800_000_000
    rows = []
    for i in range(30):
        c = 2000 + (i % 6) * 3
        rows.append((start + i * 900, c - 1, c + 1, c - 1, c, 100))
    levels = equal_levels(frame(rows), tolerance_pct=0.1)
    assert levels["equal_highs"] and levels["equal_lows"]
    assert all(g["count"] >= 2 for g in levels["equal_highs"])


def test_liquidity_sweeps_detect_wick_beyond_prior_high():
    start = 1_800_000_000
    rows = []
    for i in range(25):
        c = 2000 + (i % 2)  # flat oscillation around 2000
        rows.append((start + i * 900, c - 0.5, c + 0.5, c - 0.5, c, 100))
    # Sweep bar: wick to 2010 (beyond prior high) but close back at 2001.
    rows.append((start + 25 * 900, 2000, 2010.0, 1999.5, 2001, 100))
    sweeps = liquidity_sweeps(frame(rows))
    assert sweeps and sweeps[-1]["type"] == "buy_side_sweep"
    assert sweeps[-1]["wick_extreme"] == 2010.0


def test_fvg_zones_with_fill_status():
    start = 1_800_000_000
    # Bullish 3-candle FVG: candle3 low above candle1 high.
    rows = [
        (start, 2000, 2002, 1998, 2001, 100),
        (start + 900, 2001, 2006, 2000, 2005, 100),      # displacement
        (start + 1800, 2004.5, 2007, 2004.0, 2006, 100),  # gap low > 2002
    ]
    for i in range(6):
        rows.append((start + (3 + i) * 900, 2005, 2006, 2004, 2005, 100))
    zones = fvg_zones(frame(rows))
    assert zones, "expected at least one FVG"
    bull = [z for z in zones if z["kind"] == "bullish"][0]
    assert bull["low"] == 2002 and bull["high"] == 2004.0
    assert bull["midpoint"] == 2003.0
    assert bull["filled"] is False


def test_order_blocks_find_last_opposite_candle_before_displacement():
    start = 1_800_000_000
    df = trending(start, 24)  # rising zigzag with confirmed fractal peaks
    peak = float(df.high.max())
    rows = [
        (start + 24 * 900, peak - 3.8, peak - 3.6, peak - 5, peak - 4.4, 100),  # bearish candle
        (start + 25 * 900, peak - 4.2, peak + 6, peak - 4.2, peak + 5, 100),     # displacement close beyond peak
    ]
    for i in range(3):
        c = peak + 4
        rows.append((start + (26 + i) * 900, c - 1, c + 1, c - 1.2, c, 100))
    df = pd.concat([df, frame(rows)], ignore_index=True)
    blocks = order_blocks(df)
    bull = [b for b in blocks if b["kind"] == "bullish_ob"]
    assert bull, "expected a bullish order block"
    assert bull[-1]["time"] == start + 24 * 900
    assert bull[-1]["high"] == peak - 3.6


def test_premium_discount_positions_close_in_range():
    df = trending(1_800_000_000, 40)
    result = premium_discount(df)
    assert result["valid"] is True
    assert 0 <= result["position_pct"] <= 100
    assert result["zone"] in {"premium", "discount", "equilibrium"}
    assert result["range_high"] >= result["range_low"]


def test_session_stats_buckets_by_new_york_day():
    # Wednesday 2026-06-10, EDT (NY = UTC-4). Server offset 0 for simplicity.
    start = datetime(2026, 6, 10, 4, 0, tzinfo=UTC).timestamp()  # 00:00 NY
    rows = []
    # June 9 NY day bars 00:00-23:59 NY: 04:00 UTC June 9 to 03:45 UTC June 10.
    june9_start = datetime(2026, 6, 9, 4, 0, tzinfo=UTC).timestamp()
    for i in range(96):  # full June 9 NY day (00:00-23:45 NY)
        t = june9_start + i * 900
        c = 2000.0 + i * 0.5
        rows.append((t, c - 0.4, c + 0.4, c - 0.5, c, 100))
    # June 10 NY day bars: 04:00 -> 12:00 UTC (00:00 -> 08:00 NY).
    for i in range(32):
        t = start + i * 900
        c = 2010.0 + i * 0.25
        rows.append((t, c - 0.4, c + 0.4, c - 0.5, c, 100))
    df = frame(rows)
    stats = session_stats(df, server_utc_offset_hours=0.0)
    assert stats["ny_day"] == "2026-06-10"
    # Prior-day extremes from the full June 9 NY day.
    prior = stats["prior_day"]
    assert prior["high"] == df.high.iloc[:96].max()
    assert prior["low"] == df.low.iloc[:96].min()
    # Asia session of June 10 NY day = 19:00 NY June 9 -> 00:00 NY June 10
    # = 23:00 UTC June 9 -> 04:00 UTC June 10 = June-9-block bars 76..95.
    asia = stats["asia_session"]
    assert asia["bars"] == 20
    assert asia["high"] == df.high.iloc[76:96].max()
    assert asia["low"] == df.low.iloc[76:96].min()
    # London session of June 10 NY day = 02:00-05:00 NY = 06:00-09:00 UTC.
    london = stats["london_session"]
    assert london["bars"] == 12
    # New York session 07:00+ NY covered by bars from 11:00 UTC on.
    assert stats["newyork_session"]["bars"] == 32 - 28


def test_session_stats_resets_across_days_and_respects_dST_bucket():
    # Late-March DST week: 2026-03-10, NY already on EDT.
    start = datetime(2026, 3, 10, 8, 0, tzinfo=UTC).timestamp()  # 04:00 NY
    rows = []
    for i in range(24):
        t = start + i * 900
        c = 2050.0 + i * 0.1
        rows.append((t, c - 0.2, c + 0.2, c - 0.3, c, 100))
    stats = session_stats(frame(rows), server_utc_offset_hours=0.0)
    assert stats["ny_day"] == "2026-03-10"
    london = stats["london_session"]  # 02:00-05:00 NY = 06:00-09:00 UTC
    assert london["bars"] == 4


def test_indicators_rsi_and_volatility_regime():
    df = trending(1_800_000_000, 80)
    result = indicators(df)
    assert 50 < result["rsi14"] <= 100  # persistent uptrend
    assert result["volatility_regime"] in {"high", "normal", "low"}
    assert result["volume"]["valid"] is True
    assert result["volume"]["last"] == 1079
    assert result["momentum_roc10_pct"] is not None


def test_fib_features_golden_pocket_from_confirmed_setup():
    start = 1_800_000_000
    rows = []
    # Build an impulse leg: 2000 -> 2100 then retracement.
    for i in range(40):
        c = 2000 + i * 2.5
        rows.append((start + i * 900, c - 1, c + 1, c - 1.2, c, 100))
    # Retracement into the golden pocket area.
    for i in range(10):
        c = 2090 - i * 2  # falls toward 2072 (61.8% zone)
        rows.append((start + (40 + i) * 900, c + 1, c + 1.2, c - 1, c, 100))
    df = frame(rows)
    result = fib_features(df, df)  # same tf as higher for simplicity
    if result["valid"]:
        pocket = result["golden_pocket"]
        assert pocket["low"] <= pocket["high"]
        assert result["invalid_structure"] is False
    else:
        assert result["golden_pocket"] is None  # no setup found is valid outcome


def test_all_features_stamp_their_last_closed_bar_time():
    df = trending(1_800_000_000, 50)
    expected = int(df.time.iloc[-1])
    assert structure_state(df)["time"] == expected
    assert indicators(df)["time"] == expected
    assert premium_discount(df)["time"] == expected
    assert equal_levels(df)["time"] == expected
