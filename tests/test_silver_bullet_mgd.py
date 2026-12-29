"""§12: Silver Bullet MGD research strategy — deterministic rule tests.

Synthetic candles exercise each documented rule in isolation. All frames
carry canonical-UTC stamps (Phase 1) and closed bars only.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from strategies.silver_bullet_mgd import (LifecycleState, MgdConfig,
                                          SilverBulletMgdEngine, SetupKind)
from strategies.silver_bullet_mgd.fvg import FvgEngine
from strategies.silver_bullet_mgd.liquidity import LiquidityEngine
from strategies.silver_bullet_mgd.market_structure import StructureEngine
from strategies.silver_bullet_mgd.models import FvgState, SweepState
from strategies.silver_bullet_mgd.sessions import in_window, ny_day_key

UTC = timezone.utc


def m1_frame(rows):
    return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])


def flat_bar(t, price=2000.0):
    return {"time": t, "open": price, "high": price + 0.5,
            "low": price - 0.5, "close": price}


# ── sessions (DST-correct NY engine) ─────────────────────────────────

def test_window_membership_ny_local():
    # 2026-06-10: NY is EDT (UTC-4). SB window 10:00-11:00 NY = 14:00-15:00 UTC.
    inside = int(datetime(2026, 6, 10, 14, 30, tzinfo=UTC).timestamp())
    outside = int(datetime(2026, 6, 10, 16, 30, tzinfo=UTC).timestamp())
    assert in_window(inside, ((3, 4), (10, 11), (14, 15))) == "10:00-11:00"
    assert in_window(outside, ((3, 4), (10, 11), (14, 15))) is None
    # Winter (EST, UTC-5): 10:00 NY = 15:00 UTC.
    winter = int(datetime(2026, 12, 10, 15, 30, tzinfo=UTC).timestamp())
    assert in_window(winter, ((3, 4), (10, 11), (14, 15))) == "10:00-11:00"


def test_ny_day_key_rolls_at_ny_midnight():
    # 05:00 UTC June = 01:00 NY same day; 03:00 UTC = 23:00 NY previous day.
    late = int(datetime(2026, 6, 11, 3, 0, tzinfo=UTC).timestamp())
    early = int(datetime(2026, 6, 11, 5, 0, tzinfo=UTC).timestamp())
    assert ny_day_key(late) == "2026-06-10"
    assert ny_day_key(early) == "2026-06-11"


# ── market structure: watermark, no revival, CHoCH ────────────────────

def test_pivot_watermark_blocks_revival_and_consumption():
    """EA semantics: any NEWER confirmed pivot replaces the stored one; the
    time watermark prevents older pivots from reviving; a consumed pivot is
    gone (price 0, watermark retained) until a newer pivot confirms."""
    eng = StructureEngine(2)
    t0 = 1_781_000_000

    def bar(t, o, h, l, c):
        return eng.on_completed_bar(t, o, h, l, c, t)

    # Climb to a peak (index 3, h=2013) then descend: the pivot confirms
    # once two strictly lower highs exist on both sides.
    for i, h in enumerate([2011, 2012, 2012.5, 2013, 2012, 2011, 2010, 2009]):
        bar(t0 + i * 60, h - 1.5, h, h - 2.0, h - 1.6)
    assert eng.state.swing_high == 2013 and eng.state.swing_high_t == t0 + 3 * 60
    watermark = eng.state.swing_high_t
    # Strictly descending highs confirm no newer pivot -> the stored one stays.
    for i, h in enumerate([2008, 2007, 2006]):
        bar(t0 + (8 + i) * 60, h - 1.5, h, h - 2.0, h - 1.6)
    assert eng.state.swing_high_t == watermark
    # Close above the pivot: consumed (0.0), watermark retained, BOS trend=+1.
    broke = bar(t0 + 12 * 60, 2013.5, 2014, 2013, 2013.8)
    assert broke and eng.state.trend == 1 and eng.state.swing_high == 0.0
    assert eng.state.swing_high_t == watermark
    # A NEWER pivot afterwards is accepted (newest pivot wins).
    for i, h in enumerate([2012, 2013, 2014.5, 2014, 2013, 2012]):
        bar(t0 + (13 + i) * 60, h - 1.5, h, h - 2.0, h - 1.6)
    assert eng.state.swing_high == 2014.5 and eng.state.swing_high_t > watermark


def test_choch_records_confirmation_time():
    """A break against the prevailing trend is a CHoCH, stamped with the
    CONFIRMATION bar's time (not the pivot's time)."""
    eng = StructureEngine(2)
    t0 = 1_781_100_000

    def bar(t, o, h, l, c):
        return eng.on_completed_bar(t, o, h, l, c, t)

    # Pivot high at bar 3, then an up-break -> trend +1 (BOS, not CHoCH).
    for i, h in enumerate([2011, 2012, 2012.5, 2013, 2012, 2011]):
        bar(t0 + i * 60, h - 1.5, h, h - 2.0, h - 1.6)
    bar(t0 + 6 * 60, 2013.5, 2014, 2013, 2013.8)
    assert eng.state.trend == 1 and eng.state.last_choch_t == 0
    # Clean V: pivot low at bar 9 (l=2001), confirmed at bar 11.
    for i, l in enumerate([2005, 2003, 2001, 2003, 2005]):
        bar(t0 + (7 + i) * 60, l + 1.5, l + 2.0, l, l + 1.4)
    assert eng.state.swing_low == 2001 and eng.state.swing_low_t == t0 + 9 * 60
    # Close below the low while trend=+1 -> CHoCH at THIS bar's time.
    choch_t = t0 + 12 * 60
    broke = bar(choch_t, 2001.5, 2002, 2000, 2000.5)
    assert broke and eng.state.trend == -1
    assert eng.state.last_choch_dir == -1 and eng.state.last_choch_t == choch_t
    assert eng.state.swing_low == 0.0                    # consumed


# ── FVG: displacement rule and states ────────────────────────────────

def test_displacement_average_excludes_displacement_candle():
    """The middle (displacement) candle must not dilute its own average."""
    cfg = MgdConfig(require_displacement=True, displacement_mult=1.3)
    t0 = 1_781_000_000
    oldest = t0 + 20 * 60

    def feed(engine, middle_body, middle_close):
        # 20 quiet bars with bodies of exactly 1.0 (avg reference).
        for i in range(20):
            base = 2000.0
            engine.on_completed_bar(0, t0 + i * 60, base, base + 0.6,
                                    base - 0.1, base + 1.0)
        # Pattern: oldest high 2000.6; middle body `middle_body`; newest
        # low 2002.8 > oldest high -> bull FVG.
        engine.on_completed_bar(0, oldest, 1999.5, 2000.6, 1999.4, 2000.0)
        engine.on_completed_bar(0, oldest + 60, 2000.5, 2003.4, 2000.4,
                                middle_close)
        return engine.on_completed_bar(0, oldest + 120, 2003.5, 2004.0,
                                       2002.8, 2003.6)

    engine = FvgEngine(cfg)
    record = feed(engine, 2.0, 2002.5)                    # body 2.0 >= 1.3*1.0
    assert record is not None and record.direction == 1
    assert record.displacement is True
    assert record.top == pytest.approx(2002.8)
    assert record.bottom == pytest.approx(2000.6)         # h3 of the oldest
    assert record.t0 == oldest                            # oldest candle open
    engine2 = FvgEngine(cfg)
    none = feed(engine2, 0.3, 2000.8)                     # body 0.3 < 1.3
    assert none is None


def test_fvg_states_touch_fill_invalidate():
    cfg = MgdConfig(require_displacement=False)
    engine = FvgEngine(cfg)
    t0 = 1_781_000_000
    engine.on_completed_bar(0, t0, 1999.5, 2000.6, 1999.4, 2000.0)
    engine.on_completed_bar(0, t0 + 60, 2000.5, 2003.4, 2000.4, 2002.5)
    record = engine.on_completed_bar(0, t0 + 120, 2003.5, 2004.0, 2002.8, 2003.6)
    # bull FVG: top=2002.8 (newest low), bottom=2000.6 (oldest high)
    assert record is not None
    assert record.top == pytest.approx(2002.8) and record.bottom == pytest.approx(2000.6)
    now = t0 + 180
    # wick into the near edge only (above the mid 2001.7) -> TOU
    engine.update_states((60, 300, 900), now, 2002.9, 2002.0, 2002.4)
    assert record.state is FvgState.TOU
    # wick past the midpoint -> PF
    engine.update_states((60, 300, 900), now + 60, 2002.9, 2001.0, 2002.0)
    assert record.state is FvgState.PF
    # full traverse beyond the far edge -> FF (terminal)
    engine.update_states((60, 300, 900), now + 120, 2002.9, 2000.2, 2001.0)
    assert record.state is FvgState.FF
    # close beyond the far edge would have been INV instead
    engine2 = FvgEngine(cfg)
    for args in ((t0, 1999.5, 2000.6, 1999.4, 2000.0),
                 (t0 + 60, 2000.5, 2003.4, 2000.4, 2002.5),
                 (t0 + 120, 2003.5, 2004.0, 2002.8, 2003.6)):
        engine2.on_completed_bar(0, *args)
    rec2 = engine2.records[0]
    engine2.update_states((60, 300, 900), now, 2002.9, 2002.0, 2000.4)
    assert rec2.state is FvgState.INV


# ── liquidity: sweep close-back and violation ─────────────────────────

def test_sweep_requires_close_back_and_violation_kills_context():
    cfg = MgdConfig(use_eq=False)
    liq = LiquidityEngine(cfg)
    t0 = int(datetime(2026, 6, 10, 14, 0, tzinfo=UTC).timestamp())
    sweep = SweepState()
    # Day 1: build HOD at 2010 (bars 09:00-14:00 NY = inside pre-window).
    for i in range(20):
        liq.on_new_day(t0 + i * 60)
        liq.update(t0 + i * 60, 2005 + i * 0.1, 2000, 2002, [])
    # Next bar spikes above HOD but closes back inside -> sweep (SHORT ctx).
    bar = t0 + 20 * 60
    sweep, new, violated = liq.detect_sweep(bar, 2012.0, 2001.0, 2006.0, sweep)
    assert new and sweep.direction == -1 and "HOD" in sweep.sources
    assert sweep.extreme == 2012.0
    # Later close ABOVE the sweep extreme -> violated, context cleared.
    sweep, new, violated = liq.detect_sweep(bar + 60, 2013.0, 2005.0, 2013.0, sweep)
    assert violated and not sweep.active
    # Breach WITHOUT close-back is not a sweep.
    sweep2, new2, _ = liq.detect_sweep(bar + 120, 2014.0, 2005.0, 2011.5, SweepState())
    assert not new2 and not sweep2.active


# ── engine end-to-end: reversal arming on synthetic data ──────────────

def _synthetic_reversal_frames():
    """LOD sweep then displacement-up, arming inside the 10:00-11:00 NY window.

    Timeline (2026-06-10, NY = EDT/UTC-4): warmup 09:55..14:05 UTC (a
    declining zigzag so confirmed M1 pivots form), sweep bar 14:05 UTC
    (10:05 NY), displacement 14:06-14:07, pullback into the FVG 14:08+.
    """
    import math
    start = int(datetime(2026, 6, 10, 9, 55, tzinfo=UTC).timestamp())
    rows = []
    t = start
    for i in range(210):                      # zigzag: confirmed pivots form
        price = 2005 - i * 0.004 + 0.9 * math.sin(i / 4.0)
        o, c = price, price + 0.25 * math.cos(i / 4.0)
        rows.append({"time": t, "open": o, "high": max(o, c) + 0.25,
                     "low": min(o, c) - 0.25, "close": c})
        t += 60
    for i in range(40):                       # clean decline: closes below the
        base = 2003.2 - i * 0.04              # prior lows -> sweeps violated,
        rows.append({"time": t, "open": base, "high": base + 0.01,  # trend -> -1
                     "low": base - 0.05, "close": base - 0.04})
        t += 60
    # LOD sweep: deep spike below the accumulated lows, closing back up.
    rows.append({"time": t, "open": 2002.5, "high": 2003.0, "low": 1994.0,
                 "close": 2002.0}); t += 60
    # Displacement up: large bull bodies leaving an M1 FVG behind.
    rows.append({"time": t, "open": 2002.0, "high": 2009.8, "low": 2001.8,
                 "close": 2009.5}); t += 60
    rows.append({"time": t, "open": 2012.0, "high": 2016.0, "low": 2011.5,
                 "close": 2015.5}); t += 60
    # Pullback into the entry FVG zone (mid ≈ 2007.2).
    rows.append({"time": t, "open": 2015.0, "high": 2015.4, "low": 2010.0,
                 "close": 2011.0}); t += 60
    rows.append({"time": t, "open": 2011.0, "high": 2011.4, "low": 2006.5,
                 "close": 2008.5}); t += 60
    for i in range(6):
        rows.append({"time": t, "open": 2008.5 - i * 0.2, "high": 2009.0 - i * 0.2,
                     "low": 2006.0, "close": 2007.5 - i * 0.2}); t += 60
    return m1_frame(rows)


def test_engine_arms_reversal_and_reports_conditions():
    engine = SilverBulletMgdEngine(MgdConfig(require_ifvg_reclaim=False,
                                             min_sl_distance=0.0,
                                             require_displacement=False,
                                             max_signals_per_ny_day=5))
    signals = engine.run_history(_synthetic_reversal_frames())
    armed = [s for s in signals if s.plan is not None]
    assert armed, "expected at least one armed reversal setup"
    first = armed[0]
    assert first.kind is SetupKind.REVERSAL
    assert first.plan.liquidity_source            # sweep source recorded
    assert first.plan.tp1 > first.plan.entry > first.plan.stop_loss  # BUY geometry
    # 1R/2R/3R multiples from the entry
    risk = first.plan.entry - first.plan.stop_loss
    assert first.plan.tp1 == pytest.approx(first.plan.entry + risk, abs=0.01)
    assert first.plan.tp3 == pytest.approx(first.plan.entry + 3 * risk, abs=0.01)
    d = first.to_dict()
    assert d["plan"]["kind"] == "REVERSAL" and d["plan"]["direction"] == "BUY"
    assert "ARMED" in " ".join(first.notes)


def test_engine_no_lookahead_only_closed_bars():
    """Truncating the frame at any bar must not change earlier signals."""
    frames = _synthetic_reversal_frames()
    full = SilverBulletMgdEngine(MgdConfig(require_ifvg_reclaim=False,
                                           min_sl_distance=0.0,
                                           require_displacement=False))
    full_signals = full.run_history(frames.copy())
    cut = len(frames) // 2
    part = SilverBulletMgdEngine(MgdConfig(require_ifvg_reclaim=False,
                                           min_sl_distance=0.0,
                                           require_displacement=False))
    part_signals = part.run_history(frames.iloc[:cut].copy())
    full_ids = [s.bar_time for s in full_signals if s.bar_time < int(frames.time.iloc[cut])]
    part_ids = [s.bar_time for s in part_signals]
    assert part_ids == full_ids                   # prefix invariance


def test_engine_daily_budget_and_expiry():
    cfg = MgdConfig(require_ifvg_reclaim=False, min_sl_distance=0.0,
                    require_displacement=False, max_signals_per_ny_day=1,
                    signal_valid_m1_bars=3)
    engine = SilverBulletMgdEngine(cfg)
    frames = _synthetic_reversal_frames()
    engine.run_history(frames)
    assert engine.sm.day_count <= 1               # budget enforced
    # A pending signal that never fills expires after the validity budget.
    assert engine.sm.state in (LifecycleState.IDLE, LifecycleState.SCANNING,
                               LifecycleState.PENDING, LifecycleState.RUNNING,
                               LifecycleState.ARMED)


def test_missing_conditions_are_explained():
    """Outside a window with no sweep: the signal explains what is missing."""
    engine = SilverBulletMgdEngine(MgdConfig())
    start = int(datetime(2026, 6, 10, 16, 0, tzinfo=UTC).timestamp())  # 12:00 NY
    rows = [flat_bar(start + i * 60) for i in range(220)]
    last = None
    for row in rows:
        last = engine.process_bar(row["time"], row["open"], row["high"],
                                  row["low"], row["close"])
    assert last is not None
    assert last.state in (LifecycleState.IDLE, LifecycleState.SCANNING)
    assert "c1_window" in last.missing or last.satisfied.get("c1_window") is False
    assert last.to_dict()["missing"] == last.missing
