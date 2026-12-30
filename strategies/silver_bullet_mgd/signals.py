"""Reversal and continuation checklists (§12.D) — two independent models.

Every condition is reported (satisfied + missing), producing either a
PlanDraft (research metadata only) or a structured explanation of why the
setup is not armed yet (§12.H: explain satisfied AND missing conditions).
"""
from __future__ import annotations

from .fvg import FvgEngine, TF_SECONDS
from .ifvg import IfvgEngine
from .liquidity import LiquidityEngine
from .market_structure import StructureEngine
from .models import MgdConfig, PlanDraft, SetupKind, SweepState
from .sessions import in_window


def _plan(kind: SetupKind, direction: int, entry: float, sl: float,
          zone_top: float, zone_bottom: float, cfg: MgdConfig,
          liquidity: str, engine: int, key: int) -> tuple[PlanDraft, str | None]:
    risk = abs(entry - sl)
    if risk <= 0:
        return None, "zero risk distance"                    # type: ignore[return-value]
    if cfg.min_sl_distance > 0 and risk < cfg.min_sl_distance:
        return None, (f"SL distance {risk:.2f} below minimum "
                      f"{cfg.min_sl_distance:.2f}")           # type: ignore[return-value]
    sign = 1 if direction == 1 else -1
    return PlanDraft(
        kind=kind, direction=direction, entry=entry, stop_loss=sl, risk=risk,
        tp1=entry + sign * risk * cfg.tp_multiples[0],
        tp2=entry + sign * risk * cfg.tp_multiples[1],
        tp3=entry + sign * risk * cfg.tp_multiples[2],
        zone_top=zone_top, zone_bottom=zone_bottom,
        liquidity_source=liquidity, engine=engine, key=key), None


def evaluate_reversal(cfg: MgdConfig, liquidity: LiquidityEngine,
                      structure: list[StructureEngine], fvg: FvgEngine,
                      ifvg: IfvgEngine, sweep: SweepState, bar_utc: int,
                      high: float, low: float, close: float):
    """Checklist c1..c6. Returns (satisfied, missing, draft, reject_reason)."""
    satisfied: dict[str, bool] = {}
    window = in_window(bar_utc, cfg.windows)
    satisfied["c1_window"] = window is not None
    satisfied["c2_sweep"] = sweep.active
    entry = None
    if sweep.active:
        # Prefer the M1 entry FVG (finer entry), then any engine.
        entry = fvg.newest_valid(sweep.direction, engine=0,
                                 not_before=sweep.t0,
                                 require_displacement=cfg.require_displacement)
        if entry is None:
            entry = fvg.newest_valid(sweep.direction, not_before=sweep.t0,
                                     require_displacement=cfg.require_displacement)
    satisfied["c3_entry_fvg"] = entry is not None
    # c4: CHoCH confirmed AFTER the sweep, in the sweep direction (M1 or M5).
    choch_ok = False
    if sweep.active:
        for eng in (0, 1):
            st = structure[eng].state
            if st.last_choch_dir == sweep.direction and st.last_choch_t >= sweep.t0:
                choch_ok = True
    satisfied["c4_choch_after_sweep"] = choch_ok
    # c5: IFVG serving the direction, created after the sweep, reclaimed
    # (or the entry mid already touched) when required. When the reclaim
    # requirement is disabled the condition is satisfied outright (EA:
    # c5 = !InpReqBrk || (brkExists && (...))).
    zone, reclaimed = ifvg.serving(sweep.direction, sweep.t0) if sweep.active \
        else (None, False)
    touched_mid = bool(entry is not None and (
        (low <= entry.mid) if sweep.direction == 1 else (high >= entry.mid)))
    if cfg.require_ifvg_reclaim:
        c5 = zone is not None and (reclaimed or touched_mid)
    else:
        c5 = True
    satisfied["c5_ifvg_reclaim"] = c5
    # c6: price back inside the entry zone (wick to mid, close holds zone).
    c6 = False
    if entry is not None and sweep.active:
        c6 = ((high >= entry.mid and close <= entry.top) if sweep.direction == -1
              else (low <= entry.mid and close >= entry.bottom))
    satisfied["c6_price_in_zone"] = c6

    missing = [name for name, ok in satisfied.items() if not ok]
    draft, reject = None, None
    if all(satisfied.values()) and entry is not None:
        sign = 1 if sweep.direction == 1 else -1
        sl = sweep.extreme - sign * cfg.sl_buffer
        draft, reject = _plan(SetupKind.REVERSAL, sweep.direction, entry.mid, sl,
                              entry.top, entry.bottom, cfg, sweep.sources,
                              entry.engine, entry.t0)
    return satisfied, missing, draft, reject


def evaluate_continuation(cfg: MgdConfig, structure: list[StructureEngine],
                          fvg: FvgEngine, sweep: SweepState, bar_utc: int,
                          high: float, low: float, close: float, day_start: int,
                          is_used, require_fresh_trend: bool = True):
    """Checklist c1c..c3c. Returns (satisfied, missing, draft, reject_reason,
    selected_key)."""
    satisfied: dict[str, bool] = {}
    window = in_window(bar_utc, cfg.windows)
    satisfied["c1_window"] = window is not None or not cfg.require_window_for_continuation
    # c2: a fresh 5m/15m trend established today.
    trends = []
    for eng in (1, 2):
        st = structure[eng].state
        fresh = st.trend != 0 and (not require_fresh_trend or st.last_break_t >= day_start)
        if fresh:
            trends.append(eng)
    satisfied["c2_htf_trend_today"] = bool(trends)
    # c3: eligible FVG of the engine trend, price inside it now, not used.
    selected = None
    key = 0
    if trends and not sweep.active:
        for eng in trends:
            trend = structure[eng].state.trend
            for record in reversed(fvg.records):
                if record.engine != eng or record.direction != trend:
                    continue
                if record.state.value > 2:                    # ≤ PF
                    continue
                k = record.t0 * 10 + eng * 2 + (1 if trend == 1 else 0)
                inside = ((low <= record.top and close >= record.bottom) if trend == 1
                          else (high >= record.bottom and close <= record.top))
                if inside and not is_used(k):
                    selected, key = record, k
                    break
            if selected is not None:
                break
    satisfied["c3_fvg_pullback"] = selected is not None
    missing = [name for name, ok in satisfied.items() if not ok]
    draft, reject = None, None
    if all(satisfied.values()) and selected is not None:
        sl = (selected.bottom - cfg.sl_buffer if selected.direction == 1
              else selected.top + cfg.sl_buffer)
        draft, reject = _plan(SetupKind.CONTINUATION, selected.direction,
                              selected.mid, sl, selected.top, selected.bottom,
                              cfg, "", selected.engine, selected.t0)
    return satisfied, missing, draft, reject, key
