"""Silver Bullet MGD strategy (spec 8A).

Checklist, evaluated on closed candles only:
1. Time: inside a New York Silver Bullet window (03:00-04:00, 10:00-11:00,
   14:00-15:00 NY, DST-correct via the tz database, never fixed offsets).
2. Direction: M15 and M5 structural bias agree.
3. Liquidity: a sweep of sell-side liquidity (for BUY) beyond prior lows,
   below LOD / Asia low / PDL where those levels exist; mirrored for SELL.
4. Entry: unfilled M1 FVG created after the sweep; limit at its midpoint.
5. Stop: beyond the sweep wick extreme plus a small ATR buffer.
6. Targets: TP1=1R, TP2=2R, TP3=3R; partials 50/30/20; BE after TP1.
7. Daily cap: at most 5 trades per New York day.
"""
from __future__ import annotations

from features import fvg_zones, liquidity_sweeps, session_stats
from fib import last_break
from rules import atr
from timezones import ny_day_key, silver_bullet_window
from strategies.base import SilverBulletConfig, StrategyContext, StrategySignal


class SilverBulletStrategy:
    name = "silver_bullet_mgd"

    def __init__(self, config: SilverBulletConfig | None = None):
        self.cfg = config or SilverBulletConfig()

    def _bias(self, *frames):
        sides = []
        for frame in frames:
            if frame is None:
                return None
            break_event = last_break(frame)
            if break_event is None:
                return None
            sides.append(break_event.side)
        if self.cfg.require_m15_m5_agreement and len(set(sides)) != 1:
            return None
        return sides[0]

    def evaluate(self, ctx: StrategyContext, frames: dict) -> StrategySignal | None:
        window = silver_bullet_window(ctx.now)
        if window is None:
            return None
        m1, m5, m15 = frames.get("M1"), frames.get("M5"), frames.get("M15")
        if m1 is None or m5 is None or m15 is None or len(m1) < 30:
            return None
        if ctx.trades_today >= self.cfg.max_trades_per_ny_day:
            return None

        bias = self._bias(m15, m5)
        if bias is None:
            return None
        buy = bias == "BUY"

        day = session_stats(m1)   # canonical UTC stamps (P0): no offset
        current = day.get("current_day") or {}
        hod, lod = current.get("high"), current.get("low")
        prior = day.get("prior_day") or {}
        pdh, pdl = prior.get("high"), prior.get("low")
        asia = day.get("asia_session") or {}
        asia_high, asia_low = asia.get("high"), asia.get("low")

        sweeps = liquidity_sweeps(m1, self.cfg.sweep_lookback_bars)
        wanted = "sell_side_sweep" if buy else "buy_side_sweep"
        matching = [s for s in sweeps if s["type"] == wanted]
        if not matching:
            return None
        sweep = matching[-1]

        if buy:
            key_levels = [level for level in (lod, pdl, asia_low) if level is not None]
            if not key_levels or sweep["wick_extreme"] > min(key_levels):
                return None  # sweep did not trade below a meaningful liquidity level
        else:
            key_levels = [level for level in (hod, pdh, asia_high) if level is not None]
            if not key_levels or sweep["wick_extreme"] < max(key_levels):
                return None

        zones = fvg_zones(m1, self.cfg.fvg_lookback_bars)
        wanted_gap = "bullish" if buy else "bearish"
        gaps = [z for z in zones if z["kind"] == wanted_gap and not z["filled"]
                and z["time"] >= sweep["time"]]
        if not gaps:
            return None
        gap = gaps[-1]

        entry = gap["midpoint"]
        atr_m1 = atr(m1)
        stop = (sweep["wick_extreme"] - self.cfg.sl_buffer_atr * atr_m1 if buy
                else sweep["wick_extreme"] + self.cfg.sl_buffer_atr * atr_m1)
        risk = (entry - stop) if buy else (stop - entry)
        if risk <= 0:
            return None
        direction = 1 if buy else -1
        tp1, tp2, tp3 = (entry + direction * m * risk for m in self.cfg.tp_multiples)
        day_key = ny_day_key(ctx.now)
        evidence = (
            f"NY window {window} (DST-correct)",
            f"{wanted} at {sweep['wick_extreme']:.2f} below {min(key_levels):.2f}"
            if buy else
            f"{wanted} at {sweep['wick_extreme']:.2f} above {max(key_levels):.2f}",
            f"unfilled {wanted_gap} FVG [{gap['low']:.2f}, {gap['high']:.2f}] midpoint entry",
            f"M15/M5 bias {bias}; TP1/2/3 = {self.cfg.tp_multiples}",
        )
        return StrategySignal(
            strategy=self.name,
            side=bias,
            entry_type="LIMIT",
            entry=round(entry, 3),
            stop_loss=round(stop, 3),
            take_profits=(round(tp1, 3), round(tp2, 3), round(tp3, 3)),
            partial_ratios=self.cfg.partial_ratios,
            break_even_after_tp1=True,
            ny_day_key=day_key,
            session_window=window,
            reason=f"Silver Bullet {window} NY: liquidity sweep + FVG midpoint entry",
            evidence=evidence,
        )
