"""Deterministic market-structure, liquidity and indicator feature engine.

Every function consumes ONLY closed candles supplied by the caller, stamps its
output with the last closed bar time, and returns validity flags instead of
fabricating values (spec section 5).

CANONICAL UTC TIMESTAMP CONTRACT (P0): every candle timestamp that leaves
MarketData.candles() is canonical UTC epoch seconds — raw broker stamps
(UTC epoch OR server wall-clock) are normalized exactly once by
broker_time.BrokerClock inside the market-data layer. Downstream code must
NEVER subtract server_utc_offset_hours from these timestamps again. Session
features bucket canonical UTC instants by the DST-correct New York day
(ZoneInfo "America/New_York"), so session highs/lows reset at NY midnight.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from fib import find_setup
from timezones import UTC

WING = 2  # fractal confirmation wing on each side


def _closed(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("empty frame")
    return df


def bar_utc_time(ts: int) -> datetime:
    """Interpret a candle timestamp as the canonical UTC epoch it already is.

    Pre-P0 this helper subtracted the broker offset (the old raw-wall-clock
    contract). Candle timestamps are normalized to UTC inside
    MarketData.candles(); subtracting an offset here would shift every
    session boundary by 2-3 hours on wall-clock brokers. There is
    deliberately NO offset parameter so the defect cannot be reintroduced.
    """
    return datetime.fromtimestamp(int(ts), tz=UTC)


def canonical_bar_display(ts: int) -> str:
    """Explicit-UTC ISO display string for a canonical UTC candle timestamp.

    Operator-facing display helper (dashboard). For Jordanian local display
    use timezones.amman_time(bar_utc_time(ts)) instead — never a fixed
    offset, and never the broker offset.
    """
    return datetime.fromtimestamp(int(ts), tz=UTC).isoformat(timespec="minutes")


def swing_points(df: pd.DataFrame, wing: int = WING) -> list[dict]:
    """Confirmed fractal swings (excludes the last `wing` unconfirmed bars)."""
    _closed(df)
    h, l = df.high.to_numpy(), df.low.to_numpy()
    t = df.time.to_numpy()
    points = []
    for p in range(wing, len(df) - wing):
        window = slice(p - wing, p + wing + 1)
        if h[p] == h[window].max():
            points.append({"kind": "high", "index": p, "price": float(h[p]), "time": int(t[p])})
        if l[p] == l[window].min():
            points.append({"kind": "low", "index": p, "price": float(l[p]), "time": int(t[p])})
    return points


def structure_events(df: pd.DataFrame, wing: int = WING) -> list[dict]:
    """BOS/CHoCH events from closes beyond the latest unbroken fractal swings."""
    _closed(df)
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    t = df.time.to_numpy()
    high = low = None
    events = []
    last_side = None
    for i in range(2 * wing, len(df)):
        p = i - wing
        window = slice(p - wing, i + 1)
        if h[p] == h[window].max():
            high = p
        if l[p] == l[window].min():
            low = p
        if high is not None and c[i] > h[high]:
            side, swing, high = "BUY", high, None
        elif low is not None and c[i] < l[low]:
            side, swing, low = "SELL", low, None
        else:
            continue
        events.append({
            "kind": "CHoCH" if last_side and last_side != side else "BOS",
            "side": side,
            "bar_index": i,
            "time": int(t[i]),
            "broken_level": float(h[swing]) if side == "BUY" else float(l[swing]),
        })
        last_side = side
    return events


def structure_state(df: pd.DataFrame) -> dict:
    """HH/HL vs LH/LL labeling plus the latest structural event."""
    points = swing_points(df)
    highs = [p for p in points if p["kind"] == "high"]
    lows = [p for p in points if p["kind"] == "low"]
    events = structure_events(df)
    hh = hl = lh = ll = False
    if len(highs) >= 2:
        hh = highs[-1]["price"] > highs[-2]["price"]
        lh = not hh
    if len(lows) >= 2:
        hl = lows[-1]["price"] > lows[-2]["price"]
        ll = not hl
    trend = "ranging"
    if hh and hl:
        trend = "bullish"
    elif lh and ll:
        trend = "bearish"
    return {
        "time": int(df.time.iloc[-1]),
        "trend": trend,
        "hh": hh, "hl": hl, "lh": lh, "ll": ll,
        "last_event": events[-1] if events else None,
        "last_swing_high": highs[-1]["price"] if highs else None,
        "last_swing_low": lows[-1]["price"] if lows else None,
    }


def equal_levels(df: pd.DataFrame, tolerance_pct: float = 0.05) -> dict:
    """Equal highs / equal lows (liquidity pools) within a percent tolerance."""
    points = swing_points(df)
    def clusters(kind):
        values = sorted(p["price"] for p in points if p["kind"] == kind)
        groups = []
        for value in values:
            if groups and abs(value - groups[-1][0]) / groups[-1][0] * 100 <= tolerance_pct:
                groups[-1].append(value)
            else:
                groups.append([value])
        return [{"level": round(float(g[0]), 3), "count": len(g)}
                for g in groups if len(g) >= 2]
    return {"time": int(df.time.iloc[-1]),
            "equal_highs": clusters("high"), "equal_lows": clusters("low")}


def liquidity_sweeps(df: pd.DataFrame, lookback: int = 20) -> list[dict]:
    """Wicks beyond prior swing extremes that close back inside (liquidity grabs)."""
    _closed(df)
    sweeps = []
    for i in range(max(WING + 1, len(df) - lookback), len(df)):
        past = df.iloc[max(0, i - lookback):i - 1]
        if past.empty:
            continue
        prior_high, prior_low = float(past.high.max()), float(past.low.min())
        row = df.iloc[i]
        if row.high > prior_high and row.close < prior_high:
            sweeps.append({"time": int(row.time), "type": "buy_side_sweep",
                           "level": prior_high, "wick_extreme": float(row.high)})
        if row.low < prior_low and row.close > prior_low:
            sweeps.append({"time": int(row.time), "type": "sell_side_sweep",
                           "level": prior_low, "wick_extreme": float(row.low)})
    return sweeps


def fvg_zones(df: pd.DataFrame, lookback: int = 30) -> list[dict]:
    """Three-candle fair value gaps with fill status and midpoints."""
    _closed(df)
    h, l, t = df.high.to_numpy(), df.low.to_numpy(), df.time.to_numpy()
    zones = []
    for i in range(max(2, len(df) - lookback), len(df)):
        if l[i] > h[i - 2]:       # bullish gap
            kind, near, far = "bullish", float(l[i]), float(h[i - 2])
        elif h[i] < l[i - 2]:     # bearish gap
            kind, near, far = "bearish", float(h[i]), float(l[i - 2])
        else:
            continue
        later = df.iloc[i + 1:]
        filled = bool((later.low < near).any() if kind == "bullish" else (later.high > near).any())
        zones.append({"time": int(t[i]), "kind": kind, "low": round(min(near, far), 3),
                      "high": round(max(near, far), 3), "midpoint": round((near + far) / 2, 3),
                      "filled": filled})
    return zones


def order_blocks(df: pd.DataFrame, lookback: int = 40) -> list[dict]:
    """Last opposite candle before a displacement close beyond structure."""
    _closed(df)
    events = structure_events(df)
    blocks = []
    for event in events[-5:]:
        i = event["bar_index"]
        for j in range(i - 1, max(1, i - lookback) - 1, -1):
            o, c = float(df.open.iloc[j]), float(df.close.iloc[j])
            bearish_candle = c < o
            if event["side"] == "BUY" and bearish_candle:
                kind = "bullish_ob"
            elif event["side"] == "SELL" and not bearish_candle:
                kind = "bearish_ob"
            else:
                continue
            later = df.iloc[i + 1:]
            zone_low, zone_high = float(df.low.iloc[j]), float(df.high.iloc[j])
            mitigated = bool((later.low <= zone_high).any() if kind == "bullish_ob"
                             else (later.high >= zone_low).any())
            blocks.append({"time": int(df.time.iloc[j]), "kind": kind,
                           "low": zone_low, "high": zone_high, "mitigated": mitigated})
            break
    return blocks


def premium_discount(df: pd.DataFrame) -> dict:
    """Dealing-range position: premium / discount / equilibrium."""
    state = structure_state(df)
    high, low = state["last_swing_high"], state["last_swing_low"]
    close = float(df.close.iloc[-1])
    if high is None or low is None or high <= low:
        return {"time": int(df.time.iloc[-1]), "valid": False}
    equilibrium = (high + low) / 2
    position = (close - low) / (high - low)
    return {"time": int(df.time.iloc[-1]), "valid": True, "range_high": float(high),
            "range_low": float(low), "equilibrium": round(equilibrium, 3),
            "position_pct": round(position * 100, 1),
            "zone": "premium" if position > 0.5 else "discount" if position < 0.5 else "equilibrium"}


def session_stats(df: pd.DataFrame) -> dict:
    """Day/week/session extremes keyed to DST-correct New York calendar days.

    Input contract (P0): `df.time` holds canonical UTC epoch seconds as
    returned by MarketData.candles(). No broker offset is accepted or
    applied — normalization happened exactly once, upstream.

    Conventions: PDH/PDL = prior NY day extremes; PWH/PWL = prior NY week;
    Asia range = the most recent 19:00->00:00 NY window (anchored the previous
    evening when we are inside a New York trading day); London and New York
    session stats cover the current NY day's windows completed so far.
    """
    from datetime import date as _date

    from timezones import ny_time, session_bounds_utc

    _closed(df)
    utc_index = [bar_utc_time(int(ts)) for ts in df.time.to_numpy()]
    frame = df.copy()
    frame["utc"] = utc_index
    frame["ny_day"] = [ny_time(value).strftime("%Y-%m-%d") for value in frame["utc"]]
    days = list(dict.fromkeys(frame.ny_day))  # ordered unique day keys
    last_day_key = days[-1]
    last_day = _date(*(int(x) for x in last_day_key.split("-")))
    last_utc = frame["utc"].iloc[-1]

    def extremes(mask) -> dict | None:
        part = frame[mask]
        if part.empty:
            return None
        return {"high": float(part.high.max()), "low": float(part.low.min()),
                "bars": int(len(part))}

    stats = {"time": int(df.time.iloc[-1]), "ny_day": last_day_key,
             "current_day": extremes(frame.ny_day == last_day_key)}

    if len(days) >= 2:
        stats["prior_day"] = extremes(frame.ny_day == days[-2])   # PDH/PDL
    week_days = days[-8:-1] if len(days) >= 8 else []
    if week_days:
        stats["prior_week"] = extremes(frame.ny_day.isin(week_days))  # PWH/PWL

    # Asia range: most recent started 19:00->00:00 NY window.
    asia_anchor = last_day if ny_time(last_utc).hour >= 19 else last_day - _timedelta_days(1)
    asia_start, asia_end = session_bounds_utc(asia_anchor, 19, 24)
    asia = extremes((frame["utc"] >= asia_start) & (frame["utc"] < asia_end))
    if asia:
        stats["asia_session"] = asia

    london_start, london_end = session_bounds_utc(last_day, 2, 5)
    london = extremes((frame["utc"] >= london_start) & (frame["utc"] < london_end))
    if london:
        stats["london_session"] = london

    ny_start, ny_end = session_bounds_utc(last_day, 7, 17)
    newyork = extremes((frame["utc"] >= ny_start) & (frame["utc"] < ny_end))
    if newyork:
        stats["newyork_session"] = newyork
    return stats


def _timedelta_days(n: int):
    from datetime import timedelta
    return timedelta(days=n)


def indicators(df: pd.DataFrame) -> dict:
    """RSI, VWAP (NY-anchored), volume and volatility regime features."""
    _closed(df)
    close = df.close
    delta = close.diff()
    gains = delta.clip(lower=0).rolling(14).mean()
    losses = (-delta.clip(upper=0)).rolling(14).mean()
    ratio = gains / losses.where(losses > 0)   # NaN where losses == 0
    rsi = 100 - 100 / (1 + ratio)
    zero_loss = (losses == 0) & gains.notna() & (gains > 0)
    rsi = rsi.mask(zero_loss, 100.0)          # all-gain windows are maximal RSI
    tr = pd.concat([df.high - df.low, (df.high - close.shift()).abs(),
                    (df.low - close.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr_pct_rank = (atr14 / atr14.rolling(100, min_periods=20).mean() * 100)
    volume = df.get("tick_volume")
    vol_stats = {"valid": False}
    if volume is not None:
        volume = pd.to_numeric(volume, errors="coerce")
        vol_stats = {"valid": bool(volume.notna().all() and (volume > 0).any()),
                     "last": float(volume.iloc[-1]) if volume.notna().all() else None,
                     "mean20": float(volume.tail(20).mean())}
    roc10 = close / close.shift(10) - 1
    def fmt(value):
        return round(float(value), 3) if pd.notna(value) else None
    return {"time": int(df.time.iloc[-1]),
            "rsi14": fmt(rsi.iloc[-1]),
            "atr14": fmt(atr14.iloc[-1]),
            "atr_percentile_pct": fmt(atr_pct_rank.iloc[-1]),
            "volatility_regime": ("high" if pd.notna(atr_pct_rank.iloc[-1]) and atr_pct_rank.iloc[-1] > 120
                                  else "low" if pd.notna(atr_pct_rank.iloc[-1]) and atr_pct_rank.iloc[-1] < 80
                                  else "normal"),
            "momentum_roc10_pct": fmt(float(roc10.iloc[-1]) * 100) if pd.notna(roc10.iloc[-1]) else None,
            "volume": vol_stats}


def fib_features(df: pd.DataFrame, higher_tf: pd.DataFrame) -> dict:
    """Golden pocket and invalidation flags from the last confirmed impulse leg."""
    setup = find_setup(df, higher_tf)
    if setup is None:
        return {"time": int(df.time.iloc[-1]), "valid": False, "golden_pocket": None}
    leg = abs(setup.zero - setup.one)
    golden_pocket = None
    if leg > 0:
        down = setup.zero > setup.one  # impulse leg direction by retracement side
        # 61.8%-65% retracement zone of the impulse, expressed as price levels.
        low_level = setup.one + (1 - 0.65) * leg if down else setup.zero - 0.65 * leg
        high_level = setup.one + (1 - 0.618) * leg if down else setup.zero - 0.618 * leg
        golden_pocket = {"low": round(float(min(low_level, high_level)), 3),
                         "high": round(float(max(low_level, high_level)), 3)}
    return {"time": int(df.time.iloc[-1]), "valid": True, "side": setup.side,
            "kind": setup.kind, "zero": float(setup.zero), "one": float(setup.one),
            "entries": [round(float(x), 3) for x in setup.entries],
            "stop": round(float(setup.stop), 3),
            "targets": [round(float(x), 3) for x in setup.targets],
            "golden_pocket": golden_pocket,
            "invalid_structure": bool(setup.zero == setup.one or leg <= 0)}
