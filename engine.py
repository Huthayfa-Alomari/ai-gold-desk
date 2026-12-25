"""Bar-by-bar backtest on bid candles. Results in R (multiples of risk)."""
import pandas as pd


def run(strategy, entry: pd.DataFrame, higher: pd.DataFrame, *, spread: float, slippage: float,
        commission: float, offset: float = 0, window: int = 300,
        entry_secs: int = 900, higher_secs: int = 14400,
        include_open: bool = False) -> pd.DataFrame:
    """Costs are in price units. An order lives for one bar.

    When include_open=True, an unfinished position is returned with status=OPEN,
    closed=None and r=None. mark_to_market_R is an indicative liquidation value,
    not a realized backtest return.
    """
    trades, pos = [], None
    closed_at = higher.time.to_numpy() + higher_secs
    for i in range(window, len(entry)):
        bar = entry.iloc[i]
        fresh_limit = False
        if pos is None:
            # only what was known when bar i-1 closed
            now = entry.time.iat[i - 1] + entry_secs
            n = closed_at.searchsorted(now, side="right")
            if n < 100:
                continue
            s = strategy(entry.iloc[i - window:i], higher.iloc[max(0, n - window):n], offset)
            if s is None:
                continue
            d = 1 if s.side == "BUY" else -1
            cost = spread if d > 0 else 0
            if s.limit is None:
                price = bar.open + cost + d * slippage
            elif (bar.low + spread <= s.limit) if d > 0 else (bar.high >= s.limit):
                price, fresh_limit = s.limit, True
            else:
                continue
            if (price - s.stop) * d <= 0 or (s.target - price) * d <= 0:
                continue
            pos = (d, price, s.stop, s.target, int(bar.time))
        d, price, stop, target, opened = pos
        ask = 0 if d > 0 else spread
        low, high, opn = bar.low + ask, bar.high + ask, bar.open + ask
        exit_price = None
        if (low <= stop) if d > 0 else (high >= stop):
            gap = stop if fresh_limit else (min(stop, opn) if d > 0 else max(stop, opn))
            exit_price = gap - d * slippage
        elif not fresh_limit and ((high >= target) if d > 0 else (low <= target)):
            exit_price = target
        if exit_price is not None:
            r = ((exit_price - price) * d - commission) / abs(price - stop)
            trades.append({"opened": opened, "closed": int(bar.time), "r": r,
                           "planned_rr": abs(target - price) / abs(price - stop),
                           "status": "CLOSED", "mark_to_market_R": None})
            pos = None

    if include_open and pos is not None and len(entry):
        d, price, stop, target, opened = pos
        last = entry.iloc[-1]
        # Bid candles: a long is liquidated at bid; a short must be bought back at ask.
        liquidation_price = float(last.close) + (spread if d < 0 else 0)
        mtm_r = ((liquidation_price - price) * d - commission) / abs(price - stop)
        trades.append({"opened": opened, "closed": None, "r": None,
                       "planned_rr": abs(target - price) / abs(price - stop),
                       "status": "OPEN", "mark_to_market_R": mtm_r})

    columns = ["opened", "closed", "r", "planned_rr"]
    if include_open:
        columns += ["status", "mark_to_market_R"]
    return pd.DataFrame(trades, columns=columns)


def metrics(t: pd.DataFrame) -> dict:
    # Open positions are reported separately and never treated as realized trades.
    if "status" in t.columns:
        t = t[t.status == "CLOSED"]
    else:
        t = t[t.r.notna()] if "r" in t.columns else t
    if t.empty:
        return {"trades": 0}
    r = t.r
    equity = r.cumsum()
    losses = r <= 0
    streak = losses.groupby((~losses).cumsum()).sum().max()
    lost = -r[losses].sum()
    return {"trades": len(r), "win_rate": round(float((r > 0).mean() * 100), 1),
            "profit_factor": round(float(r[r > 0].sum() / lost), 2) if lost else None,
            "expectancy_R": round(float(r.mean()), 3), "net_R": round(float(r.sum()), 1),
            "max_dd_R": round(float((equity.cummax().clip(lower=0) - equity).max()), 1),
            "sharpe_per_trade": round(float(r.mean() / r.std()), 2) if len(r) > 1 and r.std() else None,
            "avg_planned_rr": round(float(t.planned_rr.mean()), 2),
            "max_losses_in_row": int(streak)}


def run_managed(strategy, entry: pd.DataFrame, higher: pd.DataFrame, *, spread: float,
                slippage: float, commission: float, swap_per_day: float = 0.0,
                offset: float = 0, window: int = 300, entry_secs: int = 900,
                higher_secs: int = 14400, partials: tuple = (0.5, 0.3, 0.2),
                break_even: bool = True, include_open: bool = False) -> pd.DataFrame:
    """Position lifecycle backtest: partial exits at TP1/TP2/TP3 (1R/2R/3R),
    stop moved to entry after TP1, daily swap, commission per exit.

    Take-profit levels are defined as multiples of the initial risk R
    (TP1=1R, TP2=2R, TP3=3R). Each exit row reports its R contribution
    relative to the full initial position risk; the sum over a position's rows
    is the position's total R result. Conservative conventions match run():
    stop first on same-bar ambiguity, gap opens honoured.
    """
    trades, pos = [], None
    closed_at = higher.time.to_numpy() + higher_secs

    def close_fraction(fraction, price, level, bar_time, entry_price, d, r_full):
        r_value = ((price - entry_price) * d * fraction - commission * fraction) / r_full
        if pos["swap_r"]:
            share = fraction / pos["remaining"] if pos["remaining"] > 0 else 0.0
            r_value -= pos["swap_r"] * share
            pos["swap_r"] -= pos["swap_r"] * share
        trades.append({"opened": pos["opened"], "closed": int(bar_time),
                       "r": r_value, "level": level, "fraction": round(fraction, 3),
                       "planned_rr": abs(pos["tps"][0] - entry_price) / r_full})

    for i in range(window, len(entry)):
        bar = entry.iloc[i]
        if pos is None:
            now = entry.time.iat[i - 1] + entry_secs
            n = closed_at.searchsorted(now, side="right")
            if n < 100:
                continue
            s = strategy(entry.iloc[i - window:i], higher.iloc[max(0, n - window):n], offset)
            if s is None:
                continue
            d = 1 if s.side == "BUY" else -1
            cost = spread if d > 0 else 0
            if s.limit is None:
                price = bar.open + cost + d * slippage
            elif (bar.low + spread <= s.limit) if d > 0 else (bar.high >= s.limit):
                price = s.limit
            else:
                continue
            if (price - s.stop) * d <= 0:
                continue
            r_full = abs(price - s.stop)
            pos = {"side": s.side, "d": d, "entry": price, "stop": s.stop,
                   "opened": int(bar.time), "r_full": r_full, "remaining": 1.0,
                   "tps": tuple(price + d * m * r_full for m in (1, 2, 3)),
                   "taken": 0, "be_done": False, "swap_r": 0.0,
                   "last_swap_day": int(bar.time) // 86400,
                   "fresh_limit": s.limit is not None}
            continue  # exits are evaluated from the next bar onward

        d = pos["d"]
        ask = 0 if d > 0 else spread
        low, high, opn = bar.low + ask, bar.high + ask, bar.open + ask
        # Daily swap accrues on each new UTC day the position stays open.
        day = int(bar.time) // 86400
        if day > pos["last_swap_day"]:
            pos["swap_r"] += swap_per_day * pos["remaining"] / pos["r_full"]
            pos["last_swap_day"] = day

        # Stop (including the break-even stop after TP1) takes priority.
        stop_hit = (low <= pos["stop"]) if d > 0 else (high >= pos["stop"])
        if stop_hit:
            if pos["fresh_limit"]:
                exit_price = pos["stop"]
            else:
                exit_price = (min(pos["stop"], opn) if d > 0 else max(pos["stop"], opn)) - d * slippage
            level = "be" if pos["be_done"] else "sl"
            close_fraction(pos["remaining"], exit_price, level, bar.time, pos["entry"], d, pos["r_full"])
            pos = None
            continue

        # Take partials in order at TP1/TP2/TP3.
        for tp_index in range(pos["taken"], 3):
            tp = pos["tps"][tp_index]
            hit = (high >= tp) if d > 0 else (low <= tp)
            if not hit:
                break
            fraction = partials[tp_index] if tp_index < 2 else pos["remaining"]
            if fraction > 0:
                close_fraction(fraction, tp, f"tp{tp_index + 1}", bar.time, pos["entry"], d, pos["r_full"])
                pos["remaining"] = round(pos["remaining"] - fraction, 6)
                pos["taken"] = tp_index + 1
            if tp_index == 0 and break_even:
                pos["stop"] = pos["entry"]
                pos["be_done"] = True
            if pos["remaining"] <= 0:
                pos = None
                break
        if pos is not None and pos["remaining"] <= 0:
            pos = None

    if include_open and pos is not None and len(entry):
        last = entry.iloc[-1]
        liquidation = float(last.close) + (spread if pos["d"] < 0 else 0)
        mtm_r = ((liquidation - pos["entry"]) * pos["d"] - commission * pos["remaining"]) / pos["r_full"]
        trades.append({"opened": pos["opened"], "closed": None, "r": None, "level": "OPEN",
                       "fraction": pos["remaining"], "planned_rr": None,
                       "mark_to_market_R": mtm_r})

    columns = ["opened", "closed", "r", "level", "fraction", "planned_rr"]
    if include_open:
        columns += ["mark_to_market_R"]
    return pd.DataFrame(trades, columns=columns)


def position_totals(trades: pd.DataFrame) -> pd.DataFrame:
    """Aggregate managed-exit rows into one row per position."""
    if trades.empty:
        return pd.DataFrame(columns=["opened", "closed", "r", "levels"])
    grouped = trades.groupby("opened", sort=True)
    return pd.DataFrame({
        "opened": grouped.size().index,
        "closed": grouped["closed"].last().values,
        "r": grouped["r"].sum().values,
        "levels": grouped["level"].apply(lambda lv: "+".join(lv)).values,
    })
