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
