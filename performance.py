"""Performance measurement and committee calibration.

Everything here is computed from immutable records of past decisions and
outcomes. Win rate alone is never reported without expectancy, sample size and
a confidence interval. The calibration section scores the committee's own
confidence against realized outcomes (Brier score) and measures Red Team veto
quality — how often a blocked setup would actually have failed.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from walkforward import wilson_ci

MIN_SAMPLE_FOR_METRICS = 20


@dataclass(frozen=True)
class PerformanceReport:
    trades: int
    sufficient: bool
    win_rate: float | None
    win_rate_ci: tuple[float, float] | None
    expectancy_r: float | None
    profit_factor: float | None
    net_r: float | None
    max_dd_r: float | None
    sharpe_per_trade: float | None
    sortino_per_trade: float | None
    avg_hold_bars: float | None
    long_trades: int
    short_trades: int


def _realized(trades: pd.DataFrame) -> pd.DataFrame:
    if "r" not in trades.columns:
        return trades.iloc[0:0]
    return trades[trades.r.notna()]


def performance(trades: pd.DataFrame) -> PerformanceReport:
    realized = _realized(trades)
    n = len(realized)
    sufficient = n >= MIN_SAMPLE_FOR_METRICS
    if n == 0:
        return PerformanceReport(trades=0, sufficient=False, win_rate=None, win_rate_ci=None,
                                 expectancy_r=None, profit_factor=None, net_r=None,
                                 max_dd_r=None, sharpe_per_trade=None, sortino_per_trade=None,
                                 avg_hold_bars=None, long_trades=0, short_trades=0)
    r = realized.r
    wins = int((r > 0).sum())
    losses = int((r <= 0).sum())
    gross_win = float(r[r > 0].sum())
    gross_loss = float(-r[r <= 0].sum())
    equity = r.cumsum()
    max_dd = float((equity.cummax().clip(lower=0) - equity).max())
    sharpe = (float(r.mean()) / float(r.std(ddof=1))) if n > 1 and r.std(ddof=1) else None
    downside = r[r < 0]
    sortino = (float(r.mean()) / float(downside.std(ddof=1))
               if len(downside) > 1 and downside.std(ddof=1) else None)
    hold = None
    if "opened" in realized.columns and "closed" in realized.columns:
        closed = realized[realized.closed.notna()]
        if len(closed):
            hold = float((closed.closed - closed.opened).mean())
    longs = int((realized.get("side") == "BUY").sum()) if "side" in realized.columns else 0
    shorts = int((realized.get("side") == "SELL").sum()) if "side" in realized.columns else 0
    return PerformanceReport(
        trades=n,
        sufficient=sufficient,
        win_rate=round(wins / n * 100, 1),
        win_rate_ci=(tuple(round(x * 100, 1) for x in wilson_ci(wins, n))
                    if wilson_ci(wins, n) else None),
        expectancy_r=round(float(r.mean()), 3),
        profit_factor=round(gross_win / gross_loss, 2) if gross_loss else None,
        net_r=round(float(r.sum()), 2),
        max_dd_r=round(max_dd, 2),
        sharpe_per_trade=round(sharpe, 2) if sharpe else None,
        sortino_per_trade=round(sortino, 2) if sortino else None,
        avg_hold_bars=hold,
        long_trades=longs,
        short_trades=shorts,
    )


def session_breakdown(trades: pd.DataFrame, opened_utc: pd.Series) -> dict:
    """Split realized results by the New York session in force at entry."""
    from timezones import in_session
    if trades.empty or "opened" not in trades.columns:
        return {}
    realized = _realized(trades)
    if realized.empty:
        return {}
    buckets: dict[str, dict] = {}
    for idx, row in realized.iterrows():
        stamp = opened_utc.get(idx)
        if stamp is None or pd.isna(stamp):
            continue
        stamp = stamp.to_pydatetime() if hasattr(stamp, "to_pydatetime") else stamp
        session = next((name for name in ("asia", "london", "newyork_am", "newyork_pm")
                        if in_session(stamp, name)), "other")
        entry = buckets.setdefault(session, {"trades": 0, "wins": 0, "net_r": 0.0})
        entry["trades"] += 1
        entry["wins"] += int(row.r > 0)
        entry["net_r"] += float(row.r)
    for entry in buckets.values():
        entry["win_rate"] = round(entry["wins"] / entry["trades"] * 100, 1)
        entry["net_r"] = round(entry["net_r"], 2)
    return buckets


@dataclass(frozen=True)
class CalibrationBucket:
    label: str
    count: int
    mean_confidence: float
    realized_win_rate: float


def calibration(records: list[dict]) -> dict:
    """Score past (agent, confidence, outcome) records.

    records: [{"agent": str, "confidence": 0-100, "win": bool}, ...]
    Returns per-bucket empirical accuracy vs stated confidence plus the Brier
    score. Well-calibrated agents sit near the diagonal.
    """
    valid = [rec for rec in records
             if isinstance(rec.get("confidence"), (int, float))
             and isinstance(rec.get("win"), bool)
             and 0 <= rec.get("confidence") <= 100]
    if not valid:
        return {"records": len(records), "valid": 0, "brier": None, "buckets": []}
    edges = [0, 20, 40, 60, 80, 101]
    labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
    buckets = []
    brier_sum = 0.0
    for label, lo, hi in zip(labels, edges[:-1], edges[1:]):
        group = [rec for rec in valid if lo <= rec["confidence"] < hi]
        if not group:
            continue
        mean_conf = sum(rec["confidence"] for rec in group) / len(group)
        win_rate = sum(1 for rec in group if rec["win"]) / len(group)
        buckets.append(CalibrationBucket(label=label, count=len(group),
                                         mean_confidence=round(mean_conf, 1),
                                         realized_win_rate=round(win_rate * 100, 1)))
    for rec in valid:
        p = rec["confidence"] / 100.0
        brier_sum += (p - (1.0 if rec["win"] else 0.0)) ** 2
    return {"records": len(records), "valid": len(valid),
            "brier": round(brier_sum / len(valid), 4),
            "buckets": [vars(b) for b in buckets]}


def veto_quality(records: list[dict]) -> dict:
    """Grade Red Team blocks against what actually happened to the setup.

    veto_records: [{"blocked": bool, "would_have_lost": bool}, ...]
    Precision = share of blocks that avoided a real loss; false_positive_rate
    counts blocked setups that would have won.
    """
    valid = [rec for rec in veto_records
             if isinstance(rec.get("blocked"), bool)
             and isinstance(rec.get("would_have_lost"), bool)]
    if not valid:
        return {"records": 0, "precision": None, "false_positive_rate": None}
    blocked = [rec for rec in valid if rec["blocked"]]
    if blocked:
        true_blocks = sum(1 for rec in blocked if rec["would_have_lost"])
        precision = round(true_blocks / len(blocked), 3)
        false_pos = sum(1 for rec in blocked if not rec["would_have_lost"])
        fpr = round(false_pos / len(blocked), 3)
    else:
        precision = fpr = None
    return {"records": len(valid), "precision": precision,
            "false_positive_rate": fpr}
