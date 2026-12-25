"""Walk-forward and out-of-sample analysis with minimum sample gates.

Never judge a strategy by in-sample performance alone: this module splits trade
results chronologically, enforces minimum sample sizes before any statistic is
published, computes Wilson confidence intervals, measures parameter stability
across folds, and flags overfitting when out-of-sample performance degrades
materially versus in-sample.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

MIN_FOLD_TRADES = 20
DEFAULT_TRAIN_FRACTION = 0.7
OVERFIT_DEGRADATION_RATIO = 0.5  # OOS expectancy below half of IS -> flag


@dataclass(frozen=True)
class FoldResult:
    fold: int
    train_trades: int
    test_trades: int
    train_expectancy_r: float | None
    test_expectancy_r: float | None
    sufficient: bool


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a win-rate proportion."""
    if n <= 0 or wins < 0 or wins > n:
        return None
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def chronological_split(trades: pd.DataFrame, train_fraction: float = DEFAULT_TRAIN_FRACTION):
    """Strict chronological split keyed on the `opened` column (no shuffling)."""
    if trades.empty or "opened" not in trades.columns:
        return trades.iloc[0:0], trades.iloc[0:0]
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    ordered = trades.sort_values("opened").reset_index(drop=True)
    cut = int(len(ordered) * train_fraction)
    return ordered.iloc[:cut], ordered.iloc[cut:]


def _expectancy(part: pd.DataFrame) -> float | None:
    realized = part[part.r.notna()] if "r" in part.columns else part
    if len(realized) < 1:
        return None
    return float(realized.r.mean())


def walk_forward(trades: pd.DataFrame, folds: int = 4,
                 min_fold_trades: int = MIN_FOLD_TRADES) -> list[FoldResult]:
    """Rolling-origin folds over the trade sequence; each fold's test window is
    strictly after its train window and never overlaps other test windows."""
    if folds < 2:
        raise ValueError("walk-forward requires at least 2 folds")
    if trades.empty:
        return []
    ordered = trades.sort_values("opened").reset_index(drop=True)
    fold_size = len(ordered) // (folds + 1)
    results = []
    for k in range(1, folds + 1):
        train_end = k * fold_size
        test_end = (k + 1) * fold_size if k < folds else len(ordered)
        train_part = ordered.iloc[:train_end]
        test_part = ordered.iloc[train_end:test_end]
        train_expectancy = _expectancy(train_part)
        test_expectancy = _expectancy(test_part)
        sufficient = len(train_part) >= min_fold_trades and len(test_part) >= min_fold_trades
        results.append(FoldResult(
            fold=k,
            train_trades=len(train_part),
            test_trades=len(test_part),
            train_expectancy_r=None if train_expectancy is None else round(train_expectancy, 3),
            test_expectancy_r=None if test_expectancy is None else round(test_expectancy, 3),
            sufficient=sufficient,
        ))
    return results


def parameter_stability(fold_results: list[FoldResult]) -> dict:
    """Dispersion of out-of-sample expectancy across folds."""
    test_values = [f.test_expectancy_r for f in fold_results
                   if f.test_expectancy_r is not None]
    if len(test_values) < 2:
        return {"folds": len(test_values), "stable": None, "mean_oos_r": None,
                "std_oos_r": None, "cv": None}
    series = pd.Series(test_values)
    mean, std = float(series.mean()), float(series.std(ddof=1))
    cv = abs(std / mean) if mean != 0 else None
    return {"folds": len(test_values),
            "mean_oos_r": round(mean, 3), "std_oos_r": round(std, 3),
            "cv": None if cv is None else round(cv, 3),
            "stable": None if cv is None else bool(cv <= 1.0)}


def overfit_assessment(fold_results: list[FoldResult],
                       degradation_ratio: float = OVERFIT_DEGRADATION_RATIO) -> dict:
    """Flag when OOS expectancy falls below a fraction of IS expectancy."""
    pairs = [(f.train_expectancy_r, f.test_expectancy_r) for f in fold_results
             if f.train_expectancy_r is not None and f.test_expectancy_r is not None]
    if not pairs:
        return {"folds_compared": 0, "overfit": None}
    train_mean = float(pd.Series([p for p, _ in pairs]).mean())
    test_mean = float(pd.Series([t for _, t in pairs]).mean())
    if train_mean <= 0:
        # No positive edge in-sample: nothing to degrade.
        return {"folds_compared": len(pairs), "overfit": False,
                "train_mean_r": round(train_mean, 3), "test_mean_r": round(test_mean, 3)}
    overfit = bool(test_mean < degradation_ratio * train_mean)
    return {"folds_compared": len(pairs), "overfit": overfit,
            "train_mean_r": round(train_mean, 3), "test_mean_r": round(test_mean, 3),
            "degradation_ratio": degradation_ratio}


def minimum_sample_gate(sample: int, minimum: int = MIN_FOLD_TRADES) -> dict:
    """Fail-closed gate: below the minimum, no performance statistic is credible."""
    return {"sample_size": sample, "minimum": minimum,
            "status": "SUFFICIENT_DATA" if sample >= minimum else "INSUFFICIENT_DATA"}
