"""Walk-forward and out-of-sample analysis with minimum sample gates.

Never judge a strategy by in-sample performance alone: this module splits trade
results chronologically, enforces minimum sample sizes before any statistic is
published, computes Wilson confidence intervals, measures parameter stability
across folds, and flags overfitting when out-of-sample performance degrades
materially versus in-sample.

Phase 4 adds PURGED walk-forward with embargo (López de Prado style leakage
control) over the trade TIMELINE:

- Purge: a train trade whose holding period (`closed`) extends into the test
  window is removed from training — its outcome was decided by test-period
  market data, so keeping it leaks the future backwards.
- Embargo: test trades opening within an embargo gap after the train window
  are dropped — the same market information must not decide both sides of
  the boundary.
- Rolling or expanding train origins; every fold reports a per-regime
  breakdown of its TEST trades when a `regime` label column is present.

Folds are time-segmented, never trade-count-segmented, so windows are
reproducible from the timeline alone.

PR #8 §6 — methodology audit (known limitations, stated deliberately):

1. This is walk-forward ANALYSIS of a FIXED rule, not walk-forward
   OPTIMIZATION: parameters are never re-fit inside the loop, so these
   folds measure stability of one frozen rule, not selection skill.
2. Trades are the unit of analysis. Overlapping holding periods within a
   window can correlate outcomes; the purge removes train/test overlap but
   not intra-window overlap.
3. Each fold's test trades are a SMALL sample by construction (gated by
   min_fold_trades); pooled OOS metrics (`pooled_oos`) exist precisely
   because per-fold numbers understate the pooled sample.
4. Embargo hours are a heuristic information-cooling gap, not a proof of
   independence; regime persistence across the boundary can still leak
   context.
5. Every statistic is in R units of COMPLETED trades; no capital,
   compounding or capacity assumption is implied anywhere here.

Per-fold and pooled metrics come from risk_metrics (profit factor with the
``undefined_no_gross_loss`` sentinel, R drawdown with duration/recovery,
expectancy suite with CIs) so every number ships with its trade count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from risk_metrics import (expectancy_suite, max_drawdown_r, wilson_ci)

# wilson_ci is re-exported here for existing importers (performance,
# quant_validation) — one implementation, in the risk_metrics leaf.

MIN_FOLD_TRADES = 20
DEFAULT_TRAIN_FRACTION = 0.7
OVERFIT_DEGRADATION_RATIO = 0.5  # OOS expectancy below half of IS -> flag
DEFAULT_PURGE_ENABLED = True
DEFAULT_EMBARGO_HOURS = 12.0     # information-cooling gap after train end


@dataclass(frozen=True)
class FoldResult:
    fold: int
    train_trades: int
    test_trades: int
    train_expectancy_r: float | None
    test_expectancy_r: float | None
    sufficient: bool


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


# ── Phase 4: purged walk-forward with embargo, over the trade timeline ──

@dataclass(frozen=True)
class PurgedFold:
    fold: int
    mode: str                       # rolling | expanding
    train_start: float              # epoch seconds (opened-based boundaries)
    train_end: float
    test_start: float
    test_end: float
    train_trades: int               # AFTER purging
    purged_train_trades: int        # removed: holding period crossed test start
    test_trades: int                # AFTER embargo
    embargoed_test_trades: int      # removed: opened inside the embargo gap
    train_expectancy_r: float | None
    test_expectancy_r: float | None
    regime_breakdown: dict = field(default_factory=dict)   # test window, by regime
    sufficient: bool = False
    # PR #8 §6 — per-fold metric suites on COMPLETED trades only, each
    # carrying its own trade count (profit factor with the
    # undefined_no_gross_loss sentinel, R drawdown with duration/recovery,
    # expectancy suite with CIs).
    train_metrics: dict = field(default_factory=dict)
    test_metrics: dict = field(default_factory=dict)


def purged_walk_forward(
        trades: pd.DataFrame, *, folds: int = 6,
        mode: str = "rolling", train_fraction: float = DEFAULT_TRAIN_FRACTION,
        embargo_hours: float = DEFAULT_EMBARGO_HOURS,
        min_fold_trades: int = MIN_FOLD_TRADES,
        regime_col: str = "regime") -> list[PurgedFold]:
    """Time-segmented walk-forward with leakage control.

    The timeline [first opened, last opened] is split into a reserved TRAIN
    span (the first `train_fraction` of it) and `folds` contiguous TEST
    segments tiling the remainder. For each test segment:

      expanding train = everything before the test start;
      rolling   train = the reserved-span length immediately before it.

    `trades` must carry `opened`, `closed` and `r`; a `regime` column (from
    market_regime.label_trades) enables the per-fold regime breakdown.
    """
    if mode not in {"rolling", "expanding"}:
        raise ValueError("mode must be 'rolling' or 'expanding'")
    if folds < 2:
        raise ValueError("walk-forward requires at least 2 folds")
    if trades is None or trades.empty:
        return []
    missing = {"opened", "closed", "r"} - set(trades.columns)
    if missing:
        raise ValueError(f"purged walk-forward requires columns {sorted(missing)}")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")

    ordered = trades.sort_values("opened").reset_index(drop=True)
    t0, t1 = float(ordered.opened.min()), float(ordered.opened.max())
    span = t1 - t0
    if span <= 0:
        return []
    reserve = span * train_fraction
    embargo = embargo_hours * 3600.0
    test_start0 = t0 + reserve

    results: list[PurgedFold] = []
    for k in range(folds):
        seg_lo = test_start0 + (t1 - test_start0) * k / folds
        seg_hi = test_start0 + (t1 - test_start0) * (k + 1) / folds
        train_lo = t0 if mode == "expanding" else max(t0, seg_lo - reserve)

        train = ordered[(ordered.opened >= train_lo) & (ordered.opened < seg_lo)]
        # Purge: outcome decided partly INSIDE the test window.
        keep = train.closed <= seg_lo
        purged = int((~keep).sum())
        train_kept = train[keep]

        # Test segment, minus the embargo gap hugging the train boundary.
        test = ordered[(ordered.opened >= seg_lo) & (ordered.opened < seg_hi)]
        after_embargo = test.opened >= seg_lo + embargo
        embargoed = int((~after_embargo).sum())
        test_kept = test[after_embargo]

        train_exp = _expectancy(train_kept)
        test_exp = _expectancy(test_kept)
        results.append(PurgedFold(
            fold=k + 1, mode=mode,
            train_start=train_lo, train_end=seg_lo,
            test_start=seg_lo, test_end=seg_hi,
            train_trades=len(train_kept), purged_train_trades=purged,
            test_trades=len(test_kept), embargoed_test_trades=embargoed,
            train_expectancy_r=None if train_exp is None else round(train_exp, 3),
            test_expectancy_r=None if test_exp is None else round(test_exp, 3),
            regime_breakdown=_regime_breakdown(test_kept, regime_col),
            sufficient=len(train_kept) >= min_fold_trades
            and len(test_kept) >= min_fold_trades,
            train_metrics=_metrics_suite(train_kept),
            test_metrics=_metrics_suite(test_kept),
        ))
    return results


def _metrics_suite(part: pd.DataFrame) -> dict:
    """Expectancy suite + R drawdown for one window's COMPLETED trades."""
    realized = part[part.r.notna()] if "r" in part.columns else part
    if len(realized) == 0:
        return {"trades": 0}
    r = realized.r.to_numpy(dtype=float)
    return {"trades": int(len(r)),
            "expectancy": expectancy_suite(r),
            "max_drawdown": max_drawdown_r(r)}


def pooled_oos(trades: pd.DataFrame, folds: list[PurgedFold], *,
               embargo_hours: float = DEFAULT_EMBARGO_HOURS) -> dict:
    """Pooled out-of-sample metrics across all folds (PR #8 §6).

    Test segments tile the OOS span disjointly, so pooling their kept
    trades is legitimate and gives the honest sample size per-fold windows
    cannot (each fold alone is small by construction). Per-fold numbers
    remain in the fold rows; this is the aggregate view with profit
    factor, R drawdown (with duration/recovery) and the expectancy suite —
    each with its trade count.
    """
    if trades is None or trades.empty or not folds:
        return {"trades": 0, "folds": 0}
    ordered = trades.sort_values("opened")
    embargo = embargo_hours * 3600.0
    keep = pd.Series(False, index=ordered.index)
    for f in folds:
        in_segment = (ordered.opened >= f.test_start) & (ordered.opened < f.test_end)
        after_embargo = ordered.opened >= f.test_start + embargo
        keep |= in_segment & after_embargo
    pooled = ordered[keep]
    realized = pooled[pooled.r.notna()] if "r" in pooled.columns else pooled
    if len(realized) == 0:
        return {"trades": 0, "folds": len(folds)}
    r = realized.r.to_numpy(dtype=float)
    return {"trades": int(len(r)), "folds": len(folds),
            "expectancy": expectancy_suite(r),
            "max_drawdown": max_drawdown_r(r)}


def _regime_breakdown(test: pd.DataFrame, regime_col: str) -> dict:
    """TEST-window expectancy grouped by the regime label at decision time."""
    if regime_col not in test.columns or test.empty:
        return {"available": False}
    out: dict = {"available": True}
    for label, group in test.groupby(regime_col):
        exp = _expectancy(group)
        out[str(label)] = {"trades": int(len(group)),
                           "expectancy_r": None if exp is None else round(exp, 3)}
    return out


def purged_summary(folds: list[PurgedFold]) -> dict:
    """Compact aggregate over purged folds for reports and gates."""
    if not folds:
        return {"folds": 0, "sufficient_folds": 0, "insufficient": True}
    oos = [f.test_expectancy_r for f in folds if f.test_expectancy_r is not None]
    sufficient = sum(1 for f in folds if f.sufficient)
    return {
        "folds": len(folds),
        "mode": folds[0].mode,
        "sufficient_folds": sufficient,
        "insufficient": sufficient == 0,
        "purged_trades_total": sum(f.purged_train_trades for f in folds),
        "embargoed_trades_total": sum(f.embargoed_test_trades for f in folds),
        "mean_oos_expectancy_r": round(float(pd.Series(oos).mean()), 3) if oos else None,
        "min_oos_expectancy_r": round(min(oos), 3) if oos else None,
        "test_trades_total": sum(f.test_trades for f in folds),
    }
