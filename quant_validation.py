"""Quant validation report: purged walk-forward + block Monte Carlo (Phase 4).

One entry point assembles the honest research verdict for a trade list:

    python quant_validation.py trades.csv [--bars m15.csv] [--out report.json]

- `trades.csv` must carry `opened`, `closed` (epoch seconds) and `r`.
- `m15.csv` (optional, canonical-UTC `time` column) enables point-in-time
  regime labels and the per-fold regime breakdown.
- The report embeds every input assumption (folds, embargo hours, block
  length, simulations, seed, drawdown threshold, ruin model) so any figure
  can be reproduced.

PR #8 §6:

- Profit factor (with the ``undefined_no_gross_loss`` sentinel), R
  drawdown (magnitude, duration, recovery) and the full expectancy suite
  are reported for the whole sample, PER FOLD, and POOLED OOS — always on
  completed trades, always with trade counts.
- Monte Carlo separates the drawdown-THRESHOLD probability from TRUE risk
  of ruin: ruin is computed only under the explicit ``ruin_model``
  assumptions, which are embedded in the report verbatim.
- Simulation defaults are unified with montecarlo (DEFAULT_BLOCK_SIMULATIONS
  is the canonical count); the actual count and seed used are stated in
  every result.

The verdict is deliberately conservative: small samples, folds without
enough trades, or a stress-negative expectancy publish INSUFFICIENT /
REJECTED statements, never a hopeful number.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from market_regime import label_trades
from montecarlo import (DEFAULT_BLOCK_SIMULATIONS, DRAWDOWN_THRESHOLD_R,
                        block_bootstrap, stress_table)
from risk_metrics import expectancy_suite, max_drawdown_r
from walkforward import (MIN_FOLD_TRADES, minimum_sample_gate, pooled_oos,
                         purged_summary, purged_walk_forward, wilson_ci)

DEFAULT_FOLDS = 6
# Unified with montecarlo: one canonical simulation count, actually used
# and reported — no per-module 2000/10000 drift.
DEFAULT_SIMULATIONS = DEFAULT_BLOCK_SIMULATIONS
DEFAULT_EMBARGO_HOURS = 12.0
# The ONLY account model under which "risk of ruin" is computed. 1% risk
# per trade on compounded equity; ruin declared at half the account. These
# are RESEARCH assumptions, embedded verbatim in every report that uses
# them — R-unit resampling alone cannot define ruin.
DEFAULT_RUIN_MODEL = {"risk_fraction_per_trade": 0.01,
                      "ruin_equity_fraction": 0.50}


def validate(trades: pd.DataFrame, bars: pd.DataFrame | None = None, *,
             folds: int = DEFAULT_FOLDS, mode: str = "rolling",
             embargo_hours: float = DEFAULT_EMBARGO_HOURS,
             simulations: int = DEFAULT_SIMULATIONS,
             seed: int = 11, min_fold_trades: int = MIN_FOLD_TRADES,
             drawdown_threshold_r: float = DRAWDOWN_THRESHOLD_R,
             ruin_model: dict | None = DEFAULT_RUIN_MODEL) -> dict:
    """Assemble the full validation report for one strategy's trade list."""
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    realized = trades[trades.r.notna()] if "r" in trades.columns else trades
    n = len(realized)
    wins = int((realized.r > 0).sum()) if n else 0
    sample_gate = minimum_sample_gate(n, min_fold_trades)
    r_series = realized.r.to_numpy(dtype=float) if n else []

    report: dict = {
        "generated_at": generated,
        "hypothetical_research_outcomes": True,
        "assumptions": {"folds": folds, "mode": mode,
                        "embargo_hours": embargo_hours,
                        "simulations": simulations, "seed": seed,
                        "min_fold_trades": min_fold_trades,
                        "drawdown_threshold_r": drawdown_threshold_r,
                        "ruin_model": ruin_model},
        "sample": {"trades": n,
                   "first_opened": float(realized.opened.min()) if n else None,
                   "last_opened": float(realized.opened.max()) if n else None,
                   "win_rate": round(wins / n, 4) if n else None,
                   "wilson_95": wilson_ci(wins, n),
                   "expectancy_r": round(float(realized.r.mean()), 3) if n else None},
        "gates": {"minimum_sample": sample_gate},
    }
    if n:
        # §6: full metric suite on the whole realized sample.
        report["sample"]["metrics"] = {
            "expectancy": expectancy_suite(r_series),
            "max_drawdown": max_drawdown_r(r_series),
        }

    if n == 0:
        report["verdict"] = {"status": "INSUFFICIENT_DATA",
                             "statement": "no realized trades; nothing to validate"}
        return report

    labelled = label_trades(realized, bars) if bars is not None else realized
    fold_results = purged_walk_forward(
        labelled, folds=folds, mode=mode, embargo_hours=embargo_hours,
        min_fold_trades=min_fold_trades)
    report["regime_labels"] = bars is not None
    report["walk_forward"] = {
        "folds": [f.__dict__ for f in fold_results],
        "summary": purged_summary(fold_results),
        # §6: pooled OOS — per-fold windows are small by construction; the
        # pooled view carries the honest sample size.
        "pooled_oos": pooled_oos(labelled, fold_results,
                                 embargo_hours=embargo_hours),
    }
    report["monte_carlo"] = {
        "base": block_bootstrap(realized, simulations=simulations, seed=seed,
                                drawdown_threshold_r=drawdown_threshold_r,
                                ruin_model=ruin_model).__dict__,
        "stress_table": stress_table(realized, simulations=simulations,
                                     seed=seed,
                                     drawdown_threshold_r=drawdown_threshold_r,
                                     ruin_model=ruin_model),
    }

    summary = report["walk_forward"]["summary"]
    base = report["monte_carlo"]["base"]
    sufficient = sample_gate["status"] == "SUFFICIENT_DATA" \
        and summary.get("sufficient_folds", 0) > 0
    if not sufficient:
        status = "INSUFFICIENT_DATA"
        statement = (f"{n} trades / {summary.get('sufficient_folds', 0)} sufficient "
                     f"folds — below the {min_fold_trades}-trade minimum; no "
                     "performance claim is published")
    elif base["net_r_p50"] <= 0:
        status = "REJECTED"
        statement = (f"median simulated net {base['net_r_p50']:.1f}R is not "
                     "positive under the base scenario")
    else:
        worst = report["monte_carlo"]["stress_table"]["combined_worst"]
        status = "STRESSED" if worst["net_r_p50"] <= 0 else "PROVISIONAL"
        # §6: drawdown-threshold probability is NOT called ruin here; true
        # ruin (when computed) is quoted with its explicit model.
        statement = (f"positive expectancy survives "
                     f"{'some but not all' if status == 'STRESSED' else 'all'} "
                     f"stress scenarios; P(drawdown >= "
                     f"{base['drawdown_threshold_r']:.0f}R) = "
                     f"{base['p_drawdown_threshold']:.1%} "
                     f"({base['simulations']} simulations, seed "
                     f"{base['seed']}); p95 drawdown "
                     f"{base['max_dd_r_p95']:.1f}R")
        if base.get("risk_of_ruin") is not None:
            statement += (f"; risk of ruin {base['risk_of_ruin']:.1%} under "
                          f"{base['ruin_model']} — research context only, "
                          "never a trading recommendation")
        else:
            statement += " — research context only, never a trading recommendation"
    report["verdict"] = {"status": status, "statement": statement}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Purged walk-forward + block Monte Carlo validation report")
    parser.add_argument("trades", help="CSV with opened, closed, r columns")
    parser.add_argument("--bars", default=None,
                        help="optional M15 CSV with canonical-UTC time column")
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--mode", choices=["rolling", "expanding"],
                        default="rolling")
    parser.add_argument("--embargo-hours", type=float, default=DEFAULT_EMBARGO_HOURS)
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", default=None, help="output JSON path")
    args = parser.parse_args()

    trades = pd.read_csv(args.trades)
    bars = pd.read_csv(args.bars) if args.bars else None
    report = validate(trades, bars, folds=args.folds, mode=args.mode,
                      embargo_hours=args.embargo_hours,
                      simulations=args.simulations, seed=args.seed)
    out = Path(args.out or "validation_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "out": str(out)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
