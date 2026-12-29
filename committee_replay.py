"""Historical committee replay and ablation experiments (Phase 4, §7).

Extends the Time Machine: replays a decision function at historical points
using STRICTLY point-in-time evidence (closed bars only, no future news,
no outcome visibility), grades each decision against the post-window, and
runs the three ablation arms under identical data, dates and outcome
definitions:

    rules_only      — the rule strategies alone
    committee_only  — the committee WITHOUT strategy evidence
    combined        — the committee WITH strategy evidence (production path)

LLM training-data contamination (§7): the harness never claims historical
fame-immunity; callers should prefer evaluation periods after the model
knowledge cutoff and record model_id on every experiment for auditing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from time_machine import TimeMachine, slice_as_of
from walkforward import wilson_ci

logger = logging.getLogger(__name__)

DecisionFn = Callable[[dict[str, pd.DataFrame], int], dict]
# A decision function receives the point-in-time frames and the as_of UTC
# timestamp, and returns a committee-style result dict whose
# result["final_decision"]["proposal"] (optional) carries entry/stop_loss/
# take_profit for grading.

HORIZON_BARS = 100


class ReplayError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArmResult:
    arm: str
    points: int
    tradeable: int
    tp1: int
    sl: int
    open: int
    ambiguous: int

    @property
    def tp1_rate(self) -> float | None:
        decided = self.tp1 + self.sl
        return round(self.tp1 / decided * 100, 1) if decided else None

    def as_dict(self) -> dict[str, Any]:
        rate = self.tp1_rate
        ci = wilson_ci(self.tp1, self.tp1 + self.sl) if decided_gt_zero(self) else None
        return {"arm": self.arm, "points": self.points, "tradeable": self.tradeable,
                "tp1": self.tp1, "sl": self.sl, "open": self.open,
                "ambiguous": self.ambiguous, "tp1_rate": rate,
                "tp1_rate_ci": tuple(round(x * 100, 1) for x in ci) if ci else None}


def decided_gt_zero(result: ArmResult) -> bool:
    return (result.tp1 + result.sl) > 0


class CommitteeReplay:
    """Point-in-time replay harness with a hard no-look-ahead guard."""

    def __init__(self, store, time_machine: TimeMachine | None = None):
        self.store = store
        self.tm = time_machine or TimeMachine(store)

    # ── core ──────────────────────────────────────────────────────────
    def run_point(self, *, experiment_id: str, arm: str, as_of_ts: int,
                  frames: dict[str, pd.DataFrame], decide: DecisionFn,
                  grading_tf: str = "M5", horizon_bars: int = HORIZON_BARS,
                  model_id: str = "") -> dict:
        """Replay ONE decision point.

        frames must contain full history with CANONICAL UTC stamps (Phase 1
        normalized); only bars strictly before as_of_ts are handed to the
        decision function, and the harness refuses to run if any future bar
        would leak (belt-and-braces on top of slice_as_of).
        """
        if grading_tf not in frames:
            raise ReplayError(f"grading timeframe {grading_tf} missing from frames")
        past = {tf: slice_as_of(df, as_of_ts) for tf, df in frames.items()}
        for tf, df in past.items():
            if len(df) and int(df.time.max()) >= int(as_of_ts):
                raise ReplayError(
                    f"no-look-ahead guard violated on {tf}: bar "
                    f"{int(df.time.max())} >= as_of {int(as_of_ts)}")
        decision = decide(past, int(as_of_ts))
        if not isinstance(decision, dict) or "final_decision" not in decision:
            raise ReplayError("decision function must return a committee result dict")
        outcome = self.grade(frames[grading_tf], decision, as_of_ts,
                             horizon_bars=horizon_bars)
        record = self.tm.run_committee_experiment(
            experiment_id, self._scrub(decision), outcome,
            as_of_ts=int(as_of_ts), arm=arm, model_id=model_id,
            horizon_bars=horizon_bars)
        record["arm"] = arm
        return record

    # ── grading (post-window only; mirrors evaluate_outcome semantics) ──
    @staticmethod
    def grade(grading_frame: pd.DataFrame, decision: dict, as_of_ts: int,
              *, horizon_bars: int = HORIZON_BARS) -> dict | None:
        final = decision.get("final_decision") or {}
        proposal = final.get("proposal") or {}
        side = final.get("decision")
        if side not in {"BUY", "SELL"} or not proposal.get("entry"):
            return {"outcome": "NONE"}
        entry = float(proposal["entry"])
        stop = float(proposal.get("stop_loss") or 0)
        target = float((proposal.get("take_profit") or [0])[0])
        if stop <= 0 or target <= 0:
            return {"outcome": "NONE"}
        buy = side == "BUY"
        future = grading_frame[grading_frame.time >= int(as_of_ts)].head(horizon_bars)
        if future.empty:
            return None
        for _, bar in future.iterrows():
            hit_stop = bar.low <= stop if buy else bar.high >= stop
            hit_target = bar.high >= target if buy else bar.low <= target
            if hit_stop and hit_target:
                return {"outcome": "AMBIGUOUS", "first_touch": "stop"}  # conservative
            if hit_stop:
                return {"outcome": "SL", "bar_time": int(bar.time)}
            if hit_target:
                return {"outcome": "TP1", "bar_time": int(bar.time)}
        return {"outcome": "OPEN", "bar_time": int(future.time.iloc[-1])}

    # ── ablation ──────────────────────────────────────────────────────
    def run_ablation(self, *, points: list[int], frames: dict[str, pd.DataFrame],
                     rules_decide: DecisionFn, committee_decide: DecisionFn,
                     combined_decide: DecisionFn, experiment_prefix: str = "ablation",
                     grading_tf: str = "M5", horizon_bars: int = HORIZON_BARS,
                     model_id: str = "") -> dict[str, dict]:
        """Run the three arms on identical points/data/grading."""
        arms: dict[str, DecisionFn] = {
            "rules_only": rules_decide,
            "committee_only": committee_decide,
            "combined": combined_decide,
        }
        summary: dict[str, dict] = {}
        for arm, decide in arms.items():
            counts = {"tp1": 0, "sl": 0, "open": 0, "ambiguous": 0, "tradeable": 0}
            for i, as_of in enumerate(points):
                record = self.run_point(
                    experiment_id=f"{experiment_prefix}_{arm}_{i:05d}",
                    arm=arm, as_of_ts=int(as_of), frames=frames, decide=decide,
                    grading_tf=grading_tf, horizon_bars=horizon_bars,
                    model_id=model_id)
                outcome = (record.get("outcome") or {}).get("outcome")
                key = str(outcome).lower() if outcome else ""
                if key in counts:
                    counts[key] += 1
                if outcome != "NONE":
                    counts["tradeable"] += 1
            result = ArmResult(arm=arm, points=len(points), **counts)
            summary[arm] = result.as_dict()
            logger.info("ablation %s: %s", arm, summary[arm])
        return summary

    @staticmethod
    def _scrub(decision: dict) -> dict:
        """Keep the replay record compact: committee verdicts, not raw prompts."""
        return {key: decision.get(key) for key in
                ("initial", "debate", "red_team", "chair_verdict", "final_decision")}
