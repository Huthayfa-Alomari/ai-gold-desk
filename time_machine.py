"""Point-in-time experiment replay (Time Machine).

Reconstructs what a strategy would have said at a past instant using ONLY the
candles closed before `as_of`, records the experiment in SQLite, and replays it
deterministically afterwards. This is how the committee's decisions get
audited against what actually happened, without any lookahead.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import time

import pandas as pd

from store import Store


def slice_as_of(df: pd.DataFrame, as_of_ts: int) -> pd.DataFrame:
    """Closed bars strictly before as_of: bar time < as_of."""
    if df.empty:
        return df
    return df[df.time < as_of_ts].reset_index(drop=True)


def evaluate_outcome(entry: pd.DataFrame, signal, as_of_ts: int, *,
                     horizon_bars: int = 100) -> dict | None:
    """After the fact: did price reach TP or SL first within the horizon bars?

    Uses only bars AFTER as_of (the future relative to the decision), which is
    legitimate here because we are grading a past decision, not making one.
    """
    if signal is None:
        return None
    future = entry[entry.time >= as_of_ts].head(horizon_bars)
    if future.empty:
        return None
    buy = signal.side == "BUY"
    stop, target = signal.stop_loss, signal.take_profits[0]
    for _, bar in future.iterrows():
        hit_stop = bar.low <= stop if buy else bar.high >= stop
        hit_target = bar.high >= target if buy else bar.low <= target
        if hit_stop and hit_target:
            return {"outcome": "AMBIGUOUS", "bar_time": int(bar.time),
                    "first_touch": "stop"}  # conservative same-bar convention
        if hit_stop:
            return {"outcome": "SL", "bar_time": int(bar.time)}
        if hit_target:
            return {"outcome": "TP1", "bar_time": int(bar.time)}
    return {"outcome": "OPEN", "bar_time": int(future.time.iloc[-1])}


class TimeMachine:
    def __init__(self, store: Store):
        self.store = store
        self._ensure_table()

    def _ensure_table(self) -> None:
        with self.store._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS experiments(
                experiment_id TEXT PRIMARY KEY,
                as_of INTEGER NOT NULL, created_at REAL NOT NULL,
                decision_json TEXT NOT NULL, outcome_json TEXT NOT NULL,
                params_json TEXT NOT NULL)""")

    def run_experiment(self, experiment_id: str, entry: pd.DataFrame, higher: pd.DataFrame,
                       strategy, as_of_ts: int, *, horizon_bars: int = 100) -> dict:
        """Run a strategy on truncated data, grade it against the post-window,
        persist both sides, and return the full record."""
        past_entry = slice_as_of(entry, as_of_ts)
        past_higher = slice_as_of(higher, as_of_ts)
        signal = strategy(past_entry, past_higher) if len(past_entry) else None
        decision = {
            "as_of": int(as_of_ts),
            "strategy_said": None if signal is None else {
                "side": signal.side, "entry": signal.entry,
                "stop_loss": signal.stop_loss, "take_profits": list(signal.take_profits),
                "reason": signal.reason,
            },
        }
        outcome = evaluate_outcome(entry, signal, as_of_ts, horizon_bars=horizon_bars)
        record = {
            "experiment_id": experiment_id,
            "as_of": int(as_of_ts),
            "decision": decision,
            "outcome": outcome,
            "run_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.store._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO experiments(experiment_id, as_of, created_at, "
                "decision_json, outcome_json, params_json) VALUES(?,?,?,?,?,?)",
                (experiment_id, int(as_of_ts), time.time(),
                 json.dumps(decision, ensure_ascii=False),
                 json.dumps(outcome, ensure_ascii=False),
                 json.dumps({"horizon_bars": horizon_bars})),
            )
        self.store.append_event("time_machine_experiment", {
            "experiment_id": experiment_id, "as_of": int(as_of_ts),
            "outcome": (outcome or {}).get("outcome")})
        return record

    def run_committee_experiment(self, experiment_id: str, decision: dict,
                                 outcome: dict | None, *, as_of_ts: int,
                                 arm: str, model_id: str = "",
                                 horizon_bars: int = 100) -> dict:
        """Persist a committee-replay decision and its post-hoc outcome.

        The decision dict must already be point-in-time (the replay harness
        enforces the no-look-ahead guard before the committee is invoked);
        this method only records both sides with the experiment arm and
        model identity in params for reproducible ablation comparisons.
        """
        record = {
            "experiment_id": experiment_id,
            "as_of": int(as_of_ts),
            "decision": decision,
            "outcome": outcome,
            "run_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.store._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO experiments(experiment_id, as_of, created_at, "
                "decision_json, outcome_json, params_json) VALUES(?,?,?,?,?,?)",
                (experiment_id, int(as_of_ts), time.time(),
                 json.dumps(decision, ensure_ascii=False, allow_nan=False, default=str),
                 json.dumps(outcome, ensure_ascii=False, allow_nan=False, default=str),
                 json.dumps({"horizon_bars": horizon_bars, "arm": arm,
                             "model_id": model_id, "kind": "committee_replay"})),
            )
        self.store.append_event("committee_replay_experiment", {
            "experiment_id": experiment_id, "as_of": int(as_of_ts), "arm": arm,
            "outcome": (outcome or {}).get("outcome")})
        return record

    def replay(self, experiment_id: str) -> dict | None:
        """Reproduce the stored decision and outcome record exactly."""
        with self.store._connect() as db:
            row = db.execute("SELECT * FROM experiments WHERE experiment_id=?",
                             (experiment_id,)).fetchone()
        if row is None:
            return None
        return {
            "experiment_id": row["experiment_id"],
            "as_of": int(row["as_of"]),
            "decision": json.loads(row["decision_json"]),
            "outcome": json.loads(row["outcome_json"]),
            "params": json.loads(row["params_json"]),
        }

    def list_experiments(self, limit: int = 50) -> list[dict]:
        with self.store._connect() as db:
            rows = db.execute("SELECT experiment_id, as_of, created_at FROM experiments "
                             "ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]
