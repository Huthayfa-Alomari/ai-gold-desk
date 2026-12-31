"""Outcome Tracking Engine (§5): close the real learning feedback loop.

Every qualified research signal recorded in the Decision Journal is tracked
through subsequent CLOSED candles and graded exactly once:

    TP1 / SL / OPEN / AMBIGUOUS / LIMIT_NOT_FILLED / EXPIRED

Grading rules (conservative, consistent with time_machine.evaluate_outcome):
- Evaluation uses ONLY bars at/after the decision's as-of instant; the bar
  that was closing at decision time is never used to grade it.
- MARKET-style signals: entry at `entry_reference`; SL/TP1 checked per bar;
  both touched within one bar -> AMBIGUOUS (order unknowable from OHLC).
- LIMIT-style signals: the entry must be touched (wick through the level)
  within the validity window; untouched expiry -> LIMIT_NOT_FILLED; a
  decision whose `valid_until` passed without qualification -> EXPIRED.
- Unresolved at the end of the available window -> OPEN (never graded as
  win/loss; excluded from final metrics by downstream gates).
- MFE/MAE (in R units) and time-to-outcome are recorded for case memory.

Every outcome is a HYPOTHETICAL RESEARCH OUTCOME — nothing in this module
observes or assumes a real executed trade. Recording is idempotent (the
journal's append-once outcome column) and fully resumable: the pending set
is derived from the database, so a restart simply continues.

Broker data changes: if the reloaded history no longer covers a pending
signal's window, the signal stays OPEN (never guessed). Non-monotonic or
gapped windows stop grading that signal at the gap (fail-safe skip).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from decision_journal import DecisionJournal

logger = logging.getLogger(__name__)

HYPOTHETICAL = {"hypothetical_research_outcome": True}
DEFAULT_HORIZON_BARS = 200          # M15 bars ≈ ~2 trading days
DEFAULT_LIMIT_VALIDITY_BARS = 48    # limit untouched after 12h of M15 -> not filled


@dataclass(frozen=True)
class TrackedSignal:
    decision_id: str
    created_at: float
    as_of: int                        # decision bar time (UTC epoch)
    symbol: str
    direction: str                    # BUY / SELL
    entry_type: str                   # MARKET / LIMIT
    entry: float
    stop_loss: float
    take_profit: float                # TP1
    valid_until: int | None           # epoch; None = horizon-bound only


def _signal_from_decision(record: dict) -> TrackedSignal | None:
    signal = record.get("signal") or {}
    if signal.get("decision") not in {"BUY", "SELL"}:
        return None
    entry = signal.get("entry_reference") or signal.get("entry")
    stop = signal.get("stop_loss")
    target = signal.get("take_profit")
    if not entry or not stop or not target:
        return None
    side = str(signal["decision"])
    direction = 1 if side == "BUY" else -1
    if (float(entry) - float(stop)) * direction <= 0:
        return None
    if (float(target) - float(entry)) * direction <= 0:
        return None
    return TrackedSignal(
        decision_id=record["decision_id"],
        created_at=float(record["created_at"]),
        as_of=int(signal.get("as_of") or record.get("bar_ts") or 0),
        symbol=str(record.get("symbol") or "XAUUSD"),
        direction=side,
        entry_type=str(signal.get("entry_type") or "MARKET").upper(),
        entry=float(entry),
        stop_loss=float(stop),
        take_profit=float(target),
        valid_until=int(signal["valid_until"]) if signal.get("valid_until") else None,
    )


class OutcomeTracker:
    """Grades journal signals against post-decision closed candles."""

    def __init__(self, journal: DecisionJournal,
                 horizon_bars: int = DEFAULT_HORIZON_BARS,
                 limit_validity_bars: int = DEFAULT_LIMIT_VALIDITY_BARS):
        self.journal = journal
        self.horizon_bars = max(1, int(horizon_bars))
        self.limit_validity_bars = max(1, int(limit_validity_bars))

    # ── pending discovery (DB-derived => restart-safe) ────────────────
    def pending(self, symbol: str | None = None) -> list[TrackedSignal]:
        pending: list[TrackedSignal] = []
        for row in self.journal.list_decisions(limit=2000, symbol=symbol):
            if row["has_outcome"]:
                continue
            record = self.journal.get_decision(row["decision_id"]) or {}
            signal = _signal_from_decision(record)
            if signal is not None:
                pending.append(signal)
        return pending

    # ── grading ───────────────────────────────────────────────────────
    def grade(self, signal: TrackedSignal, bars: pd.DataFrame) -> dict | None:
        """Grade one signal against bars strictly after `as_of`.

        `bars` must carry canonical UTC `time` (P0 contract), strictly
        increasing, and may contain the entire available window; only the
        portion after as_of participates. Returns the outcome payload or
        None when the window is not yet decisive (stays pending).
        """
        future = bars[bars.time > int(signal.as_of)].head(self.horizon_bars)
        if future.empty:
            return None
        # Fail-safe: a non-monotonic reload (broker history change) stops
        # grading at the first inversion instead of misreading it.
        times = future.time.to_numpy()
        if (times[1:] <= times[:-1]).any():
            future = future.iloc[:1] if len(future) > 1 else future
        direction = 1 if signal.direction == "BUY" else -1
        risk = abs(signal.entry - signal.stop_loss)
        if risk <= 0:
            return {**HYPOTHETICAL, "outcome": "OPEN", "reason": "zero_risk"}

        if signal.entry_type == "LIMIT":
            return self._grade_limit(signal, future, direction, risk)
        return self._grade_market(signal, future, direction, risk)

    def _grade_market(self, signal: TrackedSignal, future: pd.DataFrame,
                      direction: int, risk: float) -> dict:
        mfe = mae = 0.0
        for bar in future.itertuples():
            favourable = (bar.high - signal.entry) if direction > 0 \
                else (signal.entry - bar.low)
            adverse = (signal.entry - bar.low) if direction > 0 \
                else (bar.high - signal.entry)
            mfe = max(mfe, favourable)
            mae = max(mae, adverse)
            hit_stop = bar.low <= signal.stop_loss if direction > 0 \
                else bar.high >= signal.stop_loss
            hit_target = bar.high >= signal.take_profit if direction > 0 \
                else bar.low <= signal.take_profit
            if hit_stop and hit_target:
                return self._finish(signal, "AMBIGUOUS", bar.time, mfe, mae, risk)
            if hit_stop:
                return self._finish(signal, "SL", bar.time, mfe, mae, risk)
            if hit_target:
                return self._finish(signal, "TP1", bar.time, mfe, mae, risk)
            if signal.valid_until and int(bar.time) > signal.valid_until:
                return self._finish(signal, "EXPIRED", bar.time, mfe, mae, risk,
                                    reason="validity_window_elapsed")
        return None                        # OPEN: keep pending, no grading

    def _grade_limit(self, signal: TrackedSignal, future: pd.DataFrame,
                     direction: int, risk: float) -> dict:
        validity = signal.valid_until or (
            int(future.time.iloc[0]) + self.limit_validity_bars *
            max(1, int(future.time.iloc[1] - future.time.iloc[0]))
            if len(future) > 1 else None)
        mfe = mae = 0.0
        filled_at: int | None = None
        for bar in future.itertuples():
            touched = bar.low <= signal.entry if direction > 0 \
                else bar.high >= signal.entry
            if not touched:
                if validity and int(bar.time) > validity:
                    return self._finish(signal, "LIMIT_NOT_FILLED", bar.time,
                                        0.0, 0.0, risk,
                                        reason="limit_never_touched")
                continue
            # Filled at the limit price; remember the FILL bar (entry time).
            if filled_at is None:
                filled_at = int(bar.time)
            favourable = (bar.high - signal.entry) if direction > 0 \
                else (signal.entry - bar.low)
            adverse = (signal.entry - bar.low) if direction > 0 \
                else (bar.high - signal.entry)
            mfe = max(mfe, favourable)
            mae = max(mae, adverse)
            hit_stop = bar.low <= signal.stop_loss if direction > 0 \
                else bar.high >= signal.stop_loss
            hit_target = bar.high >= signal.take_profit if direction > 0 \
                else bar.low <= signal.take_profit
            if hit_stop and hit_target:
                return self._finish(signal, "AMBIGUOUS", bar.time, mfe, mae, risk,
                                    reason="same_bar_as_fill", filled_at=filled_at)
            if hit_stop:
                return self._finish(signal, "SL", bar.time, mfe, mae, risk,
                                    filled_at=filled_at)
            if hit_target:
                return self._finish(signal, "TP1", bar.time, mfe, mae, risk,
                                    filled_at=filled_at)
        return None

    @staticmethod
    def _finish(signal: TrackedSignal, outcome: str, bar_time: int,
                mfe: float, mae: float, risk: float, *,
                reason: str = "", filled_at: int | None = None) -> dict:
        payload: dict[str, Any] = {
            **HYPOTHETICAL,
            "outcome": outcome,
            "graded_at_bar": int(bar_time),
            "mfe_r": round(mfe / risk, 3),
            "mae_r": round(mae / risk, 3),
            "time_to_outcome_bars": None,       # filled by tracker.run
        }
        if reason:
            payload["reason"] = reason
        if filled_at is not None:
            payload["filled_at"] = filled_at
        return payload

    # ── the loop ──────────────────────────────────────────────────────
    def run(self, bars_by_symbol: dict[str, pd.DataFrame]) -> dict[str, int]:
        """Grade every pending signal; returns counters. Idempotent by
        construction: record_outcome refuses double writes."""
        counters = {"graded": 0, "already_recorded": 0, "still_open": 0,
                    "TP1": 0, "SL": 0, "AMBIGUOUS": 0,
                    "LIMIT_NOT_FILLED": 0, "EXPIRED": 0}
        for signal in self.pending():
            bars = bars_by_symbol.get(signal.symbol)
            if bars is None or bars.empty:
                counters["still_open"] += 1
                continue
            outcome = self.grade(signal, bars)
            if outcome is None:
                counters["still_open"] += 1
                continue
            outcome["time_to_outcome_bars"] = max(
                0, int((outcome["graded_at_bar"] - signal.as_of) /
                       max(1, _bar_seconds(bars))))
            if outcome["outcome"] in counters:
                counters[outcome["outcome"]] += 1
            appended = self.journal.record_outcome(signal.decision_id, outcome)
            if appended:
                counters["graded"] += 1
                logger.info("outcome %s for decision %s: %s",
                            outcome["outcome"], signal.decision_id, signal.symbol)
            else:
                counters["already_recorded"] += 1
        return counters


def _bar_seconds(bars: pd.DataFrame) -> int:
    if len(bars) < 2:
        return 900
    diffs = [b - a for a, b in zip(bars.time.to_numpy()[:-1],
                                   bars.time.to_numpy()[1:]) if b > a]
    return int(min(diffs)) if diffs else 900


def register_research_signal(journal: DecisionJournal, *, symbol: str,
                             direction: str, entry_type: str, entry: float,
                             stop_loss: float, take_profit: float,
                             as_of: int, valid_until: int | None = None,
                             committee: dict | None = None,
                             strategy: str = "", session: str = "research",
                             data_quality: str = "OK") -> str:
    """Register a standalone research signal for outcome tracking.

    Committee decisions already flow through main.finalize_cycle; this entry
    point lets research strategies (e.g. MGD plans) enter the SAME tracked
    pipeline with full provenance. Returns the decision id.

    Invalid directional geometry (stop on the wrong side of the entry, or
    target behind the entry) is rejected at registration: a signal that
    could never be graded consistently must not enter the tracked pipeline.
    """
    direction_sign = 1 if direction.upper() == "BUY" else -1
    if direction.upper() not in {"BUY", "SELL"}:
        raise ValueError("direction must be BUY or SELL")
    if (float(entry) - float(stop_loss)) * direction_sign <= 0:
        raise ValueError("stop_loss is on the wrong side of the entry")
    if (float(take_profit) - float(entry)) * direction_sign <= 0:
        raise ValueError("take_profit is behind the entry")
    decision_id = journal.record_cycle(
        symbol=symbol, session=session, bar_ts=int(as_of),
        data_quality=data_quality,
        committee=committee or {},
        signal={"decision": direction.upper(), "entry_type": entry_type.upper(),
                "entry_reference": float(entry), "stop_loss": float(stop_loss),
                "take_profit": float(take_profit), "as_of": int(as_of),
                "valid_until": valid_until, "strategy": strategy,
                **HYPOTHETICAL},
    )
    return decision_id


def outcome_summary(journal: DecisionJournal, limit: int = 2000) -> dict:
    """Aggregate completed hypothetical outcomes (learning inputs)."""
    counts = {"TP1": 0, "SL": 0, "AMBIGUOUS": 0, "LIMIT_NOT_FILLED": 0,
              "EXPIRED": 0, "OPEN": 0, "total": 0}
    for row in journal.list_decisions(limit=limit):
        counts["total"] += 1
        if not row["has_outcome"]:
            counts["OPEN"] += 1
            continue
        record = journal.get_decision(row["decision_id"]) or {}
        outcome = (record.get("outcome") or {}).get("outcome")
        if outcome in counts:
            counts[outcome] += 1
    return counts
