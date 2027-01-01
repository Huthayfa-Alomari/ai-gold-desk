"""Outcome Tracking Engine (§5): close the real learning feedback loop.

Every qualified research signal recorded in the Decision Journal is tracked
through subsequent CLOSED candles and graded exactly once:

    TP1 / SL / AMBIGUOUS / LIMIT_NOT_FILLED / EXPIRED

PENDING is not an outcome: it means the observation window has not
completed yet. Once the horizon completes without TP/SL the signal is
graded EXPIRED (reason ``horizon_reached``) — a signal can never stay
pending forever, and an old window is never re-scanned needlessly.

Timeline contract (canonical UTC epoch seconds, PR #8 review fix):

- ``decision_ts`` — the wall-clock instant the signal was ISSUED, captured
  after the committee, supervisor and risk checks, immediately before the
  plan is journaled. Grading eligibility: ONLY bars whose OPEN time is at
  or after ``decision_ts`` participate. A bar that opened before the
  decision contains pre-decision movement and is never used, even if it
  closed after the decision. (``decision_ts`` is captured with ceil() so a
  bar opening in the same second cannot leak sub-second pre-decision
  movement.) If ``decision_ts`` equals a bar's open time exactly, that bar
  is eligible: it started at the decision instant, not before it.
- ``reference_bar_ts`` — open time of the last CLOSED M15 bar the analysis
  referenced. Informational provenance only; NEVER a grading boundary.
- Legacy signals (recorded before this contract, carrying only ``as_of`` =
  bar open time) keep their original contract: bars opening strictly AFTER
  ``as_of``.

Validity window ordering (never grade an expired signal):

1. Determine the decision instant (the grading boundary).
2. Determine the signal's validity end (``valid_until``).
3. Determine the evaluation horizon (``horizon_bars``).
4. Determine the bars that fall ENTIRELY within the validity window
   (open >= boundary AND close = open + step <= valid_until) — only these
   grade TP/SL. A bar overlapping the expiry instant is excluded, and the
   first bar opening after ``valid_until`` grades EXPIRED
   (``validity_window_elapsed``) BEFORE any TP/SL inside it is considered.
5. For LIMIT signals: the fill is only valid on a bar entirely within the
   validity window.
6. TP/SL are graded only after entry conditions hold.

LIMIT fills are conservative and documented:

- The fill price is assumed to be the limit price — a RESEARCH assumption,
  never a real fill (gaps through the level included).
- In the FILL bar the touch order is unknowable from OHLC, so TP is never
  credited in the fill bar (the TP touch may have preceded the fill);
  SL in the fill bar counts (worst case); TP and SL both touched in the
  fill bar -> AMBIGUOUS.
- Post-fill grading continues to the horizon (validity gates the fill,
  not the management of the filled position).

Data integrity (any flaw prevents grading instead of guessing):

- Bars must be strictly increasing in time (duplicates or inversions
  truncate the window at the first violation).
- OHLC sanity per bar (high >= max(open, close), low <= min(open, close),
  high >= low, positive prices); a violation truncates the window there.
- ``now_ts``: bars that have not fully closed yet are excluded.
- If the reloaded history no longer covers a pending signal's window the
  signal stays PENDING (never guessed); a ``history_provider`` callback
  can supply deeper M15 history read-only through the existing
  MarketData interface.

Every outcome is a HYPOTHETICAL RESEARCH OUTCOME — nothing in this module
observes or assumes a real executed trade, and nothing here can send an
order. Recording is idempotent (the journal's append-once outcome column)
and fully resumable: the pending set is derived from the database via a
dedicated ungraded query (paged, so a growing graded history can never
push pending signals out of the tracking window).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from decision_journal import DecisionJournal

logger = logging.getLogger(__name__)

HYPOTHETICAL = {"hypothetical_research_outcome": True}
DEFAULT_HORIZON_BARS = 200          # M15 bars ≈ ~2 trading days
DEFAULT_LIMIT_VALIDITY_BARS = 48    # limit untouched after 12h of M15 -> not filled
_M15_SECONDS = 900                  # fallback bar size when a single bar is given


@dataclass(frozen=True)
class TrackedSignal:
    decision_id: str
    created_at: float
    as_of: int                        # legacy: reference bar open time
    symbol: str
    direction: str                    # BUY / SELL
    entry_type: str                   # MARKET / LIMIT
    entry: float
    stop_loss: float
    take_profit: float                # TP1
    valid_until: int | None           # epoch; None = horizon-bound only
    decision_ts: int | None = None    # UTC instant the signal was issued
    reference_bar_ts: int | None = None   # last closed M15 bar the analysis saw

    @property
    def grading_boundary(self) -> int:
        """Bars opening at/after this instant participate in grading.

        New signals: decision_ts (>= semantics — a bar opening exactly at
        the decision instant started at the decision, not before it).
        Legacy signals: as_of is a bar-open stamp, so the original strictly
        AFTER contract applies.
        """
        return int(self.decision_ts) if self.decision_ts is not None \
            else int(self.as_of)

    @property
    def boundary_inclusive(self) -> bool:
        return self.decision_ts is not None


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
    decision_ts = signal.get("decision_ts")
    reference = signal.get("reference_bar_ts")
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
        decision_ts=int(decision_ts) if decision_ts else None,
        reference_bar_ts=int(reference) if reference else None,
    )


def _bar_step(bars: pd.DataFrame) -> int:
    """Median positive inter-bar gap (robust to weekends and holes)."""
    if len(bars) < 2:
        return _M15_SECONDS
    diffs = [b - a for a, b in zip(bars.time.to_numpy()[:-1],
                                   bars.time.to_numpy()[1:]) if b > a]
    if not diffs:
        return _M15_SECONDS
    diffs.sort()
    return int(diffs[len(diffs) // 2])


def _eligible_bars(bars: pd.DataFrame, signal: TrackedSignal,
                   *, now_ts: float | None) -> pd.DataFrame:
    """Bars that may grade the signal, with integrity truncation.

    Eligibility: bar OPEN at/after the decision instant (inclusive for
    decision_ts signals, strictly-after for legacy as_of signals). Bars
    that have not fully closed by ``now_ts`` are excluded. The window
    truncates at the first integrity violation (non-monotonic time,
    duplicate stamp, insane OHLC) — the signal then stays PENDING rather
    than being graded on damaged data.
    """
    if signal.boundary_inclusive:
        eligible = bars[bars.time >= signal.grading_boundary]
    else:
        eligible = bars[bars.time > signal.grading_boundary]
    if now_ts is not None:
        step = _bar_step(bars)
        eligible = eligible[eligible.time + step <= int(now_ts)]
    if eligible.empty:
        return eligible
    times = eligible.time.to_numpy()
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:          # inversion or duplicate
            eligible = eligible.iloc[:i]
            break
    def _sane(bar) -> bool:
        return (bar.high >= bar.low
                and bar.high >= max(bar.open, bar.close)
                and bar.low <= min(bar.open, bar.close)
                and min(bar.open, bar.high, bar.low, bar.close) > 0)
    for i, bar in enumerate(eligible.itertuples(), start=1):
        if not _sane(bar):
            eligible = eligible.iloc[:i - 1]
            break
    return eligible


class OutcomeTracker:
    """Grades journal signals against post-decision closed candles."""

    def __init__(self, journal: DecisionJournal,
                 horizon_bars: int = DEFAULT_HORIZON_BARS,
                 limit_validity_bars: int = DEFAULT_LIMIT_VALIDITY_BARS):
        self.journal = journal
        self.horizon_bars = max(1, int(horizon_bars))
        self.limit_validity_bars = max(1, int(limit_validity_bars))

    # ── pending discovery (DB-derived => restart-safe, paged) ─────────
    def pending(self, symbol: str | None = None) -> list[TrackedSignal]:
        """Every ungraded qualifying signal — paged through the journal's
        dedicated ungraded query so a growing graded history can never
        push pending signals out of view."""
        pending: list[TrackedSignal] = []
        page = 500
        offset = 0
        while True:
            rows = self.journal.ungraded_decisions(limit=page, offset=offset,
                                                   symbol=symbol)
            for row in rows:
                record = self.journal.get_decision(row["decision_id"]) or {}
                signal = _signal_from_decision(record)
                if signal is not None:
                    pending.append(signal)
            if len(rows) < page:
                return pending
            offset += page

    # ── grading ───────────────────────────────────────────────────
    def grade(self, signal: TrackedSignal, bars: pd.DataFrame, *,
              now_ts: float | None = None) -> dict | None:
        """Grade one signal against bars that opened at/after the decision.

        Returns the outcome payload, or None while the signal is PENDING
        (observation window not yet complete or data not yet available).
        """
        future = _eligible_bars(bars, signal, now_ts=now_ts)
        if future.empty:
            return None
        step = _bar_step(bars)
        direction = 1 if signal.direction == "BUY" else -1
        risk = abs(signal.entry - signal.stop_loss)
        if risk <= 0:
            return {**HYPOTHETICAL, "outcome": "EXPIRED",
                    "reason": "zero_risk_invalid_geometry"}

        if signal.entry_type == "LIMIT":
            payload = self._grade_limit(signal, future, direction, risk, step)
        else:
            payload = self._grade_market(signal, future, direction, risk, step)
        if payload is not None:
            return payload

        # No resolution within the eligible bars. If the full horizon of
        # eligible bars has already been observed, the signal is EXPIRED —
        # never pending forever, never re-scanned on the same old window.
        if len(future) >= self.horizon_bars:
            return self._finish(signal, "EXPIRED", int(future.time.iloc[-1]),
                                0.0, 0.0, risk, reason="horizon_reached")
        return None                        # PENDING: horizon not complete yet

    def _grade_market(self, signal: TrackedSignal, future: pd.DataFrame,
                      direction: int, risk: float, step: int) -> dict | None:
        mfe = mae = 0.0
        for bar in future.itertuples():
            # Validity BEFORE any TP/SL: a bar opening after the validity
            # window has expired the signal first.
            if signal.valid_until and int(bar.time) > signal.valid_until:
                return self._finish(signal, "EXPIRED", bar.time, mfe, mae, risk,
                                    reason="validity_window_elapsed")
            # A bar overlapping the expiry instant is not fully within the
            # validity window -> excluded from grading (documented).
            if signal.valid_until and int(bar.time) + step > signal.valid_until:
                continue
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
        return None                        # PENDING within what is observable

    def _grade_limit(self, signal: TrackedSignal, future: pd.DataFrame,
                     direction: int, risk: float, step: int) -> dict | None:
        # The validity window is explicit or anchored on the decision
        # instant: deterministic and restart-safe (never re-derived from
        # whichever bars happen to be loaded).
        validity = signal.valid_until or (
            signal.grading_boundary + self.limit_validity_bars * step)
        mfe = mae = 0.0
        filled_at: int | None = None
        for bar in future.itertuples():
            if filled_at is None:
                # Entry phase: the fill is only valid on a bar entirely
                # within the validity window.
                if int(bar.time) > validity:
                    return self._finish(signal, "LIMIT_NOT_FILLED", bar.time,
                                        0.0, 0.0, risk,
                                        reason="validity_window_elapsed")
                if int(bar.time) + step > validity:
                    continue                     # overlaps expiry: excluded
                touched = bar.low <= signal.entry if direction > 0 \
                    else bar.high >= signal.entry
                if not touched:
                    continue
                # Filled at the limit price (research assumption, not a
                # real fill; gaps through the level included).
                filled_at = int(bar.time)
                hit_stop = bar.low <= signal.stop_loss if direction > 0 \
                    else bar.high >= signal.stop_loss
                hit_target = bar.high >= signal.take_profit if direction > 0 \
                    else bar.low <= signal.take_profit
                # In the fill bar the touch order is unknowable from OHLC:
                # TP may have preceded the fill -> never credited here;
                # SL counts (conservative worst case); both -> AMBIGUOUS.
                if hit_stop and hit_target:
                    return self._finish(signal, "AMBIGUOUS", bar.time,
                                        0.0, 0.0, risk,
                                        reason="same_bar_as_fill",
                                        filled_at=filled_at)
                if hit_stop:
                    return self._finish(signal, "SL", bar.time, 0.0, 0.0, risk,
                                        filled_at=filled_at)
                continue                       # TP in the fill bar: not credited
            # Management phase (post-fill): grade TP/SL to the horizon.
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
                                    reason="same_bar_as_fill",
                                    filled_at=filled_at)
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

    # ── the loop ──────────────────────────────────────────────────
    def run(self, bars_by_symbol: dict[str, pd.DataFrame], *,
            now_ts: float | None = None,
            history_provider: Callable[[str, int], pd.DataFrame | None] | None
            = None) -> dict[str, int]:
        """Grade every pending signal; returns counters. Idempotent by
        construction: record_outcome refuses double writes.

        ``history_provider(symbol, count)`` optionally supplies deeper
        read-only M15 history (through the existing MarketData interface)
        when the passed window does not reach back to an old signal's
        decision instant — the last ~300 live bars are not assumed to
        cover every pending signal.
        """
        counters = {"graded": 0, "already_recorded": 0, "still_open": 0,
                    "TP1": 0, "SL": 0, "AMBIGUOUS": 0,
                    "LIMIT_NOT_FILLED": 0, "EXPIRED": 0}
        for signal in self.pending():
            bars = bars_by_symbol.get(signal.symbol)
            if bars is None or bars.empty:
                bars = None
            required_gap = (_bar_step(bars) * (
                1 if signal.boundary_inclusive else 2)
                if bars is not None and not bars.empty else 0)
            if (bars is not None and not bars.empty
                    and int(bars.time.min()) - signal.grading_boundary
                    >= required_gap):
                # A recent fragment cannot grade an old signal: an earlier
                # unseen bar may already have hit TP/SL. Missing provider or
                # incomplete history therefore leaves the signal PENDING.
                if history_provider is None:
                    bars = None
                    logger.warning(
                        "no deep-history provider for old decision %s; leaving PENDING",
                        signal.decision_id)
                else:
                    step = _bar_step(bars)
                    span_bars = int((int(bars.time.max()) - signal.grading_boundary)
                                    // max(1, step)) + self.horizon_bars + 10
                    try:
                        deeper = history_provider(signal.symbol, span_bars)
                    except Exception as exc:                 # noqa: BLE001
                        logger.warning("history provider failed for %s: %s",
                                       signal.symbol, exc)
                        deeper = None
                    covered = (
                        deeper is not None and not deeper.empty
                        and "time" in deeper.columns
                        and len(deeper) >= span_bars
                        and int(deeper.time.min()) <= signal.grading_boundary
                    )
                    if not covered:
                        bars = None
                        logger.warning(
                            "incomplete M15 history for %s decision %s "
                            "(requested=%s, received=%s); leaving PENDING",
                            signal.symbol, signal.decision_id, span_bars,
                            0 if deeper is None else len(deeper))
                    else:
                        bars = pd.concat([bars, deeper]).drop_duplicates(
                            subset="time").sort_values("time")
            if bars is None or bars.empty:
                counters["still_open"] += 1
                continue
            outcome = self.grade(signal, bars, now_ts=now_ts)
            if outcome is None:
                counters["still_open"] += 1
                continue
            outcome["time_to_outcome_bars"] = max(
                0, int((outcome["graded_at_bar"] - signal.grading_boundary) /
                       max(1, _bar_step(bars))))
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


def register_research_signal(journal: DecisionJournal, *, symbol: str,
                             direction: str, entry_type: str, entry: float,
                             stop_loss: float, take_profit: float,
                             as_of: int, valid_until: int | None = None,
                             committee: dict | None = None,
                             strategy: str = "", session: str = "research",
                             data_quality: str = "OK",
                             decision_ts: int | None = None,
                             reference_bar_ts: int | None = None) -> str:
    """Register a standalone research signal for outcome tracking.

    Committee decisions already flow through main.finalize_cycle; this entry
    point lets research strategies (e.g. MGD plans) enter the SAME tracked
    pipeline with full provenance. ``decision_ts`` is the wall-clock issue
    instant (grading boundary); ``as_of``/``reference_bar_ts`` describe the
    reference bar. Invalid directional geometry is rejected at registration.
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
                **({"decision_ts": int(decision_ts)}
                   if decision_ts is not None else {}),
                **({"reference_bar_ts": int(reference_bar_ts)}
                   if reference_bar_ts is not None else {}),
                **HYPOTHETICAL},
    )
    return decision_id


def outcome_summary(journal: DecisionJournal, limit: int | None = None) -> dict:
    """Aggregate all hypothetical outcomes; optionally cap for callers.

    By default, page through the complete journal instead of silently
    understating long-running totals at an arbitrary 2,000-row limit.
    """
    counts = {"TP1": 0, "SL": 0, "AMBIGUOUS": 0, "LIMIT_NOT_FILLED": 0,
              "EXPIRED": 0, "OPEN": 0, "total": 0}
    page_size, offset = 500, 0
    while limit is None or offset < int(limit):
        page_limit = page_size if limit is None else min(page_size, int(limit) - offset)
        page = journal.list_decisions(limit=page_limit, offset=offset)
        for row in page:
            record = journal.get_decision(row["decision_id"]) or {}
            signal = record.get("signal") or {}
            if signal.get("decision") not in {"BUY", "SELL"}:
                # WAIT/empty journal cycles are not tracked signals.
                continue
            counts["total"] += 1
            if not row["has_outcome"]:
                counts["OPEN"] += 1
                continue
            outcome = (record.get("outcome") or {}).get("outcome")
            if outcome in counts:
                counts[outcome] += 1
        if len(page) < page_limit:
            break
        offset += page_limit
    return counts
