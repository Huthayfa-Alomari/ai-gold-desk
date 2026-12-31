"""§5 Outcome Tracking Engine: the closed learning feedback loop."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import decision_journal as dj
from decision_journal import DecisionJournal
from outcome_tracker import (OutcomeTracker, outcome_summary,
                             register_research_signal)


class FakeClock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def journal(tmp_path, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(dj, "time", SimpleNamespace(time=clock))
    journal = DecisionJournal(str(tmp_path / "ot.db"))
    journal.clock = clock
    return journal


def bars_from(start: int, rows: list[tuple[float, float, float, float]]):
    """Canonical-UTC M15 bars: (open, high, low, close)."""
    return pd.DataFrame(
        [{"time": start + i * 900, "open": o, "high": h, "low": l, "close": c}
         for i, (o, h, l, c) in enumerate(rows)])


AS_OF = 1_781_000_000


def commit_signal(journal, *, direction="BUY", entry_type="MARKET", entry=2000.0,
                  sl=1995.0, tp=2010.0, valid_until=None, at=1000.0):
    journal.clock.now = at
    return register_research_signal(
        journal, symbol="XAUUSD", direction=direction, entry_type=entry_type,
        entry=entry, stop_loss=sl, take_profit=tp, as_of=AS_OF,
        valid_until=valid_until)


# ── market-style grading ──────────────────────────────────────────────

def test_market_tp1_with_mfe_mae(journal):
    did = commit_signal(journal)
    bars = bars_from(AS_OF + 900, [(2000, 2004, 1999, 2003), (2003, 2012, 2002, 2011)])
    tracker = OutcomeTracker(journal)
    counters = tracker.run({"XAUUSD": bars})
    assert counters["TP1"] == 1 and counters["graded"] == 1
    outcome = journal.get_decision(did)["outcome"]
    assert outcome["outcome"] == "TP1"
    assert outcome["hypothetical_research_outcome"] is True
    assert outcome["mfe_r"] == pytest.approx(12.0 / 5.0)   # (2012-2000)/5
    assert outcome["mae_r"] == pytest.approx(1.0 / 5.0)    # (2000-1999)/5
    assert outcome["time_to_outcome_bars"] == 2


def test_market_sl_then_ambiguous_same_bar(journal):
    did = commit_signal(journal)
    sl_first = bars_from(AS_OF + 900, [(2000, 2001, 1994, 1995)])
    assert OutcomeTracker(journal).run({"XAUUSD": sl_first})["SL"] == 1
    assert journal.get_decision(did)["outcome"]["outcome"] == "SL"

    did2 = commit_signal(journal, at=1001.0)
    both = bars_from(AS_OF + 900, [(2000, 2011, 1994, 1996)])  # TP+SL same bar
    assert OutcomeTracker(journal).run({"XAUUSD": both})["AMBIGUOUS"] == 1
    assert journal.get_decision(did2)["outcome"]["outcome"] == "AMBIGUOUS"


def test_decision_bar_is_never_used_for_grading(journal):
    """The bar that was still closing at decision time must not grade it."""
    commit_signal(journal)
    # Bar AT as_of hits SL (low=1990) — must be ignored; next bar hits TP.
    bars = pd.concat([
        pd.DataFrame([{"time": AS_OF, "open": 2000, "high": 2001,
                       "low": 1990, "close": 1991}]),
        bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])])
    assert OutcomeTracker(journal).run({"XAUUSD": bars})["TP1"] == 1


def test_market_expired_after_validity(journal):
    commit_signal(journal, valid_until=AS_OF + 3 * 900)
    bars = bars_from(AS_OF + 900, [(2000, 2002, 1998, 2001)] * 5)
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["EXPIRED"] == 1


def test_unresolved_stays_open_and_is_not_graded(journal):
    did = commit_signal(journal)
    bars = bars_from(AS_OF + 900, [(2000, 2002, 1998, 2001)] * 3)
    tracker = OutcomeTracker(journal)
    counters = tracker.run({"XAUUSD": bars})
    assert counters["still_open"] == 1 and counters["graded"] == 0
    assert journal.get_decision(did)["outcome"] is None
    # Summary reports it as OPEN, never as a win/loss.
    assert outcome_summary(journal)["OPEN"] == 1


# ── limit-style grading ───────────────────────────────────────────────

def test_limit_filled_then_tp(journal):
    did = commit_signal(journal, entry_type="LIMIT", entry=1995.0, sl=1990.0,
                        tp=2005.0)
    bars = bars_from(AS_OF + 900, [(2000, 2001, 1997, 1999),   # no touch yet
                                   (1999, 2000, 1994, 1996),   # fills at 1995
                                   (1996, 2006, 1995, 2005)])  # TP1 after fill
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["TP1"] == 1
    outcome = journal.get_decision(did)["outcome"]
    assert outcome["filled_at"] == AS_OF + 2 * 900


def test_limit_not_filled_within_validity(journal):
    commit_signal(journal, entry_type="LIMIT", entry=1990.0, sl=1985.0,
                  tp=2010.0, valid_until=AS_OF + 2 * 900)
    bars = bars_from(AS_OF + 900, [(2000, 2003, 1996, 2002)] * 4)  # never
    assert OutcomeTracker(journal).run({"XAUUSD": bars})["LIMIT_NOT_FILLED"] == 1


def test_limit_invalid_geometry_rejected_at_registration(journal):
    with pytest.raises(ValueError, match="wrong side"):
        register_research_signal(journal, symbol="XAUUSD", direction="BUY",
                                 entry_type="MARKET", entry=2000.0,
                                 stop_loss=2005.0,       # stop above BUY entry
                                 take_profit=2010.0, as_of=AS_OF)


# ── idempotency, resume, robustness ──────────────────────────────────

def test_double_run_is_idempotent(journal):
    did = commit_signal(journal)
    bars = bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])
    tracker = OutcomeTracker(journal)
    first = tracker.run({"XAUUSD": bars})
    second = tracker.run({"XAUUSD": bars})
    assert first["graded"] == 1
    # The recorded signal left the pending set entirely; nothing to redo.
    assert second["graded"] == 0 and second["still_open"] == 0
    # Belt and braces: the journal refuses a second outcome write outright.
    assert journal.record_outcome(did, {"outcome": "SL"}) is False
    assert journal.get_decision(did)["outcome"]["outcome"] == "TP1"


def test_resume_after_restart_tracks_new_signals_only(journal):
    """A fresh tracker instance continues where the old one left off."""
    commit_signal(journal, at=1000.0)
    bars = bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])
    OutcomeTracker(journal).run({"XAUUSD": bars})
    # "Restart": a new process; a new signal decided 20 bars later.
    as_of2 = AS_OF + 20 * 900
    journal.clock.now = 2000.0
    did2 = register_research_signal(
        journal, symbol="XAUUSD", direction="BUY", entry_type="MARKET",
        entry=2010.0, stop_loss=2004.0, take_profit=2025.0, as_of=as_of2)
    bars2 = bars_from(as_of2 + 900, [(2010, 2026, 2009, 2025)])
    tracker2 = OutcomeTracker(DecisionJournal(journal._path))
    tracker2.journal.clock = journal.clock
    counters = tracker2.run({"XAUUSD": pd.concat([bars, bars2])})
    assert counters["graded"] == 1          # only the new signal
    assert counters["still_open"] == 0
    assert journal.get_decision(did2)["outcome"]["outcome"] == "TP1"
    # The pre-restart signal's outcome is untouched (still its own record).
    first = journal.list_decisions(limit=10)[0]
    assert first["has_outcome"] == 1


def test_non_monotonic_reload_stops_grading(journal):
    commit_signal(journal)
    good = bars_from(AS_OF + 900, [(2000, 2002, 1999, 2001),
                                   (2001, 2003, 2000, 2002)])
    torn = pd.DataFrame([{"time": AS_OF + 900 + 300, "open": 2000, "high": 2001,
                          "low": 1999, "close": 2000}])       # backwards step
    tp = bars_from(AS_OF + 900 + 4500, [(2002, 2013, 2001, 2012)])
    bars = pd.concat([good, torn, tp])
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["still_open"] == 1      # never graded on torn data


def test_missing_symbol_window_leaves_pending(journal):
    commit_signal(journal, )
    assert OutcomeTracker(journal).run({})["still_open"] == 1


def test_summary_counts_all_outcome_classes(journal):
    commit_signal(journal, at=1000.0)                              # -> TP1
    commit_signal(journal, direction="SELL", entry=2000.0, sl=2005.0,
                  tp=1990.0, at=1001.0)                            # -> SL
    bars_up = bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])
    bars_dn = bars_from(AS_OF + 900, [(2000, 1998, 1989, 1991)])
    tracker = OutcomeTracker(journal)
    tracker.run({"XAUUSD": bars_up})
    tracker.run({"XAUUSD": bars_dn})
    summary = outcome_summary(journal)
    assert summary["TP1"] == 1 and summary["SL"] == 1 and summary["total"] == 2


# ── contract with main.py's live-cycle signal payload ─────────────────

def test_main_cycle_signal_payload_is_gradeable(tmp_path):
    """main.finalize_cycle records entry_type=MARKET and as_of = the last
    CLOSED M15 bar at decision time. That exact payload shape must be picked
    up by pending() and graded with no look-ahead."""
    from decision_journal import DecisionJournal as DJ
    live = DJ(str(tmp_path / "main.db"))
    as_of = AS_OF - 900                    # last closed M15 bar at decision
    did = live.record_cycle(
        symbol="XAUUSD", session="newyork_am", bar_ts=as_of, data_quality="OK",
        committee={},
        signal={"decision": "BUY", "signal_id": "sig42", "volume": 0.10,
                "entry_reference": 2000.0, "stop_loss": 1995.0,
                "take_profit": 2010.0, "entry_type": "MARKET", "as_of": as_of})
    pending = OutcomeTracker(live).pending()
    assert len(pending) == 1
    assert pending[0].entry_type == "MARKET" and pending[0].as_of == as_of
    # Bars strictly after the decision instant grade the signal.
    bars = bars_from(as_of + 900, [(2000, 2012, 1999, 2011)])
    assert OutcomeTracker(live).run({"XAUUSD": bars})["TP1"] == 1
    assert live.get_decision(did)["outcome"]["outcome"] == "TP1"
    assert live.get_decision(did)["outcome"]["hypothetical_research_outcome"] is True
