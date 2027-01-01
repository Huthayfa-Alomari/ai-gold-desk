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
                  sl=1995.0, tp=2010.0, valid_until=None, at=1000.0,
                  decision_ts=None, reference_bar_ts=None):
    journal.clock.now = at
    return register_research_signal(
        journal, symbol="XAUUSD", direction=direction, entry_type=entry_type,
        entry=entry, stop_loss=sl, take_profit=tp, as_of=AS_OF,
        valid_until=valid_until, decision_ts=decision_ts,
        reference_bar_ts=reference_bar_ts)


def _insert_filler_decisions(db_path, *, count, start_created_at):
    """Bulk ungraded filler decisions straight into the journal table —
    the pagination test is about pending discovery SQL, not insert speed."""
    import sqlite3
    rows = [(f"filler{i:06d}", float(start_created_at + i)) for i in range(count)]
    with sqlite3.connect(db_path) as db:
        db.executemany(
            "INSERT INTO decisions(decision_id, created_at, symbol, session, "
            "bar_ts, data_quality, committee_json) "
            "VALUES(?,?,'XAUUSD','asia',0,'OK','{}')", rows)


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


# ── §2 P0: decision_ts timeline contract (no look-ahead) ─────────────

def test_pre_decision_bar_excluded_even_when_closed_after(journal):
    """A bar OPENING before the decision instant contains pre-decision
    movement and never grades the signal — even though it CLOSES after the
    decision. Its adverse excursion must not leak into mae either."""
    dts = AS_OF + 450                       # issued mid-bar (bar spans AS_OF..+900)
    did = commit_signal(journal, decision_ts=dts, reference_bar_ts=AS_OF)
    bars = pd.concat([
        # Opens BEFORE the decision, closes AFTER it: SL hit inside must be
        # ignored, and its deep adverse excursion must not count as mae.
        pd.DataFrame([{"time": AS_OF, "open": 2000, "high": 2001,
                       "low": 1985, "close": 1990}]),
        bars_from(AS_OF + 900, [(2000, 2012, 1996, 2011)]),   # post-decision TP
    ])
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["TP1"] == 1 and counters["SL"] == 0
    outcome = journal.get_decision(did)["outcome"]
    assert outcome["outcome"] == "TP1"
    # mae from the ELIGIBLE bar only (2000-1996)/5 = 0.8R — not the
    # pre-decision bar's (2000-1985)/5 = 3.0R adverse excursion.
    assert outcome["mae_r"] == pytest.approx(4.0 / 5.0)


def test_unclosed_bar_excluded_via_now_ts(journal):
    """A bar that has not fully closed by now_ts is excluded: grading never
    uses a candle that is still forming."""
    dts = AS_OF + 450
    commit_signal(journal, decision_ts=dts, reference_bar_ts=AS_OF)
    bars = bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])  # TP inside
    tracker = OutcomeTracker(journal)
    # now_ts falls BEFORE the first eligible bar closes -> PENDING.
    assert tracker.run({"XAUUSD": bars}, now_ts=AS_OF + 900 + 400)["still_open"] == 1
    # once it has closed -> graded.
    assert tracker.run({"XAUUSD": bars}, now_ts=AS_OF + 1800 + 1)["TP1"] == 1


def test_first_bar_opening_after_decision_grades(journal):
    dts = AS_OF + 450
    commit_signal(journal, decision_ts=dts, reference_bar_ts=AS_OF)
    bars = bars_from(AS_OF + 900, [(2000, 2001, 1994, 1995)])   # SL
    assert OutcomeTracker(journal).run({"XAUUSD": bars})["SL"] == 1


def test_exact_boundary_equality_is_eligible(journal):
    """A bar opening EXACTLY at the decision instant started at the
    decision, not before it: it participates in grading (documented)."""
    commit_signal(journal, decision_ts=AS_OF + 900, reference_bar_ts=AS_OF)
    bars = bars_from(AS_OF + 900, [(2000, 2001, 1994, 1995)])   # SL in boundary bar
    assert OutcomeTracker(journal).run({"XAUUSD": bars})["SL"] == 1


def test_analysis_time_and_issue_time_divergence(journal):
    """reference_bar_ts (analysis provenance) is NOT the grading boundary.
    Bars opening after the reference bar but BEFORE the issue instant are
    still pre-decision and excluded — the committee saw them before
    deciding, so their movement cannot grade the signal."""
    dts = AS_OF + 3 * 900                   # issued two bars after the reference
    commit_signal(journal, decision_ts=dts, reference_bar_ts=AS_OF)
    bars = pd.concat([
        bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)]),    # post-analysis, PRE-issue: TP ignored
        bars_from(AS_OF + 3 * 900, [(2000, 2001, 1994, 1995)]),  # post-issue: SL
    ])
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["SL"] == 1 and counters["TP1"] == 0


def test_decision_ts_boundary_survives_restart(journal):
    """A fresh tracker instance re-derives the SAME boundary from the
    journal record — grading semantics never drift across restarts."""
    dts = AS_OF + 450
    commit_signal(journal, decision_ts=dts, reference_bar_ts=AS_OF)
    pre = bars_from(AS_OF, [(2000, 2001, 1985, 1990)])          # pre-decision only
    assert OutcomeTracker(journal).run({"XAUUSD": pre})["still_open"] == 1
    # "Restart": a fresh instance over the same database file.
    tracker2 = OutcomeTracker(DecisionJournal(journal._path))
    tracker2.journal.clock = journal.clock
    pending = tracker2.pending()
    assert len(pending) == 1
    assert pending[0].grading_boundary == dts
    assert pending[0].boundary_inclusive is True
    assert pending[0].reference_bar_ts == AS_OF   # provenance preserved separately


# ── §3 P1: PENDING is not final — the horizon lifecycle ──────────────

def test_full_horizon_without_target_expires(journal):
    """Once horizon_bars eligible bars are observed with no TP/SL the signal
    is EXPIRED (reason horizon_reached) — never pending forever."""
    did = commit_signal(journal, decision_ts=AS_OF + 900)
    tracker = OutcomeTracker(journal, horizon_bars=4)
    bars3 = bars_from(AS_OF + 900, [(2000, 2002, 1998, 2001)] * 3)
    assert tracker.run({"XAUUSD": bars3})["still_open"] == 1     # horizon incomplete
    assert journal.get_decision(did)["outcome"] is None
    bars4 = pd.concat([bars3,
                       bars_from(AS_OF + 4 * 900, [(2001, 2003, 1999, 2002)])])
    assert tracker.run({"XAUUSD": bars4})["EXPIRED"] == 1
    outcome = journal.get_decision(did)["outcome"]
    assert outcome["outcome"] == "EXPIRED"
    assert outcome["reason"] == "horizon_reached"


def test_expired_window_is_not_rescanned(journal):
    """After EXPIRED is recorded, re-running over the same old window does
    nothing: the signal has left the pending set entirely."""
    commit_signal(journal, decision_ts=AS_OF + 900)
    tracker = OutcomeTracker(journal, horizon_bars=2)
    bars = bars_from(AS_OF + 900, [(2000, 2002, 1998, 2001)] * 2)
    assert tracker.run({"XAUUSD": bars})["EXPIRED"] == 1
    second = tracker.run({"XAUUSD": bars})
    assert second["graded"] == 0 and second["still_open"] == 0


def test_validity_expiry_after_issue_expires_signal(journal):
    """valid_until in the future relative to the issue instant: bars up to
    the window count, the first bar opening past it expires the signal."""
    did = commit_signal(journal, decision_ts=AS_OF + 450,
                        valid_until=AS_OF + 1000)
    bars = bars_from(AS_OF + 900, [
        (2000, 2002, 1998, 2001),           # overlaps expiry: excluded from grading
        (2002, 2004, 2000, 2003)])          # opens after expiry -> EXPIRED
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["EXPIRED"] == 1
    assert journal.get_decision(did)["outcome"]["reason"] == "validity_window_elapsed"


# ── §3 P1: deep history + paged pending discovery ────────────────────

def test_old_signal_graded_from_provider_history(journal):
    """A pending signal older than the live window is graded from deeper
    read-only history supplied through the history_provider callback — the
    live window alone cannot reach it."""
    commit_signal(journal, decision_ts=AS_OF, reference_bar_ts=AS_OF - 900)
    deep_rows = [(2000, 2012, 1999, 2011)] + [(2000, 2002, 1998, 2001)] * 259
    deep = bars_from(AS_OF, deep_rows)                            # full requested span
    live = bars_from(AS_OF + 50 * 900, [(2000, 2002, 1999, 2001)])  # recent, quiet
    tracker = OutcomeTracker(journal)
    # The live window cannot grade the old signal on its own.
    assert tracker.run({"XAUUSD": live})["still_open"] == 1
    calls = []

    def provider(symbol, count):
        calls.append((symbol, count))
        return deep

    counters = tracker.run({"XAUUSD": live}, history_provider=provider)
    assert counters["TP1"] == 1
    assert calls and calls[0][0] == "XAUUSD"
    assert calls[0][1] >= 50 + 200                          # deep enough to span the horizon


def test_history_provider_failure_leaves_pending(journal):
    """A failing provider never guesses: the signal stays PENDING."""
    commit_signal(journal, decision_ts=AS_OF)
    live = bars_from(AS_OF + 50 * 900, [(2000, 2002, 1999, 2001)])  # quiet bars

    def provider(symbol, count):
        raise ConnectionError("history unavailable")

    counters = OutcomeTracker(journal).run({"XAUUSD": live},
                                           history_provider=provider)
    assert counters["still_open"] == 1 and counters["graded"] == 0


def test_pending_discovery_pages_beyond_2000_decisions(journal):
    """A pending signal with 2050 NEWER ungraded decisions ahead of it is
    still discovered: the dedicated paged ungraded query cannot lose it to
    a fixed listing window."""
    did = commit_signal(journal, at=500.0)                   # oldest record
    _insert_filler_decisions(journal._path, count=2050, start_created_at=600.0)
    # Empty/WAIT journal rows are not eligible signals.
    assert [row["decision_id"] for row in journal.ungraded_decisions(limit=500)] == [did]
    bars = bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["TP1"] == 1                              # found and graded
    assert journal.get_decision(did)["outcome"]["outcome"] == "TP1"


def test_ungraded_decisions_query_is_paged_and_filtered(journal):
    """ungraded_decisions pages with OFFSET, filters on outcome IS NULL and
    never returns graded rows."""
    did0 = commit_signal(journal, at=1000.0)                       # -> TP1
    did1 = commit_signal(journal, entry=2005.0, sl=1998.0, tp=2013.0, at=1001.0)
    did2 = commit_signal(journal, entry=2006.0, sl=1997.0, tp=2014.0, at=1002.0)
    bars = bars_from(AS_OF + 900, [(2000, 2012, 1999, 2011)])      # grades did0 only
    OutcomeTracker(journal).run({"XAUUSD": bars})
    remaining = journal.ungraded_decisions(limit=500)
    ids = {row["decision_id"] for row in remaining}
    assert ids == {did1, did2}                    # the graded row never reappears
    assert all(row["has_outcome"] == 0 for row in remaining)
    page1 = journal.ungraded_decisions(limit=1, offset=0)          # newest first
    page2 = journal.ungraded_decisions(limit=1, offset=1)
    assert len(page1) == 1 and len(page2) == 1
    assert {page1[0]["decision_id"], page2[0]["decision_id"]} == {did1, did2}


# ── §4 P1: validity ordering and LIMIT boundary rules ────────────────

def test_validity_expiry_precedes_tp_sl_in_same_bar(journal):
    """Ordering rule: the first bar opening after the validity end grades
    EXPIRED BEFORE any TP/SL inside it is considered — TP+SL in that bar
    cannot rescue the signal."""
    did = commit_signal(journal, decision_ts=AS_OF + 450,
                        valid_until=AS_OF + 1000)
    bars = bars_from(AS_OF + 900, [
        (2000, 2002, 1998, 2001),           # overlaps expiry: excluded
        (2001, 2013, 1994, 1995)])          # opens AFTER expiry: TP+SL both inside
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["EXPIRED"] == 1
    assert counters["TP1"] == 0 and counters["SL"] == 0 and counters["AMBIGUOUS"] == 0
    assert journal.get_decision(did)["outcome"]["reason"] == "validity_window_elapsed"


def test_tp_inside_expiry_overlapping_bar_not_credited(journal):
    """A bar opening before the expiry but closing after it is excluded
    entirely: a TP inside it never counts (conservative, documented)."""
    commit_signal(journal, decision_ts=AS_OF + 450, valid_until=AS_OF + 1000)
    bars = bars_from(AS_OF + 900, [
        (2001, 2013, 2000, 2012),           # TP inside an OVERLAPPING bar
        (2002, 2004, 2000, 2003)])          # opens after expiry -> EXPIRED
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["TP1"] == 0 and counters["EXPIRED"] == 1


def test_limit_fill_bar_tp_never_credited(journal):
    """In the fill bar the touch order is unknowable: TP is not credited
    there; management continues on the following bars."""
    did = commit_signal(journal, decision_ts=AS_OF + 450, entry_type="LIMIT",
                        entry=1995.0, sl=1990.0, tp=2005.0)
    bars = bars_from(AS_OF + 900, [
        (1996, 2006, 1994, 2000),           # fills at 1995; TP ALSO touched -> not credited
        (1999, 2004, 1996, 2000),           # no hit
        (2000, 2007, 1997, 2006)])          # TP1 in management
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["TP1"] == 1
    assert journal.get_decision(did)["outcome"]["filled_at"] == AS_OF + 900


def test_limit_fill_bar_both_tp_and_sl_is_ambiguous(journal):
    did = commit_signal(journal, decision_ts=AS_OF + 450, entry_type="LIMIT",
                        entry=1995.0, sl=1990.0, tp=2005.0)
    bars = bars_from(AS_OF + 900, [(1996, 2006, 1989, 1991)])  # fill + TP + SL
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["AMBIGUOUS"] == 1
    assert journal.get_decision(did)["outcome"]["reason"] == "same_bar_as_fill"


def test_limit_fill_bar_sl_counts_worst_case(journal):
    commit_signal(journal, decision_ts=AS_OF + 450, entry_type="LIMIT",
                  entry=1995.0, sl=1990.0, tp=2005.0)
    bars = bars_from(AS_OF + 900, [(1996, 2001, 1989, 1992)])  # fill + SL
    assert OutcomeTracker(journal).run({"XAUUSD": bars})["SL"] == 1


def test_limit_gap_through_level_fills_at_limit_and_sl_counts(journal):
    """Documented research assumption: the fill price IS the limit price
    even when price gaps through the level; the gapped-through SL counts
    (worst case, never a fabricated favourable fill)."""
    did = commit_signal(journal, decision_ts=AS_OF + 450, entry_type="LIMIT",
                        entry=1995.0, sl=1990.0, tp=2005.0)
    bars = bars_from(AS_OF + 900, [(1988, 1996, 1987, 1993)])  # gaps below both
    counters = OutcomeTracker(journal).run({"XAUUSD": bars})
    assert counters["SL"] == 1
    outcome = journal.get_decision(did)["outcome"]
    assert outcome["filled_at"] == AS_OF + 900            # fill = the limit price


def test_limit_default_validity_anchored_on_decision_boundary(journal):
    """No explicit valid_until: the fill window is decision boundary +
    limit_validity_bars — deterministic, restart-safe, never re-derived from
    whichever bars happen to be loaded."""
    dts = AS_OF + 450
    commit_signal(journal, decision_ts=dts, entry_type="LIMIT",
                  entry=1990.0, sl=1985.0, tp=2010.0)
    tracker = OutcomeTracker(journal, limit_validity_bars=3)
    bars = bars_from(AS_OF + 900, [
        (2000, 2002, 1996, 2001),           # quiet
        (2000, 2002, 1996, 2001),           # quiet
        (2000, 2002, 1994, 2001),           # touch in the OVERLAPPING bar: no fill
        (2000, 2002, 1996, 2001)])          # opens past the anchored window
    counters = tracker.run({"XAUUSD": bars})
    assert counters["LIMIT_NOT_FILLED"] == 1


def test_insane_ohlc_bar_truncates_window(journal):
    """An OHLC-impossible bar (high < low) truncates the window: the signal
    stays PENDING rather than being graded on damaged data."""
    commit_signal(journal, decision_ts=AS_OF + 900)
    good = bars_from(AS_OF + 900, [(2000, 2002, 1999, 2001)])
    insane = pd.DataFrame([{"time": AS_OF + 1800, "open": 2001, "high": 2000,
                            "low": 2002, "close": 2001}])     # high < low
    tp = bars_from(AS_OF + 2700, [(2002, 2013, 2001, 2012)])
    counters = OutcomeTracker(journal).run({"XAUUSD": pd.concat([good, insane, tp])})
    assert counters["still_open"] == 1


def test_incomplete_deep_history_never_grades_recent_disconnected_bars(journal):
    did = commit_signal(journal, decision_ts=AS_OF)
    live = bars_from(AS_OF + 50 * 900, [(2000, 2012, 1999, 2011)])
    partial = bars_from(AS_OF, [(2000, 2002, 1998, 2001)])

    def provider(symbol, count):
        return partial

    counters = OutcomeTracker(journal).run(
        {"XAUUSD": live}, history_provider=provider)
    assert counters["still_open"] == 1
    assert counters["TP1"] == 0 and counters["graded"] == 0
    assert journal.get_decision(did)["outcome"] is None


def test_old_signal_without_history_provider_stays_pending(journal):
    did = commit_signal(journal, decision_ts=AS_OF)
    # A TP in the recent fragment is not enough: an earlier, unseen M15 bar
    # could have resolved the signal already.
    recent = bars_from(AS_OF + 50 * 900, [(2000, 2012, 1999, 2011)])
    counters = OutcomeTracker(journal).run({"XAUUSD": recent})
    assert counters["still_open"] == 1
    assert counters["TP1"] == 0 and counters["graded"] == 0
    assert journal.get_decision(did)["outcome"] is None


def test_outcome_summary_excludes_wait_and_empty_journal_cycles(journal):
    signal_id = commit_signal(journal)
    journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=AS_OF,
                         data_quality="OK", committee={},
                         signal={"decision": "WAIT"})
    journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=AS_OF,
                         data_quality="OK", committee={})

    summary = outcome_summary(journal)
    assert summary["total"] == 1
    assert summary["OPEN"] == 1
    assert summary["TP1"] == summary["SL"] == 0
    assert journal.get_decision(signal_id)["outcome"] is None
