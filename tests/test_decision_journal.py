"""Phase 2: Decision Journal persistence + secret scrubbing (§5)."""
import json
import sqlite3

import pytest

from decision_journal import (DecisionJournal, JournalError, SNAPSHOT_KINDS,
                              scrub_secrets)
from store import Store


@pytest.fixture()
def journal(tmp_path):
    return DecisionJournal(str(tmp_path / "journal.db"))


def committee_payload():
    return {
        "initial": {"smc_ict": {"direction": "BUY", "confidence": 72,
                                "thesis": "BOS confirmed", "evidence": ["M15 CHoCH 3310.5"]}},
        "debate": {"smc_ict": {"changed_mind": False}},
        "red_team": {"should_block": False, "conclusion": "No material failure mode"},
        "chair_verdict": {"direction": "BUY", "confidence": 65, "entry_reference": 3312.0,
                          "stop_loss": 3306.0, "take_profit": 3324.0},
        "final_decision": {"decision": "BUY", "confidence": 65},
    }


def test_cycle_roundtrip_full_reconstruction(journal):
    decision_id = journal.record_cycle(
        symbol="XAUUSD", session="newyork_am", bar_ts=1781200000,
        data_quality="OK", committee=committee_payload(),
        risk={"approved": False, "reason": "spread too high"},
        signal={"decision": "WAIT"},
        model_provider="ollama", model_versions={"quick": "qwen3:1.7b", "deep": "qwen3:1.7b"},
        prompt_version="v1.2", token_usage={"total": 4096},
        latency_ms=1850, calendar_context={"next_event": "NFP"})
    journal.attach_snapshot(decision_id, "features", {"atr": 12.4, "structure": "bull"})
    journal.attach_snapshot(decision_id, "market", {"last_h1": 1781196400})
    record = journal.get_decision(decision_id)
    assert record["symbol"] == "XAUUSD"
    assert record["committee"]["chair_verdict"]["direction"] == "BUY"
    assert record["risk"]["reason"] == "spread too high"
    assert record["model_versions"]["quick"] == "qwen3:1.7b"
    assert record["latency_ms"] == 1850
    assert record["snapshots"]["features"]["atr"] == 12.4
    assert record["outcome"] is None


def test_secret_scrubbing_recursive(journal):
    payload = committee_payload()
    payload["context"] = {
        "telegram_bot_token": "123:ABC",
        "OPENAI_API_KEY": "sk-xxx",
        "nested": {"password": "hunter2", "chat_id": 42, "safe": "keep me"},
        "account_login": 99887,
    }
    decision_id = journal.record_cycle(symbol="XAUUSD", session="asia",
                                       bar_ts=1, data_quality="OK", committee=payload)
    stored = journal.get_decision(decision_id)["committee"]
    ctx = stored["context"]
    assert ctx["telegram_bot_token"] == "[REDACTED]"
    assert ctx["OPENAI_API_KEY"] == "[REDACTED]"
    assert ctx["nested"]["password"] == "[REDACTED]"
    assert ctx["nested"]["chat_id"] == "[REDACTED]"
    assert ctx["account_login"] == "[REDACTED]"
    assert ctx["nested"]["safe"] == "keep me"
    raw = open(journal._path, "rb").read()
    assert b"sk-xxx" not in raw and b"hunter2" not in raw and b"123:ABC" not in raw


def test_scrub_secrets_never_mutates_input():
    payload = {"api_key": "secret-value", "ok": 1}
    cleaned = scrub_secrets(payload)
    assert payload["api_key"] == "secret-value"      # original untouched
    assert cleaned["api_key"] == "[REDACTED]" and cleaned["ok"] == 1


def test_outcome_append_once(journal):
    decision_id = journal.record_cycle(symbol="XAUUSD", session="london",
                                       bar_ts=2, data_quality="OK",
                                       committee=committee_payload())
    assert journal.record_outcome(decision_id, {"outcome": "TP1", "r": 1.0}) is True
    assert journal.record_outcome(decision_id, {"outcome": "SL", "r": -1.0}) is False
    record = journal.get_decision(decision_id)
    assert record["outcome"]["outcome"] == "TP1"   # first grade sticks


def test_snapshot_rejects_unknown_kind_and_unknown_decision(journal):
    decision_id = journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=3,
                                       data_quality="OK", committee={})
    with pytest.raises(JournalError, match="snapshot kind"):
        journal.attach_snapshot(decision_id, "arbitrary", {})
    with pytest.raises(JournalError, match="unknown decision_id"):
        journal.attach_snapshot("nonexistent000", "market", {})


def test_non_serialisable_payload_rejected(journal):
    with pytest.raises(JournalError, match="serialisable"):
        journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=4,
                             data_quality="OK", committee={"bad": {1, 2}})


def test_list_decisions_filtering(journal):
    for i in range(3):
        journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=10 + i,
                             data_quality="OK", committee={})
    journal.record_cycle(symbol="XAGUSD", session="asia", bar_ts=99,
                         data_quality="OK", committee={})
    assert len(journal.list_decisions(limit=10)) == 4
    gold = journal.list_decisions(limit=10, symbol="XAUUSD")
    assert len(gold) == 3 and all(r["symbol"] == "XAUUSD" for r in gold)
    assert all(r["has_outcome"] == 0 for r in gold)


def test_schema_version_is_three_and_idempotent(journal, tmp_path):
    db = sqlite3.connect(journal._path)
    assert int(db.execute("PRAGMA user_version").fetchone()[0]) == 3
    db.close()
    # Re-opening the same file must not fail or downgrade.
    again = DecisionJournal(journal._path)
    db = sqlite3.connect(again._path)
    assert int(db.execute("PRAGMA user_version").fetchone()[0]) == 3
    db.close()


def test_journal_shares_store_database_without_conflict(tmp_path):
    """Journal v3 and Store v2 coexist on one database file."""
    path = str(tmp_path / "shared.db")
    store = Store(path)
    store.append_event("boot", {"ok": True})
    journal = DecisionJournal(path)
    decision_id = journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=5,
                                       data_quality="OK", committee={})
    assert journal.get_decision(decision_id)["decision_id"] == decision_id
    assert store.pending_count() == 0                    # store still functional
    db = sqlite3.connect(path)
    assert int(db.execute("PRAGMA user_version").fetchone()[0]) == 3
    db.close()


def test_concurrent_recorders_produce_distinct_ids(journal):
    ids = {journal.record_cycle(symbol="XAUUSD", session="asia", bar_ts=6,
                                data_quality="OK", committee={}) for _ in range(25)}
    assert len(ids) == 25                                 # no collisions


def test_list_decisions_paginates_with_and_without_symbol_filter(journal):
    for i in range(5):
        journal.record_cycle(symbol="XAUUSD" if i % 2 == 0 else "XAGUSD",
                             session="asia", bar_ts=100 + i,
                             data_quality="OK", committee={"n": i})

    first = journal.list_decisions(limit=2, offset=0)
    second = journal.list_decisions(limit=2, offset=2)
    third = journal.list_decisions(limit=2, offset=4)
    assert len(first) == 2 and len(second) == 2 and len(third) == 1
    assert len({row["decision_id"] for row in first + second + third}) == 5

    gold_first = journal.list_decisions(limit=1, offset=0, symbol="XAUUSD")
    gold_second = journal.list_decisions(limit=1, offset=1, symbol="XAUUSD")
    assert len(gold_first) == len(gold_second) == 1
    assert gold_first[0]["decision_id"] != gold_second[0]["decision_id"]
    assert all(row["symbol"] == "XAUUSD" for row in gold_first + gold_second)
