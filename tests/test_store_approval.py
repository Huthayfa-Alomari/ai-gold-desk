import time
from settings import load
from store import Store


def test_safe_defaults():
    cfg = load()
    assert (cfg.mode, cfg.dry_run, cfg.kill_switch, cfg.autonomous_enabled, cfg.demo_only) == (
        "signal_only", True, True, False, True
    )


def test_claims_survive_restarts_and_retry_cap(tmp_path):
    path = tmp_path / "desk.db"
    first = Store(path)
    assert first.claim("XAUUSD", 100, 2)
    assert first.claim("XAUUSD", 100, 2)
    assert not first.claim("XAUUSD", 100, 2)
    first.done("XAUUSD", 100)
    assert not Store(path).claim("XAUUSD", 100, 3)


def test_approval_is_single_use(tmp_path):
    store = Store(tmp_path / "approve.db")
    approval_token = store.create_approval("id-one", {"direction": "BUY"}, 60)
    accepted = store.decide_approval("id-one", "APPROVED", "test-user", approval_token)
    assert accepted["payload"]["direction"] == "BUY"
    assert store.decide_approval("id-one", "REJECTED", "test-user", approval_token) is None


def test_expired_approval_cannot_be_consumed(tmp_path):
    store = Store(tmp_path / "expired.db")
    approval_token = store.create_approval("id-two", {"direction": "SELL"}, 60)
    with store._connect() as db:
        db.execute("UPDATE approvals SET expires_at=? WHERE approval_id=?", (time.time() - 1, "id-two"))
    assert store.decide_approval("id-two", "APPROVED", "test-user", approval_token) is None
    assert store.get_approval("id-two")["status"] == "EXPIRED"


def test_approval_rejects_wrong_approval_token_without_consuming(tmp_path):
    store = Store(tmp_path / "hash.db")
    approval_token = store.create_approval("id-hash", {"direction": "BUY", "volume": 0.01}, 60)
    assert store.decide_approval("id-hash", "APPROVED", "test-user", "0" * 32) is None
    assert store.get_approval("id-hash")["status"] == "PENDING"
    accepted = store.decide_approval("id-hash", "APPROVED", "test-user", approval_token)
    assert accepted is not None
    assert accepted["status"] == "APPROVED"



def test_tampered_approval_payload_fails_closed(tmp_path):
    store = Store(tmp_path / "tampered.db")
    token = store.create_approval(
        "tampered", {"direction": "BUY", "volume": 0.01, "stop_loss": 2490.0}, 60
    )
    with store._connect() as db:
        db.execute(
            "UPDATE approvals SET payload_json=? WHERE approval_id=?",
            ('{"direction":"SELL","volume":0.50,"stop_loss":2600.0}', "tampered"),
        )

    assert store.decide_approval("tampered", "APPROVED", "test-user", token) is None
    assert store.get_approval("tampered")["status"] == "PENDING"
    assert store.recent_events(1)[0]["event"] == "approval_payload_hash_mismatch"


def test_legacy_approval_database_migrates_and_fails_closed(tmp_path):
    import sqlite3
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE approvals(approval_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL, status TEXT NOT NULL, decided_by TEXT, decided_at REAL)""")
        db.execute("""INSERT INTO approvals VALUES('legacy', '{\"direction\":\"BUY\"}', 1, 9999999999, 'PENDING', NULL, NULL)""")
    store = Store(path)
    legacy = store.get_approval("legacy")
    assert legacy["approval_token"] == ""
    assert store.decide_approval("legacy", "APPROVED", "test-user", "a" * 32) is None
    assert store.get_approval("legacy")["status"] == "PENDING"
    token = store.create_approval("new", {"direction": "SELL"}, 60)
    assert len(token) == 32
    assert store.decide_approval("new", "APPROVED", "test-user", token) is not None


def test_concurrent_approval_attempts_exactly_one_wins(tmp_path):
    """Two concurrent consumers with the same valid token: SQLite immediate
    transactions guarantee exactly one wins; the loser is not consumed."""
    import threading
    path = tmp_path / "race.db"
    store = Store(path)
    token = store.create_approval("race", {"direction": "BUY", "volume": 0.01}, 60)
    results = []
    barrier = threading.Barrier(2)

    def consumer(store_index):
        race_store = Store(path) if store_index else store
        barrier.wait()
        results.append(race_store.decide_approval("race", "APPROVED", "user", token))

    threads = [threading.Thread(target=consumer, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(result is not None for result in results) == [False, True]
    assert store.get_approval("race")["status"] == "APPROVED"
    assert store.get_approval("race")["decided_by"] in {"user"}
