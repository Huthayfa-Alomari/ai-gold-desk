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
    store.create_approval("id-one", {"direction": "BUY"}, 60)
    proposal_hash = store.create_approval("id-one", {"direction": "BUY"}, 60)
    accepted = store.decide_approval("id-one", "APPROVED", "test-user", proposal_hash)
    assert accepted["payload"]["direction"] == "BUY"
    assert store.decide_approval("id-one", "REJECTED", "test-user", proposal_hash) is None

def test_expired_approval_cannot_be_consumed(tmp_path):
    store = Store(tmp_path / "expired.db")
    proposal_hash = store.create_approval("id-two", {"direction": "SELL"}, 60)
    with store._connect() as db:
        db.execute("UPDATE approvals SET expires_at=? WHERE approval_id=?", (time.time() - 1, "id-two"))
    assert store.decide_approval("id-two", "APPROVED", "test-user", proposal_hash) is None
    assert store.get_approval("id-two")["status"] == "EXPIRED"



def test_approval_rejects_wrong_proposal_hash_without_consuming(tmp_path):
    store = Store(tmp_path / "hash.db")
    proposal_hash = store.create_approval("id-hash", {"direction": "BUY", "volume": 0.01}, 60)
    assert store.decide_approval("id-hash", "APPROVED", "test-user", "0" * 16) is None
    assert store.get_approval("id-hash")["status"] == "PENDING"
    accepted = store.decide_approval("id-hash", "APPROVED", "test-user", proposal_hash)
    assert accepted is not None
    assert accepted["status"] == "APPROVED"
