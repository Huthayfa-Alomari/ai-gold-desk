"""Account-scoped risk state: identity validation, isolation across accounts,
legacy migration fail-closed behaviour, restart and concurrency safety.

Covers the account-isolation contract: a shared SQLite database must never mix
the daily equity baseline or the equity high-water mark of two MT5 accounts.
"""
import sqlite3
import threading
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import execution
from contracts import AccountIdentity
from execution import RiskManager, RiskRejected
from store import SCHEMA_VERSION, Store

UTC = timezone.utc


def cfg(**overrides):
    values = dict(server_utc_offset_hours=2, magic_number=20251218, symbol="XAUUSD",
                  max_daily_loss_pct=2.0, max_drawdown_pct=5.0, max_open_positions=1,
                  max_trades_per_day=5)
    values.update(overrides)
    return SimpleNamespace(**values)


def account(equity=10000.0, login=10001, server="Demo-Server", currency="USD",
            trade_mode=0):
    return SimpleNamespace(equity=equity, login=login, server=server,
                           currency=currency, trade_mode=trade_mode)


class FakeMT5:
    def __init__(self, equity=10000.0, login=10001, server="Demo-Server",
                 currency="USD", trade_mode=0, deals=(), positions=()):
        self.equity = equity
        self.login = login
        self.server = server
        self.currency = currency
        self.trade_mode = trade_mode
        self.deals = list(deals)
        self.positions = list(positions)

    def account_info(self):
        return account(self.equity, self.login, self.server, self.currency, self.trade_mode)

    def history_deals_get(self, start, end):
        return self.deals

    def positions_get(self, symbol):
        return self.positions


ACCOUNT_A = "Demo-Server__10001__USD__t0"
ACCOUNT_B = "Demo-Server__20002__USD__t0"
DAY = "2026-06-10"


# ---------------------------------------------------------------- identity

def test_account_identity_rejects_missing_login():
    with pytest.raises(ValueError, match="login"):
        AccountIdentity.from_account_info(
            SimpleNamespace(login=None, server="Demo-Server", currency="USD", trade_mode=0))


def test_account_identity_rejects_missing_server():
    with pytest.raises(ValueError, match="server"):
        AccountIdentity.from_account_info(
            SimpleNamespace(login=10001, server=None, currency="USD", trade_mode=0))


def test_account_identity_rejects_placeholder_metadata():
    with pytest.raises(ValueError):
        AccountIdentity.from_account_info(
            SimpleNamespace(login=10001, server="unknown", currency="USD", trade_mode=0))


def test_account_identity_key_distinguishes_server_login_currency_and_mode():
    base = dict(login=10001, server="Broker-A", currency="USD", trade_mode=0)
    key = AccountIdentity.from_account_info(SimpleNamespace(**base)).account_key
    same = AccountIdentity.from_account_info(SimpleNamespace(**base)).account_key
    different_server = AccountIdentity.from_account_info(
        SimpleNamespace(**{**base, "server": "Broker-B"})).account_key
    different_login = AccountIdentity.from_account_info(
        SimpleNamespace(**{**base, "login": 20002})).account_key
    different_currency = AccountIdentity.from_account_info(
        SimpleNamespace(**{**base, "currency": "EUR"})).account_key
    different_mode = AccountIdentity.from_account_info(
        SimpleNamespace(**{**base, "trade_mode": 2})).account_key
    assert key == same
    assert len({key, different_server, different_login, different_currency,
                different_mode}) == 5


def test_risk_manager_fails_closed_when_identity_is_invalid(monkeypatch, tmp_path):
    fake = FakeMT5()
    fake.login = 0  # invalid: non-positive login
    monkeypatch.setattr(execution, "mt5", fake)
    manager = RiskManager(cfg(), SimpleNamespace(), Store(tmp_path / "risk.db"))
    with pytest.raises(RiskRejected, match="Account identity cannot be established"):
        manager._daily_limits(fake.account_info())


# ------------------------------------------------------- account isolation

def test_baseline_and_peak_never_leak_between_accounts(tmp_path):
    """Prompt scenario: A (10k initial, 11k peak), B (5k/5k), A→B→A switch."""
    store = Store(tmp_path / "shared.db")
    # Account A: baseline 10k, peak rises to 11k.
    assert store.get_or_create_baseline(ACCOUNT_A, DAY, 10000.0) == 10000.0
    assert store.peak_equity(ACCOUNT_A, 10000.0) == 10000.0
    assert store.peak_equity(ACCOUNT_A, 11000.0) == 11000.0
    # Account B on the SAME database and broker day: fresh state, nothing inherited.
    assert store.get_or_create_baseline(ACCOUNT_B, DAY, 5000.0) == 5000.0
    assert store.peak_equity(ACCOUNT_B, 5000.0) == 5000.0
    # Switching back to A restores A's persisted state exactly.
    assert store.get_or_create_baseline(ACCOUNT_A, DAY, 9999.0) == 10000.0
    assert store.peak_equity(ACCOUNT_A, 10999.0) == 11000.0
    assert store.peak_equity(ACCOUNT_B, 4999.0) == 5000.0


def test_same_login_on_different_broker_servers_is_isolated(tmp_path):
    store = Store(tmp_path / "servers.db")
    account_a = "BrokerA__10001__USD__t0"
    account_b = "BrokerB__10001__USD__t0"
    assert store.get_or_create_baseline(account_a, DAY, 10000.0) == 10000.0
    assert store.get_or_create_baseline(account_b, DAY, 7000.0) == 7000.0
    assert store.peak_equity(account_a, 12000.0) == 12000.0
    assert store.peak_equity(account_b, 7000.0) == 7000.0


def test_account_switch_does_not_inherit_drawdown_veto(monkeypatch, tmp_path):
    """Full pipeline: A is in drawdown on day 2; B on the same DB must not
    inherit A's peak; A's veto persists after switching back."""
    from datetime import datetime as dt

    store = Store(tmp_path / "switch.db")
    manager = RiskManager(cfg(), SimpleNamespace(), store)
    fixed_day = {"key": "2026-06-09"}
    monkeypatch.setattr(execution, "broker_day_key", lambda now, offset: fixed_day["key"])
    monkeypatch.setattr(execution, "broker_day_start_utc",
                        lambda now, offset: dt(2026, 6, 9, 22, tzinfo=UTC))

    account_a = FakeMT5(equity=10000.0, login=10001, server="Demo-Server")
    monkeypatch.setattr(execution, "mt5", account_a)
    manager._daily_limits(account_a.account_info())          # day 9: baseline 10k, peak 10k
    account_a.equity = 11000.0
    manager._daily_limits(account_a.account_info())          # peak -> 11k

    # Day 10: first check fixes a new baseline (10500, above the drawdown
    # threshold); the 11k peak persists -> subsequent drop breaches drawdown.
    fixed_day["key"] = "2026-06-10"
    account_a.equity = 10500.0
    manager._daily_limits(account_a.account_info())          # baseline 10500 fixed
    account_a.equity = 10300.0
    with pytest.raises(RiskRejected, match="Max drawdown breached"):
        manager._daily_limits(account_a.account_info())      # 10300 < 11k * 0.95

    # B connects with its own identity: 9600 equity and a fresh 9600 peak —
    # A's 11k high-water mark must NOT veto B.
    account_b = FakeMT5(equity=9600.0, login=20002, server="Demo-Server")
    monkeypatch.setattr(execution, "mt5", account_b)
    manager._daily_limits(account_b.account_info())

    # And A is still blocked when it reconnects (persisted peak survives).
    monkeypatch.setattr(execution, "mt5", account_a)
    with pytest.raises(RiskRejected, match="Max drawdown breached"):
        manager._daily_limits(account_a.account_info())      # 10300 still < 10450


def test_risk_state_survives_restart_per_account(tmp_path):
    path = tmp_path / "restart.db"
    store = Store(path)
    store.get_or_create_baseline(ACCOUNT_A, DAY, 10000.0)
    store.peak_equity(ACCOUNT_A, 11000.0)
    reopened = Store(path)
    assert reopened.get_or_create_baseline(ACCOUNT_A, DAY, 10250.0) == 10000.0
    assert reopened.peak_equity(ACCOUNT_A, 10500.0) == 11000.0
    assert reopened.get_or_create_baseline(ACCOUNT_B, DAY, 5000.0) == 5000.0


def test_concurrent_baseline_creation_yields_single_row(tmp_path):
    path = tmp_path / "concurrent.db"
    Store(path)
    results = []
    barrier = threading.Barrier(8)

    def creator(value):
        barrier.wait()
        results.append(Store(path).get_or_create_baseline(ACCOUNT_A, DAY, value))

    threads = [threading.Thread(target=creator, args=(9000.0 + i,))
               for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # Exactly one winning value; every concurrent creator converges on it.
    assert len(set(results)) == 1
    with sqlite3.connect(path) as db:
        rows = db.execute(
            "SELECT equity FROM daily_baseline_v2 WHERE account_id=? AND day=?",
            (ACCOUNT_A, DAY)).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == results[0]


# ------------------------------------------------------ legacy migration

def test_legacy_risk_state_is_untrusted_and_preserved(tmp_path):
    """v1 rows have no account ownership: never inherited, never deleted."""
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE daily_baseline(day TEXT PRIMARY KEY, equity REAL NOT NULL, created_at REAL NOT NULL)")
        db.execute("CREATE TABLE equity_state(key TEXT PRIMARY KEY, value REAL NOT NULL)")
        db.execute("INSERT INTO daily_baseline VALUES(?, ?, ?)", (DAY, 9800.0, 1.0))
        db.execute("INSERT INTO equity_state VALUES('peak', 12000.0)")
    store = Store(path)
    # The new account-scoped API ignores legacy rows entirely (fail closed on
    # ownership): a fresh baseline is created from the current equity.
    assert store.get_or_create_baseline(ACCOUNT_A, DAY, 10000.0) == 10000.0
    assert store.peak_equity(ACCOUNT_A, 10000.0) == 10000.0
    # Legacy data is preserved untouched on disk.
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT equity FROM daily_baseline WHERE day=?", (DAY,)).fetchone()[0] == 9800.0
        assert db.execute("SELECT value FROM equity_state WHERE key='peak'").fetchone()[0] == 12000.0
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_migration_is_idempotent_and_restart_safe(tmp_path):
    path = tmp_path / "versioned.db"
    store = Store(path)
    store.get_or_create_baseline(ACCOUNT_A, DAY, 10000.0)
    for _ in range(3):  # repeated restarts must not re-migrate or duplicate
        Store(path)
    assert Store(path).get_or_create_baseline(ACCOUNT_A, DAY, 10100.0) == 10000.0
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        rows = db.execute("SELECT COUNT(*) FROM daily_baseline_v2").fetchone()[0]
    assert rows == 1


# -------------------------------------------------- corrupted state

def test_corrupted_peak_record_fails_closed(tmp_path):
    path = tmp_path / "corrupt.db"
    store = Store(path)
    store.peak_equity(ACCOUNT_A, 10000.0)
    with store._connect() as db:
        db.execute("UPDATE equity_state_v2 SET value=0 WHERE account_id=?", (ACCOUNT_A,))
    with pytest.raises(ValueError, match="invalid"):
        Store(path).peak_equity(ACCOUNT_A, 10000.0)


def test_corrupted_baseline_record_fails_closed(tmp_path):
    path = tmp_path / "corrupt2.db"
    store = Store(path)
    store.get_or_create_baseline(ACCOUNT_A, DAY, 10000.0)
    with store._connect() as db:
        db.execute("UPDATE daily_baseline_v2 SET equity=-5 WHERE account_id=? AND day=?",
                   (ACCOUNT_A, DAY))
    with pytest.raises(ValueError, match="invalid"):
        Store(path).get_or_create_baseline(ACCOUNT_A, DAY, 10000.0)


def test_risk_state_requires_account_identity_argument(tmp_path):
    store = Store(tmp_path / "noaccount.db")
    with pytest.raises(ValueError):
        store.get_or_create_baseline("", DAY, 10000.0)
    with pytest.raises(ValueError):
        store.peak_equity(None, 10000.0)  # type: ignore[arg-type]
