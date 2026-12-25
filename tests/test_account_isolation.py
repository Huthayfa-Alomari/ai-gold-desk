"""Account-scoped risk state: identity validation, isolation across accounts,
legacy migration fail-closed behaviour, restart and concurrency safety.

Covers the account-isolation contract: a shared SQLite database must never mix
the daily equity baseline or the equity high-water mark of two MT5 accounts.
"""
import os
import re
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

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


REPO_ROOT = Path(__file__).resolve().parent.parent
KEY_PATTERN = re.compile(r"acct_v2_[0-9a-f]{64}")


def identity(**overrides):
    """AccountIdentity built the way the RiskManager builds it (from account_info)."""
    values = dict(login=10001, server="Broker-A", currency="USD", trade_mode=0)
    values.update(overrides)
    return AccountIdentity.from_account_info(SimpleNamespace(**values))


# ------------------------------------------------ collision-resistant keys

def test_account_key_is_a_full_v2_sha256_digest():
    """No sanitization/truncation: the key is a domain-separated SHA-256."""
    key = identity().account_key
    assert KEY_PATTERN.fullmatch(key)
    assert len(key) == 72  # store limit is 256 chars: always fits
    assert "10001" not in key  # the login is not recoverable from the key


def test_space_and_underscore_servers_get_distinct_keys():
    """'Broker A' vs 'Broker_A' collided under the legacy sanitizer."""
    assert (identity(server="Broker A").account_key
            != identity(server="Broker_A").account_key)


def test_servers_sharing_the_first_64_characters_get_distinct_keys():
    """Legacy keys truncated at 64 characters: long shared prefixes collided."""
    shared = "S" * 64
    assert (identity(server=shared + "AAA").account_key
            != identity(server=shared + "BBB").account_key)


def test_unicode_server_names_get_distinct_keys():
    """Legacy sanitization erased non-ASCII characters entirely."""
    keys = {identity(server=name).account_key for name in (
        "Demo-Server", "Demo-Server-α", "Demo-Server-β", "Сервер-Демо", "服务器-演示")}
    assert len(keys) == 5


def test_same_login_on_different_servers_gets_distinct_keys():
    keys = {identity(server=name).account_key for name in ("Broker-A", "Broker-B", "Broker C")}
    assert len(keys) == 3


def test_different_currencies_get_distinct_keys():
    assert identity(currency="USD").account_key != identity(currency="EUR").account_key


def test_different_trade_modes_get_distinct_keys():
    keys = {identity(trade_mode=mode).account_key for mode in (0, 1, 2)}
    assert len(keys) == 3


def test_identical_metadata_yields_identical_keys():
    from_account_info = identity().account_key
    direct = AccountIdentity(login=10001, broker_server="Broker-A",
                              currency="USD", trade_mode=0).account_key
    assert from_account_info == direct == identity().account_key


def test_account_key_is_stable_across_python_processes():
    """PYTHONHASHSEED must not leak into the identity digest."""
    script = (
        "from types import SimpleNamespace\n"
        "from contracts import AccountIdentity\n"
        "info = SimpleNamespace(login=10001, server='Broker A', currency='USD', trade_mode=0)\n"
        "print(AccountIdentity.from_account_info(info).account_key)\n"
    )
    expected = identity(server="Broker A").account_key
    outputs = set()
    for seed in ("0", "1", "42"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=REPO_ROOT, env=env,
            capture_output=True, text=True, check=True,
        )
        outputs.add(result.stdout.strip())
    assert outputs == {expected}


def test_account_key_covers_the_account_not_symbol_or_magic():
    """Account-wide risk scope: symbol/magic must not fork the identity."""
    base = AccountIdentity(login=10001, broker_server="Broker-A",
                           currency="USD", trade_mode=0)
    variant = AccountIdentity(login=10001, broker_server="Broker-A",
                               currency="USD", trade_mode=0,
                               symbol="EURUSD", magic_number=777)
    assert base.account_key == variant.account_key


def test_invalid_identity_fields_fail_closed_at_key_construction():
    for bad in (
        dict(login=10001, broker_server="", currency="USD", trade_mode=0),
        dict(login=10001, broker_server="   ", currency="USD", trade_mode=0),
        dict(login=10001, broker_server="Broker-A", currency="USD", trade_mode=3),
        dict(login=0, broker_server="Broker-A", currency="USD", trade_mode=0),
    ):
        with pytest.raises(ValidationError):
            AccountIdentity(**bad)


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


def test_legacy_collision_pair_gets_isolated_risk_state(monkeypatch, tmp_path):
    """'Broker A' vs 'Broker_A' with the SAME login: the exact pair the legacy
    sanitizer merged must have fully isolated baseline and peak on one DB.

    If the keys still collided, account B (9600) would inherit A's 10k baseline
    and 11k peak: the daily loss veto (9600 vs 10k baseline) or the drawdown
    veto (9600 < 11k * 0.95) would fire. B must stay clean.
    """
    from datetime import datetime as dt

    store = Store(tmp_path / "collision.db")
    manager = RiskManager(cfg(), SimpleNamespace(), store)
    monkeypatch.setattr(execution, "broker_day_key", lambda now, offset: DAY)
    monkeypatch.setattr(execution, "broker_day_start_utc",
                        lambda now, offset: dt(2026, 6, 10, 22, tzinfo=UTC))

    account_a = FakeMT5(equity=10000.0, login=10001, server="Broker A")
    monkeypatch.setattr(execution, "mt5", account_a)
    manager._daily_limits(account_a.account_info())      # A: baseline 10k, peak 10k
    account_a.equity = 11000.0
    manager._daily_limits(account_a.account_info())      # A: peak -> 11k

    # The collision twin: same login, same currency, same trade mode.
    account_b = FakeMT5(equity=9600.0, login=10001, server="Broker_A")
    monkeypatch.setattr(execution, "mt5", account_b)
    manager._daily_limits(account_b.account_info())      # B: fresh baseline/peak

    # A's own persisted state survives untouched when A reconnects.
    monkeypatch.setattr(execution, "mt5", account_a)
    account_a.equity = 10900.0
    manager._daily_limits(account_a.account_info())      # A peak stays 11k; no veto

    with sqlite3.connect(tmp_path / "collision.db") as db:
        baselines = db.execute("SELECT account_id, equity FROM daily_baseline_v2").fetchall()
        peaks = db.execute("SELECT account_id, value FROM equity_state_v2").fetchall()
    assert len(baselines) == 2 and len({row[0] for row in baselines}) == 2
    assert {round(row[1]) for row in baselines} == {10000, 9600}
    assert len(peaks) == 2 and len({row[0] for row in peaks}) == 2
    assert {round(row[1]) for row in peaks} == {11000, 9600}


# ------------------------------------------------------ legacy migration

def test_identity_format_change_requires_fresh_baselines(tmp_path):
    """Risk state written under legacy-format keys is never mapped onto the
    new identity keys: fresh baseline/peak from current equity only, legacy
    rows preserved verbatim for audit (no silent mapping, no state transfer)."""
    path = tmp_path / "legacy_keys.db"
    store = Store(path)
    # What the pre-fix sanitizer produced for server "Broker A", login 10001.
    legacy_key = "Broker_A__10001__USD__t0"
    store.get_or_create_baseline(legacy_key, DAY, 8000.0)
    store.peak_equity(legacy_key, 12000.0)

    info = SimpleNamespace(login=10001, server="Broker A", currency="USD", trade_mode=0)
    new_key = AccountIdentity.from_account_info(info).account_key
    assert new_key != legacy_key  # no old-key -> new-key mapping ever happens
    # The new identity owns nothing: a fresh baseline and peak are required.
    assert store.get_or_create_baseline(new_key, DAY, 9600.0) == 9600.0
    assert store.peak_equity(new_key, 9600.0) == 9600.0
    # Legacy records are preserved untouched for audit.
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT equity FROM daily_baseline_v2 WHERE account_id=?",
            (legacy_key,)).fetchone()[0] == 8000.0
        assert db.execute(
            "SELECT value FROM equity_state_v2 WHERE account_id=? AND key='peak'",
            (legacy_key,)).fetchone()[0] == 12000.0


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
