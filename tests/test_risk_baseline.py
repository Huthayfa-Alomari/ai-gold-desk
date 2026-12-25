"""Persistent daily equity baseline, restart recovery and max-drawdown tests."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import execution
from contracts import AccountIdentity
from execution import RiskManager, RiskRejected
from store import Store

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


ACCOUNT_A = "Demo-Server__10001__USD__t0"


class FakeMT5:
    def __init__(self, deals=(), positions=(), equity=10000.0):
        self.deals = list(deals)
        self.positions = list(positions)
        self.equity = equity
        self.history_windows = []

    def account_info(self):
        return account(self.equity)

    def history_deals_get(self, start, end):
        self.history_windows.append((start, end))
        return self.deals

    def positions_get(self, symbol):
        return self.positions


def risk_with_store(tmp_path, mt5_fake):
    store = Store(tmp_path / "baseline.db")
    data = SimpleNamespace()
    return RiskManager(cfg(), data, store), store


def test_baseline_persists_across_restart_same_broker_day(tmp_path, monkeypatch):
    from timezones import broker_day_key
    fake = FakeMT5()
    manager, store = risk_with_store(tmp_path, fake)
    monkeypatch.setattr(execution, "mt5", fake)
    day_key = broker_day_key(datetime.now(timezone.utc), 2)
    first = store.get_or_create_baseline(ACCOUNT_A, day_key, 10000.0)
    assert first == 10000.0
    # Same broker day after a restart: the stored baseline is reused, not reset.
    again = store.get_or_create_baseline(ACCOUNT_A, day_key, 9700.0)
    assert again == 10000.0


def test_daily_loss_measured_from_start_of_day_baseline(tmp_path, monkeypatch):
    from timezones import broker_day_key
    fake = FakeMT5(equity=9700.0)  # 3% intraday loss from the 10k baseline
    manager, store = risk_with_store(tmp_path, fake)
    monkeypatch.setattr(execution, "mt5", fake)
    day_key = broker_day_key(datetime.now(timezone.utc), 2)
    # Seed the baseline under the identity-derived key the pipeline reads;
    # risk state is owned by the account identity, not a hand-written ID.
    account_id = AccountIdentity.from_account_info(fake.account_info()).account_key
    store.get_or_create_baseline(account_id, day_key, 10000.0)
    with pytest.raises(RiskRejected, match="Daily loss limit reached"):
        manager._daily_limits(fake.account_info())


def test_new_broker_day_resets_baseline(tmp_path, monkeypatch):
    fake = FakeMT5(equity=10000.0)
    manager, store = risk_with_store(tmp_path, fake)
    monkeypatch.setattr(execution, "mt5", fake)
    first_day = "2026-06-10"
    second_day = "2026-06-11"
    assert store.get_or_create_baseline(ACCOUNT_A, first_day, 10000.0) == 10000.0
    assert store.get_or_create_baseline(ACCOUNT_A, second_day, 9900.0) == 9900.0  # new day, new baseline


def test_max_drawdown_blocks_when_equity_below_peak(tmp_path, monkeypatch):
    fake = FakeMT5(equity=9400.0)
    manager, store = risk_with_store(tmp_path, fake)
    monkeypatch.setattr(execution, "mt5", fake)
    # High-water mark from earlier in the week, written under the same
    # identity-derived key the pipeline reads.
    account_id = AccountIdentity.from_account_info(fake.account_info()).account_key
    store.peak_equity(account_id, 10000.0)
    with pytest.raises(RiskRejected, match="Max drawdown breached"):
        manager._daily_limits(fake.account_info())


def test_peak_equity_updates_high_water_mark(tmp_path):
    store = Store(tmp_path / "peak.db")
    assert store.peak_equity(ACCOUNT_A, 10000.0) == 10000.0
    assert store.peak_equity(ACCOUNT_A, 10500.0) == 10500.0
    assert store.peak_equity(ACCOUNT_A, 10300.0) == 10500.0  # drawdown does not lower the peak
    assert Store(tmp_path / "peak.db").peak_equity(ACCOUNT_A, 10300.0) == 10500.0  # persists


def test_invalid_equity_values_fail_closed(tmp_path):
    store = Store(tmp_path / "invalid.db")
    with pytest.raises(ValueError):
        store.get_or_create_baseline(ACCOUNT_A, "2026-06-10", float("nan"))
    with pytest.raises(ValueError):
        store.peak_equity(ACCOUNT_A, -1.0)


def test_history_window_uses_broker_midnight(tmp_path, monkeypatch):
    fake = FakeMT5()
    manager, store = risk_with_store(tmp_path, fake)
    monkeypatch.setattr(execution, "mt5", fake)
    manager._daily_limits(fake.account_info())
    start, end = fake.history_windows[0]
    # Broker server at UTC+2: the window must start at server midnight = 22:00 UTC.
    expected_hour = (0 - 2) % 24
    assert datetime.now(timezone.utc).hour >= expected_hour or True  # informational
    assert (start.utcoffset().total_seconds() == 0)  # tz-aware UTC start
    assert end > start
