"""Real RiskManager + ExecutionGateway rejection tests.

All broker state is deterministic and mocked. No MT5 terminal, network feed,
or live order submission is used.
"""
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import execution
from contracts import AccountIdentity
from execution import ExecutionGateway, RiskManager, RiskRejected
from store import Store
from timezones import broker_day_key


MAGIC = 20251218
SYMBOL = "XAUUSD"


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_INOUT = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1

    def __init__(self):
        self.equity = 10_000.0
        self.deals = []
        self.positions = []
        self.bid = 2499.9
        self.ask = 2500.0
        self.order_send_calls = []

    def account_info(self):
        return SimpleNamespace(
            equity=self.equity,
            login=10001,
            server="Demo-Server",
            currency="USD",
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbol_info(self, symbol):
        assert symbol == SYMBOL
        return SimpleNamespace(
            point=0.01,
            volume_step=0.01,
            volume_min=0.01,
            volume_max=10.0,
            filling_mode=0,
        )

    def history_deals_get(self, start, end):
        return self.deals

    def positions_get(self, symbol):
        assert symbol == SYMBOL
        return self.positions

    def order_calc_profit(self, order_type, symbol, volume, entry, stop):
        if order_type == self.ORDER_TYPE_BUY:
            return (float(stop) - float(entry)) * 100.0 * float(volume)
        return (float(entry) - float(stop)) * 100.0 * float(volume)

    def order_send(self, request):
        self.order_send_calls.append(request)
        raise AssertionError("order_send must not be reached by a rejected plan")


class FakeMarketData:
    def __init__(self, mt5_fake):
        self.mt5 = mt5_fake

    def tick(self):
        return SimpleNamespace(bid=self.mt5.bid, ask=self.mt5.ask)


def make_config(**overrides):
    values = dict(
        symbol=SYMBOL,
        magic_number=MAGIC,
        server_utc_offset_hours=2,
        max_daily_loss_pct=2.0,
        max_drawdown_pct=5.0,
        max_open_positions=1,
        max_trades_per_day=5,
        max_spread_points=50,
        min_sl_atr=0.8,
        max_sl_atr=3.0,
        min_rr=1.5,
        risk_pct=0.5,
        max_lot=0.5,
        approval_ttl_seconds=90,
        max_entry_drift_atr=0.25,
        mode="semi_auto",
        dry_run=False,
        kill_switch=False,
        autonomous_enabled=False,
        demo_only=True,
        deviation_points=20,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_plan(**overrides):
    plan = {
        "symbol": SYMBOL,
        "direction": "BUY",
        "entry_reference": 2500.0,
        "stop_loss": 2490.0,
        "take_profit": 2530.0,
        "volume": 0.03,
        "atr": 10.0,
        "created_at": time.time(),
    }
    plan.update(overrides)
    return plan


def build_system(tmp_path, monkeypatch, *, config_overrides=None):
    broker = FakeMT5()
    monkeypatch.setattr(execution, "mt5", broker)
    cfg = make_config(**(config_overrides or {}))
    store = Store(tmp_path / "risk-gateway.db")
    manager = RiskManager(cfg, FakeMarketData(broker), store)
    gateway = ExecutionGateway(cfg, manager, store, telegram=None)
    return broker, cfg, store, manager, gateway


def assert_rejected_without_order(gateway, broker, plan):
    with pytest.raises(RiskRejected):
        gateway.execute(plan, approved=True)
    assert broker.order_send_calls == []


def test_daily_loss_limit_blocks_gateway_before_order_send(tmp_path, monkeypatch):
    broker, _cfg, _store, _manager, gateway = build_system(tmp_path, monkeypatch)
    broker.deals = [
        SimpleNamespace(
            magic=MAGIC,
            symbol=SYMBOL,
            position_id=101,
            entry=FakeMT5.DEAL_ENTRY_IN,
            profit=-250.0,
            swap=0.0,
            commission=0.0,
        )
    ]

    assert_rejected_without_order(gateway, broker, make_plan())


def test_max_open_positions_blocks_gateway_before_order_send(tmp_path, monkeypatch):
    broker, _cfg, _store, _manager, gateway = build_system(tmp_path, monkeypatch)
    broker.positions = [SimpleNamespace(magic=MAGIC, profit=0.0, swap=0.0)]

    assert_rejected_without_order(gateway, broker, make_plan())


def test_expired_plan_approval_blocks_gateway_before_order_send(tmp_path, monkeypatch):
    broker, cfg, _store, _manager, gateway = build_system(tmp_path, monkeypatch)
    stale = make_plan(created_at=time.time() - cfg.approval_ttl_seconds - 1)

    with pytest.raises(RiskRejected, match="Approval expired"):
        gateway.execute(stale, approved=True)
    assert broker.order_send_calls == []


def test_price_drift_after_approval_blocks_gateway_before_order_send(tmp_path, monkeypatch):
    broker, _cfg, _store, _manager, gateway = build_system(tmp_path, monkeypatch)
    broker.bid = 2503.9
    broker.ask = 2504.0  # 4.0 price units > 0.25 ATR approval drift allowance

    with pytest.raises(RiskRejected, match="Price moved too far"):
        gateway.execute(make_plan(), approved=True)
    assert broker.order_send_calls == []


def test_invalid_stop_geometry_blocks_gateway_before_order_send(tmp_path, monkeypatch):
    broker, _cfg, _store, _manager, gateway = build_system(tmp_path, monkeypatch)
    invalid = make_plan(stop_loss=2501.0)

    with pytest.raises(RiskRejected, match="wrong side"):
        gateway.execute(invalid, approved=True)
    assert broker.order_send_calls == []


def test_risk_state_uses_the_current_demo_account_identity(tmp_path, monkeypatch):
    broker, cfg, store, manager, _gateway = build_system(tmp_path, monkeypatch)
    account_id = AccountIdentity.from_account_info(broker.account_info()).account_key
    day_key = broker_day_key(datetime.now(timezone.utc), cfg.server_utc_offset_hours)

    assert store.get_or_create_baseline(account_id, day_key, 10_000.0) == 10_000.0
    manager._daily_limits(broker.account_info())
    assert store.peak_equity(account_id, 10_000.0) == 10_000.0
