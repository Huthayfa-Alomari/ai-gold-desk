from types import SimpleNamespace

import pytest

import execution
from execution import ExecutionGateway, RiskRejected


class FakeRisk:
    def __init__(self):
        self.revalidated = False

    def revalidate(self, plan):
        self.revalidated = True
        return {"direction": plan["direction"], "volume": plan["volume"]}


class FakeStore:
    def __init__(self):
        self.events = []

    def append_event(self, name, payload):
        self.events.append((name, payload))


class FakeMT5:
    def __init__(self):
        self.order_send_calls = 0

    def order_send(self, request):
        self.order_send_calls += 1
        raise AssertionError("order_send must never be called by this test")


def gateway(*, dry_run, kill_switch):
    cfg = SimpleNamespace(
        mode="semi_auto",
        dry_run=dry_run,
        kill_switch=kill_switch,
        approval_ttl_seconds=90,
        autonomous_enabled=False,
        demo_only=True,
    )
    risk = FakeRisk()
    store = FakeStore()
    mt5_fake = FakeMT5()
    return ExecutionGateway(cfg, risk, store, telegram=None), risk, store, mt5_fake


def test_dry_run_revalidates_and_never_sends_order(monkeypatch):
    instance, risk, store, mt5_fake = gateway(dry_run=True, kill_switch=True)
    monkeypatch.setattr(execution, "mt5", mt5_fake)

    result = instance.execute(
        {"direction": "BUY", "volume": 0.01},
        approved=True,
    )

    assert "DRY RUN only" in result
    assert risk.revalidated is True
    assert mt5_fake.order_send_calls == 0
    assert store.events[0][0] == "dry_run"


def test_kill_switch_blocks_non_dry_run_before_order_send(monkeypatch):
    instance, risk, store, mt5_fake = gateway(dry_run=False, kill_switch=True)
    monkeypatch.setattr(execution, "mt5", mt5_fake)

    with pytest.raises(RiskRejected, match="Kill switch is ON"):
        instance.execute(
            {"direction": "BUY", "volume": 0.01},
            approved=True,
        )

    assert risk.revalidated is False
    assert mt5_fake.order_send_calls == 0
    assert store.events == []
