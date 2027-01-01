"""End-to-end orchestration test: committee -> risk gate -> Telegram approval -> dry-run gateway.

No broker connection, network request, or real MT5 order is allowed in this test.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

import execution
import main
from committee import SCHOOLS, build_final_decision
from execution import ExecutionGateway


class FakeStore:
    def __init__(self):
        self.events = []
        self.approvals = {}

    def append_event(self, name, payload):
        self.events.append((name, payload))

    def pending_count(self):
        return 0

    def create_approval(self, approval_id, payload, ttl):
        self.approvals[approval_id] = dict(payload)
        return "a" * 32

    def decide_approval(self, approval_id, decision, actor, token):
        if token != "a" * 32 or decision != "APPROVED":
            return None
        return {"payload": self.approvals[approval_id]}


class FakeTelegram:
    configured = True

    def __init__(self):
        self.approval = None
        self.messages = []

    def send_text(self, text):
        self.messages.append(text)

    def send_approval(self, text, approval_id, token):
        self.approval = (text, approval_id, token)


class FakeRisk:
    def __init__(self):
        self.plan_calls = 0
        self.revalidate_calls = 0

    def build_plan(self, verdict, atr):
        self.plan_calls += 1
        return {
            "symbol": "XAUUSD",
            "direction": verdict["direction"],
            "entry_reference": 2500.0,
            "stop_loss": float(verdict["stop_loss"]),
            "take_profit": float(verdict["take_profit"]),
            "volume": 0.01,
            "atr": float(atr),
            "created_at": 1_800_000_000.0,
            "rr": 2.0,
            "spread_points": 10.0,
            "risk_cash": 5.0,
            "risk_pct": 0.5,
        }

    def revalidate(self, plan):
        self.revalidate_calls += 1
        return dict(plan)


class FakeData:
    connected = False

    def __init__(self, frames):
        self.frames = frames

    def tick(self):
        return SimpleNamespace(bid=2499.9, ask=2500.0)

    def candles(self, timeframe):
        return self.frames[timeframe]


def test_meeting_approval_finishes_in_dry_run_without_order_send(monkeypatch):
    now = datetime.now(timezone.utc)
    rows = [{"time": 1_800_000_000 + i * 60, "open": 2500.0,
             "high": 2501.0, "low": 2499.0, "close": 2500.5}
            for i in range(240)]
    frames = {tf: pd.DataFrame(rows) for tf in main.TIMEFRAMES}

    cfg = SimpleNamespace(
        symbol="XAUUSD",
        server_utc_offset_hours=2,
        max_entry_drift_atr=0.25,
        mode="semi_auto",
        dry_run=True,
        kill_switch=True,
        committee_architecture="A",
        autonomous_enabled=False,
        max_open_positions=1,
        approval_ttl_seconds=90,
    )
    store = FakeStore()
    telegram = FakeTelegram()
    risk = FakeRisk()
    gateway = ExecutionGateway(cfg, risk, store, telegram)

    chair = {
        "direction": "BUY",
        "confidence": 80,
        "entry_reference": 2500.0,
        "stop_loss": 2490.0,
        "take_profit": 2520.0,
        "rationale": "Mocked, validated bullish setup",
        "dissent": "",
    }
    final = build_final_decision(chair, {"should_block": False}, ttl_seconds=90)
    committee_result = {
        # §20: evidence + invalidation per analyst so the decision is
        # supervisable (a bare majority with no evidence is force-waited).
        "initial": {name: {"direction": "BUY", "confidence": 70,
                           "evidence": [f"{name} confirmed signal"],
                           "invalidation": "structure invalidation"}
                    for name in SCHOOLS},
        "debate": {name: {"direction": "BUY", "confidence": 70} for name in SCHOOLS},
        "red_team": {"should_block": False, "failure_modes": ["news spike"],
                     "conclusion": "No blocking issue"},
        "chair_verdict": chair,
        "verdict": chair,
        "final_decision": final,
    }

    monkeypatch.setattr(main, "CFG", cfg)
    monkeypatch.setattr(main, "DATA", FakeData(frames))
    monkeypatch.setattr(main, "STORE", store)
    monkeypatch.setattr(main, "TELEGRAM", telegram)
    monkeypatch.setattr(main, "RISK", risk)
    monkeypatch.setattr(main, "GATEWAY", gateway)
    monkeypatch.setattr(main, "near_news", lambda _now: None)
    monkeypatch.setattr(main, "validate_mtf_sync", lambda _times: None)
    monkeypatch.setattr(main, "facts", lambda _frame: {"trend": {"atr14": 10.0}})
    research_payload = {"gamma_exposure": {"available": True, "execution_eligible": False, "net_gex": 1200.0}}
    observed_research = {}
    monkeypatch.setattr(main, "_research_evidence",
                        lambda _frames, _now, _macro=None: research_payload)
    monkeypatch.setattr(main, "macro_view", lambda _day: {"available": True})
    monkeypatch.setattr(main, "build_market_snapshot", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(main, "llm_clients", lambda: (object(), object()))
    def fake_committee(_market, _macro, _quick, _deep, research=None, **kwargs):
        observed_research.update(research or {})
        return dict(committee_result)
    monkeypatch.setattr(main, "run_committee", fake_committee)
    monkeypatch.setattr(main, "update_dashboard", lambda **_kwargs: None)

    order_sends = []
    monkeypatch.setattr(execution.mt5, "order_send",
                        lambda request: order_sends.append(request))

    assert main.meeting() is True
    assert observed_research["gamma_exposure"]["execution_eligible"] is False
    assert risk.plan_calls == 1
    assert telegram.approval is not None
    assert store.pending_count() == 0

    _message, approval_id, token = telegram.approval
    main._telegram_callback("approve", approval_id, "test-operator", token)

    assert risk.revalidate_calls == 1
    assert order_sends == []
    assert any(name == "dry_run" for name, _payload in store.events)
    assert any("DRY RUN only" in message for message in telegram.messages)
