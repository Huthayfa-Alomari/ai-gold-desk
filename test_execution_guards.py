import pytest
from execution import ExecutionGateway, RiskRejected

class FakeRisk:
    def revalidate(self, plan):
        return dict(plan, entry_reference=2000.2, volume=0.01)

class FakeStore:
    def __init__(self):
        self.events = []
    def append_event(self, name, payload):
        self.events.append((name, payload))

class FakeConfig:
    mode = "signal_only"
    kill_switch = False
    dry_run = False
    autonomous_enabled = False
    demo_only = True

def test_signal_only_never_executes():
    gateway = ExecutionGateway(FakeConfig(), FakeRisk(), FakeStore(), None)
    with pytest.raises(RiskRejected, match="never places"):
        gateway.execute({"direction": "BUY"}, approved=True)

def test_autonomous_requires_explicit_enablement():
    cfg = FakeConfig()
    cfg.mode = "autonomous"
    gateway = ExecutionGateway(cfg, FakeRisk(), FakeStore(), None)
    with pytest.raises(RiskRejected, match="not explicitly enabled"):
        gateway.execute({"direction": "BUY", "created_at": 0}, approved=False, autonomous=True)
