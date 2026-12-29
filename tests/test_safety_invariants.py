"""Master-prompt §1: non-negotiable safety invariants as regression tests.

Any change that flips one of these defaults is rejected by CI, regardless
of what else it improves. Execution-path gates are additionally asserted
against the execution module directly.
"""
import yaml
import pytest

from settings import Settings, load
from execution import ExecutionGateway, RiskManager, RiskRejected


def test_default_settings_are_fail_closed():
    cfg = Settings()
    assert cfg.mode == "signal_only"
    assert cfg.dry_run is True
    assert cfg.kill_switch is True
    assert cfg.autonomous_enabled is False
    assert cfg.demo_only is True


def test_shipped_settings_yaml_is_fail_closed():
    cfg = load()
    assert cfg.mode == "signal_only"
    assert cfg.dry_run is True
    assert cfg.kill_switch is True
    assert cfg.autonomous_enabled is False
    assert cfg.demo_only is True


def test_settings_yaml_documented_values_match_model_defaults():
    raw = yaml.safe_load(open("settings.yaml", encoding="utf-8"))
    model = Settings()
    for key in ("mode", "dry_run", "kill_switch", "autonomous_enabled", "demo_only"):
        assert raw[key] == getattr(model, key), key


def test_signal_only_mode_never_places_orders_even_if_approved():
    """signal_only rejects execution before any risk or broker call."""
    class _Cfg:
        mode = "signal_only"
        dry_run = False
        kill_switch = False
        autonomous_enabled = True
        demo_only = True
    gateway = ExecutionGateway(_Cfg(), RiskManager(_Cfg(), None), None, None)
    with pytest.raises(RiskRejected, match="never places orders"):
        gateway.execute({"direction": "BUY"}, approved=True, autonomous=True)


def test_autonomous_execution_blocked_by_defaults():
    class _Cfg:
        mode = "autonomous"
        dry_run = False
        kill_switch = True                  # default ON -> hard block
        autonomous_enabled = False          # default OFF -> hard block
        demo_only = True
    gateway = ExecutionGateway(_Cfg(), RiskManager(_Cfg(), None), None, None)
    with pytest.raises(RiskRejected, match="Kill switch"):
        gateway.execute({"direction": "BUY"}, approved=True, autonomous=True)
