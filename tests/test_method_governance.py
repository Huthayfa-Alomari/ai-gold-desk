"""§20.F/G: method fingerprints, registry, human-only method changes."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from method_governance import (METHOD_CHANGE_REQUIREMENTS, MethodRegistry,
                               MethodRegistryError, current_method_signature,
                               method_comparison, method_fingerprint)


class FakeCfg:
    committee_architecture = "C"


def trades(n: int, *, win_rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    opened = 1_000_000 + np.arange(n) * 3600
    return pd.DataFrame({"opened": opened, "closed": opened + 1800,
                         "r": np.where(rng.random(n) < win_rate, 1.5, -1.0)})


# ── signature + fingerprint (§20.F) ───────────────────────────────────

def test_signature_captures_architecture_and_strategies():
    signature = current_method_signature(
        FakeCfg(), {"silver_bullet": object(), "range_fib": object()})
    assert signature["committee_architecture"] == "C"
    assert signature["strategies"] == ["range_fib", "silver_bullet"]
    assert signature["prompt_family"]


def test_fingerprint_is_stable_and_discriminative():
    a = current_method_signature(FakeCfg(), {"s1": object()})
    b = current_method_signature(FakeCfg(), {"s2": object()})
    assert method_fingerprint(a) == method_fingerprint(dict(a))
    assert method_fingerprint(a) != method_fingerprint(b)
    assert method_fingerprint(a).startswith("m-")


# ── the registry (§20.G) ──────────────────────────────────────────────

def test_register_requires_motivation(tmp_path):
    registry = MethodRegistry(tmp_path / "m.json")
    with pytest.raises(MethodRegistryError, match="motivation"):
        registry.register({"a": 1}, motivation="  ")


def test_approval_requires_a_named_human(tmp_path):
    """The engine cannot approve its own method changes."""
    registry = MethodRegistry(tmp_path / "m.json")
    fingerprint = registry.register({"a": 1}, motivation="try arch B")
    with pytest.raises(MethodRegistryError, match="named human"):
        registry.approve(fingerprint, approved_by="   ")
    assert registry.is_approved(fingerprint) is False
    assert registry.pending_approvals()[0]["fingerprint"] == fingerprint


def test_approval_lifecycle_register_approve_revoke(tmp_path):
    registry = MethodRegistry(tmp_path / "m.json")
    fingerprint = registry.register({"a": 1}, motivation="arch B",
                                    evidence="wf report x")
    result = registry.approve(fingerprint, approved_by="operator",
                              evidence="compared on 600 decisions")
    assert result["approved_by"] == "operator"
    assert registry.is_approved(fingerprint) is True
    assert registry.pending_approvals() == []
    registry.revoke(fingerprint, reason="regression in production")
    assert registry.is_approved(fingerprint) is False
    # History is append-only: register + approve + revoke all recorded.
    actions = [h["action"] for h in registry.history()]
    assert actions == ["register", "approve", "revoke"]


def test_registry_persists_and_fails_closed(tmp_path):
    path = tmp_path / "m.json"
    registry = MethodRegistry(path)
    fingerprint = registry.register({"a": 1}, motivation="x")
    registry.approve(fingerprint, approved_by="op")
    again = MethodRegistry(path)
    assert again.is_approved(fingerprint) is True
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(MethodRegistryError, match="unreadable"):
        MethodRegistry(path)


def test_approve_unknown_fingerprint_rejected(tmp_path):
    registry = MethodRegistry(tmp_path / "m.json")
    with pytest.raises(MethodRegistryError, match="register first"):
        registry.approve("m-doesnotexist", approved_by="op")


# ── method comparison (§20.G) ─────────────────────────────────────────

def test_method_comparison_defers_to_a_human():
    comparison = method_comparison(
        trades(600, win_rate=0.55, seed=3),
        trades(600, win_rate=0.62, seed=11),
        challenger_name="arch_b",
        folds=4, simulations=200)
    assert comparison["promotion_is_automatic"] is False
    assert comparison["advisory"]["recommendation"].startswith("MANUAL_REVIEW")
    assert comparison["advisory"]["promotion_is_automatic"] is False
    # Same pipeline for both methods, same assumptions.
    assert len(comparison["requirements"]) == 3
    assert "human_approval" in comparison["requirements"][2]


def test_method_comparison_reports_both_sides_honestly():
    comparison = method_comparison(
        trades(600, win_rate=0.62, seed=11),
        trades(600, win_rate=0.35, seed=5),
        folds=4, simulations=200)
    assert comparison["proposed_method"]["verdict"]["status"] == "REJECTED"
    assert comparison["current_method"]["acceptance"]["overall_pass"] in \
        (True, False)
    assert comparison["walk_forward"]["current"]["folds"] == 4


def test_requirements_are_the_documented_bar():
    joined = " ".join(METHOD_CHANGE_REQUIREMENTS)
    assert "independent_tests" in joined
    assert "comparison_against_current" in joined
    assert "human_approval" in joined
