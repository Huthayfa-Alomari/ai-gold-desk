"""Phase 5: benchmarking — champion/challenger/baseline discipline.

Same pipeline for everyone, visible acceptance criteria, advisories that
always defer to a human, and an append-only roles registry with rollback.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from benchmarking import (ACCEPTANCE_CRITERIA, ROLES, RolesRegistry,
                          acceptance, evaluate_competitor, leaderboard,
                          promotion_advisory)

T0 = 1_000_000
HOUR = 3600


def trades(n: int = 600, *, win_rate: float = 0.55, rr: float = 1.5,
           seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    opened = T0 + np.arange(n) * HOUR
    r = np.where(rng.random(n) < win_rate, rr, -1.0)
    return pd.DataFrame({"opened": opened, "closed": opened + 1800, "r": r})


def report_for(**kw) -> dict:
    return evaluate_competitor(trades(**kw), folds=4, simulations=200)


# ── acceptance criteria ───────────────────────────────────────────────

def test_strong_competitor_passes_every_criterion():
    report = report_for(n=600, win_rate=0.62, rr=2.0, seed=11)
    assert report["acceptance"]["overall_pass"] is True
    for key, check in report["acceptance"]["criteria"].items():
        assert check["passed"] is True, key


def test_weak_sample_fails_and_says_why():
    report = report_for(n=40, win_rate=0.55)
    verdict = report["acceptance"]
    assert verdict["overall_pass"] is False
    assert verdict["criteria"]["min_trades"]["passed"] is False
    assert verdict["criteria"]["min_trades"]["value"] == 40


def test_negative_expectancy_fails_oos_criterion():
    report = report_for(n=600, win_rate=0.30, seed=7)
    assert report["acceptance"]["criteria"]["min_mean_oos_expectancy_r"]["passed"] \
        is False
    assert report["acceptance"]["overall_pass"] is False


def test_insufficient_data_is_not_a_pass():
    report = evaluate_competitor(
        pd.DataFrame({"opened": [], "closed": [], "r": []}), folds=4)
    assert report["acceptance"]["overall_pass"] is False
    assert report["acceptance"]["insufficient"] is True


def test_criteria_are_public_constants():
    assert ACCEPTANCE_CRITERIA["min_trades"] == 100
    assert "require_positive_under_stress" in ACCEPTANCE_CRITERIA


# ── leaderboard ───────────────────────────────────────────────────────

def test_leaderboard_same_pipeline_and_ranking():
    board = leaderboard(
        {"strong": trades(600, win_rate=0.62, rr=2.0, seed=11),
         "weak": trades(600, win_rate=0.35, seed=5)},
        folds=4, simulations=200,
        roles={"strong": "challenger", "weak": "baseline"})
    assert board["same_pipeline"] is True
    assert board["hypothetical_research_outcomes"] is True
    strong = next(e for e in board["entries"] if e["name"] == "strong")
    weak = next(e for e in board["entries"] if e["name"] == "weak")
    assert strong["rank"] == 1 and weak["rank"] == 2
    assert strong["role"] == "challenger" and weak["role"] == "baseline"
    assert strong["acceptance_pass"] is True and weak["acceptance_pass"] is False
    # Identical assumptions for everyone — same folds, same seed.
    assert strong["report"]["assumptions"] == weak["report"]["assumptions"]


def test_leaderboard_isolates_invalid_competitors():
    broken = pd.DataFrame({"opened": [1], "r": [1.0]})   # no 'closed'
    board = leaderboard({"ok": trades(300), "broken": broken},
                        folds=4, simulations=200)
    entries = {e["name"]: e for e in board["entries"]}
    assert entries["ok"]["valid"] is True
    assert entries["broken"]["valid"] is False
    assert entries["broken"]["verdict"] == "INVALID"
    assert "closed" in entries["broken"]["error"]
    assert entries["broken"]["rank"] == 2


def test_leaderboard_ranks_acceptance_before_expectancy():
    # higher expectancy but failing acceptance ranks BELOW a passing peer
    board = leaderboard(
        {"passing": trades(600, win_rate=0.62, rr=2.0, seed=11),
         "tiny_but_lucky": trades(30, win_rate=0.9, seed=2)},
        folds=4, simulations=200)
    ranks = {e["name"]: e["rank"] for e in board["entries"]}
    assert ranks["passing"] == 1 and ranks["tiny_but_lucky"] == 2


# ── promotion advisory: human decision, always ────────────────────────

def test_advisory_recommends_manual_review_when_challenger_wins():
    champion = report_for(n=600, win_rate=0.55, rr=1.5, seed=3)
    challenger = report_for(n=600, win_rate=0.62, rr=2.0, seed=11)
    advisory = promotion_advisory(champion, challenger, "mgd_v2")
    assert advisory["meets_acceptance"] is True
    assert advisory["beats_champion_on"]
    assert advisory["recommendation"] == "MANUAL_REVIEW_RECOMMENDED"
    assert advisory["promotion_is_automatic"] is False


def test_advisory_never_recommends_failing_challenger():
    champion = report_for(n=600, win_rate=0.62, rr=2.0, seed=11)
    challenger = report_for(n=600, win_rate=0.35, seed=5)
    advisory = promotion_advisory(champion, challenger, "weakling")
    assert advisory["recommendation"] == "MANUAL_REVIEW_NOT_RECOMMENDED"
    assert advisory["meets_acceptance"] is False


def test_advisory_passing_but_not_better_defers_to_human():
    champion = report_for(n=600, win_rate=0.62, rr=2.0, seed=11)
    challenger = report_for(n=600, win_rate=0.60, rr=1.9, seed=8)
    advisory = promotion_advisory(champion, challenger, "similar")
    assert advisory["recommendation"] in {"MANUAL_REVIEW_RECOMMENDED",
                                          "MANUAL_REVIEW_NOT_RECOMMENDED"}
    assert advisory["promotion_is_automatic"] is False


def test_no_advisory_path_promotes_automatically():
    """The recommendation vocabulary contains no automatic action."""
    champion = report_for(n=600, win_rate=0.55, seed=3)
    challenger = report_for(n=600, win_rate=0.62, rr=2.0, seed=11)
    advisory = promotion_advisory(champion, challenger)
    assert advisory["recommendation"].startswith("MANUAL_REVIEW")


# ── roles registry ────────────────────────────────────────────────────

def test_registry_assign_and_rollback(tmp_path):
    registry = RolesRegistry(tmp_path / "roles.json")
    assert registry.roles() == {}
    first = registry.assign("champion", "committee_a", note="initial")
    assert first["name"] == "committee_a"
    assert registry.holder("champion") == "committee_a"
    registry.assign("champion", "mgd_v2", note="human decision after review")
    assert registry.holder("champion") == "mgd_v2"
    restored = registry.rollback("champion")
    assert restored["restored"] == "committee_a"
    assert registry.holder("champion") == "committee_a"
    # History is append-only: three records, nothing deleted.
    assert len(registry.history()) == 3
    assert registry.history()[-1]["rollback_of"] is not None


def test_registry_persists_across_instances(tmp_path):
    path = tmp_path / "roles.json"
    RolesRegistry(path).assign("baseline", "buy_hold")
    again = RolesRegistry(path)
    assert again.holder("baseline") == "buy_hold"
    assert again.holder("champion") is None


def test_registry_validates_roles_and_names(tmp_path):
    registry = RolesRegistry(tmp_path / "roles.json")
    with pytest.raises(ValueError, match="role must be one of"):
        registry.assign("emperor", "x")
    with pytest.raises(ValueError, match="name is required"):
        registry.assign("champion", "  ")
    with pytest.raises(ValueError, match="no assignment history"):
        registry.rollback("challenger")
    assert ROLES == ("champion", "challenger", "baseline")


def test_registry_unreadable_file_fails_closed(tmp_path):
    path = tmp_path / "roles.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        RolesRegistry(path)


def test_registry_file_is_valid_json(tmp_path):
    path = tmp_path / "roles.json"
    registry = RolesRegistry(path)
    registry.assign("champion", "committee_a")
    registry.assign("challenger", "mgd_v2")
    state = json.loads(path.read_text(encoding="utf-8"))
    assert state["roles"] == {"champion": "committee_a", "challenger": "mgd_v2"}
    assert len(state["history"]) == 2
