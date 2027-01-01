"""Benchmarking engine: Champion / Challenger / Baseline (Phase 5).

Every strategy competes through the SAME pipeline on the SAME data window
with the SAME costs and gates: quant_validation.validate() is the single
source of truth. This module adds:

- ACCEPTANCE_CRITERIA: the pre-set, visible bar a challenger must clear
  (sample size, sufficient folds, OOS expectancy, ruin, stress survival).
- leaderboard(): all competitors through the identical pipeline, ranked;
  a competitor that cannot be validated is reported INVALID, never silently
  dropped and never allowed to break the board.
- promotion_advisory(): challenger-vs-champion comparison. The engine
  ADVISES ONLY — the recommendation string is always MANUAL_REVIEW_*;
  promotion and demotion are human decisions, full stop.
- RolesRegistry: an append-only on-disk registry of who is champion,
  challenger, baseline — with history and one-step rollback, so a bad
  human call is reversible. The code never writes roles by itself.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quant_validation import validate

logger = logging.getLogger(__name__)

ROLE_CHAMPION = "champion"
ROLE_CHALLENGER = "challenger"
ROLE_BASELINE = "baseline"
ROLES = (ROLE_CHAMPION, ROLE_CHALLENGER, ROLE_BASELINE)

# The pre-set, visible bar. A challenger that fails ANY criterion does not
# get promoted — no exceptions, no averaging, no "close enough".
ACCEPTANCE_CRITERIA = {
    "min_trades": 100,
    "min_sufficient_folds": 3,
    "min_mean_oos_expectancy_r": 0.05,
    # PR #8 §6: this bars the DRAWDOWN-THRESHOLD probability — P(max
    # additive-R drawdown >= drawdown_threshold_r) under the base block
    # bootstrap — which is what the old name mislabelled "risk of ruin".
    # True ruin needs the explicit account model and is reported alongside,
    # never gated on here.
    "max_p_drawdown_threshold": 0.05,
    "require_positive_under_stress": True,   # combined_worst net p50 > 0
}


# ── acceptance ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Criterion:
    key: str
    required: str            # human statement of the bar
    value: object = None
    passed: bool | None = None


def acceptance(report: dict,
               criteria: dict = ACCEPTANCE_CRITERIA) -> dict:
    """Evaluate every acceptance criterion; the overall pass requires ALL."""
    checks: list[Criterion] = []
    sample = report.get("sample", {})
    verdict = report.get("verdict", {})
    wf = (report.get("walk_forward") or {}).get("summary", {})
    mc = report.get("monte_carlo") or {}
    base = mc.get("base") or {}
    worst = (mc.get("stress_table") or {}).get("combined_worst") or {}

    n = sample.get("trades") or 0
    checks.append(Criterion("min_trades", f">= {criteria['min_trades']} trades",
                            n, n >= criteria["min_trades"]))
    sufficient = wf.get("sufficient_folds") or 0
    checks.append(Criterion(
        "min_sufficient_folds", f">= {criteria['min_sufficient_folds']} sufficient folds",
        sufficient, sufficient >= criteria["min_sufficient_folds"]))
    oos = wf.get("mean_oos_expectancy_r")
    checks.append(Criterion(
        "min_mean_oos_expectancy_r",
        f"mean OOS expectancy >= {criteria['min_mean_oos_expectancy_r']}R",
        oos, None if oos is None else
        oos >= criteria["min_mean_oos_expectancy_r"]))
    threshold = base.get("drawdown_threshold_r")
    p_dd = base.get("p_drawdown_threshold")
    bar = criteria["max_p_drawdown_threshold"]
    checks.append(Criterion(
        "max_p_drawdown_threshold",
        f"P(max drawdown >= {threshold}R) <= {bar:.0%}" if threshold is not None
        else f"drawdown-threshold probability <= {bar:.0%}",
        p_dd, None if p_dd is None else p_dd <= bar))
    if criteria["require_positive_under_stress"]:
        worst_p50 = worst.get("net_r_p50")
        checks.append(Criterion(
            "positive_under_stress", "combined_worst net p50 > 0",
            worst_p50, None if worst_p50 is None else worst_p50 > 0))

    evaluated = [c for c in checks if c.passed is not None]
    overall = bool(evaluated) and all(c.passed for c in evaluated) \
        and len(evaluated) == len(checks) \
        and verdict.get("status") not in {"INSUFFICIENT_DATA", "REJECTED"}
    return {
        "criteria": {c.key: {"required": c.required, "value": c.value,
                             "passed": c.passed} for c in checks},
        "overall_pass": overall,
        "insufficient": len(evaluated) < len(checks),
        "statement": "ALL criteria met" if overall else
                     ("insufficient data to evaluate" if not evaluated
                      else "at least one criterion failed"),
    }


# ── leaderboard ───────────────────────────────────────────────────────

def evaluate_competitor(trades: pd.DataFrame, bars: pd.DataFrame | None = None,
                        **validation_kwargs) -> dict:
    """One competitor through the standard pipeline + acceptance check."""
    report = validate(trades, bars, **validation_kwargs)
    report["acceptance"] = acceptance(report)
    return report


def leaderboard(competitors: dict[str, pd.DataFrame],
                bars: pd.DataFrame | None = None,
                roles: dict[str, str] | None = None,
                **validation_kwargs) -> dict:
    """Every competitor, identical pipeline and assumptions, ranked.

    Ranking key: acceptance first (passers above non-passers), then mean
    OOS expectancy. INVALID competitors (unreadable input) are listed with
    their error and rank last — the board itself never crashes.
    """
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entries: list[dict] = []
    for name, trades in competitors.items():
        try:
            report = evaluate_competitor(trades, bars, **validation_kwargs)
            entries.append({
                "name": name,
                "role": (roles or {}).get(name),
                "trades": report["sample"]["trades"],
                "mean_oos_expectancy_r":
                    report["walk_forward"]["summary"].get("mean_oos_expectancy_r")
                    if report.get("walk_forward") else None,
                "p_drawdown_threshold": (report.get("monte_carlo") or {}).get(
                    "base", {}).get("p_drawdown_threshold"),
                "risk_of_ruin": (report.get("monte_carlo") or {}).get(
                    "base", {}).get("risk_of_ruin"),
                "verdict": report["verdict"]["status"],
                "acceptance_pass": report["acceptance"]["overall_pass"],
                "valid": True,
                "report": report,
            })
        except Exception as exc:                     # noqa: BLE001 — isolate
            logger.error("competitor %s failed validation: %s", name, exc)
            entries.append({"name": name, "role": (roles or {}).get(name),
                            "trades": 0, "mean_oos_expectancy_r": None,
                            "p_drawdown_threshold": None, "risk_of_ruin": None,
                            "verdict": "INVALID",
                            "acceptance_pass": False, "valid": False,
                            "error": str(exc)[:300]})

    def sort_key(entry: dict):
        oos = entry["mean_oos_expectancy_r"]
        return (entry["acceptance_pass"],
                oos if oos is not None else float("-inf"))

    entries.sort(key=sort_key, reverse=True)
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank
    return {
        "generated_at": generated,
        "hypothetical_research_outcomes": True,
        "same_pipeline": True,
        "assumptions": entries[0]["report"]["assumptions"]
        if entries and entries[0]["valid"] else validation_kwargs,
        "entries": entries,
    }


# ── promotion advisory (manual, never automatic) ──────────────────────

def promotion_advisory(champion_report: dict, challenger_report: dict,
                       challenger_name: str = "challenger") -> dict:
    """Compare a challenger against the incumbent champion.

    The engine states facts and ALWAYS defers the decision to a human:
    the recommendation is MANUAL_REVIEW_* by construction — there is no
    code path that promotes anything.
    """
    challenger_ok = challenger_report["acceptance"]["overall_pass"]
    champ_oos = (champion_report.get("walk_forward") or {}).get(
        "summary", {}).get("mean_oos_expectancy_r")
    chal_oos = (challenger_report.get("walk_forward") or {}).get(
        "summary", {}).get("mean_oos_expectancy_r")
    champ_dd = (champion_report.get("monte_carlo") or {}).get(
        "base", {}).get("p_drawdown_threshold")
    chal_dd = (challenger_report.get("monte_carlo") or {}).get(
        "base", {}).get("p_drawdown_threshold")
    champ_ruin = (champion_report.get("monte_carlo") or {}).get(
        "base", {}).get("risk_of_ruin")
    chal_ruin = (challenger_report.get("monte_carlo") or {}).get(
        "base", {}).get("risk_of_ruin")

    beats_on: list[str] = []
    if chal_oos is not None and champ_oos is not None and chal_oos > champ_oos:
        beats_on.append(f"mean OOS expectancy ({chal_oos}R vs {champ_oos}R)")
    if chal_dd is not None and champ_dd is not None and chal_dd < champ_dd:
        beats_on.append(f"drawdown-threshold probability ({chal_dd:.1%} vs "
                        f"{champ_dd:.1%})")
    if chal_ruin is not None and champ_ruin is not None and chal_ruin < champ_ruin:
        beats_on.append(f"risk of ruin ({chal_ruin:.1%} vs {champ_ruin:.1%})")

    if not challenger_ok:
        recommendation = "MANUAL_REVIEW_NOT_RECOMMENDED"
        statement = (f"{challenger_name} does not meet the acceptance "
                     "criteria; promotion is not advisable")
    elif beats_on:
        recommendation = "MANUAL_REVIEW_RECOMMENDED"
        statement = (f"{challenger_name} meets every criterion and beats the "
                     f"champion on: {'; '.join(beats_on)} — decision is human")
    else:
        recommendation = "MANUAL_REVIEW_NOT_RECOMMENDED"
        statement = (f"{challenger_name} meets the criteria but does not beat "
                     "the champion on the tracked metrics")

    return {
        "challenger": challenger_name,
        "meets_acceptance": challenger_ok,
        "beats_champion_on": beats_on,
        "champion_mean_oos_r": champ_oos,
        "challenger_mean_oos_r": chal_oos,
        "champion_p_drawdown_threshold": champ_dd,
        "challenger_p_drawdown_threshold": chal_dd,
        "champion_risk_of_ruin": champ_ruin,
        "challenger_risk_of_ruin": chal_ruin,
        "recommendation": recommendation,
        "statement": statement,
        "promotion_is_automatic": False,
    }


# ── roles registry (append-only, human-editable, rollback) ────────────

@dataclass
class RegistryEntry:
    role: str
    name: str
    at: str
    note: str = ""
    previous: dict | None = None


class RolesRegistry:
    """On-disk champion/challenger/baseline assignments with history.

    The ENGINE never writes here — only an operator does, through an
    explicit call after a human decision. History is append-only; rollback
    restores the previous holder of a role without deleting the record.
    """

    def __init__(self, path: str | Path = "roles_registry.json"):
        self.path = Path(path)
        self._state: dict = {"roles": {}, "history": []}
        if self.path.exists():
            try:
                self._state = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"roles registry unreadable: {exc}") from None

    # ── reads ─────────────────────────────────────────────────────────
    def roles(self) -> dict[str, str]:
        return dict(self._state["roles"])

    def history(self) -> list[dict]:
        return list(self._state["history"])

    def holder(self, role: str) -> str | None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        return self._state["roles"].get(role)

    # ── writes (operator-initiated only) ──────────────────────────────
    def assign(self, role: str, name: str, *, note: str = "") -> dict:
        """Record a HUMAN decision: who holds `role` from now on."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        if not name or not str(name).strip():
            raise ValueError("competitor name is required")
        previous = {"role": role, "name": self._state["roles"].get(role)} \
            if self._state["roles"].get(role) else None
        entry = RegistryEntry(role, str(name),
                              datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              note, previous)
        self._state["roles"][role] = str(name)
        self._state["history"].append(
            {"role": role, "name": entry.name, "at": entry.at,
             "note": note, "previous": previous})
        self._save()
        return {"role": role, "name": entry.name, "previous": previous}

    def rollback(self, role: str, *, note: str = "manual rollback") -> dict:
        """Undo the LAST assignment of `role` (history stays intact)."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        last = None
        for record in reversed(self._state["history"]):
            if record["role"] == role:
                last = record
                break
        if last is None:
            raise ValueError(f"no assignment history for role {role!r}")
        previous = (last.get("previous") or {}).get("name")
        self._state["roles"][role] = previous       # may become None
        self._state["history"].append(
            {"role": role, "name": previous, "at":
             datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "note": note, "rollback_of": last["at"]})
        self._save()
        return {"role": role, "restored": previous}

    def _save(self) -> None:
        self.path.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2),
            encoding="utf-8")
