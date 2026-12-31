"""Method Governance (§20.F/G): versioned methods, human-only changes.

§20.F: every journaled decision must reference the METHOD that produced
it — committee architecture, strategy set, prompt family — so an audit
can reconstruct not only what was decided but with which thinking
apparatus.

§20.G core principle, enforced structurally:

    NO change to the thinking method, analyst weights or strategies may
    take effect without (1) independent tests, (2) comparison against
    the current method on the same discipline, and (3) final human
    approval.

The engine can never satisfy (3) itself: MethodRegistry.approve()
records a HUMAN decision (it requires a non-empty approver identity and
refuses to run without one), method_comparison()'s recommendation
vocabulary contains MANUAL_REVIEW_* only, and there is no code path
that flips a method to "active" — main.py runs whatever the operator
configured; this module makes the approval state auditable.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

PROMPT_FAMILY = "committee-v1"        # bump when prompts materially change

# The change bar, documented once and referenced everywhere.
METHOD_CHANGE_REQUIREMENTS = (
    "independent_tests: the proposed method must be validated through "
    "quant_validation (purged walk-forward + block Monte Carlo), never "
    "in-sample-only",
    "comparison_against_current: both methods must run the SAME pipeline "
    "on the SAME decision windows with the SAME costs and gates",
    "human_approval: a named human approves the change in the registry; "
    "the engine has no code path that approves anything",
)


def current_method_signature(cfg=None, strategies: dict | None = None) -> dict:
    """The identity of the thinking apparatus behind each decision."""
    signature: dict = {"prompt_family": PROMPT_FAMILY}
    if cfg is not None:
        signature["committee_architecture"] = getattr(
            cfg, "committee_architecture", "unknown")
    if strategies:
        signature["strategies"] = sorted(strategies.keys())
    return signature


def method_fingerprint(signature: dict) -> str:
    """Stable short fingerprint of a method signature (json canonical)."""
    canonical = json.dumps(signature, sort_keys=True, ensure_ascii=False)
    return "m-" + hashlib.sha256(canonical.encode()).hexdigest()[:12]


class MethodRegistryError(RuntimeError):
    pass


class MethodRegistry:
    """Append-only registry of method versions and their approval state.

    The ENGINE never approves: approve() exists to record a human
    decision, and refuses to run without an explicit approver identity.
    """

    def __init__(self, path: str | Path = "method_registry.json"):
        self.path = Path(path)
        self._state: dict = {"versions": {}, "history": []}
        if self.path.exists():
            try:
                self._state = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise MethodRegistryError(
                    f"method registry unreadable: {exc}") from None

    # ── reads ─────────────────────────────────────────────────────────
    def fingerprint_state(self, fingerprint: str) -> dict | None:
        return self._state["versions"].get(fingerprint)

    def is_approved(self, fingerprint: str) -> bool:
        entry = self.fingerprint_state(fingerprint)
        return bool(entry and entry.get("approved_by"))

    def pending_approvals(self) -> list[dict]:
        return [dict(v, fingerprint=f) for f, v in
                self._state["versions"].items() if not v.get("approved_by")]

    def history(self) -> list[dict]:
        return list(self._state["history"])

    # ── writes (operator-initiated) ───────────────────────────────────
    def register(self, signature: dict, *, motivation: str,
                 evidence: str = "") -> str:
        """Register a method version awaiting (or documenting) approval."""
        if not motivation or not motivation.strip():
            raise MethodRegistryError(
                "a method change must state its motivation")
        fingerprint = method_fingerprint(signature)
        entry = self._state["versions"].get(fingerprint) or {}
        self._state["versions"][fingerprint] = {
            **entry, "signature": signature, "motivation": motivation[:500],
            "evidence": evidence[:500],
            "registered_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
            "approved_by": entry.get("approved_by"),
            "approved_at": entry.get("approved_at"),
        }
        self._state["history"].append(
            {"action": "register", "fingerprint": fingerprint,
             "motivation": motivation[:200],
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        self._save()
        return fingerprint

    def approve(self, fingerprint: str, *, approved_by: str,
                evidence: str = "") -> dict:
        """Record a HUMAN approval decision. The engine cannot call this
        without an explicit human identity — and never does."""
        if not approved_by or not str(approved_by).strip():
            raise MethodRegistryError(
                "method approval requires a named human approver; the "
                "engine cannot approve its own changes")
        entry = self._state["versions"].get(fingerprint)
        if entry is None:
            raise MethodRegistryError(
                f"unknown method fingerprint {fingerprint}; register first")
        entry["approved_by"] = str(approved_by).strip()
        entry["approved_at"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        if evidence:
            entry["approval_evidence"] = evidence[:500]
        self._state["history"].append(
            {"action": "approve", "fingerprint": fingerprint,
             "approved_by": entry["approved_by"],
             "at": entry["approved_at"]})
        self._save()
        return {"fingerprint": fingerprint, "approved_by": entry["approved_by"]}

    def revoke(self, fingerprint: str, *, reason: str) -> dict:
        """Withdraw an approval (a bad human call is reversible)."""
        entry = self._state["versions"].get(fingerprint)
        if entry is None or not entry.get("approved_by"):
            raise MethodRegistryError(
                f"no approval to revoke for {fingerprint}")
        entry["approved_by"] = None
        entry["approved_at"] = None
        self._state["history"].append(
            {"action": "revoke", "fingerprint": fingerprint,
             "reason": reason[:300],
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        self._save()
        return {"fingerprint": fingerprint, "revoked": True}

    def _save(self) -> None:
        self.path.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2),
            encoding="utf-8")


# ── method comparison: same discipline as strategies (§20.G) ──────────

def method_comparison(current_trades, proposed_trades, *,
                      challenger_name: str = "proposed_method",
                      **validation_kwargs) -> dict:
    """Compare a proposed thinking method against the current one through
    the IDENTICAL validation pipeline, and defer to a human.

    `current_trades` / `proposed_trades` are decision-derived trade lists
    (analysis_quality.decisions_as_trades or committee_replay outputs).
    """
    from benchmarking import evaluate_competitor, promotion_advisory

    current_report = evaluate_competitor(current_trades, **validation_kwargs)
    proposed_report = evaluate_competitor(proposed_trades, **validation_kwargs)
    advisory = promotion_advisory(current_report, proposed_report,
                                  challenger_name)
    return {
        "requirements": list(METHOD_CHANGE_REQUIREMENTS),
        "current_method": {k: v for k, v in current_report.items()
                           if k != "walk_forward"},
        "proposed_method": {k: v for k, v in proposed_report.items()
                            if k != "walk_forward"},
        "walk_forward": {
            "current": current_report["walk_forward"]["summary"],
            "proposed": proposed_report["walk_forward"]["summary"]},
        "advisory": advisory,
        "promotion_is_automatic": False,
        "note": "the engine compares and advises; activating a method is "
                "an operator configuration change plus a registry approval",
    }
