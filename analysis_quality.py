"""Analysis Quality (§20.E): learn how well the system ANALYZES.

Beyond "which strategy won": measure the quality of the analysis process
itself, from the journal's complete records — every metric below is a
DERIVED VIEW over stored decisions (recomputable, never stored twice, and
never leaking future information into a past decision):

- evidence_usefulness: which evidence domains actually accompanied wins.
- analyst_value_added: which analysts beat the decision base rate.
- recurring_errors: losing decision patterns by market context.
- wait_hindsight: completed losers that carried WAIT-worthy flags at
  decision time — what SHOULD have stopped them.
- hypothesis_staleness: directional decisions whose window has clearly
  passed unresolved.
- lessons_learned: per-decision deterministic lessons (was the critic
  validated? was the confidence honest?).
- decisions_as_trades: completed decisions as a walk-forward-ready trade
  list (feeds §20.G method comparison).
"""
from __future__ import annotations

from typing import Any

from walkforward import wilson_ci

MIN_GROUP_SAMPLE = 5              # below this a pattern says nothing
DEFAULT_STALE_DAYS = 7            # unresolved directional decision age


def _completed(journal, limit: int | None = None,
               page_size: int = 500) -> list[dict]:
    """Completed decisions, paged without silent caps.

    An optional caller-requested limit is honored; by default every
    completed record is included.
    """
    out = []
    offset = 0
    while limit is None or offset < int(limit):
        take = page_size if limit is None else min(page_size, int(limit) - offset)
        page = journal.list_decisions(limit=take, offset=offset)
        for row in page:
            if not row["has_outcome"]:
                continue
            record = journal.get_decision(row["decision_id"]) or {}
            out.append(record)
        if len(page) < take:
            break
        offset += take
    return out


def _decisive(records: list[dict]) -> list[dict]:
    """Only TP1/SL outcomes carry process lessons."""
    return [r for r in records
            if (r.get("outcome") or {}).get("outcome") in {"TP1", "SL"}]


def _won(record: dict) -> bool:
    return (record.get("outcome") or {}).get("outcome") == "TP1"


def _reasoning(record: dict) -> dict:
    return (record.get("snapshots") or {}).get("reasoning") or {}


def _features(record: dict) -> dict:
    return (record.get("snapshots") or {}).get("features") or {}


# ── which evidence was actually useful ────────────────────────────────

def evidence_usefulness(journal, *, min_group: int = MIN_GROUP_SAMPLE) -> dict:
    """Win rates by presence of each evidence domain (features snapshot
    top-level keys). A domain is 'useful' only with a sufficient sample
    AND a materially different win rate from its absence."""
    records = _decisive(_completed(journal))
    # Two passes: discover every domain first (the journal returns newest
    # first, so single-pass discovery would miss absent counts for domains
    # introduced by older records), then count present/absent per record.
    all_keys: set[str] = set()
    per_record: list[tuple[bool, set[str]]] = []
    for record in records:
        keys = {k for k, v in _features(record).items()
                if isinstance(v, (dict, list)) and v}
        all_keys |= keys
        per_record.append((_won(record), keys))
    domains = {key: {"present_win": 0, "present_n": 0,
                     "absent_win": 0, "absent_n": 0} for key in all_keys}
    for won, keys in per_record:
        for key in all_keys:
            marker = "present" if key in keys else "absent"
            domains[key][f"{marker}_n"] += 1
            if won:
                domains[key][f"{marker}_win"] += 1

    report: dict[str, Any] = {"decisions": len(records), "domains": {}}
    for key, slot in sorted(domains.items()):
        entry: dict[str, Any] = {
            "present_n": slot["present_n"],
            "absent_n": slot["absent_n"]}
        if slot["present_n"] >= min_group:
            rate = slot["present_win"] / slot["present_n"]
            ci = wilson_ci(slot["present_win"], slot["present_n"])
            entry["present_win_rate"] = round(rate, 3)
            entry["present_wilson_95"] = [round(c, 3) for c in ci] if ci else None
        if slot["absent_n"] >= min_group:
            entry["absent_win_rate"] = round(
                slot["absent_win"] / slot["absent_n"], 3)
        if "present_win_rate" in entry and "absent_win_rate" in entry:
            entry["useful"] = entry["present_win_rate"] > entry["absent_win_rate"]
        report["domains"][key] = entry
    return report


# ── which analysts added predictive value ─────────────────────────────

def analyst_value_added(journal, *, min_sample: int = MIN_GROUP_SAMPLE) -> dict:
    """Per analyst, TWO labelled views (PR #8 §7):

    - agreement (the ``n``/``win_rate``/``value_added_vs_base`` fields):
      win rate when the analyst's direction MATCHED the traded side,
      against the base rate of all completed decisive decisions. Only
      sides the analyst agreed with grade them — a dissenting call is NOT
      tested and is never counted as a failure here.
    - independent (the ``independent_*`` fields): directional accuracy
      over ALL decisive decisions, where the realised move (TP1 = traded
      side, SL = opposite) grades every analyst INCLUDING dissenters.
      Approximate for dissenters (the outcome's timing and levels belong
      to the traded plan, not theirs); reported separately so neither
      view is read as the other.
    """
    records = _decisive(_completed(journal))
    base_wins = sum(1 for r in records if _won(r))
    base_rate = base_wins / len(records) if records else None
    per_analyst: dict[str, dict[str, int]] = {}
    independent: dict[str, dict[str, int]] = {}
    for record in records:
        won = _won(record)
        side = (record.get("signal") or {}).get("decision") or \
            ((record.get("committee") or {}).get("final_decision") or {}) \
            .get("decision")
        if side not in {"BUY", "SELL"}:
            continue
        opposite = "SELL" if side == "BUY" else "BUY"
        realised = side if won else opposite
        for role, first in ((record.get("committee") or {})
                            .get("initial") or {}).items():
            direction = (first or {}).get("direction")
            if direction == side:
                slot = per_analyst.setdefault(str(role), {"win": 0, "n": 0})
                slot["n"] += 1
                if won:
                    slot["win"] += 1
            if direction in {"BUY", "SELL"}:
                islot = independent.setdefault(str(role),
                                               {"right": 0, "n": 0})
                islot["n"] += 1
                if direction == realised:
                    islot["right"] += 1
    analysts: dict[str, Any] = {}
    # Pure dissenters (no endorsed trade) still appear via the independent
    # view — they were never graded by the committee, but the market
    # graded their direction on every decisive decision.
    for role in sorted(set(per_analyst) | set(independent)):
        slot = per_analyst.get(role)
        entry: dict[str, Any] = {}
        if slot is not None:
            if slot["n"] < min_sample:
                entry = {"n": slot["n"], "below_min_sample": True}
            else:
                rate = slot["win"] / slot["n"]
                ci = wilson_ci(slot["win"], slot["n"])
                entry = {
                    "n": slot["n"], "win_rate": round(rate, 3),
                    "wilson_95": [round(c, 3) for c in ci] if ci else None,
                    "value_added_vs_base":
                        round(rate - base_rate, 3)
                        if base_rate is not None else None}
        islot = independent.get(role)
        if islot and islot["n"] >= min_sample:
            irate = islot["right"] / islot["n"]
            ici = wilson_ci(islot["right"], islot["n"])
            entry["independent_n"] = islot["n"]
            entry["independent_accuracy"] = round(irate, 3)
            entry["independent_wilson_95"] = [round(c, 3) for c in ici] \
                if ici else None
        if entry:
            analysts[role] = entry
    return {"decisions": len(records),
            "base_win_rate": round(base_rate, 3) if base_rate is not None
            else None,
            "measurement": {
                "agreement": "graded only on trades whose traded side the "
                             "analyst endorsed; dissenters are not tested "
                             "there (never failed for dissenting)",
                "independent": "all decisive decisions grade each analyst's "
                               "direction against the realised move; "
                               "approximate for dissenters",
            },
            "analysts": analysts}


# ── recurring error patterns ──────────────────────────────────────────

def recurring_errors(journal, *, min_group: int = MIN_GROUP_SAMPLE) -> dict:
    """Losing decisions grouped by market context (regime x MTF alignment)
    from the decision-time reasoning snapshot — the honest 'where do we
    keep losing' view."""
    records = _decisive(_completed(journal))
    groups: dict[tuple, dict[str, int]] = {}
    for record in records:
        reasoning = _reasoning(record)
        context = reasoning.get("market_context") or {}
        key = (context.get("regime_h1") or "unknown",
               context.get("mtf_alignment") or "unknown")
        slot = groups.setdefault(key, {"tp1": 0, "sl": 0})
        slot["tp1" if _won(record) else "sl"] += 1
    patterns = []
    for (regime, alignment), slot in sorted(groups.items()):
        n = slot["tp1"] + slot["sl"]
        if n < min_group:
            continue
        sl_share = slot["sl"] / n
        ci = wilson_ci(slot["sl"], n)
        patterns.append({
            "regime_h1": regime, "mtf_alignment": alignment,
            "decisions": n, "sl_count": slot["sl"],
            "sl_share": round(sl_share, 3),
            "sl_share_wilson_95": [round(c, 3) for c in ci] if ci else None,
            "recurring_error": sl_share > 0.6})
    patterns.sort(key=lambda p: p["sl_share"], reverse=True)
    return {"decisions": len(records), "patterns": patterns}


# ── WAIT hindsight: what should have stopped the losers ───────────────

def wait_hindsight(journal, *, min_flags: int = 1) -> list[dict]:
    """Completed LOSING decisions that carried WAIT-worthy flags at
    decision time. The flags are read from the stored reasoning snapshot —
    what was known THEN, never what happened after."""
    losers = [r for r in _decisive(_completed(journal)) if not _won(r)]
    hindsight: list[dict] = []
    for record in losers:
        reasoning = _reasoning(record)
        committee = record.get("committee") or {}
        supervisor = (committee.get("research_supervisor") or {})
        critic = (committee.get("adversarial_critic") or {})
        flags: list[str] = []
        if supervisor.get("verdict") == "DOWNGRADE_CONFIDENCE":
            flags.append("supervisor_downgraded_confidence")
        if supervisor.get("verdict") in {"FORCE_WAIT", "REJECT"}:
            flags.append(f"supervisor_{supervisor.get('verdict')}")
        uncertainty = ((reasoning.get("uncertainty") or {}).get("score"))
        if isinstance(uncertainty, (int, float)) and uncertainty >= 30:
            flags.append(f"uncertainty_{uncertainty}")
        if (critic.get("high_severity_count") or 0) > 0:
            flags.append("high_severity_objections_stood")
        if len(flags) >= min_flags:
            hindsight.append({
                "decision_id": record["decision_id"],
                "outcome": (record.get("outcome") or {}).get("outcome"),
                "flags": flags,
                "stated_confidence":
                    ((committee.get("final_decision") or {})
                     .get("confidence"))})
    return hindsight


# ── stale hypotheses ──────────────────────────────────────────────────

def hypothesis_staleness(journal, now_ts: float,
                         *, stale_days: int = DEFAULT_STALE_DAYS) -> dict:
    """Directional decisions still unresolved past any reasonable window —
    the hypothesis has aged out and should be treated as expired."""
    stale: list[dict] = []
    pending = 0
    page_size, offset = 500, 0
    while True:
        page = journal.ungraded_decisions(limit=page_size, offset=offset)
        for row in page:
            pending += 1
            age_days = (now_ts - float(row["created_at"])) / 86400.0
            if age_days >= stale_days:
                stale.append({"decision_id": row["decision_id"],
                              "age_days": round(age_days, 1),
                              "created_at": row["created_at"]})
        if len(page) < page_size:
            break
        offset += page_size
    return {"pending_directional": pending, "stale_days": stale_days,
            "stale": stale}


# ── per-decision lessons (derived, deterministic) ─────────────────────

def lessons_learned(record: dict) -> list[str]:
    """What one completed decision teaches — pure function over the stored
    record; recomputable at any time, never stored twice."""
    lessons: list[str] = []
    outcome = (record.get("outcome") or {}).get("outcome")
    committee = record.get("committee") or {}
    critic = committee.get("adversarial_critic") or {}
    supervisor = committee.get("research_supervisor") or {}
    reasoning = _reasoning(record)
    stated = ((committee.get("final_decision") or {}).get("confidence"))

    if outcome == "SL" and (critic.get("high_severity_count") or 0) > 0:
        lessons.append(
            "the adversarial critic flagged this analysis before the loss; "
            "the objections were valid")
    if outcome == "SL" and supervisor.get("verdict") == "DOWNGRADE_CONFIDENCE":
        lessons.append(
            "the supervisor's confidence downgrade was justified by the loss")
    if outcome == "TP1" and supervisor.get("verdict") == "FORCE_WAIT":
        lessons.append(
            "the supervisor forced WAIT on a setup that would have won — "
            "review the blocking rules for over-conservatism")
    uncertainty = ((reasoning.get("uncertainty") or {}).get("score"))
    if outcome == "SL" and isinstance(uncertainty, (int, float)) \
            and uncertainty >= 30:
        lessons.append(
            f"a contested analysis (uncertainty {uncertainty}) was traded "
            "and lost; contestation should have weighed more")
    if isinstance(stated, (int, float)) and stated >= 70 and outcome == "SL":
        lessons.append(
            f"stated confidence {stated}% met a stop-loss; high confidence "
            "needs a calibrated basis (§20.D)")
    if outcome == "AMBIGUOUS":
        lessons.append(
            "same-bar TP+SL conflict: the outcome is unknowable from OHLC; "
            "treat as no-information, not as a win or a loss")
    if not lessons:
        lessons.append("no process lesson: the decision was clean and the "
                       "outcome decisive")
    return lessons


# ── the aggregate report ──────────────────────────────────────────────

def analysis_quality_report(journal, now_ts: float) -> dict:
    completed = _completed(journal)
    decisive = _decisive(completed)
    return {
        "completed_decisions": len(completed),
        "decisive_decisions": len(decisive),
        "evidence_usefulness": evidence_usefulness(journal),
        "analyst_value_added": analyst_value_added(journal),
        "recurring_errors": recurring_errors(journal),
        "wait_hindsight": wait_hindsight(journal),
        "hypothesis_staleness": hypothesis_staleness(journal, now_ts),
        "note": "derived views over stored decisions; recomputable and "
                "free of look-ahead (every input was recorded at decision "
                "time or at outcome grading time)",
    }


# ── feed for §20.G method comparison ──────────────────────────────────

def decisions_as_trades(journal, *, limit: int | None = None) -> "Any":
    """Completed decisive decisions as a walk-forward-ready DataFrame with
    opened/closed/r columns (r = +1 TP1 / -1 SL in R units)."""
    import pandas as pd

    rows = []
    for record in _completed(journal, limit):
        outcome = (record.get("outcome") or {}).get("outcome")
        if outcome not in {"TP1", "SL"}:
            continue
        mfe_r = (record.get("outcome") or {}).get("mfe_r")
        rows.append({
            "opened": float(record["created_at"]),
            "closed": float(record["created_at"]) + 3600.0,
            "r": 1.0 if outcome == "TP1" else -1.0,
            "mfe_r": mfe_r,
            "decision_id": record["decision_id"],
        })
    return pd.DataFrame(rows)
