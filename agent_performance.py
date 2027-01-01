"""Individual agent performance engine (§6).

Evaluates every analyst INDEPENDENTLY from the Decision Journal — never
as one aggregated committee unit — plus the Red Team on its own terms.

TWO SEPARATE MEASUREMENTS (PR #8 §7 — selection bias made explicit):

1. COMMITTEE-AGREEMENT performance (the ``directional_accuracy`` fields):
   an analyst is graded on a trade ONLY when its first-round direction
   MATCHED the traded side. This answers "when this analyst endorsed the
   trade we actually took, how did it end?" — it measures endorsement
   quality on taken trades, NOT independent forecasting skill. Analysts
   who opposed a trade are simply NOT GRADED on it here (never failed for
   dissenting); their agreement sample only grows on trades they endorsed.

2. INDEPENDENT directional accuracy (``independent_*`` fields): every
   decisive decision grades EVERY analyst's first-round direction against
   the realised outcome direction — TP1 means the market moved with the
   traded side, SL means it moved against, so both agreeing and dissenting
   analysts are graded by what the market did, not by the committee's
   choice. Abstentions (NONE) carry no directional call and are skipped.
   This view is approximate for dissenters (the outcome timing/levels
   belong to the traded plan, not theirs) and is labelled as such.

Grading model (documented, conservative):
- Only decisive outcomes (TP1 / SL) grade a call.
- Calibration: stated confidence vs realised accuracy with the Brier
  score (performance.calibration), bucket-level sample gates — computed on
  the committee-agreement sample (confidence is only meaningful for calls
  the analyst committed to the traded side on).

Red Team (independent): veto precision (blocked setups that would have
lost), veto false positives (blocked setups that would have won), missed
losing setups (not blocked and lost).

Every reported number carries its sample size and a Wilson interval;
metrics below MIN_SAMPLE_FOR_METRICS are suppressed, never shown as
precise percentages (§6: no misleading small-sample rankings).
"""
from __future__ import annotations

from typing import Any

from performance import MIN_SAMPLE_FOR_METRICS, calibration
from risk_metrics import wilson_ci


def _pct(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator * 100, 1) if denominator else None


def _ci(numerator: int, denominator: int) -> tuple[float, float] | None:
    if denominator <= 0:
        return None
    bounds = wilson_ci(numerator, denominator)
    return tuple(round(x * 100, 1) for x in bounds) if bounds else None


class AgentPerformance:
    """Reads the Decision Journal; produces per-agent reports."""

    def __init__(self, journal, min_sample: int = MIN_SAMPLE_FOR_METRICS):
        self.journal = journal
        self.min_sample = max(1, int(min_sample))

    # ── data extraction ───────────────────────────────────────────────
    def _completed(self, as_of: float | None = None):
        """Completed, decisive cycles from the journal (optionally only
        those recorded before as_of — no future information)."""
        rows = []
        cutoff = float(as_of) if as_of is not None else float("inf")
        page_size, offset = 500, 0
        while True:
            page = self.journal.completed_decisions(
                as_of=cutoff, limit=page_size, offset=offset)
            for row in page:
                if float(row["created_at"]) >= cutoff:
                    continue
                record = self.journal.get_decision(row["decision_id"]) or {}
                if float(record.get("outcome_at") or float("inf")) >= cutoff:
                    continue
                outcome = (record.get("outcome") or {}).get("outcome")
                if outcome in {"TP1", "SL"}:
                    rows.append((record, outcome == "TP1"))
            if len(page) < page_size:
                break
            offset += page_size
        return rows

    def agent_calls(self, as_of: float | None = None) -> dict[str, list[dict]]:
        """(confidence, correct) per analyst over matched decisive trades.

        SELECTION: only trades whose traded side the analyst ENDORSED —
        the committee-agreement view (see module docstring).
        """
        calls: dict[str, list[dict]] = {}
        for record, won in self._completed(as_of):
            side = (record.get("signal") or {}).get("decision") \
                or (record.get("committee", {}).get("final_decision") or {}) \
                .get("decision")
            if side not in {"BUY", "SELL"}:
                continue
            for role, first in (record.get("committee", {}).get("initial")
                                or {}).items():
                if first.get("direction") != side:
                    continue
                confidence = first.get("confidence")
                if not isinstance(confidence, (int, float)):
                    continue
                calls.setdefault(str(role), []).append(
                    {"confidence": float(confidence), "correct": won,
                     "session": record.get("session", ""),
                     "win": won})
        return calls

    def independent_calls(self, as_of: float | None = None) -> dict[str, list[bool]]:
        """Per-analyst directional correctness over ALL decisive decisions.

        The market, not the committee, grades the call: TP1 means the
        traded side's direction was right, SL means the opposite was
        right. Dissenters are graded here (fairly — against the realised
        move); abstentions are skipped. Approximate for dissenters because
        the outcome's timing and levels belong to the traded plan.
        """
        calls: dict[str, list[bool]] = {}
        for record, won in self._completed(as_of):
            side = (record.get("signal") or {}).get("decision") \
                or (record.get("committee", {}).get("final_decision") or {}) \
                .get("decision")
            if side not in {"BUY", "SELL"}:
                continue
            opposite = "SELL" if side == "BUY" else "BUY"
            realised = side if won else opposite
            for role, first in (record.get("committee", {}).get("initial")
                                or {}).items():
                direction = (first or {}).get("direction")
                if direction not in {"BUY", "SELL"}:
                    continue                   # abstentions carry no call
                calls.setdefault(str(role), []).append(direction == realised)
        return calls

    def red_team_records(self, as_of: float | None = None) -> list[dict]:
        """(blocked, would_have_lost) pairs for veto quality."""
        records = []
        for record, won in self._completed(as_of):
            blocked = bool((record.get("committee", {}).get("red_team") or {})
                           .get("should_block"))
            records.append({"blocked": blocked, "would_have_lost": not won,
                            "session": record.get("session", "")})
        return records

    # ── reports ───────────────────────────────────────────────────────
    def agent_report(self, as_of: float | None = None) -> dict[str, Any]:
        """Per-analyst metrics; samples below the gate are suppressed.

        Two labelled views per analyst (see module docstring): the
        committee-agreement sample (``sample``/``directional_accuracy``*)
        and the independent directional sample
        (``independent_sample``/``independent_*``) which also grades
        dissenters against the realised move.
        """
        agreement = self.agent_calls(as_of)
        independent = self.independent_calls(as_of)
        report: dict[str, Any] = {
            "min_sample": self.min_sample,
            "measurement": {
                "committee_agreement":
                    "graded only on trades whose traded side the analyst "
                    "endorsed; dissenters are NOT graded (never failed) there",
                "independent":
                    "every decisive decision grades each analyst's direction "
                    "against the realised move (TP1 = traded side right, SL = "
                    "opposite right); approximate for dissenters because the "
                    "outcome timing/levels belong to the traded plan",
            },
            "agents": {},
        }
        agents = set(agreement) | set(independent)
        for agent in agents:
            calls = agreement.get(agent, [])
            entry: dict[str, Any] = {}
            if len(calls) >= self.min_sample:
                wins = sum(1 for c in calls if c["correct"])
                entry = {
                    "sample": len(calls),
                    "directional_accuracy": _pct(wins, len(calls)),
                    "directional_accuracy_ci": _ci(wins, len(calls)),
                    "calibration": calibration([
                        {"agent": agent, "confidence": c["confidence"],
                         "win": c["correct"]} for c in calls]),
                }
                by_session = self._by_dimension(calls, key=lambda c: c["session"])
                if by_session:
                    entry["by_session"] = by_session
            indep = independent.get(agent, [])
            if len(indep) >= self.min_sample:
                right = sum(1 for ok in indep if ok)
                entry["independent_sample"] = len(indep)
                entry["independent_accuracy"] = _pct(right, len(indep))
                entry["independent_accuracy_ci"] = _ci(right, len(indep))
            if entry:
                report["agents"][agent] = entry
        return report

    def red_team_report(self, as_of: float | None = None) -> dict[str, Any]:
        """Independent veto-quality evaluation (§6)."""
        records = self.red_team_records(as_of)
        n = len(records)
        if n < self.min_sample:
            return {"min_sample": self.min_sample, "sample": n,
                    "note": "insufficient sample; suppressed"}
        blocked = [r for r in records if r["blocked"]]
        true_blocks = sum(1 for r in blocked if r["would_have_lost"])
        false_blocks = sum(1 for r in blocked if not r["would_have_lost"])
        missed_losses = sum(1 for r in records
                            if not r["blocked"] and r["would_have_lost"])
        not_blocked = n - len(blocked)
        return {
            "sample": n,
            "blocked": len(blocked),
            "veto_precision": _pct(true_blocks, len(blocked)),
            "veto_false_positive_rate": _pct(false_blocks, len(blocked)),
            "missed_losing_setups": missed_losses,
            "missed_loss_rate": _pct(missed_losses, not_blocked),
            "note": "veto precision is the share of blocks that avoided a "
                    "real loss; false positives blocked winners",
        }

    def _by_dimension(self, calls: list[dict], key) -> dict[str, dict]:
        buckets: dict[str, list[dict]] = {}
        for call in calls:
            buckets.setdefault(key(call) or "unknown", []).append(call)
        out = {}
        for label, group in buckets.items():
            if len(group) < self.min_sample:
                continue
            wins = sum(1 for c in group if c["correct"])
            out[label] = {"sample": len(group),
                          "directional_accuracy": _pct(wins, len(group)),
                          "directional_accuracy_ci": _ci(wins, len(group))}
        return out

    # ── read-only rendering ───────────────────────────────────────────
    def render_html(self, as_of: float | None = None) -> str:
        """Escaped, control-free HTML fragment for read-only dashboards."""
        import html
        agents = self.agent_report(as_of)
        red = self.red_team_report(as_of)
        rows = []
        for agent, entry in sorted(agents["agents"].items()):
            acc = entry.get("directional_accuracy")
            ci = entry.get("directional_accuracy_ci")
            indep = entry.get("independent_accuracy")
            indep_ci = entry.get("independent_accuracy_ci")
            agreement_text = "—" if acc is None else f"{acc}%"
            agreement_ci = f" ({ci[0]}–{ci[1]})" if ci else ""
            independent_text = "—" if indep is None else f"{indep}%"
            independent_ci = (f" ({indep_ci[0]}–{indep_ci[1]})"
                              if indep_ci else "")
            rows.append(
                f"<tr><td>{html.escape(agent)}</td>"
                f"<td>{entry.get('sample', '—')}</td>"
                f"<td>{agreement_text}{agreement_ci}</td>"
                f"<td>{independent_text}{independent_ci} "
                f"({entry.get('independent_sample', '—')})</td>"
                f"<td>{entry.get('calibration', {}).get('brier', '—')}</td></tr>")
        agent_table = ("<table border='1' cellpadding='4'><tr><th>Analyst</th>"
                       "<th>Agreement sample</th><th>Agreement accuracy</th>"
                       "<th>Independent accuracy (n)</th>"
                       "<th>Brier</th></tr>" + "".join(rows) + "</table>")
        red_html = (f"Red Team: sample {red.get('sample', 0)}, veto precision "
                    f"{red.get('veto_precision', '—')}, false positives "
                    f"{red.get('veto_false_positive_rate', '—')}"
                    + (f" — {html.escape(red['note'])}" if "note" in red else ""))
        return f"<h3>Agent performance (min sample {agents['min_sample']})</h3>" \
               f"<p>Agreement accuracy grades only trades the analyst endorsed; " \
               f"independent accuracy also grades dissenters against the " \
               f"realised move.</p>{agent_table}<p>{red_html}</p>"
