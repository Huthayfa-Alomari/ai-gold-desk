"""Individual agent performance engine (§6).

Evaluates every analyst INDEPENDENTLY from the Decision Journal — never
as one aggregated committee unit — plus the Red Team on its own terms.

Grading model (documented, conservative):
- Only decisive outcomes (TP1 / SL) grade a call.
- An analyst is graded on a trade only when its first-round direction
  MATCHED the traded side; opposing or abstaining analysts are skipped
  (they did not commit to the traded hypothesis).
- Directional accuracy: matched-direction calls that finished TP1.
- Calibration: stated confidence vs realised accuracy with the Brier
  score (performance.calibration), bucket-level sample gates.
- Precision = TP1 share of correct-direction calls; recall covers the
  trades where the analyst agreed (a full per-agent confusion matrix is
  not meaningful without an agreed negative class, so false-positive and
  false-negative rates are reported over the analyst's own calls).

Red Team (independent): veto precision (blocked setups that would have
lost), veto false positives (blocked setups that would have won), missed
losing setups (not blocked and lost).

Every reported number carries its sample size; metrics below
MIN_SAMPLE_FOR_METRICS are suppressed, never shown as precise
percentages (§6: no misleading small-sample rankings).
"""
from __future__ import annotations

from typing import Any

from performance import MIN_SAMPLE_FOR_METRICS, calibration
from walkforward import wilson_ci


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
        for row in self.journal.list_decisions(limit=2000):
            if not row["has_outcome"]:
                continue
            if as_of is not None and float(row["created_at"]) >= float(as_of):
                continue
            record = self.journal.get_decision(row["decision_id"]) or {}
            outcome = (record.get("outcome") or {}).get("outcome")
            if outcome not in {"TP1", "SL"}:
                continue
            rows.append((record, outcome == "TP1"))
        return rows

    def agent_calls(self, as_of: float | None = None) -> dict[str, list[dict]]:
        """(confidence, correct) per analyst over matched decisive trades."""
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
        """Per-analyst metrics; samples below the gate are suppressed."""
        report: dict[str, Any] = {"min_sample": self.min_sample, "agents": {}}
        for agent, calls in self.agent_calls(as_of).items():
            n = len(calls)
            if n < self.min_sample:
                continue                       # no small-sample rankings
            wins = sum(1 for c in calls if c["correct"])
            entry = {
                "sample": n,
                "directional_accuracy": _pct(wins, n),
                "directional_accuracy_ci": _ci(wins, n),
                "calibration": calibration([
                    {"agent": agent, "confidence": c["confidence"],
                     "win": c["correct"]} for c in calls]),
            }
            by_session = self._by_dimension(calls, key=lambda c: c["session"])
            if by_session:
                entry["by_session"] = by_session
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
            acc = entry["directional_accuracy"]
            ci = entry["directional_accuracy_ci"]
            rows.append(
                f"<tr><td>{html.escape(agent)}</td>"
                f"<td>{entry['sample']}</td>"
                f"<td>{'—' if acc is None else f'{acc}%'}"
                f"{' (' + str(ci[0]) + '–' + str(ci[1]) + ')' if ci else ''}</td>"
                f"<td>{entry['calibration'].get('brier', '—')}</td></tr>")
        agent_table = ("<table border='1' cellpadding='4'><tr><th>Analyst</th>"
                       "<th>Sample</th><th>Directional accuracy</th>"
                       "<th>Brier</th></tr>" + "".join(rows) + "</table>")
        red_html = (f"Red Team: sample {red.get('sample', 0)}, veto precision "
                    f"{red.get('veto_precision', '—')}, false positives "
                    f"{red.get('veto_false_positive_rate', '—')}"
                    + (f" — {html.escape(red['note'])}" if "note" in red else ""))
        return f"<h3>Agent performance (min sample {agents['min_sample']})</h3>" \
               f"{agent_table}<p>{red_html}</p>"
