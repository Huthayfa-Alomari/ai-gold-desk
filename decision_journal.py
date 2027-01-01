"""Decision Journal: persistent, auditable record of every committee cycle.

Master-development-prompt §5. Every cycle must be reconstructable: what the
system knew (market snapshot reference, closed candles via the features
payload), what every analyst said, the debate, the Red Team findings, the
CTO decision, the Risk Manager verdict, the final signal, which model and
prompt produced it, how long it took, and — later — what actually happened.

Design rules:
- Additive schema v3 on the existing Store database (PRAGMA user_version);
  legacy tables untouched.
- NEVER store secrets: payloads are recursively scrubbed of credential-like
  keys (tokens, API keys, passwords, logins, chat ids) before persistence.
- Outcomes are append-once: an existing outcome is never overwritten, so the
  record of what was predicted cannot be edited after the fact.
- The journal is pure persistence with zero trading authority.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

DECISIONS_SCHEMA_VERSION = 3

# Keys that must never reach the journal (case-insensitive substring match).
_SECRET_KEY_PATTERN = re.compile(
    r"(token|secret|password|api_?key|authorization|credential|chat_?id|"
    r"bot_?token|login|account_?number|cookie|session_?id)", re.IGNORECASE)

SNAPSHOT_KINDS = ("market", "features", "macro", "research", "gex", "reasoning")


class JournalError(RuntimeError):
    pass


def scrub_secrets(value: Any, path: str = "$") -> Any:
    """Recursively drop credential-like keys from a JSON-serialisable value.

    Returns a cleaned copy; the input is never mutated. Values under a
    suspicious key are replaced by "[REDACTED]" so operators can see that a
    field existed without learning its content.
    """
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            key_text = str(key)
            if _SECRET_KEY_PATTERN.search(key_text):
                cleaned[key_text] = "[REDACTED]"
            else:
                cleaned[key_text] = scrub_secrets(item, f"{path}.{key_text}")
        return cleaned
    if isinstance(value, (list, tuple)):
        return [scrub_secrets(item, f"{path}[{i}]") for i, item in enumerate(value)]
    return value


def _json_bytes(payload: Any) -> str:
    """Strict JSON encoding: silently stringifying exotic types would corrupt
    the audit record, so non-serialisable payloads are rejected outright."""
    try:
        return json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise JournalError(f"payload is not JSON-serialisable: {exc}") from None


class DecisionJournal:
    """Versioned SQLite decision journal sharing the Store database file."""

    def __init__(self, db: sqlite3.Connection | str = "gold_desk.db"):
        self._path = db if isinstance(db, str) else None
        self._shared = None if isinstance(db, str) else db
        self._ensure_schema()

    # ── schema ────────────────────────────────────────────────
    def _connect(self):
        if self._shared is not None:
            return _SharedConnection(self._shared)
        connection = sqlite3.connect(self._path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=15000")
        return _StandaloneConnection(connection)

    def _ensure_schema(self) -> None:
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS decisions(
                decision_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                symbol TEXT NOT NULL,
                session TEXT NOT NULL,
                bar_ts INTEGER NOT NULL,
                data_quality TEXT NOT NULL,
                committee_json TEXT NOT NULL,
                risk_json TEXT NOT NULL DEFAULT '{}',
                signal_json TEXT NOT NULL DEFAULT '{}',
                model_provider TEXT NOT NULL DEFAULT '',
                model_versions_json TEXT NOT NULL DEFAULT '{}',
                prompt_version TEXT NOT NULL DEFAULT '',
                token_usage_json TEXT,
                latency_ms INTEGER,
                calendar_context_json TEXT,
                outcome_json TEXT,
                outcome_at REAL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS decision_snapshots(
                decision_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY(decision_id, kind))""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_decisions_created "
                       "ON decisions(created_at DESC)")
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_decisions_completed "
                "ON decisions(outcome_at DESC, created_at DESC) "
                "WHERE outcome_json IS NOT NULL AND outcome_at IS NOT NULL")
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_decisions_pending_signal "
                "ON decisions(created_at DESC) WHERE outcome_json IS NULL "
                "AND json_extract(signal_json, '$.decision') IN ('BUY','SELL')")
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version < DECISIONS_SCHEMA_VERSION:
                # user_version participates in the surrounding transaction:
                # the stamp rolls back with any failed DDL (atomic, idempotent).
                db.execute(f"PRAGMA user_version={DECISIONS_SCHEMA_VERSION}")

    # ── writes ────────────────────────────────────────────────
    def record_cycle(self, *, symbol: str, session: str, bar_ts: int,
                     data_quality: str, committee: dict[str, Any],
                     risk: dict[str, Any] | None = None,
                     signal: dict[str, Any] | None = None,
                     model_provider: str = "", model_versions: dict | None = None,
                     prompt_version: str = "", token_usage: dict | None = None,
                     latency_ms: int | None = None,
                     calendar_context: dict | None = None) -> str:
        """Persist one full committee cycle; returns the decision id."""
        if not symbol or not str(symbol).strip():
            raise JournalError("symbol is required")
        decision_id = uuid.uuid4().hex[:16]
        row = {
            "decision_id": decision_id,
            "created_at": time.time(),
            "symbol": str(symbol),
            "session": str(session or "unknown"),
            "bar_ts": int(bar_ts),
            "data_quality": str(data_quality or "OK"),
            "committee_json": _json_bytes(scrub_secrets(committee)),
            "risk_json": _json_bytes(scrub_secrets(risk or {})),
            "signal_json": _json_bytes(scrub_secrets(signal or {})),
            "model_provider": str(model_provider or ""),
            "model_versions_json": _json_bytes(model_versions or {}),
            "prompt_version": str(prompt_version or ""),
            "token_usage_json": _json_bytes(token_usage) if token_usage else None,
            "latency_ms": int(latency_ms) if latency_ms is not None else None,
            "calendar_context_json": _json_bytes(calendar_context) if calendar_context else None,
        }
        with self._connect() as db:
            db.execute(
                "INSERT INTO decisions(decision_id, created_at, symbol, session, bar_ts, "
                "data_quality, committee_json, risk_json, signal_json, model_provider, "
                "model_versions_json, prompt_version, token_usage_json, latency_ms, "
                "calendar_context_json) VALUES(:decision_id, :created_at, :symbol, :session, "
                ":bar_ts, :data_quality, :committee_json, :risk_json, :signal_json, "
                ":model_provider, :model_versions_json, :prompt_version, :token_usage_json, "
                ":latency_ms, :calendar_context_json)",
                row,
            )
        logger.info("journal: recorded decision %s (symbol=%s session=%s bar=%s)",
                    decision_id, symbol, session, bar_ts)
        return decision_id

    def attach_snapshot(self, decision_id: str, kind: str, payload: dict[str, Any]) -> None:
        """Attach a reproducible evidence snapshot to a decision."""
        if kind not in SNAPSHOT_KINDS:
            raise JournalError(f"snapshot kind must be one of {SNAPSHOT_KINDS}")
        with self._connect() as db:
            exists = db.execute("SELECT 1 FROM decisions WHERE decision_id=?",
                                (decision_id,)).fetchone()
            if exists is None:
                raise JournalError(f"unknown decision_id {decision_id}")
            db.execute(
                "INSERT OR REPLACE INTO decision_snapshots(decision_id, kind, payload_json, created_at) "
                "VALUES(?,?,?,?)",
                (decision_id, kind, _json_bytes(scrub_secrets(payload)), time.time()),
            )

    def record_outcome(self, decision_id: str, outcome: dict[str, Any]) -> bool:
        """Append-once outcome record; returns False if one already exists.

        The predicted decision can never be re-graded after the fact.
        """
        with self._connect() as db:
            cur = db.execute(
                "UPDATE decisions SET outcome_json=?, outcome_at=? "
                "WHERE decision_id=? AND outcome_json IS NULL",
                (_json_bytes(scrub_secrets(outcome)), time.time(), decision_id),
            )
            appended = cur.rowcount == 1
        if not appended:
            logger.warning("journal: outcome already recorded for %s; refusing overwrite",
                           decision_id)
        return appended

    def finalize_cycle(self, decision_id: str, *, risk: dict[str, Any] | None = None,
                       signal: dict[str, Any] | None = None) -> bool:
        """Fill in the risk verdict and final signal once the cycle resolves.

        Append-once: fields already recorded are never overwritten, so the
        journal reflects what was decided at the time, not a later edit.
        Returns True when anything was written.
        """
        with self._connect() as db:
            row = db.execute("SELECT risk_json, signal_json FROM decisions "
                             "WHERE decision_id=?", (decision_id,)).fetchone()
            if row is None:
                raise JournalError(f"unknown decision_id {decision_id}")
            updates, changed = [], False
            if risk is not None and not str(row["risk_json"] or "").strip("{}"):
                updates.append(("risk_json", _json_bytes(scrub_secrets(risk))))
                changed = True
            if signal is not None and not str(row["signal_json"] or "").strip("{}"):
                updates.append(("signal_json", _json_bytes(scrub_secrets(signal))))
                changed = True
            for column, value in updates:
                db.execute(f"UPDATE decisions SET {column}=? WHERE decision_id=?",
                           (value, decision_id))
        return changed

    # ── reads ─────────────────────────────────────────────────
    @staticmethod
    def _row_to_decision(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in ("committee_json", "risk_json", "signal_json", "model_versions_json",
                    "token_usage_json", "calendar_context_json", "outcome_json"):
            value = item.pop(key, None)
            item[key.removesuffix("_json")] = json.loads(value) if value is not None else None
        return item

    def get_decision(self, decision_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM decisions WHERE decision_id=?",
                             (decision_id,)).fetchone()
            if row is None:
                return None
            decision = self._row_to_decision(row)
            snaps = db.execute(
                "SELECT kind, payload_json, created_at FROM decision_snapshots "
                "WHERE decision_id=?", (decision_id,)).fetchall()
            decision["snapshots"] = {s["kind"]: json.loads(s["payload_json"]) for s in snaps}
            return decision

    def list_decisions(self, limit: int = 50, *, offset: int = 0,
                       symbol: str | None = None) -> list[dict]:
        with self._connect() as db:
            if symbol:
                rows = db.execute(
                    "SELECT decision_id, created_at, symbol, session, bar_ts, data_quality, "
                    "model_provider, latency_ms, outcome_json IS NOT NULL AS has_outcome, "
                    "outcome_at "
                    "FROM decisions WHERE symbol=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (symbol, int(limit), int(offset))).fetchall()
            else:
                rows = db.execute(
                    "SELECT decision_id, created_at, symbol, session, bar_ts, data_quality, "
                    "model_provider, latency_ms, outcome_json IS NOT NULL AS has_outcome, "
                    "outcome_at "
                    "FROM decisions ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (int(limit), int(offset))).fetchall()
            return [dict(row) for row in rows]

    def completed_decisions(self, *, as_of: float, limit: int = 500,
                            offset: int = 0,
                            symbol: str | None = None) -> list[dict]:
        """Paged completed decisions whose outcomes were known before as_of.

        A decision may be old while its outcome was recorded later. Both
        created_at and outcome_at must be strictly before the query instant.
        """
        cutoff = float(as_of)
        with self._connect() as db:
            if symbol:
                rows = db.execute(
                    "SELECT decision_id, created_at, symbol, session, bar_ts, data_quality, "
                    "model_provider, latency_ms, outcome_json IS NOT NULL AS has_outcome, "
                    "outcome_at FROM decisions WHERE symbol=? AND outcome_json IS NOT NULL "
                    "AND outcome_at IS NOT NULL AND outcome_at < ? AND created_at < ? "
                    "ORDER BY outcome_at DESC, created_at DESC LIMIT ? OFFSET ?",
                    (symbol, cutoff, cutoff, int(limit), int(offset))).fetchall()
            else:
                rows = db.execute(
                    "SELECT decision_id, created_at, symbol, session, bar_ts, data_quality, "
                    "model_provider, latency_ms, outcome_json IS NOT NULL AS has_outcome, "
                    "outcome_at FROM decisions WHERE outcome_json IS NOT NULL "
                    "AND outcome_at IS NOT NULL AND outcome_at < ? AND created_at < ? "
                    "ORDER BY outcome_at DESC, created_at DESC LIMIT ? OFFSET ?",
                    (cutoff, cutoff, int(limit), int(offset))).fetchall()
            return [dict(row) for row in rows]

    def ungraded_decisions(self, *, limit: int = 500, offset: int = 0,
                            symbol: str | None = None) -> list[dict]:
        """Qualified BUY/SELL signals still awaiting an outcome, newest first.

        WAIT cycles and non-signal journal rows are excluded in SQL. Results
        are paged so a growing completed history cannot hide old signals.
        """
        with self._connect() as db:
            if symbol:
                rows = db.execute(
                    "SELECT decision_id, created_at, symbol, session, bar_ts, data_quality, "
                    "model_provider, latency_ms, 0 AS has_outcome "
                    "FROM decisions WHERE symbol=? AND outcome_json IS NULL "
                    "AND json_extract(signal_json, '$.decision') IN ('BUY','SELL') "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (symbol, int(limit), int(offset))).fetchall()
            else:
                rows = db.execute(
                    "SELECT decision_id, created_at, symbol, session, bar_ts, data_quality, "
                    "model_provider, latency_ms, 0 AS has_outcome "
                    "FROM decisions WHERE outcome_json IS NULL "
                    "AND json_extract(signal_json, '$.decision') IN ('BUY','SELL') "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (int(limit), int(offset))).fetchall()
            return [dict(row) for row in rows]


class _StandaloneConnection:
    """Connection wrapper that owns (and closes) its own sqlite handle."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db

    def __enter__(self):
        return self._db

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._db.commit()
        else:
            self._db.rollback()
        self._db.close()
        return False


class _SharedConnection:
    """Connection wrapper for an externally owned handle (test injection)."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db

    def __enter__(self):
        return self._db

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._db.commit()
        else:
            self._db.rollback()
        return False
