"""SQLite persistence for bar claims, single-use approvals and audit events."""
from __future__ import annotations
import hashlib
import hmac
import json
import math
import sqlite3
import secrets
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class Store:
    def __init__(self, path: Path | str = "gold_desk.db") -> None:
        self.path = str(path)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS meetings(
                symbol TEXT NOT NULL, bar INTEGER NOT NULL, attempts INTEGER NOT NULL,
                done INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(symbol, bar))""")
            db.execute("""CREATE TABLE IF NOT EXISTS approvals(
                approval_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL,
                created_at REAL NOT NULL, expires_at REAL NOT NULL,
                status TEXT NOT NULL, decided_by TEXT, decided_at REAL,
                proposal_hash TEXT NOT NULL DEFAULT '',
                approval_token TEXT NOT NULL DEFAULT '')""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(approvals)")}
            if "proposal_hash" not in columns:
                db.execute("ALTER TABLE approvals ADD COLUMN proposal_hash TEXT NOT NULL DEFAULT ''")
            if "approval_token" not in columns:
                db.execute("ALTER TABLE approvals ADD COLUMN approval_token TEXT NOT NULL DEFAULT ''")
            db.execute("""CREATE TABLE IF NOT EXISTS audit(
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL,
                event TEXT NOT NULL, payload_json TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS daily_baseline(
                day TEXT PRIMARY KEY, equity REAL NOT NULL, created_at REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS equity_state(
                key TEXT PRIMARY KEY, value REAL NOT NULL)""")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=15000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def claim(self, symbol: str, bar: int, max_attempts: int) -> bool:
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO meetings VALUES(?,?,0,0)", (symbol, bar))
            cur = db.execute("UPDATE meetings SET attempts=attempts+1 WHERE symbol=? AND bar=? AND done=0 AND attempts<?",
                             (symbol, bar, max_attempts))
            claimed = cur.rowcount == 1
        return claimed

    def done(self, symbol: str, bar: int) -> None:
        with self._connect() as db:
            db.execute("UPDATE meetings SET done=1 WHERE symbol=? AND bar=?", (symbol, bar))

    @staticmethod
    def _proposal_hash(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def create_approval(self, approval_id: str, payload: dict[str, Any], ttl: int) -> str:
        now = time.time()
        proposal_hash = self._proposal_hash(payload)
        approval_token = secrets.token_hex(16)
        with self._connect() as db:
            db.execute(
                "INSERT INTO approvals(approval_id,payload_json,created_at,expires_at,status,decided_by,decided_at,proposal_hash,approval_token) "
                "VALUES(?,?,?,?, 'PENDING', NULL, NULL, ?, ?)",
                (approval_id, json.dumps(payload, ensure_ascii=False, allow_nan=False),
                 now, now + ttl, proposal_hash, approval_token),
            )
        self.append_event("approval_created", {"approval_id": approval_id,
                                                "proposal_hash": proposal_hash[:16],
                                                "expires_at": now + ttl})
        return approval_token

    def get_approval(self, approval_id: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def decide_approval(self, approval_id: str, decision: str, actor: str, expected_token: str):
        if decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("Invalid approval decision")
        now = time.time()
        token_mismatch = False
        payload_mismatch = False
        result = None
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            if row is None or row["status"] != "PENDING":
                return None
            stored_token = str(row["approval_token"] or "")
            if not stored_token or not hmac.compare_digest(stored_token, expected_token):
                token_mismatch = True
            else:
                try:
                    payload = json.loads(row["payload_json"])
                    actual_hash = self._proposal_hash(payload) if isinstance(payload, dict) else ""
                except (TypeError, ValueError, json.JSONDecodeError):
                    actual_hash = ""
                stored_hash = str(row["proposal_hash"] or "")
                if not stored_hash or not hmac.compare_digest(stored_hash, actual_hash):
                    payload_mismatch = True
                elif float(row["expires_at"]) <= now:
                    db.execute("UPDATE approvals SET status='EXPIRED', decided_at=? WHERE approval_id=?",
                               (now, approval_id))
                else:
                    cur = db.execute(
                        "UPDATE approvals SET status=?, decided_by=?, decided_at=? "
                        "WHERE approval_id=? AND status='PENDING' AND expires_at>eload?>",
                        (decision, actor, now, approval_id, now),
                    )
                    if cur.rowcount != 1:
                        return None
                    saved = db.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
                    result = dict(saved)
                    result["payload"] = payload
        if token_mismatch:
            self.append_event("approval_token_mismatch", {"approval_id": approval_id})
            return None
        if payload_mismatch:
            self.append_event("approval_payload_hash_mismatch", {"approval_id": approval_id})
            return None
        if result is None:
            return None
        self.append_event("approval_" + decision.lower(), {"approval_id": approval_id,
                                                           "actor": actor,
                                                           "proposal_hash": result["proposal_hash"][:16]})
        return result

    def expire_pending(self) -> int:
        with self._connect() as db:
            cur = db.execute("UPDATE approvals SET status='EXPIRED' WHERE status='PENDING' AND expires_at<=?",
                             (time.time(),))
            changed = cur.rowcount
        return changed

    def pending_count(self) -> int:
        with self._connect() as db:
            count = int(db.execute("SELECT COUNT(*) FROM approvals WHERE status='PENDING' AND expires_at>?",
                                   (time.time(),)).fetchone()[0])
        return count

    def append_event(self, event: str, payload: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO audit(created_at,event,payload_json) VALUES(?,?,?)",
                       (time.time(), event, json.dumps(payload, ensure_ascii=False, default=str)))

    def get_or_create_baseline(self, day_key: str, equity: float) -> float:
        """Start-of-day equity baseline; the first check of a broker day fixes it,
        and restarts on the same day reuse the stored value (recovery semantics)."""
        if not (isinstance(equity, float) and math.isfinite(equity)) or equity <= 0:
            raise ValueError("baseline equity must be a positive finite number")
        with self._connect() as db:
            row = db.execute("SELECT equity FROM daily_baseline WHERE day=?", (day_key,)).fetchone()
            if row is not None:
                return float(row["equity"])
            db.execute("INSERT INTO daily_baseline(day, equity, created_at) VALUES(?,?,?)",
                       (day_key, float(equity), time.time()))
        return float(equity)

    def peak_equity(self, equity: float) -> float:
        """Persistent equity high-water mark used for maximum-drawdown control."""
        if not (isinstance(equity, float) and math.isfinite(equity)) or equity <= 0:
            raise ValueError("equity must be a positive finite number")
        with self._connect() as db:
            row = db.execute("SELECT value FROM equity_state WHERE key='peak'").fetchone()
            if row is None:
                db.execute("INSERT INTO equity_state(key, value) VALUES('peak', ?)",
                           (float(equity),))
                return float(equity)
            peak = float(row["value"])
            if equity > peak:
                db.execute("INSERT OR REPLACE INTO equity_state(key, value) VALUES('peak', ?)",
                           (float(equity),))
                peak = float(equity)
        return peak

    def recent_events(self, limit: int = 100):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]
