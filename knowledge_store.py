"""Knowledge store: sourced, provenance-carrying research knowledge (§6).

Every record entering the store carries FULL provenance — source name,
canonical URL, publication and fetch timestamps, a content hash and a
reliability class — so any statement the research engine later makes can
be traced back to exactly what was fetched, when, and from where.

Knowledge is separated into three honest kinds (the A/B/C contract):

    A_MARKET_FACT   — dated, numeric market facts from official sources
    B_EDUCATIONAL   — evergreen concepts and explanations
    C_HYPOTHESIS    — speculation and forward claims: MUST be tested
                      (walk-forward / Monte Carlo) before influencing
                      anything; the default for anything unclear

The store is additive SQLite (WAL, PRAGMA user_version) with append-only
records: content is deduplicated by hash and URL, never overwritten. No
secrets, no API keys — public RSS text and operator-supplied transcripts
only.
"""
from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

KNOWLEDGE_SCHEMA_VERSION = 1

KIND_A = "A_MARKET_FACT"
KIND_B = "B_EDUCATIONAL"
KIND_C = "C_HYPOTHESIS"
KINDS = (KIND_A, KIND_B, KIND_C)

RELIABILITY_PRIMARY = "PRIMARY_OFFICIAL"
RELIABILITY_SECONDARY = "SECONDARY"
RELIABILITY_COMMUNITY = "COMMUNITY"
RELIABILITY = (RELIABILITY_PRIMARY, RELIABILITY_SECONDARY, RELIABILITY_COMMUNITY)

# Official primary sources for gold-macro research (master prompt §6).
OFFICIAL_DOMAINS = (
    "federalreserve.gov", "bls.gov", "bea.gov", "treasury.gov",
    "cftc.gov", "gold.org", "cmegroup.com", "fomc.gov", "newyorkfed.org",
)

_EDUCATIONAL_PATTERNS = re.compile(
    r"(?i)\b(what is|what are|how does|how do|explained|explainer|guide to|"
    r"tutorial|introduction to|basics of|understanding| primer)\b")
# NOTE: "may" is deliberately absent — it collides with the month May
# under case-insensitive matching; the remaining markers are sufficient.
_SPECULATIVE_PATTERNS = re.compile(
    r"(?i)\b(could|might|expects?|forecast|outlook|will likely|"
    r"potentially|analysts? (?:expect|see|predict)| poised)\b")
_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?%?")
_DATEISH_PATTERN = re.compile(
    r"(?i)\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december|q[1-4]|20\d\d)\b")


class KnowledgeError(RuntimeError):
    pass


def content_hash(*parts: str) -> str:
    """Stable sha256 over the record's identifying content."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part or "").encode("utf-8", "replace"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:32]


def reliability_for(url: str) -> str:
    """Domain-based reliability class; official sources are primary."""
    try:
        domain = (urlparse(url).hostname or "").lower()
    except ValueError:
        return RELIABILITY_SECONDARY
    if any(domain == d or domain.endswith("." + d) for d in OFFICIAL_DOMAINS):
        return RELIABILITY_PRIMARY
    if "youtube.com" in domain or "youtu.be" in domain:
        return RELIABILITY_COMMUNITY
    return RELIABILITY_SECONDARY


def classify(title: str, content: str, *, url: str = "",
             published_at: str | None = None) -> str:
    """Rule-based A/B/C classification, conservative by default.

    A requires an OFFICIAL source, a number, and a date anchor. B requires
    educational phrasing. Speculative language is always C. Everything
    unclear lands in C — the kind that must be tested before use.
    """
    text = f"{title or ''} {content or ''}"
    reliability = reliability_for(url)
    if _SPECULATIVE_PATTERNS.search(title or ""):
        return KIND_C
    if _EDUCATIONAL_PATTERNS.search(text):
        return KIND_B
    if (reliability == RELIABILITY_PRIMARY and _NUMBER_PATTERN.search(text)
            and (_DATEISH_PATTERN.search(text) or published_at)):
        return KIND_A
    if _SPECULATIVE_PATTERNS.search(content or "") and not _NUMBER_PATTERN.search(text):
        return KIND_C
    return KIND_C                     # unclear -> hypothesis (must be tested)


@dataclass(frozen=True)
class KnowledgeRecord:
    record_id: str
    kind: str
    source: str
    url: str
    title: str
    content: str
    published_at: str | None
    fetched_at: str
    content_hash: str
    reliability: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_from_item(item: Any, *, fetched_at: str | None = None,
                      kind: str | None = None) -> KnowledgeRecord:
    """Build a provenance-complete record from a macro_news.NewsItem."""
    title = str(getattr(item, "title", "") or "")
    summary = str(getattr(item, "summary", "") or "")
    url = str(getattr(item, "url", "") or "")
    source = str(getattr(item, "source", "") or urlparse(url).hostname or "unknown")
    published_at = str(getattr(item, "published_at", "") or "") or None
    digest = content_hash(source, url, title, summary)
    return KnowledgeRecord(
        record_id=f"K{digest[:12]}",
        kind=kind or classify(title, summary, url=url, published_at=published_at),
        source=source, url=url, title=title[:300], content=summary[:4000],
        published_at=published_at, fetched_at=fetched_at or _now_iso(),
        content_hash=digest, reliability=reliability_for(url))


def record_from_transcript(*, title: str, url: str, content: str,
                           source: str = "user_transcript",
                           published_at: str | None = None,
                           fetched_at: str | None = None) -> KnowledgeRecord:
    """User-owned transcript material (§7): always COMMUNITY reliability."""
    digest = content_hash(source, url or title, title, content)
    return KnowledgeRecord(
        record_id=f"K{digest[:12]}",
        kind=classify(title, content, url=url, published_at=published_at),
        source=source, url=url or "(user-supplied file)", title=title[:300],
        content=content[:8000], published_at=published_at,
        fetched_at=fetched_at or _now_iso(), content_hash=digest,
        reliability=RELIABILITY_COMMUNITY)


class KnowledgeStore:
    """Append-only, deduplicated, provenance-complete knowledge base."""

    def __init__(self, db: str = "knowledge.db"):
        self._path = db
        self._ensure_schema()

    def _connect(self):
        connection = sqlite3.connect(self._path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=15000")
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS knowledge_records(
                record_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                published_at TEXT,
                fetched_at TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                reliability TEXT NOT NULL,
                created_at REAL NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_knowledge_kind "
                       "ON knowledge_records(kind)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_knowledge_hash "
                       "ON knowledge_records(content_hash)")
            db.execute("""CREATE TABLE IF NOT EXISTS knowledge_embeddings(
                content_hash TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                created_at REAL NOT NULL)""")
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version < KNOWLEDGE_SCHEMA_VERSION:
                db.execute(f"PRAGMA user_version={KNOWLEDGE_SCHEMA_VERSION}")

    # ── writes ────────────────────────────────────────────────────────
    def ingest(self, record: KnowledgeRecord) -> bool:
        """Append one record; False when it is a duplicate (by content hash).

        Duplicates are silently skipped — ingestion is idempotent, so a
        re-run of the same feeds never inflates the store. The hash covers
        source+url+title+content, and an append-only store may legitimately
        hold two records that share a URL (e.g. a video transcript plus its
        extracted hypotheses, or an updated story — both versions stay).
        """
        if record.kind not in KINDS:
            raise KnowledgeError(f"kind must be one of {KINDS}")
        if record.reliability not in RELIABILITY:
            raise KnowledgeError(f"reliability must be one of {RELIABILITY}")
        with self._connect() as db:
            seen = db.execute(
                "SELECT 1 FROM knowledge_records WHERE content_hash=?",
                (record.content_hash,)).fetchone()
            if seen:
                return False
            db.execute(
                "INSERT INTO knowledge_records(record_id, kind, source, url, "
                "title, content, published_at, fetched_at, content_hash, "
                "reliability, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (record.record_id, record.kind, record.source, record.url,
                 record.title, record.content, record.published_at,
                 record.fetched_at, record.content_hash, record.reliability,
                 time.time()))
        return True

    def ingest_items(self, items: list[Any]) -> dict:
        """Ingest macro_news.NewsItem objects; returns counters."""
        counters = {"ingested": 0, "duplicates": 0, "by_kind":
                    {kind: 0 for kind in KINDS}}
        for item in items:
            record = record_from_item(item)
            if self.ingest(record):
                counters["ingested"] += 1
                counters["by_kind"][record.kind] += 1
            else:
                counters["duplicates"] += 1
        return counters

    # ── reads ─────────────────────────────────────────────────────────
    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> KnowledgeRecord:
        return KnowledgeRecord(
            record_id=row["record_id"], kind=row["kind"], source=row["source"],
            url=row["url"], title=row["title"], content=row["content"],
            published_at=row["published_at"], fetched_at=row["fetched_at"],
            content_hash=row["content_hash"], reliability=row["reliability"])

    def search(self, *, kind: str | None = None, source: str | None = None,
               reliability: str | None = None, limit: int = 100) \
            -> list[KnowledgeRecord]:
        clauses, params = ["1=1"], []
        if kind:
            clauses.append("kind=?")
            params.append(kind)
        if source:
            clauses.append("source=?")
            params.append(source)
        if reliability:
            clauses.append("reliability=?")
            params.append(reliability)
        params.append(int(limit))
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM knowledge_records WHERE " + " AND ".join(clauses)
                + " ORDER BY created_at DESC LIMIT ?", params).fetchall()
            return [self._row_to_record(row) for row in rows]

    def get(self, record_id: str) -> KnowledgeRecord | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM knowledge_records WHERE record_id=?",
                             (record_id,)).fetchone()
            return self._row_to_record(row) if row else None

    def stats(self) -> dict:
        with self._connect() as db:
            def count(where: str = "1=1", *params) -> int:
                return int(db.execute(
                    f"SELECT COUNT(*) FROM knowledge_records WHERE {where}",
                    params).fetchone()[0])
            by_kind = {kind: count("kind=?", kind) for kind in KINDS}
            by_reliability = {level: count("reliability=?", level)
                              for level in RELIABILITY}
            sources = db.execute(
                "SELECT source, COUNT(*) AS n FROM knowledge_records "
                "GROUP BY source ORDER BY n DESC").fetchall()
            return {"total": count(), "by_kind": by_kind,
                    "by_reliability": by_reliability,
                    "sources": {row["source"]: row["n"] for row in sources}}


def citations(records: list[KnowledgeRecord]) -> list[dict]:
    """Provenance block for reports: every fact traces to its source."""
    return [{"record_id": r.record_id, "kind": r.kind, "source": r.source,
             "url": r.url, "published_at": r.published_at,
             "fetched_at": r.fetched_at, "content_hash": r.content_hash,
             "reliability": r.reliability} for r in records]


def keyword_search(store: KnowledgeStore, terms: str, *, limit: int = 20) \
        -> list[KnowledgeRecord]:
    """No-Ollama fallback retrieval: case-insensitive term overlap ranking."""
    words = [w for w in re.findall(r"[a-zA-Z0-9%$]{3,}", terms.lower())]
    if not words:
        return []
    scored = []
    for record in store.search(limit=2000):
        text = f"{record.title} {record.content}".lower()
        score = sum(1 for w in words if w in text)
        if score:
            scored.append((score, record))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [record for _, record in scored[:int(limit)]]


def main() -> int:
    """Operator CLI: python knowledge_store.py {ingest-macro|stats|search}."""
    import argparse
    import json as _json

    parser = argparse.ArgumentParser(description="Knowledge store operations")
    parser.add_argument("command", choices=["ingest-macro", "stats", "search"])
    parser.add_argument("query", nargs="?", default=None)
    parser.add_argument("--db", default="knowledge.db")
    parser.add_argument("--kind", choices=KINDS, default=None)
    parser.add_argument("--lookback-hours", type=int, default=168)
    args = parser.parse_args()
    store = KnowledgeStore(args.db)

    if args.command == "ingest-macro":
        from macro_news import fetch_macro_news      # deferred: network only on demand
        items = fetch_macro_news(lookback_hours=args.lookback_hours)
        counters = store.ingest_items(items)
        print(_json.dumps(counters, ensure_ascii=False, indent=2))
    elif args.command == "stats":
        print(_json.dumps(store.stats(), ensure_ascii=False, indent=2))
    else:
        if not args.query:
            parser.error("search requires a query")
        records = store.search(kind=args.kind) if args.kind else None
        hits = keyword_search(store, args.query) if records is None else \
            [r for r in records if args.query.lower()
             in f"{r.title} {r.content}".lower()]
        print(_json.dumps(citations(hits), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
