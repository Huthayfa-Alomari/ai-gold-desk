"""RAG retrieval over the knowledge store — local Ollama embeddings only.

Retrieval-augmented research with the project's citation discipline:

- Embeddings come from the LOCAL Ollama instance (no external API, no
  keys, nothing leaves the machine). Vectors are cached in the store by
  content hash, so a record is embedded exactly once no matter how many
  times it is retrieved.
- `retrieve()` returns evidence records WITH a citations block. The
  committee-facing context is rendered from the records themselves, so an
  answer grounded in this layer always carries its sources.
- Fail-closed: when Ollama is unreachable, RAGUnavailable is raised —
  never an empty or silently degraded answer. Callers fall back to
  knowledge_store.keyword_search explicitly if they choose to.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass

import numpy as np
import requests

from knowledge_store import (KnowledgeRecord, KnowledgeStore, citations,
                             content_hash)

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_TIMEOUT_SECONDS = 30


class RAGUnavailable(RuntimeError):
    """Local Ollama embeddings are not reachable — retrieval fails closed."""


@dataclass(frozen=True)
class Retrieved:
    record: KnowledgeRecord
    score: float


def _ollama_root(base_url: str) -> str:
    """Accept either the native root or the OpenAI-compatible /v1 base."""
    root = (base_url or "http://localhost:11434").rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


class RAGIndex:
    """Embedding index over the knowledge store, cached by content hash."""

    def __init__(self, store: KnowledgeStore, *,
                 model: str = DEFAULT_EMBEDDING_MODEL,
                 base_url: str | None = None,
                 session: requests.Session | None = None):
        self.store = store
        self.model = model
        self.base_url = _ollama_root(
            base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
        self._session = session or requests.Session()
        self._vectors: dict[str, np.ndarray] = {}
        self._load_cached_vectors()

    # ── embeddings ────────────────────────────────────────────────────
    def _load_cached_vectors(self) -> None:
        with self.store._connect() as db:                     # noqa: SLF001
            try:
                rows = db.execute(
                    "SELECT content_hash, vector_json FROM knowledge_embeddings "
                    "WHERE model=?", (self.model,)).fetchall()
            except sqlite3.OperationalError:
                rows = []
        for row in rows:
            try:
                self._vectors[row["content_hash"]] = np.array(
                    json.loads(row["vector_json"]), dtype=float)
            except (TypeError, ValueError):
                continue
        if rows:
            logger.info("rag: %d cached embeddings loaded", len(rows))

    def _embed_remote(self, text: str) -> list[float]:
        """One embedding call to the local Ollama (single retry, then fail)."""
        payload = {"model": self.model, "prompt": text[:6000]}
        last_error: Exception | None = None
        for _ in range(2):
            try:
                response = self._session.post(
                    f"{self.base_url}/api/embeddings", json=payload,
                    timeout=EMBEDDING_TIMEOUT_SECONDS)
                response.raise_for_status()
                body = response.json()
                embedding = body.get("embedding")
                if isinstance(embedding, list) and embedding:
                    return [float(v) for v in embedding]
                last_error = ValueError("empty embedding in response")
            except Exception as exc:                         # noqa: BLE001
                last_error = exc
                time.sleep(0.2)
        raise RAGUnavailable(
            f"local Ollama embeddings unavailable at {self.base_url}: "
            f"{type(last_error).__name__}") from last_error

    def _embed(self, text: str) -> np.ndarray:
        digest = content_hash("embedding", self.model, text)
        if digest in self._vectors:
            return self._vectors[digest]
        vector = np.array(self._embed_remote(text), dtype=float)
        self._vectors[digest] = vector
        with self.store._connect() as db:                     # noqa: SLF001
            db.execute(
                "INSERT OR REPLACE INTO knowledge_embeddings(content_hash, "
                "model, vector_json, created_at) VALUES(?,?,?,?)",
                (digest, self.model, json.dumps(vector.tolist()), time.time()))
        return vector

    def index(self, *, limit: int | None = None) -> dict:
        """Embed every record not yet embedded (title + content)."""
        records = self.store.search(limit=limit or 5000)
        embedded = 0
        for record in records:
            self._embed(f"{record.title}\n{record.content}")
            embedded += 1
        return {"records": len(records), "embedded_calls": embedded}

    # ── retrieval ─────────────────────────────────────────────────────
    def retrieve(self, question: str, *, k: int = 5,
                 kinds: tuple[str, ...] | None = None) -> list[Retrieved]:
        """Top-k records by cosine similarity, optionally kind-filtered."""
        if not self.store.search(limit=1):
            return []
        query_vec = self._embed(question)
        scored: list[Retrieved] = []
        for record in self.store.search(limit=2000):
            if kinds and record.kind not in kinds:
                continue
            doc_vec = self._embed(f"{record.title}\n{record.content}")
            denom = float(np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
            if denom <= 0:
                continue
            score = float(np.dot(query_vec, doc_vec) / denom)
            scored.append(Retrieved(record, round(score, 4)))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:int(k)]

    def retrieve_with_citations(self, question: str, *, k: int = 5,
                                kinds: tuple[str, ...] | None = None) -> dict:
        """Committee-facing evidence bundle: rendered context + citations.

        The context is built ONLY from the retrieved records, so whatever
        an LLM answers from this bundle is traceable to the cited sources.
        """
        hits = self.retrieve(question, k=k, kinds=kinds)
        lines = []
        for i, hit in enumerate(hits, start=1):
            lines.append(
                f"[{i}] ({hit.record.kind}, {hit.record.reliability}) "
                f"{hit.record.source}: {hit.record.title}\n"
                f"{hit.record.content}\n"
                f"source: {hit.record.url} "
                f"(published {hit.record.published_at or 'n/a'}, "
                f"fetched {hit.record.fetched_at})")
        return {
            "question": question,
            "answer_context": "\n\n".join(lines),
            "citations": citations([hit.record for hit in hits]),
            "scores": [{"record_id": hit.record.record_id,
                        "score": hit.score} for hit in hits],
            "retrieval": "ollama_embeddings",
            "note": "every statement drawn from this context must cite the "
                    "bracketed source numbers above",
        }
