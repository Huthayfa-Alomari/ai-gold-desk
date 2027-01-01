"""§6 RAG: local-Ollama embeddings, caching, citations, fail-closed."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from knowledge_store import (KIND_A, KIND_B, KIND_C, KnowledgeStore,
                             record_from_item)
from rag import DEFAULT_EMBEDDING_MODEL, RAGIndex, RAGUnavailable, _ollama_root


@pytest.fixture()
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge.db"))


def item(title, summary, url, source="fed", published="2026-06-01T00:00:00+00:00"):
    return SimpleNamespace(title=title, summary=summary, url=url,
                           published_at=published, source=source)


def seeded_store(store):
    store.ingest_items([
        item("CPI rose 3.1% in May 2026", "gold inflation consumer prices",
             "https://www.bls.gov/cpi"),
        item("Treasury yields fall after auction", "yields treasury bonds gold",
             "https://home.treasury.gov/auction"),
    ])
    return store


class FakeResponse:
    def __init__(self, body):
        self._body = body
        self.status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


class FakeSession:
    """Deterministic embeddings: topic words map to fixed axes."""

    def __init__(self):
        self.posts = []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs.get("json")))
        prompt = (kwargs.get("json") or {}).get("prompt", "")
        if "yields" in prompt:
            vector = [0.0, 1.0]
        else:                                  # gold-flavoured default
            vector = [1.0, 0.0]
        return FakeResponse({"embedding": vector})


def index_for(store, session=None):
    return RAGIndex(store, session=session or FakeSession(),
                    base_url="http://localhost:11434")


def test_retrieval_ranks_relevant_record_first(store):
    rag = index_for(seeded_store(store))
    hits = rag.retrieve("what happened to gold inflation cpi", k=2)
    assert hits[0].record.title.startswith("CPI rose")
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].record.title.startswith("Treasury yields")


def test_embeddings_cached_by_content_hash(store):
    session = FakeSession()
    rag = RAGIndex(seeded_store(store), session=session)
    rag.retrieve("gold question", k=2)          # 2 docs + 1 query = 3 posts
    first_calls = len(session.posts)
    rag.retrieve("gold question", k=2)          # everything cached
    assert len(session.posts) == first_calls
    assert first_calls == 3


def test_cached_vectors_survive_a_new_index_instance(store):
    path = seeded_store(store)._path
    session = FakeSession()
    RAGIndex(store, session=session).retrieve("gold question", k=2)
    assert len(session.posts) == 3
    reopened = KnowledgeStore(path)
    fresh_session = FakeSession()
    RAGIndex(reopened, session=fresh_session).retrieve("gold question", k=2)
    assert len(fresh_session.posts) == 0        # all vectors came from the cache


def test_kind_filter_restricts_retrieval(store):
    store.ingest_items([
        item("CPI rose 3.1% in May 2026", "gold inflation numbers",
             "https://www.bls.gov/cpi"),                       # -> A
        item("Gold could surge if the Fed pivots", "gold rally hopes",
             "https://www.youtube.com/watch?v=abc", source="yt"),  # -> C
    ])
    rag = index_for(store)
    only_hypotheses = rag.retrieve("gold rally", k=5, kinds=(KIND_C,))
    assert only_hypotheses and all(h.record.kind == KIND_C for h in only_hypotheses)


def test_retrieve_with_citations_builds_traceable_context(store):
    rag = index_for(seeded_store(store))
    bundle = rag.retrieve_with_citations("gold inflation", k=2)
    assert bundle["retrieval"] == "ollama_embeddings"
    assert len(bundle["citations"]) == 2
    assert bundle["citations"][0]["url"].startswith("https://")
    assert "[1] (A_MARKET_FACT, PRIMARY_OFFICIAL)" in bundle["answer_context"]
    assert "source: https://www.bls.gov/cpi" in bundle["answer_context"]
    assert "must cite" in bundle["note"]


def test_unavailable_ollama_fails_closed(store):
    class DeadSession:
        def post(self, url, **kwargs):
            raise ConnectionError("refused")

    rag = RAGIndex(seeded_store(store), session=DeadSession())
    with pytest.raises(RAGUnavailable, match="unavailable"):
        rag.retrieve("gold", k=1)


def test_empty_store_retrieves_nothing_without_embedding(store):
    rag = index_for(store)
    assert rag.retrieve("anything", k=3) == []


def test_index_embeds_every_record_once(store):
    session = FakeSession()
    rag = RAGIndex(seeded_store(store), session=session)
    result = rag.index()
    assert result == {"records": 2, "embedded_calls": 2}
    assert len(session.posts) == 2


def test_default_model_and_root_normalisation():
    assert DEFAULT_EMBEDDING_MODEL == "nomic-embed-text"
    assert _ollama_root("http://localhost:11434/v1") == "http://localhost:11434"
    assert _ollama_root("http://ollama:11434") == "http://ollama:11434"
