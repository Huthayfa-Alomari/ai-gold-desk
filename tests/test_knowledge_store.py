"""§6 knowledge store: provenance, A/B/C kinds, dedup, retrieval."""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from knowledge_store import (KIND_A, KIND_B, KIND_C, KnowledgeError,
                             KnowledgeStore, citations, classify,
                             content_hash, keyword_search, record_from_item,
                             record_from_transcript, reliability_for)


@pytest.fixture()
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge.db"))


def item(title="Fed raises rates 25bp in June 2026", summary="The FOMC raised "
         "the federal funds rate by 0.25% at its June meeting.",
         url="https://www.federalreserve.gov/press/x.htm", source="fed"):
    return SimpleNamespace(title=title, summary=summary, url=url,
                           published_at="2026-06-18T00:00:00+00:00",
                           source_name=source)


# ── classification (A/B/C contract) ─────────────────────────────────

def test_official_numeric_dated_fact_is_kind_a():
    kind = classify("CPI rose 3.1% in May 2026", "Consumer prices increased 3.1%",
                    url="https://www.bls.gov/news.release/cpi.htm",
                    published_at="2026-06-10T00:00:00+00:00")
    assert kind == KIND_A


def test_educational_phrasing_is_kind_b():
    assert classify("What is quantitative tightening?",
                    "A guide to understanding QT and how it works") == KIND_B


def test_speculative_language_is_kind_c():
    assert classify("Gold could surge if the Fed pivots",
                    "Analysts expect a rally", url="https://www.bls.gov/x") == KIND_C


def test_unclear_defaults_to_hypothesis():
    assert classify("FOMC minutes released", "The minutes were published",
                    url="https://www.federalreserve.gov/x") == KIND_C


def test_numbers_without_official_source_are_not_facts():
    kind = classify("Gold at 2,700", "Spot touched 2,700 in the session",
                    url="https://someblog.example/x")
    assert kind == KIND_C


# ── reliability ───────────────────────────────────────────────────────

@pytest.mark.parametrize("url,expected", [
    ("https://www.federalreserve.gov/a", "PRIMARY_OFFICIAL"),
    ("https://www.bls.gov/feed/cpi.rss", "PRIMARY_OFFICIAL"),
    ("https://home.treasury.gov/news", "PRIMARY_OFFICIAL"),
    ("https://www.gold.org/research", "PRIMARY_OFFICIAL"),
    ("https://www.youtube.com/watch?v=abc", "COMMUNITY"),
    ("https://finance.example.com/article", "SECONDARY"),
    ("not a url", "SECONDARY"),
])
def test_reliability_by_domain(url, expected):
    assert reliability_for(url) == expected


# ── records and provenance ────────────────────────────────────────────

def test_record_from_item_carries_full_provenance():
    record = record_from_item(item())
    assert record.record_id.startswith("K")
    assert len(record.content_hash) == 32
    assert record.reliability == "PRIMARY_OFFICIAL"
    assert record.fetched_at and record.published_at
    assert record.url.startswith("https://www.federalreserve.gov")


def test_record_from_transcript_is_community_grade():
    record = record_from_transcript(title="Gold analysis video",
                                    url="https://youtu.be/abcdefghijk",
                                    content="Transcript text" * 10)
    assert record.reliability == "COMMUNITY"
    assert record.source == "user_transcript"


def test_content_hash_is_stable_and_discriminative():
    a = content_hash("x", "y")
    assert a == content_hash("x", "y") and a != content_hash("x", "z")


# ── store: ingest, dedup, search ──────────────────────────────────────

def test_ingest_deduplicates_by_hash_and_url(store):
    first = record_from_item(item())
    assert store.ingest(first) is True
    assert store.ingest(first) is False               # same content
    again = record_from_item(item(), fetched_at="2026-12-31T00:00:00+00:00")
    assert store.ingest(again) is False               # same hash despite new fetch


def test_ingest_rejects_invalid_kinds(store):
    record = record_from_item(item())
    broken = record.__class__(**{**record.__dict__, "kind": "rumour"})
    with pytest.raises(KnowledgeError, match="kind"):
        store.ingest(broken)


def test_ingest_items_counters(store):
    counters = store.ingest_items([item(), item()])
    assert counters["ingested"] == 1 and counters["duplicates"] == 1
    assert counters["by_kind"][KIND_A] + counters["by_kind"][KIND_B] \
        + counters["by_kind"][KIND_C] == 1


def test_search_filters_and_stats(store):
    store.ingest_items([
        item(title="CPI rose 3.1% in May 2026",
             url="https://www.bls.gov/a", source="bls"),
        item(title="What is quantitative tightening",
             summary="A guide to understanding QT",
             url="https://www.federalreserve.gov/b", source="fed"),
        item(title="Gold could surge if the Fed pivots",
             summary="Analysts expect a rally",
             url="https://www.youtube.com/watch?v=abc", source="yt"),
    ])
    kinds = {r.kind for r in store.search()}
    assert KIND_A in kinds and KIND_B in kinds and KIND_C in kinds
    assert all(r.kind == KIND_A for r in store.search(kind=KIND_A))
    stats = store.stats()
    assert stats["total"] == 3
    assert stats["by_reliability"]["PRIMARY_OFFICIAL"] == 2
    assert stats["by_reliability"]["COMMUNITY"] == 1
    assert stats["sources"]["bls"] == 1


def test_get_by_record_id(store):
    record = record_from_item(item())
    store.ingest(record)
    assert store.get(record.record_id).url == record.url
    assert store.get("Kmissing") is None


def test_citations_block_exposes_everything_needed_for_audit(store):
    record = record_from_item(item())
    store.ingest(record)
    block = citations(store.search())
    assert block[0]["record_id"] == record.record_id
    for key in ("url", "published_at", "fetched_at", "content_hash",
                "reliability", "kind", "source"):
        assert key in block[0]


def test_keyword_search_ranks_by_term_overlap(store):
    store.ingest_items([
        item(title="Gold prices and the dollar", summary="gold gold gold",
             url="https://www.federalreserve.gov/g", source="fed"),
        item(title="Oil inventories rise", summary="oil oil oil",
             url="https://www.bls.gov/o", source="bls"),
    ])
    hits = keyword_search(store, "gold prices today")
    assert hits and "gold" in hits[0].title.lower()


def test_schema_version_stamped(tmp_path):
    path = str(tmp_path / "k.db")
    KnowledgeStore(path)
    db = sqlite3.connect(path)
    assert int(db.execute("PRAGMA user_version").fetchone()[0]) == 1
    db.close()
    KnowledgeStore(path)                       # idempotent re-open
