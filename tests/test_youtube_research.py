"""§7 YouTube research: permitted metadata, user-owned transcripts,
rule-based extraction of TESTABLE hypotheses only."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from knowledge_store import KIND_C, KnowledgeStore
from youtube_research import (YouTubeResearchError, extract_hypotheses,
                              extract_video_id, fetch_metadata,
                              ingest_transcripts, load_transcript)

VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


class Ok:
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {"title": "Gold Macro Outlook", "author_name": "Research Channel"}


# ── metadata: oEmbed only ─────────────────────────────────────────

def test_extract_video_id_accepts_common_url_shapes():
    assert extract_video_id(VIDEO_URL) == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") \
        == "dQw4w9WgXcQ"


def test_extract_video_id_rejects_non_youtube():
    with pytest.raises(YouTubeResearchError, match="not a YouTube"):
        extract_video_id("https://example.com/video/123")


def test_fetch_metadata_uses_public_oembed_only():
    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured["params"] = kwargs.get("params")
        return Ok()

    meta = fetch_metadata(VIDEO_URL, get=fake_get)
    assert meta.video_id == "dQw4w9WgXcQ"
    assert meta.title == "Gold Macro Outlook"
    assert meta.channel == "Research Channel"
    assert captured["url"] == "https://www.youtube.com/oembed"
    assert "dQw4w9WgXcQ" in captured["params"]["url"]


def test_fetch_metadata_fails_closed_on_missing_fields():
    class Bad(Ok):
        def json(self):
            return {"title": "", "author_name": "x"}

    with pytest.raises(YouTubeResearchError, match="missing title"):
        fetch_metadata(VIDEO_URL, get=lambda *a, **k: Bad())


def test_fetch_metadata_network_error_is_wrapped():
    def dead(*args, **kwargs):
        raise ConnectionError("refused")

    with pytest.raises(YouTubeResearchError, match="unavailable"):
        fetch_metadata(VIDEO_URL, get=dead)


# ── transcripts: user-owned files only ────────────────────────────

SRT = """1
00:00:01,000 --> 00:00:04,000
If the Fed cuts rates in September,

2
00:00:04,000 --> 00:00:08,000
gold could rise to $2,700 per ounce
as yields fall.
"""


def test_load_transcript_strips_srt_timing(tmp_path):
    path = tmp_path / "gold_video.srt"
    path.write_text(SRT, encoding="utf-8")
    title, content = load_transcript(path)
    assert title == "gold_video"
    assert "-->" not in content
    assert "If the Fed cuts rates in September" in content
    assert "$2,700 per ounce" in content


def test_load_transcript_rejects_unsupported_formats(tmp_path):
    path = tmp_path / "video.pdf"
    path.write_text("nope", encoding="utf-8")
    with pytest.raises(YouTubeResearchError, match="unsupported transcript"):
        load_transcript(path)


# ── hypothesis extraction: testable claims only ───────────────────────

def test_full_claim_with_direction_magnitude_condition_is_extracted():
    text = ("If the Fed cuts rates in September, gold could rise to "
            "$2,700 per ounce as yields fall.")
    claims = extract_hypotheses(text)
    assert claims and "2,700" in claims[0]


@pytest.mark.parametrize("weak", [
    "Gold will be interesting this year.",                    # no direction/magnitude
    "Gold could rise significantly if the Fed pivots.",       # no magnitude
    "Gold could rise to $2,700.",                             # no condition
    "Short text.",                                            # below length gate
])
def test_untestable_statements_are_rejected(weak):
    assert extract_hypotheses(weak) == []


def test_extraction_is_capped(tmp_path):
    claim = ("If the Fed cuts rates in September, gold could rise to "
             "$2,700 per ounce as yields fall. ") * 30
    assert len(extract_hypotheses(claim, max_hypotheses=5)) == 5


# ── ingestion into the knowledge store ────────────────────────────────

@pytest.fixture()
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge.db"))


@pytest.fixture()
def transcripts(tmp_path):
    directory = tmp_path / "transcripts"
    directory.mkdir()
    body = ("If the Fed cuts rates in September, gold could rise to "
            "$2,700 per ounce as yields fall. " * 5
            + "General commentary about the market and macro environment. " * 10)
    (directory / "gold_outlook.srt").write_text(SRT_HEADER + body,
                                                encoding="utf-8")
    (directory / "tiny.txt").write_text("too short", encoding="utf-8")
    (directory / "ignored.md").write_text("not a transcript", encoding="utf-8")
    return directory


SRT_HEADER = "1\n00:00:01,000 --> 00:00:05,000\nintro line\n\n"


def test_ingest_transcripts_counters_and_records(store, transcripts):
    counters = ingest_transcripts(
        store, transcripts, url_map={"gold_outlook": VIDEO_URL})
    assert counters["files"] == 2                       # .srt + .txt (not .md)
    assert counters["skipped_empty"] == 1               # tiny.txt
    assert counters["records"] >= 2                     # base + hypotheses
    assert counters["hypotheses"] >= 1
    # All YouTube-derived records are COMMUNITY grade, hypotheses are C kind.
    records = store.search()
    assert all(r.reliability == "COMMUNITY" for r in records)
    assert any(r.kind == KIND_C and "hypothesis" in r.title for r in records)
    base = next(r for r in records if r.title == "gold_outlook")
    assert base.url == VIDEO_URL


def test_ingest_transcripts_is_idempotent(store, transcripts):
    first = ingest_transcripts(store, transcripts)
    second = ingest_transcripts(store, transcripts)
    assert first["records"] > 0
    assert second["records"] == 0
    assert second["duplicates"] == first["records"]


def test_ingest_transcripts_requires_real_directory(store, tmp_path):
    with pytest.raises(YouTubeResearchError, match="not found"):
        ingest_transcripts(store, tmp_path / "missing")
