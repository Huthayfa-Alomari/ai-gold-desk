"""YouTube research: permitted metadata + user-owned transcripts (§7).

A strictly permission-compliant channel from video material to TESTABLE
research hypotheses:

- METADATA ONLY from YouTube: the public oEmbed endpoint (no API key,
  no scraping) supplies title / channel / thumbnails. Video and audio are
  NEVER downloaded — that would violate YouTube's terms.
- TRANSCRIPTS the USER owns: files (txt / srt / vtt) the operator places
  in a directory, one per video. Nothing is fetched behind a paywall or
  against a creator's wishes.
- Hypothesis extraction: rule-based mining of TESTABLE claims (direction
  + level + condition language). Extracted claims enter the knowledge
  store as C_HYPOTHESIS with COMMUNITY reliability and full provenance —
  they are explicitly flagged as requiring validation (walk-forward /
  Monte Carlo) before influencing anything.

No API keys in the repo, no keys in the store, no automated downloading.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import requests

from knowledge_store import (KIND_C, KnowledgeRecord, KnowledgeStore,
                             record_from_transcript)

logger = logging.getLogger(__name__)

OEMBED_URL = "https://www.youtube.com/oembed"
OEMBED_TIMEOUT_SECONDS = 15
TRANSCRIPT_SUFFIXES = (".txt", ".srt", ".vtt")

_VIDEO_ID = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|embed/|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})")
_TIME_LINE = re.compile(r"^\d{1,2}:\d{2}:\d{2}[.,]\d{3}\s*-->")
_TIMESTAMP = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$\s*", re.M)

# Testable-claim language: a direction, a magnitude, and a condition or
# a timeframe — the ingredients of a backtestable statement.
_DIRECTION = re.compile(r"(?i)\b(rise|riseS|fall|falls|drop|drops|surge|"
                        r"plunge|rally|climb|sink|higher|lower|up to|down to|"
                        r"bullish|bearish)\b")
_MAGNITUDE = re.compile(r"(?i)(\$\s?\d[\d,.]*\s?(?:per ounce|/oz)?|"
                        r"\d[\d,.]*\s?%|xauusd\s?\d[\d,.]*|"
                        r"\d[\d,.]*\s?(?:dollars|bps|basis points))")
_CONDITION = re.compile(r"(?i)\b(if|when|unless|after|before|once|by "
                        r"(?:the end of )?(?:20\d\d|q[1-4]|next \w+)|"
                        r"following|in response to)\b")


class YouTubeResearchError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    url: str
    title: str
    channel: str
    fetched_via: str = "oembed"


def extract_video_id(url: str) -> str:
    match = _VIDEO_ID.search(url or "")
    if not match:
        raise YouTubeResearchError(f"not a YouTube video URL: {url!r}")
    return match.group(1)


def fetch_metadata(url: str, *, get=None) -> VideoMetadata:
    """Public oEmbed metadata ONLY — no key, no scraping, no media."""
    video_id = extract_video_id(url)
    getter = get or requests.get
    try:
        response = getter(OEMBED_URL,
                          params={"url": f"https://www.youtube.com/watch?v={video_id}",
                                  "format": "json"},
                          timeout=OEMBED_TIMEOUT_SECONDS,
                          headers={"User-Agent": "AIGoldDesk/1.0 (research)"})
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:                                # noqa: BLE001
        raise YouTubeResearchError(
            f"oEmbed metadata unavailable for {video_id}: "
            f"{type(exc).__name__}") from exc
    for key in ("title", "author_name"):
        if not str(payload.get(key) or "").strip():
            raise YouTubeResearchError(f"oEmbed response missing {key}")
    return VideoMetadata(video_id=video_id, url=url,
                         title=str(payload["title"])[:300],
                         channel=str(payload["author_name"])[:200])


def _clean_transcript(text: str) -> str:
    """Strip srt/vtt timing lines and artefacts into plain prose."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _TIME_LINE.match(stripped) or stripped.isdigit():
            continue                       # cue timing / sequence number
        line = re.sub(r"<[^>]+>", " ", stripped)          # vtt tags
        lines.append(line)
    cleaned = " ".join(lines)
    return _TIMESTAMP.sub(" ", cleaned)


def load_transcript(path: str | Path) -> tuple[str, str]:
    """Load one operator-supplied transcript file -> (title, content)."""
    path = Path(path)
    if path.suffix.lower() not in TRANSCRIPT_SUFFIXES:
        raise YouTubeResearchError(
            f"unsupported transcript format {path.suffix!r}; "
            f"expected {TRANSCRIPT_SUFFIXES}")
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise YouTubeResearchError(f"transcript unreadable: {exc}") from None
    return path.stem, _clean_transcript(raw)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
            if len(s.strip()) >= 20]


def extract_hypotheses(text: str, *, max_hypotheses: int = 10) -> list[str]:
    """Testable-claim mining: direction + magnitude + condition language.

    Anything without all three ingredients is NOT extracted — a claim that
    cannot be turned into a rule cannot be tested, and untestable claims
    do not enter the research pipeline.
    """
    found: list[str] = []
    for sentence in _sentences(text):
        if (_DIRECTION.search(sentence) and _MAGNITUDE.search(sentence)
                and _CONDITION.search(sentence)):
            found.append(sentence[:400])
            if len(found) >= max_hypotheses:
                break
    return found


def ingest_transcripts(store: KnowledgeStore, directory: str | Path, *,
                       url_map: dict[str, str] | None = None) -> dict:
    """Ingest every user-owned transcript file in `directory` (§7).

    `url_map` optionally maps file stem -> video URL for provenance. Each
    file becomes provenance-complete knowledge records: the full transcript
    as one record plus one C_HYPOTHESIS record per extracted testable
    claim, all flagged COMMUNITY reliability.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise YouTubeResearchError(f"transcript directory not found: {directory}")
    url_map = url_map or {}
    counters = {"files": 0, "records": 0, "hypotheses": 0,
                "duplicates": 0, "skipped_empty": 0}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in TRANSCRIPT_SUFFIXES or not path.is_file():
            continue
        title, content = load_transcript(path)
        counters["files"] += 1
        if len(content.strip()) < 50:
            counters["skipped_empty"] += 1
            continue
        url = url_map.get(path.stem, f"user_transcript://{path.name}")
        base = record_from_transcript(title=title, url=url, content=content,
                                      source="youtube_transcript_user_owned")
        if store.ingest(base):
            counters["records"] += 1
        else:
            counters["duplicates"] += 1
        for i, claim in enumerate(extract_hypotheses(content), start=1):
            record = record_from_transcript(
                title=f"{title} — hypothesis {i}",
                url=url, content=claim,
                source="youtube_transcript_user_owned")
            hypothesis = KnowledgeRecord(
                record_id=record.record_id, kind=KIND_C, source=record.source,
                url=record.url, title=record.title, content=claim,
                published_at=record.published_at, fetched_at=record.fetched_at,
                content_hash=record.content_hash,
                reliability=record.reliability)
            if store.ingest(hypothesis):
                counters["hypotheses"] += 1
                counters["records"] += 1
            else:
                counters["duplicates"] += 1
    return counters
