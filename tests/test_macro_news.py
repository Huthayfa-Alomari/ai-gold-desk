"""Tests for source-backed hybrid macro-news analysis."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from macro_news import (
    MacroNewsError,
    NewsItem,
    analyze_macro_news,
    fetch_macro_news,
)

UTC = timezone.utc


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None


def _rss(title, url, published, description=""):
    return (
        "<rss><channel><item>"
        f"<title>{title}</title><link>{url}</link>"
        f"<description>{description}</description>"
        f"<pubDate>{published}</pubDate>"
        "</item></channel></rss>"
    ).encode()


def test_fetch_macro_news_parses_fresh_rss_and_tolerates_partial_failure():
    from email.utils import format_datetime

    now = datetime.now(UTC)
    # Scheduled macro releases are not guaranteed to occur every 48 hours.
    # A five-day-old official item must remain eligible in the default window.
    payload = _rss(
        "Fed monetary policy update",
        "https://www.federalreserve.gov/example",
        format_datetime(now - timedelta(days=5)),
        "Official monetary policy release",
    )

    def get(url, **kwargs):
        if "failed" in url:
            raise OSError("offline")
        return FakeResponse(payload)

    items = fetch_macro_news(
        now=now,
        feeds=[("Fed", "https://fed.example/rss"),
               ("BLS", "https://failed.example/rss")],
        get=get,
    )
    assert len(items) == 1
    assert items[0].item_id == "N001"
    assert items[0].source == "Fed"
    assert items[0].title == "Fed monetary policy update"
    assert items[0].published_at.endswith("+00:00")


def test_fetch_macro_news_discards_stale_or_undated_items():
    from email.utils import format_datetime

    now = datetime.now(UTC)
    old = format_datetime(now - timedelta(days=8))
    xml = (
        "<rss><channel>"
        f"<item><title>Old</title><link>https://example.com/old</link><pubDate>{old}</pubDate></item>"
        "<item><title>Undated</title><link>https://example.com/no-date</link></item>"
        "</channel></rss>"
    ).encode()
    items = fetch_macro_news(
        now=now, feeds=[("Test", "https://test.example/rss")],
        get=lambda *a, **k: FakeResponse(xml),
    )
    assert items == []


def test_fetch_macro_news_fails_when_all_sources_are_unreachable():
    def fail(*args, **kwargs):
        raise OSError("offline")

    with pytest.raises(MacroNewsError):
        fetch_macro_news(
            feeds=[("Fed", "https://fed.example/rss")], get=fail)


def test_analyze_macro_news_requires_ollama_and_valid_source_citations():
    item = NewsItem(
        "N001", "Fed", "FOMC statement", "Policy rate unchanged",
        "https://www.federalreserve.gov/example",
        datetime.now(UTC).isoformat(),
    )

    class Router:
        def complete(self, tier, messages):
            assert tier == "deep"
            return "ollama", json.dumps({
                "rating": "MIXED",
                "decision": "Evidence suggests a balanced macro backdrop.",
                "confidence": 55,
                "drivers": ["Fed policy statement"],
                "risks": ["Headline evidence alone is incomplete"],
                "source_ids": ["N001"],
                "uncertainty": "No market reaction data supplied.",
            })

    result = analyze_macro_news([item], Router())
    assert result["available"] is True
    assert result["provider"] == "ollama"
    assert result["source_ids"] == ["N001"]
    assert result["source_count"] == 1


def test_analyze_macro_news_rejects_unknown_sources_and_remote_models():
    item = NewsItem(
        "N001", "Fed", "FOMC statement", "Policy rate unchanged",
        "https://www.federalreserve.gov/example",
        datetime.now(UTC).isoformat(),
    )

    class RemoteRouter:
        def complete(self, tier, messages):
            return "openai_compatible", "{}"

    with pytest.raises(MacroNewsError, match="local Ollama"):
        analyze_macro_news([item], RemoteRouter())

    class BadCitationRouter:
        def complete(self, tier, messages):
            return "ollama", json.dumps({
                "rating": "BULLISH", "decision": "Up",
                "confidence": 70, "drivers": [], "risks": [],
                "source_ids": ["NOT-A-REAL-SOURCE"], "uncertainty": "",
            })

    with pytest.raises(MacroNewsError, match="unknown source"):
        analyze_macro_news([item], BadCitationRouter())


def test_macro_view_ollama_empty_feed_does_not_invent_a_direction(monkeypatch, tmp_path):
    import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(main, "fetch_macro_news", lambda: [])
    result = main.macro_view("2026-12-29")
    assert result["available"] is True
    assert result["provider"] == "official_rss"
    assert result["rating"] == "NEUTRAL"
    assert result["confidence"] == 0
    assert result["source_count"] == 0
    assert "No fresh official" in result["decision"]
