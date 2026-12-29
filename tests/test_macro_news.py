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
        "N001", "BLS", "Core CPI above market expectations", "Core CPI rose above consensus estimates and the US dollar strengthened after the release.",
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
    assert result["evidence_sufficient"] is True
    assert result["confidence"] <= 60


def test_analyze_macro_news_rejects_unknown_sources_and_remote_models():
    item = NewsItem(
        "N001", "BLS", "Core CPI above market expectations", "Core CPI rose above consensus estimates and the US dollar strengthened after the release.",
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
    # A fresh old-version directional cache must not survive the rule change.
    (tmp_path / "macro_2026-12-29_ollama_v3.json").write_text(
        json.dumps({
            "available": True,
            "rating": "BULLISH",
            "confidence": 85,
            "generated_at": datetime.now(UTC).isoformat(),
        }),
        encoding="utf-8",
    )
    result = main.macro_view("2026-12-29")
    assert result["available"] is True
    assert result["provider"] == "official_rss"
    assert result["rating"] == "INSUFFICIENT_DATA"
    assert result["confidence"] == 0
    assert result["source_count"] == 0
    assert result["evidence_sufficient"] is False
    assert (tmp_path / "macro_2026-12-29_ollama_v4.json").exists()
    assert "No fresh official" in result["decision"]


def test_analysis_rejects_gdp_and_nominal_spending_as_gold_direction():
    items = [
        NewsItem(
            "N001", "BEA", "Personal Income and Outlays, November 2026",
            "Personal income rose 0.3%; personal consumption expenditures rose 0.4%.",
            "https://www.bea.gov/news/example-pce",
            datetime.now(UTC).isoformat(),
        ),
        NewsItem(
            "N002", "BEA", "GDP third estimate: 4.3% annualized",
            "Real GDP increased at a 4.3% annual rate in the third quarter.",
            "https://www.bea.gov/news/example-gdp",
            datetime.now(UTC).isoformat(),
        ),
        NewsItem(
            "N003", "Federal Reserve", "Agencies release asset-size thresholds",
            "Annual asset-size thresholds under CRA regulations.",
            "https://www.federalreserve.gov/example-cra",
            datetime.now(UTC).isoformat(),
        ),
    ]

    class MustNotCallModel:
        def complete(self, *args, **kwargs):
            raise AssertionError("Model must not create a directional view without a catalyst")

    result = analyze_macro_news(items, MustNotCallModel())
    assert result["available"] is True
    assert result["rating"] == "INSUFFICIENT_DATA"
    assert result["confidence"] == 0
    assert result["evidence_sufficient"] is False
    assert result["relevant_source_ids"] == ["N001", "N002"]
    assert result["excluded_source_ids"] == ["N003"]


def test_fetch_macro_news_cleans_html_from_publisher_description():
    from email.utils import format_datetime

    now = datetime.now(UTC)
    payload = _rss(
        "CPI above expectations",
        "https://www.bls.gov/example",
        format_datetime(now),
        "&lt;p&gt;Core CPI &lt;b&gt;rose&lt;/b&gt; above consensus.&lt;/p&gt;",
    )
    items = fetch_macro_news(
        now=now,
        feeds=[("BLS", "https://bls.example/rss")],
        get=lambda *a, **k: FakeResponse(payload),
    )
    assert len(items) == 1
    assert "<p>" not in items[0].summary
    assert "<b>" not in items[0].summary
    assert items[0].summary == "Core CPI rose above consensus."


@pytest.mark.parametrize("architecture", ["A", "B", "C"])
def test_all_committee_architectures_skip_macro_without_sufficient_evidence(architecture):
    from committee import select_schools

    schools = select_schools(
        architecture,
        {
            "available": True,
            "rating": "INSUFFICIENT_DATA",
            "evidence_sufficient": False,
        },
        research={},
    )
    assert "macro" not in schools


@pytest.mark.parametrize("architecture", ["A", "B", "C"])
def test_all_committee_architectures_keep_macro_when_evidence_is_sufficient(architecture):
    from committee import select_schools

    schools = select_schools(
        architecture,
        {
            "available": True,
            "rating": "MIXED",
            "evidence_sufficient": True,
        },
        research={},
    )
    assert "macro" in schools
