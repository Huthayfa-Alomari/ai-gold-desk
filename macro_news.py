"""Source-backed macro news ingestion and local-LLM analysis for XAUUSD.

Only public RSS metadata is ingested. Articles are never treated as verified
facts beyond their publisher-provided title, description, timestamp and URL.
The summarizer must cite the supplied item IDs and cannot create calendar events.
"""
from __future__ import annotations

import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Iterable

import requests

logger = logging.getLogger(__name__)
UTC = timezone.utc
DEFAULT_LOOKBACK_HOURS = 24 * 7
DEFAULT_TIMEOUT_SECONDS = 8
MAX_DESCRIPTION_CHARS = 900

# Official primary-source feeds. News-release feeds are paired with BLS
# latest-number feeds because scheduled releases are weekly or monthly. A
# 48-hour window would often contain no observations. Each publication date
# remains attached to its evidence for age-aware interpretation.
DEFAULT_FEEDS = (
    ("Federal Reserve - All Press Releases",
     "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("Federal Reserve - Monetary Policy",
     "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("BLS - CPI News Releases",
     "https://www.bls.gov/feed/cpi.rss"),
    ("BLS - CPI Latest Numbers",
     "https://www.bls.gov/feed/cpi_latest.rss"),
    ("BLS - Employment Situation",
     "https://www.bls.gov/feed/empsit.rss"),
    ("BLS - Employment Latest Numbers",
     "https://www.bls.gov/feed/ces_latest.rss"),
    ("BLS - Labor Force Latest Numbers",
     "https://www.bls.gov/feed/cps_latest.rss"),
    ("BLS - PPI News Releases",
     "https://www.bls.gov/feed/ppi.rss"),
    ("BLS - PPI Latest Numbers",
     "https://www.bls.gov/feed/ppi_latest.rss"),
    ("BLS - Principal Economic Indicators",
     "https://www.bls.gov/feed/bls_latest.rss"),
    ("Bureau of Economic Analysis",
     "https://apps.bea.gov/rss/rss.xml"),
)


class MacroNewsError(RuntimeError):
    """No trustworthy source response or no usable macro-analysis result."""


@dataclass(frozen=True)
class NewsItem:
    item_id: str
    source: str
    title: str
    summary: str
    url: str
    published_at: str


def _clean_publisher_text(value: str) -> str:
    """Convert publisher HTML/XML text into bounded plain text."""
    text = html.unescape(value or "")
    text = re.sub(r"(?is)<(script|style)\b.*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return " ".join(text.split())


def _text(parent: ET.Element, names: tuple[str, ...]) -> str:
    for name in names:
        node = parent.find(name)
        if node is not None and node.text:
            return _clean_publisher_text(node.text)
    return ""


def _published(value: str) -> datetime:
    if not value:
        raise ValueError("missing publication timestamp")
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("publication timestamp has no timezone")
    return parsed.astimezone(UTC)


def _entries(root: ET.Element) -> list[ET.Element]:
    rss = root.findall(".//item")
    if rss:
        return rss
    atom_ns = "{http://www.w3.org/2005/Atom}"
    return root.findall(f".//{atom_ns}entry")


def _entry_link(entry: ET.Element) -> str:
    link = _text(entry, ("link",))
    if link:
        return link
    atom_link = entry.find("{http://www.w3.org/2005/Atom}link")
    return atom_link.attrib.get("href", "") if atom_link is not None else ""


def fetch_macro_news(
    now: datetime | None = None,
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
    max_items: int = 30,
    feeds: Iterable[tuple[str, str]] = DEFAULT_FEEDS,
    get: Callable | None = None,
) -> list[NewsItem]:
    """Fetch and normalize fresh RSS/Atom headlines; partial source failure is tolerated.

    A run fails only when every configured feed is unreachable or malformed.
    Items without timezone-aware publication dates or canonical HTTP(S) links
    are discarded. Duplicate links are collapsed.
    """
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(UTC)
    cutoff = now - timedelta(hours=lookback_hours)
    getter = get or requests.get
    successful_feeds = 0
    found: dict[str, NewsItem] = {}

    for source, url in feeds:
        try:
            response = getter(
                url, timeout=DEFAULT_TIMEOUT_SECONDS,
                headers={"User-Agent": "AIGoldDesk/1.0 (macro research; RSS reader)"},
            )
            response.raise_for_status()
            root = ET.fromstring(response.content)
            successful_feeds += 1
        except Exception as exc:
            logger.warning("Macro RSS source unavailable (%s): %s",
                           source, type(exc).__name__)
            continue

        for entry in _entries(root):
            title = _text(entry, ("title",))
            summary = _text(entry, ("description", "summary",
                                    "{http://www.w3.org/2005/Atom}summary"))
            link = _entry_link(entry)
            raw_date = _text(entry, ("pubDate", "published", "updated",
                                     "{http://www.w3.org/2005/Atom}published",
                                     "{http://www.w3.org/2005/Atom}updated"))
            try:
                published = _published(raw_date)
            except (TypeError, ValueError, OverflowError):
                continue
            if not title or not link.startswith(("https://", "http://")):
                continue
            if published < cutoff or published > now + timedelta(minutes=5):
                continue
            key = link.strip()
            found.setdefault(key, NewsItem(
                item_id=f"N{len(found) + 1:03d}",
                source=source,
                title=title[:300],
                summary=summary[:MAX_DESCRIPTION_CHARS],
                url=key,
                published_at=published.isoformat(),
            ))

    if successful_feeds == 0:
        raise MacroNewsError("All configured macro RSS sources failed")
    items = sorted(found.values(), key=lambda item: item.published_at, reverse=True)
    # Re-number after sorting so IDs are deterministic in the model prompt.
    return [
        NewsItem(f"N{i:03d}", item.source, item.title, item.summary,
                 item.url, item.published_at)
        for i, item in enumerate(items[:max_items], 1)
    ]


def _classify_news_item(item: NewsItem) -> dict:
    """Assign conservative, deterministic relevance labels before LLM analysis."""
    text = f"{item.source} {item.title} {item.summary}".lower()
    if re.search(r"\b(asset[- ]size thresholds?|community reinvestment act|cra regulations|regulatory thresholds?)\b", text):
        return {"category": "regulatory_non_market", "relevance": "low"}
    if re.search(r"\b(consumer price index|cpi|producer price index|ppi|pce price index|price deflator|inflation)\b", text):
        return {"category": "inflation_prices", "relevance": "high"}
    if re.search(r"\b(gdp|gross domestic product)\b", text):
        return {"category": "gdp_growth", "relevance": "medium"}
    if re.search(r"\b(employment situation|payrolls?|unemployment|jobless|labor force|labour force|average hourly earnings|wages)\b", text):
        return {"category": "labor_market", "relevance": "high"}
    if re.search(r"\b(fomc|federal funds rate|policy rate|monetary policy|interest rate decision|rate hike|rate cut|tightening|easing)\b", text):
        return {"category": "monetary_policy", "relevance": "high"}
    if re.search(r"\b(treasury yields?|real yields?|dxy|us dollar|usd index|dollar strengthened|dollar weakened)\b", text):
        return {"category": "market_conditions", "relevance": "high"}
    if re.search(r"\b(personal income and outlays|personal consumption expenditures|\bpce\b|consumer spending|personal saving)\b", text):
        return {"category": "consumption_activity", "relevance": "medium"}
    if re.search(r"\b(central bank gold purchases?|gold reserves?|official gold demand)\b", text):
        return {"category": "central_bank_gold_demand", "relevance": "high"}
    return {"category": "non_macro_or_unclassified", "relevance": "low"}


def _has_directional_catalyst(evidence: list[dict]) -> bool:
    """Require an explicit surprise versus expectations or an observed market move."""
    expectation_patterns = (
        r"\b(?:above|below|higher|lower|stronger|weaker)\s+(?:market\s+)?(?:expectations?|consensus|forecasts?|estimates?)\b",
        r"\b(?:beat|beats|beating|missed|misses|miss)\s+(?:the\s+)?(?:market\s+)?(?:expectations?|consensus|forecasts?|estimates?)\b",
        r"\b(?:more|less)\s+than\s+(?:expected|forecast)\b",
        r"\b(?:unexpectedly|surprise|surprised)\b",
    )
    market_move = re.compile(
        r"\b(?:dollar|usd|dxy|treasury yields?|real yields?)\b.{0,60}\b(?:rose|fell|increased|decreased|surged|dropped|strengthened|weakened|climbed|declined)\b|"
        r"\b(?:rose|fell|increased|decreased|surged|dropped|strengthened|weakened|climbed|declined)\b.{0,60}\b(?:dollar|usd|dxy|treasury yields?|real yields?)\b"
    )
    for item in evidence:
        text = f"{item.get('title', '')} {item.get('summary', '')}".lower()
        if any(re.search(pattern, text) for pattern in expectation_patterns):
            return True
        if market_move.search(text):
            return True
    return False


def _insufficient_result(evidence: list[dict], relevant: list[dict], reason: str) -> dict:
    relevant_ids = [item["item_id"] for item in relevant]
    relevant_set = set(relevant_ids)
    return {
        "available": True,
        "provider": "official_rss_filter",
        "rating": "INSUFFICIENT_DATA",
        "decision": reason[:2500],
        "confidence": 0,
        "confidence_method": "not_assessed_insufficient_evidence",
        "drivers": [f"{item['category']}: {item['title']}"[:300] for item in relevant[:8]],
        "risks": [reason[:300]],
        "source_ids": relevant_ids,
        "uncertainty": reason[:1000],
        "sources": evidence,
        "source_count": len(evidence),
        "relevant_source_count": len(relevant),
        "relevant_source_ids": relevant_ids,
        "excluded_source_ids": [item["item_id"] for item in evidence if item["item_id"] not in relevant_set],
        "evidence_sufficient": False,
        "generated_at": datetime.now(UTC).isoformat(),
    }


def analyze_macro_news(items: list[NewsItem], router) -> dict:
    """Analyze only relevant evidence; require a directional catalyst for a bias."""
    evidence = [{**asdict(item), **_classify_news_item(item)} for item in items]
    relevant = [item for item in evidence if item["relevance"] != "low"]

    if not relevant:
        return _insufficient_result(
            evidence, relevant,
            "No fresh, macro-relevant evidence was found in the configured source window.",
        )
    if not _has_directional_catalyst(relevant):
        return _insufficient_result(
            evidence, relevant,
            "Macro releases are available, but none establishes a surprise versus expectations or an observed USD/yield move. GDP growth and nominal income/consumption spending alone do not establish a gold direction.",
        )

    system = (
        "You are the macroeconomic research analyst for an XAUUSD desk. "
        "Analyze ONLY supplied publisher headlines and descriptions. "
        "Do not invent events, figures, market prices, expectations, causes, or facts. "
        "Distinguish confirmed source statements from possible market impact. "
        "A GDP growth figure, personal income increase, or nominal PCE spending "
        "increase is NOT by itself an inflation reading or a bullish/bearish gold signal. "
        "Treat PCE as inflation only when the PCE price index or a price deflator is "
        "explicitly stated. Do not call a GDP revision a market surprise unless the "
        "source explicitly compares it with consensus or expectations. "
        "For gold, explain the transmission channel through USD, nominal/real yields, "
        "Fed policy or inflation only when the supplied evidence supports it. "
        "If evidence is insufficient or conflicting, use INSUFFICIENT_DATA or MIXED. "
        "Return ONLY JSON with keys: rating (BULLISH, BEARISH, NEUTRAL, MIXED, "
        "INSUFFICIENT_DATA), decision (concise Arabic or English summary), "
        "confidence (integer 0-100), drivers (array of concise strings), "
        "risks (array of concise strings), source_ids (array of supplied item_id "
        "values), uncertainty (string)."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(
            {"instrument": "XAUUSD", "evidence": relevant},
            ensure_ascii=False)},
    ]
    outcome = router.complete("deep", messages)
    if outcome is None:
        raise MacroNewsError("Local Ollama model did not return a response")
    provider, raw = outcome
    if provider != "ollama":
        raise MacroNewsError("Macro analysis must be completed by local Ollama")
    response_text = raw.strip()
    if response_text.startswith(chr(96) * 3):
        response_text = response_text.strip(chr(96)).strip()
        if response_text.lower().startswith("json"):
            response_text = response_text[4:].strip()
    try:
        payload = json.loads(response_text)
    except (TypeError, ValueError) as exc:
        raise MacroNewsError("Local macro response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise MacroNewsError("Local macro response must be a JSON object")

    rating = str(payload.get("rating", "")).upper()
    valid_ratings = {"BULLISH", "BEARISH", "NEUTRAL", "MIXED", "INSUFFICIENT_DATA"}
    if rating not in valid_ratings:
        raise MacroNewsError("Local macro response contains an invalid rating")
    try:
        confidence = int(payload.get("confidence", 0))
    except (TypeError, ValueError) as exc:
        raise MacroNewsError("Local macro confidence is invalid") from exc
    if not 0 <= confidence <= 100:
        raise MacroNewsError("Local macro confidence is outside 0-100")

    valid_ids = {item["item_id"] for item in relevant}
    source_ids = payload.get("source_ids", [])
    if not isinstance(source_ids, list) or any(not isinstance(value, str) or value not in valid_ids for value in source_ids):
        raise MacroNewsError("Local macro response cited unknown source IDs")
    if not source_ids:
        raise MacroNewsError("Local macro response did not cite its evidence")
    for key in ("drivers", "risks"):
        if not isinstance(payload.get(key, []), list):
            raise MacroNewsError(f"Local macro field {key} must be an array")

    # RSS text alone is not a statistically calibrated probability.
    confidence = 0 if rating == "INSUFFICIENT_DATA" else min(confidence, 60)
    return {
        "available": True,
        "provider": provider,
        "rating": rating,
        "decision": str(payload.get("decision", ""))[:2500],
        "confidence": confidence,
        "confidence_method": "model_score_capped_at_60_not_a_calibrated_probability",
        "drivers": [str(x)[:300] for x in payload.get("drivers", [])[:8]],
        "risks": [str(x)[:300] for x in payload.get("risks", [])[:8]],
        "source_ids": source_ids,
        "uncertainty": str(payload.get("uncertainty", ""))[:1000],
        "sources": evidence,
        "source_count": len(items),
        "relevant_source_count": len(relevant),
        "relevant_source_ids": sorted(valid_ids),
        "excluded_source_ids": [item["item_id"] for item in evidence if item["item_id"] not in valid_ids],
        "evidence_sufficient": rating != "INSUFFICIENT_DATA",
        "generated_at": datetime.now(UTC).isoformat(),
    }
