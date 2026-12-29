"""Source-backed macro news ingestion and local-LLM analysis for XAUUSD.

Only public RSS metadata is ingested. Articles are never treated as verified
facts beyond their publisher-provided title, description, timestamp and URL.
The summarizer must cite the supplied item IDs and cannot create calendar events.
"""
from __future__ import annotations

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


def _text(parent: ET.Element, names: tuple[str, ...]) -> str:
    for name in names:
        node = parent.find(name)
        if node is not None and node.text:
            return " ".join(node.text.split())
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


def analyze_macro_news(items: list[NewsItem], router) -> dict:
    """Use the supplied local ModelRouter and require evidence-linked JSON."""
    evidence = [asdict(item) for item in items]
    system = (
        "You are the macroeconomic research analyst for an XAUUSD desk. "
        "Analyze ONLY the supplied publisher headlines and descriptions. "
        "Do not invent events, figures, market prices, causes, or facts. "
        "Distinguish confirmed source statements from possible market impact. "
        "For gold, assess USD, real/nominal yields, Fed policy, inflation, "
        "employment, central-bank demand and geopolitical risk only when the "
        "provided evidence supports it. If evidence is insufficient, say so. "
        "Return ONLY JSON with keys: rating (BULLISH, BEARISH, NEUTRAL, MIXED), "
        "decision (concise Arabic or English summary), confidence (integer 0-100), "
        "drivers (array of concise strings), risks (array of concise strings), "
        "source_ids (array of supplied item_id values), uncertainty (string)."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(
            {"instrument": "XAUUSD", "evidence": evidence},
            ensure_ascii=False)},
    ]
    outcome = router.complete("deep", messages)
    if outcome is None:
        raise MacroNewsError("Local Ollama model did not return a response")
    provider, raw = outcome
    if provider != "ollama":
        raise MacroNewsError("Macro analysis must be completed by local Ollama")
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^\`\`\`(?:json)?\s*|\s*\`\`\`$", "", text,
                      flags=re.IGNORECASE)
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise MacroNewsError("Local macro response was not valid JSON") from exc

    rating = str(payload.get("rating", "")).upper()
    if rating not in {"BULLISH", "BEARISH", "NEUTRAL", "MIXED"}:
        raise MacroNewsError("Local macro response contains an invalid rating")
    try:
        confidence = int(payload.get("confidence", 0))
    except (TypeError, ValueError) as exc:
        raise MacroNewsError("Local macro confidence is invalid") from exc
    if not 0 <= confidence <= 100:
        raise MacroNewsError("Local macro confidence is outside 0-100")
    valid_ids = {item.item_id for item in items}
    source_ids = payload.get("source_ids", [])
    if not isinstance(source_ids, list) or any(x not in valid_ids for x in source_ids):
        raise MacroNewsError("Local macro response cited unknown source IDs")
    if items and not source_ids:
        raise MacroNewsError("Local macro response did not cite its evidence")
    for key in ("drivers", "risks"):
        if not isinstance(payload.get(key, []), list):
            raise MacroNewsError(f"Local macro field {key} must be an array")
    return {
        "available": True,
        "provider": provider,
        "rating": rating,
        "decision": str(payload.get("decision", ""))[:2500],
        "confidence": confidence,
        "drivers": [str(x)[:300] for x in payload.get("drivers", [])[:8]],
        "risks": [str(x)[:300] for x in payload.get("risks", [])[:8]],
        "source_ids": source_ids,
        "uncertainty": str(payload.get("uncertainty", ""))[:1000],
        "sources": evidence,
        "source_count": len(items),
        "generated_at": datetime.now(UTC).isoformat(),
    }
