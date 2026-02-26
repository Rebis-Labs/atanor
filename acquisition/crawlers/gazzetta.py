"""Gazzetta Ufficiale RSS monitor.

Monitors Gazzetta Ufficiale RSS feeds for new legislation, filters for
relevant act types, and triggers re-crawls of affected statutes on
Normattiva when amendments are detected.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from xml.etree import ElementTree as ET

from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import CrawlResult, CrawlStatus, SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Gazzetta Ufficiale RSS feed URL
_GU_RSS_URL = "https://www.gazzettaufficiale.it/rss/SG"

# Act types we care about
_RELEVANT_ACT_TYPES = re.compile(
    r"(decreto\s+legislativo|legge\s+\d|d\.lgs\.|d\.p\.r\.|d\.l\.\s)"
    r"|decreto\s+del\s+presidente",
    re.IGNORECASE,
)


class GazzettaCrawler(BaseCrawler):
    """Monitor for Gazzetta Ufficiale RSS, detects amendments to tracked statutes."""

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        timestamp = datetime.now(UTC)

        try:
            resp = await self._get(_GU_RSS_URL)
        except Exception as exc:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message=f"RSS fetch failed: {exc}",
            )

        entries = self._parse_rss(resp.text)
        relevant = [e for e in entries if self._is_relevant(e)]

        content = "\n".join(
            f"[{e['pub_date']}] {e['title']}" for e in relevant
        )
        content_hash = self.compute_hash(content) if content else ""

        logger.info(
            "gazzetta_check_complete",
            total_entries=len(entries),
            relevant_entries=len(relevant),
        )

        return CrawlResult(
            source_id=source.source_id,
            timestamp=timestamp,
            status=CrawlStatus.SUCCESS if relevant else CrawlStatus.NO_CHANGE,
            content_hash=content_hash,
            raw_text=content or None,
            articles_found=len(relevant),
        )

    async def check_update(self, source: SourceConfig) -> bool:
        return True  # RSS is checked daily

    # ------------------------------------------------------------------
    # RSS parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_rss(xml_text: str) -> list[dict]:
        """Parse RSS XML into a list of entry dicts."""
        entries: list[dict] = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            logger.warning("gazzetta_rss_parse_error")
            return entries

        for item in root.iter("item"):
            title = item.findtext("title", "")
            link = item.findtext("link", "")
            pub_date = item.findtext("pubDate", "")
            description = item.findtext("description", "")
            entries.append({
                "title": title,
                "link": link,
                "pub_date": pub_date,
                "description": description,
            })
        return entries

    @staticmethod
    def _is_relevant(entry: dict) -> bool:
        """Check if an RSS entry is about a relevant act type."""
        text = f"{entry.get('title', '')} {entry.get('description', '')}"
        return bool(_RELEVANT_ACT_TYPES.search(text))

    def get_affected_sources(
        self, entries: list[dict], known_source_ids: list[str],
    ) -> list[str]:
        """Cross-reference new GU entries with tracked source IDs.

        Returns source_ids that should be re-crawled because their
        underlying statute was amended.
        """
        # This is a heuristic: we look for act references (number/year)
        # in the GU entries and match against known sources.
        # Full implementation requires parsing the GU entry text for
        # "modifica" / "sostituisce" references.
        affected: list[str] = []
        for entry in entries:
            text = f"{entry.get('title', '')} {entry.get('description', '')}"
            # Look for patterns like "modifica ... decreto legislativo 23 del 2015"
            if any(sid.replace("normattiva_", "") in text.lower() for sid in known_source_ids):
                affected.append(entry.get("title", "unknown"))
        return affected
