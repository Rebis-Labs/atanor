"""Corte Costituzionale crawler — Italian Constitutional Court decisions.

The Corte Costituzionale website provides free access to all constitutional
court decisions with a search interface.  Importantly, it provides OFFICIAL
massime — we use them directly instead of LLM-generated ones.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from acquisition.acq_config import ACQ_RAW_DIR, CORTE_COST_BASE_URL
from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import (
    CrawlResult,
    CrawlStatus,
    JudgmentRaw,
    SourceConfig,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SEARCH_ENDPOINT = f"{CORTE_COST_BASE_URL}/actionPronuncia.do"


class CorteCostituzionaleCrawler(BaseCrawler):
    """Crawler for Corte Costituzionale decisions."""

    def __init__(self) -> None:
        super().__init__(rate_limit=2.0)

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        timestamp = datetime.now(UTC)

        judgments: list[JudgmentRaw] = []

        # Crawl recent years (configurable via params, default: last 3 years)
        current_year = datetime.now(UTC).year
        years_back = source.crawler_params.model_extra.get("years_back", 3)

        for year in range(current_year, current_year - years_back, -1):
            for tipo in ("sentenza", "ordinanza"):
                try:
                    year_judgments = await self._search_year(year, tipo)
                    judgments.extend(year_judgments)
                except Exception as exc:
                    logger.warning(
                        "corte_cost_year_failed",
                        year=year,
                        tipo=tipo,
                        error=str(exc),
                    )

        if not judgments:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.NO_CHANGE,
                articles_found=0,
            )

        content = "\n".join(f"{j.court} {j.number}/{j.year}" for j in judgments)
        content_hash = self.compute_hash(content)
        raw_path = self._save_raw(source.source_id, judgments)

        return CrawlResult(
            source_id=source.source_id,
            timestamp=timestamp,
            status=CrawlStatus.SUCCESS,
            content_hash=content_hash,
            raw_content_path=str(raw_path),
            articles_found=len(judgments),
        )

    async def check_update(self, source: SourceConfig) -> bool:
        return True

    # ------------------------------------------------------------------
    # Search and parse
    # ------------------------------------------------------------------

    async def _search_year(self, year: int, tipo: str) -> list[JudgmentRaw]:
        """Search for decisions of a given year and type."""
        resp = await self._get(
            _SEARCH_ENDPOINT,
            params={"anno": str(year), "tipoPronuncia": tipo, "sort": "data"},
        )
        return self._parse_search_results(resp.text, year, tipo)

    def _parse_search_results(
        self, html: str, year: int, tipo: str,
    ) -> list[JudgmentRaw]:
        """Parse search results HTML into JudgmentRaw objects."""
        soup = BeautifulSoup(html, "lxml")
        judgments: list[JudgmentRaw] = []

        # The Corte Cost. site returns results in a structured list.
        # We look for the result containers and extract fields.
        for item in soup.select(".pronuncia-item, .risultato, tr.riga"):
            try:
                judgment = self._parse_single_result(item, year, tipo)
                if judgment:
                    judgments.append(judgment)
            except Exception as exc:
                logger.debug("corte_cost_parse_item_error", error=str(exc))
                continue

        return judgments

    def _parse_single_result(
        self, element, year: int, tipo: str,
    ) -> JudgmentRaw | None:
        """Extract a single judgment from an HTML result element."""
        # Try to get the decision number
        number_el = (
            element.select_one(".numero")
            or element.select_one("td:first-child")
        )
        number = number_el.get_text(strip=True) if number_el else ""
        if not number:
            return None

        # Get date
        date_el = element.select_one(".data") or element.select_one("td:nth-child(2)")
        date_text = date_el.get_text(strip=True) if date_el else ""
        date_published = None
        for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y"):
            try:
                date_published = datetime.strptime(date_text, fmt).date()
                break
            except ValueError:
                continue

        # Get massima (official)
        massima_el = element.select_one(".massima") or element.select_one(".abstract")
        massima = massima_el.get_text(strip=True) if massima_el else None

        # Get full text (may need a follow-up request to detail page)
        full_text_el = element.select_one(".testo") or element.select_one(".full-text")
        full_text = full_text_el.get_text(separator="\n", strip=True) if full_text_el else ""

        # If no inline full text, try to get detail page link
        if not full_text or len(full_text) < 100:
            detail_link = element.select_one("a[href]")
            if detail_link:
                full_text = f"[detail_url:{detail_link['href']}]"

        judgment_type = "sentenza" if "sentenza" in tipo.lower() else "ordinanza"

        return JudgmentRaw(
            source="corte_cost",
            source_id=f"corte_cost_{judgment_type}_{number}_{year}",
            court="Corte Costituzionale",
            judgment_type=judgment_type,
            number=str(number),
            year=year,
            date_published=date_published,
            full_text=full_text or f"Corte Cost. {judgment_type} n. {number}/{year}",
            full_text_source="html_parsed",
            has_official_massima=bool(massima),
            official_massima=massima,
            url=f"{CORTE_COST_BASE_URL}/actionPronuncia.do?numero={number}&anno={year}",
        )

    async def fetch_full_text(self, detail_url: str) -> str | None:
        """Fetch the full text of a decision from its detail page."""
        if not detail_url.startswith("http"):
            detail_url = f"{CORTE_COST_BASE_URL}{detail_url}"

        try:
            resp = await self._get(detail_url)
            soup = BeautifulSoup(resp.text, "lxml")
            text_div = (
                soup.select_one(".testo-pronuncia")
                or soup.select_one(".testo-sentenza")
                or soup.select_one("article")
                or soup.select_one("main")
            )
            if text_div:
                return text_div.get_text(separator="\n", strip=True)
        except Exception as exc:
            logger.warning("corte_cost_fulltext_failed", url=detail_url, error=str(exc))
        return None

    @staticmethod
    def _save_raw(source_id: str, judgments: list[JudgmentRaw]) -> Path:
        import json

        out_dir = ACQ_RAW_DIR / "corte_cost"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{source_id}_{ts}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for j in judgments:
                f.write(j.model_dump_json() + "\n")
        return path
