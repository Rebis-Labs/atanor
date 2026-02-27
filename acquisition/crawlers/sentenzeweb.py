"""SentenzeWeb crawler — Cassazione civil decisions.

SentenzeWeb (italgiure.giustizia.it/sncass) is the public search portal for
Cassazione civil decisions.  No API exists; we parse HTML responses.

IMPORTANT: this crawler respects robots.txt and rate-limits strictly (3s).
If automated access is disallowed, it logs a warning and returns NO_CHANGE
rather than retrying aggressively.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from acquisition.acq_config import ACQ_RAW_DIR, SENTENZEWEB_BASE_URL
from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import (
    CrawlResult,
    CrawlStatus,
    JudgmentRaw,
    SourceConfig,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SentenzeWebCrawler(BaseCrawler):
    """Crawler for Cassazione civil decisions via SentenzeWeb.

    Crawl strategy: search by sezione + anno for systematic coverage.
    """

    def __init__(self) -> None:
        super().__init__(rate_limit=3.0)  # strict: 3s minimum between requests

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        timestamp = datetime.now(UTC)

        # Step 0: check robots.txt
        if source.crawler_params.respect_robots_txt:
            allowed = await self._check_robots_txt()
            if not allowed:
                logger.warning(
                    "sentenzeweb_robots_disallowed",
                    message="Automated access disallowed by robots.txt. "
                    "Falling back to manual upload mode.",
                )
                return CrawlResult(
                    source_id=source.source_id,
                    timestamp=timestamp,
                    status=CrawlStatus.NO_CHANGE,
                    error_message="robots.txt disallows automated access",
                )

        # Step 1: crawl by sezione + anno
        current_year = datetime.now(UTC).year
        sezioni = ["Sez. Lavoro", "Sez. I", "Sez. II", "Sez. III"]
        years_back = source.crawler_params.model_extra.get("years_back", 2)

        judgments: list[JudgmentRaw] = []
        for sezione in sezioni:
            for year in range(current_year, current_year - years_back, -1):
                try:
                    batch = await self._search_sezione_anno(sezione, year)
                    judgments.extend(batch)
                except Exception as exc:
                    logger.warning(
                        "sentenzeweb_search_failed",
                        sezione=sezione,
                        year=year,
                        error=str(exc),
                    )

        if not judgments:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.NO_CHANGE,
            )

        content = "\n".join(f"Cass. {j.court_section} n. {j.number}/{j.year}" for j in judgments)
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
    # robots.txt
    # ------------------------------------------------------------------

    async def _check_robots_txt(self) -> bool:
        """Check if robots.txt allows our crawling."""
        try:
            resp = await self._get(
                f"{SENTENZEWEB_BASE_URL}/robots.txt",
                timeout=10,
            )
            text = resp.text.lower()
            # Simple check: if "disallow: /" is present for all user-agents
            if "disallow: /" in text and "user-agent: *" in text:
                return False
            return True
        except Exception:
            # If we can't fetch robots.txt, assume allowed but log
            logger.info("sentenzeweb_robots_txt_unavailable")
            return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def _search_sezione_anno(
        self, sezione: str, anno: int,
    ) -> list[JudgmentRaw]:
        """Search SentenzeWeb by sezione and year."""
        resp = await self._get(
            SENTENZEWEB_BASE_URL,
            params={"sezione": sezione, "anno": str(anno)},
        )
        return self._parse_results(resp.text, sezione, anno)

    def _parse_results(
        self, html: str, sezione: str, anno: int,
    ) -> list[JudgmentRaw]:
        """Parse HTML results into JudgmentRaw objects."""
        soup = BeautifulSoup(html, "lxml")
        judgments: list[JudgmentRaw] = []

        for item in soup.select(".sentenza, .risultato, tr"):
            try:
                j = self._parse_item(item, sezione, anno)
                if j:
                    judgments.append(j)
            except Exception:
                continue

        return judgments

    def _parse_item(
        self, element, sezione: str, anno: int,
    ) -> JudgmentRaw | None:
        """Extract a single judgment from an HTML element."""
        number_el = element.select_one(".numero") or element.select_one("td:first-child")
        number = number_el.get_text(strip=True) if number_el else ""
        if not number:
            return None

        date_el = element.select_one(".data") or element.select_one("td:nth-child(2)")
        date_text = date_el.get_text(strip=True) if date_el else ""
        date_published = None
        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                date_published = datetime.strptime(date_text, fmt).date()
                break
            except ValueError:
                continue

        text_el = element.select_one(".testo") or element.select_one(".massima")
        full_text = text_el.get_text(separator="\n", strip=True) if text_el else ""

        materia_el = element.select_one(".materia")
        materia = materia_el.get_text(strip=True) if materia_el else None

        esito_el = element.select_one(".esito")
        esito = esito_el.get_text(strip=True) if esito_el else None

        if not full_text:
            return None

        return JudgmentRaw(
            source="sentenzeweb",
            source_id=f"cass_{sezione}_{number}_{anno}",
            court="Cassazione",
            court_section=sezione,
            judgment_type="sentenza",
            number=str(number),
            year=anno,
            date_published=date_published,
            materia=materia,
            esito=esito,
            full_text=full_text,
            full_text_source="html_parsed",
        )

    @staticmethod
    def _save_raw(source_id: str, judgments: list[JudgmentRaw]) -> Path:
        import json

        out_dir = ACQ_RAW_DIR / "sentenzeweb"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{source_id}_{ts}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for j in judgments:
                f.write(j.model_dump_json() + "\n")
        return path
