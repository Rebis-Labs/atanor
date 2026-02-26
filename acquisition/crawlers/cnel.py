"""CNEL CCNL archive crawler for Italian collective bargaining contracts.

CNEL (cnel.it) provides an open-data archive of all national collective
contracts (CCNL).  Contracts are searchable by sector code and downloadable
as PDF or text.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from acquisition.acq_config import ACQ_RAW_DIR, CNEL_BASE_URL, CNEL_TIMEOUT
from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import CrawlResult, CrawlStatus, SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Search endpoint for CCNL lookup
_SEARCH_PATH = (
    "/Archivio-Contratti-Collettivi"
    "/Archivio-Nazionale-dei-contratti-e-degli-accordi-collettivi-di-lavoro"
    "/Contrattazione-Nazionale/Ricerca-CCNL"
)


class CNELCrawler(BaseCrawler):
    """Crawler for CNEL's CCNL contract archive."""

    def __init__(self) -> None:
        super().__init__(rate_limit=3.0)

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        params = source.crawler_params
        timestamp = datetime.now(UTC)

        sector_code = params.sector_code
        if not sector_code:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="No sector_code in crawler_params",
            )

        # Step 1: search for the contract by sector code
        contract_url = await self._search_contract(sector_code)
        if not contract_url:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message=f"CCNL not found for sector {sector_code}",
            )

        # Step 2: download the contract text / PDF
        text = await self._download_contract(contract_url)
        if not text:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message=f"Failed to download contract from {contract_url}",
            )

        content_hash = self.compute_hash(text)
        raw_path = self._save_raw(source.source_id, text)

        return CrawlResult(
            source_id=source.source_id,
            timestamp=timestamp,
            status=CrawlStatus.SUCCESS,
            content_hash=content_hash,
            raw_content_path=str(raw_path),
            raw_text=text,
        )

    async def check_update(self, source: SourceConfig) -> bool:
        """CCNL contracts renew every ~3 years; always re-check."""
        return True

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _search_contract(self, sector_code: str) -> str | None:
        """Search CNEL portal for a CCNL by sector code, return detail URL."""
        search_url = f"{CNEL_BASE_URL}{_SEARCH_PATH}"
        try:
            resp = await self._get(
                search_url,
                params={"settore": sector_code},
                timeout=CNEL_TIMEOUT,
            )
        except Exception as exc:
            logger.warning("cnel_search_failed", sector=sector_code, error=str(exc))
            return None

        soup = BeautifulSoup(resp.text, "lxml")

        # Look for contract detail links in the results
        for a_tag in soup.select("a[href]"):
            href = a_tag["href"]
            if "/contratto/" in href or "/ccnl/" in href.lower():
                if not href.startswith("http"):
                    href = f"{CNEL_BASE_URL}{href}"
                return href

        logger.warning("cnel_no_contract_link", sector=sector_code)
        return None

    async def _download_contract(self, url: str) -> str | None:
        """Download contract text from detail page. Tries PDF link first, then HTML."""
        try:
            resp = await self._get(url, timeout=CNEL_TIMEOUT)
        except Exception as exc:
            logger.warning("cnel_download_failed", url=url, error=str(exc))
            return None

        soup = BeautifulSoup(resp.text, "lxml")

        # Look for a PDF download link
        for a_tag in soup.select("a[href]"):
            href = a_tag["href"]
            if href.lower().endswith(".pdf"):
                pdf_url = href if href.startswith("http") else f"{CNEL_BASE_URL}{href}"
                text = await self._download_pdf_text(pdf_url)
                if text and len(text) > 100:
                    return text

        # Fallback: extract text directly from the HTML page
        content_div = (
            soup.select_one(".field-item")
            or soup.select_one(".contract-text")
            or soup.select_one("article")
            or soup.select_one("main")
        )
        if content_div:
            return content_div.get_text(separator="\n", strip=True)

        return None

    async def _download_pdf_text(self, pdf_url: str) -> str | None:
        """Download a PDF and extract text via PyMuPDF."""
        try:
            resp = await self._get(pdf_url, timeout=CNEL_TIMEOUT)
            import fitz  # PyMuPDF

            doc = fitz.open(stream=resp.content, filetype="pdf")
            pages = [page.get_text("text") for page in doc]
            doc.close()
            return "\n".join(pages)
        except Exception as exc:
            logger.warning("cnel_pdf_extract_failed", url=pdf_url, error=str(exc))
            return None

    @staticmethod
    def _save_raw(source_id: str, text: str) -> Path:
        out_dir = ACQ_RAW_DIR / "cnel"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{source_id}_{ts}.txt"
        path.write_text(text, encoding="utf-8")
        return path
