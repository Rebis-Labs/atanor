"""MIT and regional portal crawler for building regulation PDFs.

Direct HTTP download of known PDF URLs. For NTC and regional building
regulations that are published as static PDF documents.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from acquisition.acq_config import ACQ_RAW_DIR
from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import CrawlResult, CrawlStatus, SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MITPortalCrawler(BaseCrawler):
    """Crawler for MIT and regional portal PDF downloads."""

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        params = source.crawler_params
        timestamp = datetime.now(UTC)

        url = params.url
        if not url:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="No URL in crawler_params",
            )

        # Step 1: download the PDF
        try:
            resp = await self._get(url, timeout=60)
        except Exception as exc:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message=f"Download failed: {exc}",
            )

        content_type = resp.headers.get("content-type", "")

        # Step 2: extract text
        if "pdf" in content_type.lower() or url.lower().endswith(".pdf"):
            text = self._extract_pdf_text(resp.content)
        else:
            # HTML page — try to find the actual PDF link
            text = await self._find_and_download_pdf(resp.text, url)

        if not text or len(text) < 100:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="No text extracted from download",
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
        """These docs change rarely; always re-check and let change_detector diff."""
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_pdf_text(content: bytes) -> str:
        """Extract text from PDF bytes using PyMuPDF."""
        import fitz

        doc = fitz.open(stream=content, filetype="pdf")
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(pages)

    async def _find_and_download_pdf(self, html: str, base_url: str) -> str | None:
        """Parse HTML page to find a PDF link, download and extract text."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        for a_tag in soup.select("a[href]"):
            href = a_tag["href"]
            if href.lower().endswith(".pdf"):
                pdf_url = href if href.startswith("http") else f"{base_url.rsplit('/', 1)[0]}/{href}"
                try:
                    resp = await self._get(pdf_url, timeout=60)
                    return self._extract_pdf_text(resp.content)
                except Exception as exc:
                    logger.warning("mit_pdf_download_failed", url=pdf_url, error=str(exc))
        return None

    @staticmethod
    def _save_raw(source_id: str, text: str) -> Path:
        out_dir = ACQ_RAW_DIR / "mit"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{source_id}_{ts}.txt"
        path.write_text(text, encoding="utf-8")
        return path
