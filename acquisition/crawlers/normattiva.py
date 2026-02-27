"""Normattiva Open Data API client — the core legislation crawler.

Normattiva (dati.normattiva.it) provides programmatic, free access to the
consolidated text of ANY Italian statute.  No API key required.

Workflow:
    1. POST /ricerca/semplice → get act URN
    2. POST /richiesta-export  → request async text export
    3. GET  /conferma-ricerca  → poll until export is ready
    4. Download the exported text
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

from acquisition.acq_config import (
    ACQ_RAW_DIR,
    NORMATTIVA_BASE_URL,
    NORMATTIVA_EXPORT_POLL_INTERVAL,
    NORMATTIVA_EXPORT_POLL_MAX,
)
from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import CrawlResult, CrawlStatus, SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class NormattivaCrawler(BaseCrawler):
    """Crawler for the Normattiva Open Data API."""

    BASE = NORMATTIVA_BASE_URL

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        params = source.crawler_params
        timestamp = datetime.now(UTC)

        # Step 1: search for the act
        urn = await self._search_act(params)
        if not urn:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="Act not found in Normattiva search results",
            )

        logger.info("normattiva_act_found", source_id=source.source_id, urn=urn)

        # Step 2: request text export
        export_id = await self._request_export(urn, params.formato_export)
        if not export_id:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="Failed to request export from Normattiva",
            )

        # Step 3: poll until ready
        text = await self._poll_and_download(export_id)
        if not text:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="Export timed out or failed",
            )

        # Step 4: persist raw text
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
        """Quick check: re-crawl and compare hash (Normattiva has no last-modified header)."""
        return True  # always re-crawl; change_detector handles the diff

    # ------------------------------------------------------------------
    # Normattiva API steps
    # ------------------------------------------------------------------

    async def _search_act(self, params) -> str | None:
        """Step 1: search for the act and return its URN identifier."""
        search_params = {}
        if params.tipo_atto:
            search_params["tipoAtto"] = params.tipo_atto
        if params.numero:
            search_params["numero"] = str(params.numero)
        if params.anno:
            search_params["anno"] = str(params.anno)
        if params.data:
            search_params["data"] = params.data

        resp = await self._get(f"{self.BASE}/ricerca/semplice", params=search_params)
        data = resp.json()

        # The API returns a list of matching acts.  Extract the URN from
        # the first result.  The exact response schema may vary; we try
        # several common field names.
        results = data if isinstance(data, list) else data.get("risultati", data.get("results", []))
        if not results:
            return None

        first = results[0] if isinstance(results, list) else results
        return (
            first.get("urn")
            or first.get("URN")
            or first.get("urnAtto")
            or first.get("id")
        )

    async def _request_export(self, urn: str, fmt: str = "txt") -> str | None:
        """Step 2: request an async export of the act text."""
        resp = await self._post(
            f"{self.BASE}/richiesta-export",
            params={"urn": urn, "formato": fmt, "multivigenza": "true"},
        )
        data = resp.json()
        return (
            data.get("exportId")
            or data.get("export_id")
            or data.get("id")
        )

    async def _poll_and_download(self, export_id: str) -> str | None:
        """Step 3-4: poll until the export is ready, then download."""
        elapsed = 0.0
        while elapsed < NORMATTIVA_EXPORT_POLL_MAX:
            await asyncio.sleep(NORMATTIVA_EXPORT_POLL_INTERVAL)
            elapsed += NORMATTIVA_EXPORT_POLL_INTERVAL

            resp = await self._get(
                f"{self.BASE}/conferma-ricerca",
                params={"exportId": export_id},
            )
            data = resp.json()

            status = data.get("stato") or data.get("status") or ""
            if status.lower() in ("completato", "completed", "ready"):
                download_url = (
                    data.get("downloadUrl")
                    or data.get("download_url")
                    or data.get("url")
                )
                if download_url:
                    dl_resp = await self._get(download_url)
                    return dl_resp.text

                # Some API versions inline the text directly
                return data.get("testo") or data.get("text")

            if status.lower() in ("errore", "error", "failed"):
                logger.error("normattiva_export_failed", export_id=export_id, data=data)
                return None

        logger.warning("normattiva_export_timeout", export_id=export_id, elapsed=elapsed)
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _save_raw(source_id: str, text: str) -> Path:
        """Persist raw downloaded text to disk."""
        out_dir = ACQ_RAW_DIR / "normattiva"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{source_id}_{ts}.txt"
        path.write_text(text, encoding="utf-8")
        return path
