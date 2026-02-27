"""OpenGA connector — open data portal for Italian administrative justice.

OpenGA (openga.giustizia-amministrativa.it) provides structured CSV/JSON
datasets for TAR and Consiglio di Stato decisions under CC BY 4.0.
This is the CLEANEST source: no HTML parsing, no scraping, just CSV download.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from pathlib import Path

from acquisition.acq_config import ACQ_RAW_DIR, OPENGA_BASE_URL
from acquisition.crawlers.base import BaseCrawler
from acquisition.models.schemas import (
    CrawlResult,
    CrawlStatus,
    JudgmentRaw,
    SourceConfig,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OpenGACrawler(BaseCrawler):
    """Crawler for OpenGA open data datasets (TAR + Consiglio di Stato)."""

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def crawl(self, source: SourceConfig) -> CrawlResult:
        timestamp = datetime.now(UTC)

        # Step 1: discover dataset resources (CSV links)
        resource_urls = await self._discover_resources(source)
        if not resource_urls:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="No CSV resources found in OpenGA dataset",
            )

        # Step 2: download each CSV resource and parse judgments
        all_judgments: list[JudgmentRaw] = []
        combined_text_parts: list[str] = []

        for url in resource_urls:
            judgments = await self._download_and_parse_csv(url, source)
            all_judgments.extend(judgments)
            combined_text_parts.append(f"# Resource: {url}\n# Judgments: {len(judgments)}\n")

        if not all_judgments:
            return CrawlResult(
                source_id=source.source_id,
                timestamp=timestamp,
                status=CrawlStatus.FAILED,
                error_message="No judgments parsed from CSV resources",
            )

        combined_text = "\n".join(combined_text_parts)
        content_hash = self.compute_hash(combined_text)
        raw_path = self._save_raw(source.source_id, all_judgments)

        logger.info(
            "openga_crawl_complete",
            source_id=source.source_id,
            resources=len(resource_urls),
            judgments=len(all_judgments),
        )

        return CrawlResult(
            source_id=source.source_id,
            timestamp=timestamp,
            status=CrawlStatus.SUCCESS,
            content_hash=content_hash,
            raw_content_path=str(raw_path),
            raw_text=combined_text,
            articles_found=len(all_judgments),
        )

    async def check_update(self, source: SourceConfig) -> bool:
        """OpenGA datasets grow append-only; always re-crawl to get new entries."""
        return True

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _discover_resources(self, source: SourceConfig) -> list[str]:
        """Fetch the dataset page and extract CSV resource URLs.

        OpenGA datasets use a CKAN-compatible API.  We try the CKAN
        ``package_show`` endpoint first, falling back to HTML scraping
        of the dataset landing page.
        """
        base = source.base_url or OPENGA_BASE_URL

        # Try CKAN API first
        try:
            api_url = f"{OPENGA_BASE_URL}/api/3/action/package_show"
            dataset_name = base.rstrip("/").split("/")[-1]
            resp = await self._get(api_url, params={"id": dataset_name})
            data = resp.json()
            if data.get("success"):
                resources = data.get("result", {}).get("resources", [])
                return [
                    r["url"]
                    for r in resources
                    if r.get("format", "").upper() == "CSV" and r.get("url")
                ]
        except Exception:
            logger.debug("openga_ckan_api_unavailable", dataset=base)

        # Fallback: parse the HTML page for CSV links
        try:
            resp = await self._get(base)
            html = resp.text
            urls = []
            for line in html.split('"'):
                if line.endswith(".csv") or "format=csv" in line.lower():
                    url = line if line.startswith("http") else f"{OPENGA_BASE_URL}{line}"
                    urls.append(url)
            return urls
        except Exception as exc:
            logger.warning("openga_resource_discovery_failed", error=str(exc))
            return []

    async def _download_and_parse_csv(
        self, url: str, source: SourceConfig,
    ) -> list[JudgmentRaw]:
        """Download a CSV resource and parse rows into JudgmentRaw objects."""
        resp = await self._get(url)
        text = resp.text

        reader = csv.DictReader(io.StringIO(text))
        judgments: list[JudgmentRaw] = []

        for row in reader:
            try:
                judgment = self._row_to_judgment(row, source)
                if judgment:
                    judgments.append(judgment)
            except Exception as exc:
                logger.debug("openga_row_parse_error", url=url, error=str(exc))
                continue

        return judgments

    def _row_to_judgment(self, row: dict, source: SourceConfig) -> JudgmentRaw | None:
        """Convert a CSV row to a JudgmentRaw. Returns None if essential fields are missing."""
        # OpenGA CSV columns vary by dataset. Try common field names.
        full_text = (
            row.get("testo_integrale")
            or row.get("testo")
            or row.get("abstract")
            or row.get("massima")
            or ""
        )
        if not full_text or len(full_text.strip()) < 50:
            return None

        number = (
            row.get("numero_provvedimento")
            or row.get("numero")
            or row.get("n_provvedimento")
            or "0"
        )
        year_str = row.get("anno") or ""
        date_str = (
            row.get("data_pubblicazione")
            or row.get("data_decisione")
            or row.get("data_udienza")
            or ""
        )

        # Parse year from date if not available directly
        year = 0
        if year_str.isdigit():
            year = int(year_str)
        elif date_str and len(date_str) >= 4:
            try:
                year = int(date_str[:4])
            except ValueError:
                pass

        date_published = None
        if date_str:
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%dT%H:%M:%S"):
                try:
                    date_published = datetime.strptime(date_str.strip()[:19], fmt).date()
                    break
                except ValueError:
                    continue

        court = row.get("sede") or row.get("organo") or source.display_name
        section = row.get("sezione") or row.get("sez")
        materia = row.get("materia") or row.get("categoria")
        esito = row.get("esito") or row.get("tipo_esito")
        tipo = row.get("tipo_provvedimento") or row.get("tipo") or "sentenza"

        judgment_type = "sentenza"
        tipo_lower = tipo.lower()
        if "ordinanza" in tipo_lower:
            judgment_type = "ordinanza"
        elif "decreto" in tipo_lower:
            judgment_type = "decreto"
        elif "parere" in tipo_lower:
            judgment_type = "parere"

        return JudgmentRaw(
            source="openga",
            source_id=f"openga_{court}_{number}_{year}",
            court=court,
            court_section=section,
            judgment_type=judgment_type,
            number=str(number),
            year=year,
            date_published=date_published,
            materia=materia,
            esito=esito,
            full_text=full_text.strip(),
            full_text_source="csv",
            has_official_massima=bool(row.get("massima")),
            official_massima=row.get("massima"),
            raw_metadata=dict(row),
        )

    @staticmethod
    def _save_raw(source_id: str, judgments: list[JudgmentRaw]) -> Path:
        """Persist parsed judgments as JSONL."""
        import json

        out_dir = ACQ_RAW_DIR / "openga"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{source_id}_{ts}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for j in judgments:
                f.write(j.model_dump_json() + "\n")
        return path
