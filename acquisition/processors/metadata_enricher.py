"""Extract and validate structured metadata from legal document headers."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

from acquisition.models.schemas import SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Patterns for extracting metadata from legislation headers
_ACT_TYPE_RE = re.compile(
    r"(LEGGE|DECRETO\s+LEGISLATIVO|DECRETO\s+DEL\s+PRESIDENTE\s+DELLA\s+REPUBBLICA"
    r"|REGIO\s+DECRETO|DECRETO\s+MINISTERIALE|DECRETO[-\s]LEGGE)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?:n\.?\s*|numero\s+)(\d+)", re.IGNORECASE)
_DATE_RE = re.compile(
    r"(\d{1,2})\s+(gennaio|febbraio|marzo|aprile|maggio|giugno"
    r"|luglio|agosto|settembre|ottobre|novembre|dicembre)\s+(\d{4})",
    re.IGNORECASE,
)
_GU_REF_RE = re.compile(
    r"Gazzetta\s+Ufficiale.*?n\.\s*(\d+).*?del\s+([\d/]+)",
    re.IGNORECASE,
)

_MONTH_MAP = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4,
    "maggio": 5, "giugno": 6, "luglio": 7, "agosto": 8,
    "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}


def extract_metadata(text: str, source: SourceConfig) -> dict[str, Any]:
    """Extract structured metadata from a legislation text header.

    Returns a dict with keys: act_type, number, date, title, authority,
    publication_date, gazzetta_reference, article_count, source_id, domain.
    """
    header = text[:2000]  # metadata is in the first ~2000 chars
    meta: dict[str, Any] = {
        "source_id": source.source_id,
        "domain": source.domain,
        "display_name": source.display_name,
    }

    # Act type
    act_match = _ACT_TYPE_RE.search(header)
    if act_match:
        meta["act_type"] = act_match.group(1).strip().upper()

    # Number
    num_match = _NUMBER_RE.search(header)
    if num_match:
        meta["number"] = int(num_match.group(1))

    # Date
    date_match = _DATE_RE.search(header)
    if date_match:
        day = int(date_match.group(1))
        month = _MONTH_MAP.get(date_match.group(2).lower(), 1)
        year = int(date_match.group(3))
        try:
            meta["date"] = datetime(year, month, day).date().isoformat()
        except ValueError:
            pass

    # Gazzetta Ufficiale reference
    gu_match = _GU_REF_RE.search(header)
    if gu_match:
        meta["gazzetta_reference"] = f"GU n. {gu_match.group(1)} del {gu_match.group(2)}"

    # Article count (from source config or by counting)
    if source.expected_articles:
        meta["expected_articles"] = source.expected_articles

    # Generate stable document ID
    meta["document_id"] = _generate_document_id(source.source_id, text)

    return meta


def validate_metadata(
    extracted: dict[str, Any],
    source: SourceConfig,
) -> list[str]:
    """Validate extracted metadata against source_registry expectations.

    Returns a list of warning messages (empty if all OK).
    """
    warnings: list[str] = []

    if source.crawler_params.numero and extracted.get("number"):
        if extracted["number"] != source.crawler_params.numero:
            warnings.append(
                f"Number mismatch: extracted {extracted['number']}, "
                f"expected {source.crawler_params.numero}"
            )

    if source.crawler_params.anno and extracted.get("date"):
        extracted_year = extracted["date"][:4]
        if extracted_year != str(source.crawler_params.anno):
            warnings.append(
                f"Year mismatch: extracted {extracted_year}, "
                f"expected {source.crawler_params.anno}"
            )

    if warnings:
        logger.warning(
            "metadata_validation_warnings",
            source_id=source.source_id,
            warnings=warnings,
        )

    return warnings


def _generate_document_id(source_id: str, text: str) -> str:
    """Generate a stable, unique document ID: {source_id}_{hash[:8]}."""
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{source_id}_{h}"
