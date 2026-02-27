"""Text extraction from PDF, HTML, and Normattiva XML formats."""

from __future__ import annotations

from src.utils.logger import get_logger

logger = get_logger(__name__)


def extract_from_pdf(path_or_bytes: str | bytes) -> str:
    """Extract text from a PDF file or bytes using PyMuPDF."""
    import fitz

    if isinstance(path_or_bytes, bytes):
        doc = fitz.open(stream=path_or_bytes, filetype="pdf")
    else:
        doc = fitz.open(path_or_bytes)

    pages = []
    for page in doc:
        text = page.get_text("text")
        if text.strip():
            pages.append(text)
    doc.close()
    return "\n".join(pages)


def extract_from_html(html: str) -> str:
    """Strip HTML tags, preserving paragraph structure."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")

    # Remove script and style tags
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    return soup.get_text(separator="\n", strip=True)


def extract_from_xml(xml_text: str) -> str:
    """Parse Normattiva XML format and extract article text.

    Normattiva's XML uses a schema with ``<articolo>`` elements containing
    ``<corpo>`` (body text) and ``<rubrica>`` (article title).
    """
    from xml.etree import ElementTree as ET

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        logger.warning("xml_parse_failed_fallback_to_text")
        # Fallback: strip XML tags manually
        import re
        return re.sub(r"<[^>]+>", "", xml_text)

    parts: list[str] = []

    # Try Normattiva-specific structure
    for articolo in root.iter("articolo"):
        rubrica = articolo.findtext("rubrica", "")
        num = articolo.get("numero", articolo.get("num", ""))
        corpo = articolo.findtext("corpo", "")

        if num:
            parts.append(f"\nArt. {num}")
        if rubrica:
            parts.append(f"({rubrica})")
        if corpo:
            parts.append(corpo.strip())
        else:
            # Fallback: get all text within the articolo
            text = "".join(articolo.itertext())
            if text.strip():
                parts.append(text.strip())

    if parts:
        return "\n".join(parts)

    # Generic fallback: extract all text
    return "".join(root.itertext())
