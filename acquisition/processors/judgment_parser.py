"""Parse sentenza raw text into its logical sections.

Italian sentenze follow a standard structure:
    1. INTESTAZIONE — court, section, date, parties, judges
    2. SVOLGIMENTO DEL PROCESSO — facts and procedural history
    3. MOTIVI DELLA DECISIONE — legal reasoning (the core content)
    4. DISPOSITIVO — the actual decision (P.Q.M.)
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime

from acquisition.models.schemas import (
    ArticleCitedRef,
    JudgmentCitedRef,
    JudgmentParsed,
    JudgmentRaw,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Section detection patterns (ordered by specificity)
# ---------------------------------------------------------------------------

_SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("svolgimento", re.compile(
        r"^[\s]*(?:SVOLGIMENTO\s+DEL\s+PROCESSO|IN\s+FATTO|FATTO|RITENUTO\s+IN\s+FATTO)",
        re.MULTILINE | re.IGNORECASE,
    )),
    ("motivi", re.compile(
        r"^[\s]*(?:MOTIVI\s+DELLA\s+DECISIONE|RAGIONI\s+DELLA\s+DECISIONE"
        r"|IN\s+DIRITTO|DIRITTO|CONSIDERATO\s+IN\s+DIRITTO|RITENUTO\s+IN\s+DIRITTO)",
        re.MULTILINE | re.IGNORECASE,
    )),
    ("dispositivo", re.compile(
        r"^[\s]*(?:P\.?\s*Q\.?\s*M\.?|PER\s+QUESTI\s+MOTIVI|DISPOSITIVO)",
        re.MULTILINE | re.IGNORECASE,
    )),
]

# Cited article patterns: "art. 2043 c.c.", "art. 192 c.p.p.", "art. 5 D.Lgs. 231/2001"
_ARTICLE_CITE_RE = re.compile(
    r"art\.?\s+(\d+(?:\s*[-‐]\s*(?:bis|ter|quater|quinquies))?)"
    r"(?:\s*,?\s*(?:comma|co\.?)\s+(\d+))?"
    r"(?:\s+(c\.c\.|c\.p\.|c\.p\.c\.|c\.p\.p\.|Cost\.|"
    r"D\.Lgs\.\s*\d+/\d{4}|D\.P\.R\.\s*\d+/\d{4}|L\.\s*\d+/\d{4}))?",
    re.IGNORECASE,
)

# Cited sentenze: "Cass. n. 12345/2023", "Cass., Sez. III, n. 5678/2020"
# Uses re.DOTALL so the {0,60} gap can span line breaks in wrapped text.
_SENTENZA_CITE_RE = re.compile(
    r"(?:Cass\.?|Cassazione|C(?:orte)?\s+Cost\.?|Cons\.?\s+St\.?|TAR)"
    r".{0,60}?"
    r"n\.?\s*(\d{2,6})\s*/\s*(\d{4})",
    re.IGNORECASE | re.DOTALL,
)

# Judge name pattern: "Dott. Cognome" or "Cons. Cognome"
_JUDGE_RE = re.compile(
    r"(?:Dott\.?|Cons\.?|Pres\.?|Rel\.?)\s+([A-Z][a-zàèéìòù]+(?:\s+[A-Z][a-zàèéìòù]+)?)",
)


def parse_judgment(raw: JudgmentRaw) -> JudgmentParsed:
    """Parse a raw judgment into its structured sections with metadata extraction."""
    text = raw.full_text
    judgment_id = str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"{raw.source}:{raw.court}:{raw.number}:{raw.year}",
    ))

    # --- Section splitting ---
    sections, confidence = _split_sections(text)

    # --- Metadata extraction ---
    articoli = _extract_article_citations(text)
    sentenze = _extract_sentenza_citations(text)
    judges = _extract_judges(sections.get("intestazione", text[:500]))

    return JudgmentParsed(
        judgment_id=judgment_id,
        raw=raw,
        sections=sections,
        section_confidence=confidence,
        articoli_citati=articoli,
        sentenze_citate=sentenze,
        judges=judges,
        parsed_at=datetime.now(UTC),
    )


# ---------------------------------------------------------------------------
# Section splitting
# ---------------------------------------------------------------------------


def _split_sections(text: str) -> tuple[dict[str, str], float]:
    """Split judgment text into named sections.

    Returns (sections_dict, confidence_score).
    confidence is 0-1 based on how many standard sections were detected.
    """
    section_positions: list[tuple[str, int]] = []

    for name, pattern in _SECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            section_positions.append((name, match.start()))

    # Sort by position in text
    section_positions.sort(key=lambda x: x[1])

    sections: dict[str, str] = {}

    if not section_positions:
        # No sections detected — everything goes into a single section
        sections["testo_integrale"] = text.strip()
        return sections, 0.0

    # Intestazione = everything before first detected section
    first_pos = section_positions[0][1]
    intestazione = text[:first_pos].strip()
    if intestazione:
        sections["intestazione"] = intestazione

    # Fill sections from detected boundaries
    for i, (name, start) in enumerate(section_positions):
        end = section_positions[i + 1][1] if i + 1 < len(section_positions) else len(text)
        # Skip the section header itself
        header_end = text.find("\n", start)
        if header_end == -1 or header_end > end:
            header_end = start
        body = text[header_end:end].strip()
        if body:
            sections[name] = body

    # Confidence: how many of the 3 standard sections (svolgimento, motivi, dispositivo)
    # were found? intestazione is bonus.
    standard_found = sum(1 for s in ("svolgimento", "motivi", "dispositivo") if s in sections)
    confidence = standard_found / 3.0

    if confidence < 0.5:
        logger.debug(
            "low_section_confidence",
            found=list(sections.keys()),
            confidence=confidence,
        )

    return sections, round(confidence, 2)


# ---------------------------------------------------------------------------
# Citation extraction
# ---------------------------------------------------------------------------


def _extract_article_citations(text: str) -> list[ArticleCitedRef]:
    """Extract cited legislative articles from text."""
    seen: set[tuple] = set()
    results: list[ArticleCitedRef] = []

    for match in _ARTICLE_CITE_RE.finditer(text):
        articolo = match.group(1).strip()
        comma = match.group(2)
        atto = match.group(3) or ""

        # Expand abbreviations
        atto_map = {
            "c.c.": "Codice Civile",
            "c.p.": "Codice Penale",
            "c.p.c.": "Codice di Procedura Civile",
            "c.p.p.": "Codice di Procedura Penale",
            "Cost.": "Costituzione",
        }
        atto = atto_map.get(atto, atto)

        key = (atto, articolo, comma)
        if key not in seen:
            seen.add(key)
            results.append(ArticleCitedRef(atto=atto, articolo=articolo, comma=comma))

    return results


def _extract_sentenza_citations(text: str) -> list[JudgmentCitedRef]:
    """Extract cited court decisions from text."""
    seen: set[tuple] = set()
    results: list[JudgmentCitedRef] = []

    for match in _SENTENZA_CITE_RE.finditer(text):
        number = match.group(1)
        year = int(match.group(2))
        # Infer court from prefix
        prefix = match.group(0)[:20].lower()
        if "cass" in prefix:
            court = "Cassazione"
        elif "cost" in prefix:
            court = "Corte Costituzionale"
        elif "cons" in prefix:
            court = "Consiglio di Stato"
        elif "tar" in prefix:
            court = "TAR"
        else:
            court = "sconosciuto"

        key = (court, number, year)
        if key not in seen:
            seen.add(key)
            results.append(JudgmentCitedRef(court=court, number=number, year=year))

    return results


def _extract_judges(intestazione_text: str) -> list[str]:
    """Extract judge names from the intestazione section."""
    return list({m.group(1) for m in _JUDGE_RE.finditer(intestazione_text)})
