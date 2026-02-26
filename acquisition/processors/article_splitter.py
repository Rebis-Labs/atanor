"""Split Italian legal text by article/section boundaries.

Produces ArticleUnit objects for article-level change detection and
semantically coherent chunking.
"""

from __future__ import annotations

import hashlib
import re

from acquisition.models.schemas import ArticleUnit
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Regex to detect article headers in Italian legislation.
# Handles: "Art. 1", "Art. 1.", "Art. 1-bis", "Art. 143-quater",
# "Articolo 1", "ART. 1", and optional titles on the same or next line.
_ARTICLE_RE = re.compile(
    r"^(?:Art\.?|Articolo|ART\.?)\s+"
    r"(\d+(?:\s*[-‐–]\s*(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies))?)"
    r"\.?\s*(.*)",
    re.MULTILINE | re.IGNORECASE,
)

# CCNL-specific section patterns
_CCNL_SECTION_RE = re.compile(
    r"^(PARTE\s+\w+|TITOLO\s+\w+|Capo\s+\w+|SEZIONE\s+\w+|ALLEGATO\s+\w+)",
    re.MULTILINE | re.IGNORECASE,
)

# Comma (paragraph) splitter within articles
_COMMA_RE = re.compile(r"^\s*(\d+)\.\s+", re.MULTILINE)


def split_by_article(text: str) -> list[ArticleUnit]:
    """Split legislation text into ArticleUnit objects by article boundaries.

    Each article becomes a discrete unit with its own content hash,
    enabling article-level change detection.
    """
    matches = list(_ARTICLE_RE.finditer(text))

    if not matches:
        # No articles found — treat entire text as one unit
        logger.debug("no_articles_found_single_unit")
        return [
            ArticleUnit(
                article_number="0",
                title="(intero testo)",
                text=text.strip(),
                content_hash=_hash(text),
            )
        ]

    articles: list[ArticleUnit] = []

    # Handle text before the first article (preamble)
    preamble = text[: matches[0].start()].strip()
    if preamble and len(preamble) > 50:
        articles.append(
            ArticleUnit(
                article_number="0",
                title="Preambolo",
                text=preamble,
                content_hash=_hash(preamble),
            )
        )

    for i, match in enumerate(matches):
        art_num = match.group(1).strip()
        title_fragment = match.group(2).strip()

        # Article body extends from this match to the next article (or end)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        # Title might be on the same line as "Art. N" or on the next line
        title = ""
        if title_fragment and not title_fragment[0].isdigit():
            title = title_fragment
        elif body:
            first_line = body.split("\n", 1)[0].strip()
            # Heuristic: if first line is short and doesn't start with a digit,
            # it's likely the article title
            if len(first_line) < 120 and first_line and not first_line[0].isdigit():
                title = first_line
                body = body[len(first_line):].strip()

        # Split body into commi (paragraphs)
        commi = _split_commi(body)

        articles.append(
            ArticleUnit(
                article_number=_normalize_article_number(art_num),
                title=title.rstrip("."),
                text=body,
                commi=commi,
                content_hash=_hash(body),
            )
        )

    logger.info("article_split_complete", articles_found=len(articles))
    return articles


def split_ccnl_sections(text: str) -> list[ArticleUnit]:
    """Split CCNL contract text by section AND article.

    CCNL contracts have a structure: Parte Normativa → Titoli → Articoli
    plus Parte Economica and Allegati.
    """
    # First split by major sections
    section_matches = list(_CCNL_SECTION_RE.finditer(text))

    if not section_matches:
        return split_by_article(text)

    all_articles: list[ArticleUnit] = []

    for i, match in enumerate(section_matches):
        section_name = match.group(1).strip()
        start = match.end()
        end = section_matches[i + 1].start() if i + 1 < len(section_matches) else len(text)
        section_text = text[start:end].strip()

        # Split each section by article
        section_articles = split_by_article(section_text)
        for art in section_articles:
            art.metadata["ccnl_section"] = section_name
        all_articles.extend(section_articles)

    return all_articles


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _split_commi(text: str) -> list[str]:
    """Split article body into numbered paragraphs (commi)."""
    matches = list(_COMMA_RE.finditer(text))
    if not matches:
        return [text] if text.strip() else []

    commi: list[str] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        commi.append(text[start:end].strip())
    return commi


def _normalize_article_number(raw: str) -> str:
    """Normalize article number: '1 - bis' → '1-bis', '143  quater' → '143-quater'."""
    return re.sub(r"\s*[-‐–]?\s*(bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)",
                  r"-\1", raw.strip(), flags=re.IGNORECASE)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
