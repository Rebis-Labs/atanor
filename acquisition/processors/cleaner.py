"""Italian legal text cleaning pipeline.

Normalizes text extracted from legislation and case law to produce
clean, consistent input for the chunking stage.
"""

from __future__ import annotations

import re

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Header / footer noise patterns
# ---------------------------------------------------------------------------
_HEADER_PATTERNS = [
    re.compile(r"^Gazzetta Ufficiale.*$", re.MULTILINE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$", re.MULTILINE),  # page numbers like " - 12 - "
    re.compile(r"^Pagina\s+\d+\s+di\s+\d+\s*$", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$", re.MULTILINE),  # bare page numbers on their own line
    re.compile(r"^={3,}$", re.MULTILINE),  # decorative separators
]

# Editorial annotations from Normattiva (marked with special patterns)
_EDITORIAL_PATTERNS = [
    re.compile(r"\(\(.*?\)\)", re.DOTALL),  # Normattiva editorial notes in (( ))
    re.compile(r"\[\[.*?\]\]", re.DOTALL),  # editorial notes in [[ ]]
]

# Common OCR artifacts in Italian legal text
_OCR_FIXES = [
    (re.compile(r"l\s*['ʼ']\s*"), "l'"),
    (re.compile(r"d\s*['ʼ']\s*"), "d'"),
    (re.compile(r"dell\s*['ʼ']\s*"), "dell'"),
    (re.compile(r"all\s*['ʼ']\s*"), "all'"),
    (re.compile(r"nell\s*['ʼ']\s*"), "nell'"),
    (re.compile(r"sull\s*['ʼ']\s*"), "sull'"),
    (re.compile(r"un\s*['ʼ']\s*"), "un'"),
    (re.compile(r"(?<!\w)n\.\s*(\d)"), r"n. \1"),  # "n.1" → "n. 1"
]

# Whitespace normalization
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_MULTI_SPACES = re.compile(r"[ \t]{2,}")


def clean_legal_text(
    text: str,
    *,
    remove_headers: bool = True,
    remove_editorial: bool = True,
    fix_ocr: bool = True,
    normalize_whitespace: bool = True,
) -> str:
    """Clean Italian legal text for indexing.

    Args:
        text: Raw extracted text.
        remove_headers: Strip page headers/footers and numbers.
        remove_editorial: Remove Normattiva editorial annotations.
        fix_ocr: Fix common OCR artifacts in Italian text.
        normalize_whitespace: Collapse excess whitespace while
            preserving paragraph breaks.

    Returns:
        Cleaned text ready for chunking.
    """
    if not text:
        return text

    if remove_headers:
        for pat in _HEADER_PATTERNS:
            text = pat.sub("", text)

    if remove_editorial:
        for pat in _EDITORIAL_PATTERNS:
            text = pat.sub("", text)

    if fix_ocr:
        for pat, repl in _OCR_FIXES:
            text = pat.sub(repl, text)

    if normalize_whitespace:
        text = _MULTI_SPACES.sub(" ", text)
        text = _MULTI_BLANK_LINES.sub("\n\n", text)

    # Final strip
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines).strip()

    return text


def clean_judgment_text(text: str) -> str:
    """Specialized cleaning for court decision text.

    Preserves more structure than legislation cleaning (paragraph
    numbering, section headers) because judgments are narrative.
    """
    if not text:
        return text

    # Remove headers/footers
    for pat in _HEADER_PATTERNS:
        text = pat.sub("", text)

    # Fix OCR
    for pat, repl in _OCR_FIXES:
        text = pat.sub(repl, text)

    # Normalize whitespace but keep section-indicating blank lines
    text = _MULTI_SPACES.sub(" ", text)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)

    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()
