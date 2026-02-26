"""Dual-strategy chunker for jurisprudence (sentenze).

Strategy A — Massima-centric: one short chunk per judgment containing
    only the massima (legal principle summary).  This is the primary
    retrieval target.

Strategy B — Section-centric: chunk the judgment by logical section
    (intestazione, svolgimento, motivi, dispositivo).  These are
    follow-up targets for deep reading after finding the massima.
"""

from __future__ import annotations

import uuid
from typing import Any

from acquisition.models.schemas import JudgmentParsed, MassimaResult
from src.ingestion.chunker import ChunkResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Max tokens per massima chunk (approx: 1 token ≈ 4 chars)
_MASSIMA_MAX_CHARS = 1200  # ~300 tokens

# Max chars per section chunk before sub-splitting
_SECTION_MAX_CHARS = 3200  # ~800 tokens
_SECTION_OVERLAP_CHARS = 480  # ~120 tokens


def chunk_judgment(
    parsed: JudgmentParsed,
    massima: MassimaResult | None = None,
) -> list[ChunkResult]:
    """Produce both massima and section chunks for a parsed judgment.

    Returns a list of ChunkResult objects compatible with ATANOR's
    existing embedding pipeline.
    """
    chunks: list[ChunkResult] = []

    base_meta = _build_base_metadata(parsed)

    # Strategy A: massima chunk
    massima_chunk = _create_massima_chunk(parsed, massima, base_meta)
    if massima_chunk:
        chunks.append(massima_chunk)

    # Strategy B: section chunks
    section_chunks = _create_section_chunks(parsed, base_meta)
    chunks.extend(section_chunks)

    logger.info(
        "judgment_chunked",
        judgment_id=parsed.judgment_id,
        massima_chunks=1 if massima_chunk else 0,
        section_chunks=len(section_chunks),
    )
    return chunks


# ---------------------------------------------------------------------------
# Strategy A: Massima
# ---------------------------------------------------------------------------


def _create_massima_chunk(
    parsed: JudgmentParsed,
    massima: MassimaResult | None,
    base_meta: dict[str, Any],
) -> ChunkResult | None:
    """Create the massima chunk (primary retrieval target)."""
    text = ""

    if massima and massima.text:
        text = massima.text
    elif parsed.raw.has_official_massima and parsed.raw.official_massima:
        text = parsed.raw.official_massima
    else:
        # No massima available — use first ~300 tokens of motivi or full text
        motivi = parsed.sections.get("motivi", "")
        if motivi:
            text = motivi[:_MASSIMA_MAX_CHARS]
        else:
            text = parsed.raw.full_text[:_MASSIMA_MAX_CHARS]

    if not text or len(text.strip()) < 20:
        return None

    text = text[:_MASSIMA_MAX_CHARS]

    meta = {
        **base_meta,
        "chunk_type": "massima",
        "is_official_massima": bool(
            (massima and massima.is_official)
            or parsed.raw.has_official_massima
        ),
        "articoli_citati": [
            f"{a.atto}.{a.articolo}" for a in parsed.articoli_citati
        ],
        "sentenze_citate": [
            f"{s.court} n. {s.number}/{s.year}" for s in parsed.sentenze_citate
        ],
    }

    return ChunkResult(
        text=text.strip(),
        chunk_id=f"juris_{parsed.judgment_id}_massima",
        chunk_index=0,
        char_start=0,
        char_end=len(text),
        parent_metadata=meta,
    )


# ---------------------------------------------------------------------------
# Strategy B: Section chunks
# ---------------------------------------------------------------------------


def _create_section_chunks(
    parsed: JudgmentParsed,
    base_meta: dict[str, Any],
) -> list[ChunkResult]:
    """Create section-level chunks for deep reading."""
    chunks: list[ChunkResult] = []
    chunk_index = 1  # 0 is reserved for massima

    section_order = ["intestazione", "svolgimento", "motivi", "dispositivo", "testo_integrale"]

    for section_name in section_order:
        text = parsed.sections.get(section_name, "")
        if not text or len(text.strip()) < 30:
            continue

        if len(text) <= _SECTION_MAX_CHARS:
            # Single chunk for this section
            meta = {
                **base_meta,
                "chunk_type": "section",
                "section_name": section_name,
            }
            chunks.append(ChunkResult(
                text=text.strip(),
                chunk_id=f"juris_{parsed.judgment_id}_{section_name}",
                chunk_index=chunk_index,
                char_start=0,
                char_end=len(text),
                parent_metadata=meta,
            ))
            chunk_index += 1
        else:
            # Sub-split long sections at paragraph boundaries
            sub_chunks = _split_long_section(text, section_name, parsed.judgment_id, base_meta)
            for sc in sub_chunks:
                sc.metadata["chunk_index"] = chunk_index
                chunk_index += 1
            chunks.extend(sub_chunks)

    return chunks


def _split_long_section(
    text: str,
    section_name: str,
    judgment_id: str,
    base_meta: dict[str, Any],
) -> list[ChunkResult]:
    """Split a long section into overlapping chunks at paragraph boundaries."""
    paragraphs = text.split("\n\n")
    chunks: list[ChunkResult] = []
    current = ""
    part = 1
    char_pos = 0

    for para in paragraphs:
        if len(current) + len(para) + 2 > _SECTION_MAX_CHARS and current:
            meta = {
                **base_meta,
                "chunk_type": "section",
                "section_name": section_name,
                "section_part": part,
            }
            chunks.append(ChunkResult(
                text=current.strip(),
                chunk_id=f"juris_{judgment_id}_{section_name}_{part}",
                chunk_index=0,  # will be reassigned by caller
                char_start=char_pos,
                char_end=char_pos + len(current),
                parent_metadata=meta,
            ))
            # Overlap: keep last portion of current
            overlap_text = current[-_SECTION_OVERLAP_CHARS:] if len(current) > _SECTION_OVERLAP_CHARS else ""
            char_pos += len(current) - len(overlap_text)
            current = overlap_text
            part += 1

        current += ("\n\n" if current else "") + para

    # Final chunk
    if current.strip():
        meta = {
            **base_meta,
            "chunk_type": "section",
            "section_name": section_name,
            "section_part": part,
        }
        chunks.append(ChunkResult(
            text=current.strip(),
            chunk_id=f"juris_{judgment_id}_{section_name}_{part}",
            chunk_index=0,
            char_start=char_pos,
            char_end=char_pos + len(current),
            parent_metadata=meta,
        ))

    return chunks


# ---------------------------------------------------------------------------
# Metadata builder
# ---------------------------------------------------------------------------


def _build_base_metadata(parsed: JudgmentParsed) -> dict[str, Any]:
    """Build metadata dict shared across all chunks of a judgment."""
    raw = parsed.raw
    return {
        "source_type": "jurisprudence",
        "judgment_id": parsed.judgment_id,
        "court": raw.court,
        "court_section": raw.court_section or "",
        "judgment_type": raw.judgment_type,
        "number": raw.number,
        "year": raw.year,
        "date_published": raw.date_published.isoformat() if raw.date_published else "",
        "materia": raw.materia or "",
        "esito": raw.esito or "",
        "source": raw.source,
    }
