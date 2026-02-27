"""Text chunking with token-aware splitting and Jaccard deduplication."""

import uuid
from typing import Any

from config import CHUNK_OVERLAP, CHUNK_SIZE, DEDUP_THRESHOLD
from src.ingestion.loader import PageDocument
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ChunkResult:
    """A single text chunk with full lineage metadata."""

    def __init__(
        self,
        text: str,
        chunk_id: str,
        chunk_index: int,
        char_start: int,
        char_end: int,
        parent_metadata: dict[str, Any],
    ) -> None:
        self.text = text
        self.chunk_id = chunk_id
        self.metadata = {
            **parent_metadata,
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "char_start": char_start,
            "char_end": char_end,
        }

    def __repr__(self) -> str:
        return f"<ChunkResult id={self.chunk_id[:8]} len={len(self.text)}>"


def _tokenize(text: str) -> set[str]:
    """Simple whitespace tokeniser for Jaccard similarity."""
    return set(text.lower().split())


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _deduplicate(chunks: list[ChunkResult], threshold: float) -> list[ChunkResult]:
    """
    Remove chunks whose token-set Jaccard similarity with any earlier kept chunk
    exceeds *threshold*. Keeps the first occurrence.
    """
    kept: list[ChunkResult] = []
    kept_tokens: list[set[str]] = []

    for chunk in chunks:
        tokens = _tokenize(chunk.text)
        duplicate = any(_jaccard(tokens, kt) >= threshold for kt in kept_tokens)
        if not duplicate:
            kept.append(chunk)
            kept_tokens.append(tokens)

    return kept


def _group_pages_by_source(pages: list[PageDocument]) -> dict[str, list[PageDocument]]:
    """Group pages by source_file, preserving order."""
    groups: dict[str, list[PageDocument]] = {}
    for page in pages:
        key = page.metadata["source_file"]
        groups.setdefault(key, []).append(page)
    return groups


def _find_page_for_offset(
    offset: int,
    page_boundaries: list[tuple[int, PageDocument]],
) -> PageDocument:
    """Given a character offset in the joined text, find which page it belongs to."""
    for i, (boundary_start, page) in enumerate(page_boundaries):
        next_start = (
            page_boundaries[i + 1][0]
            if i + 1 < len(page_boundaries)
            else float("inf")
        )
        if boundary_start <= offset < next_start:
            return page
    return page_boundaries[-1][1]


def chunk_documents(
    pages: list[PageDocument],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    dedup_threshold: float = DEDUP_THRESHOLD,
) -> list[ChunkResult]:
    """
    Split a list of PageDocuments into overlapping chunks.

    Pages from the same source document are joined before splitting so that
    articles spanning page boundaries are not fragmented. Page-number metadata
    is preserved by mapping chunk offsets back to the original pages.

    Args:
        pages: Extracted page documents from the loader.
        chunk_size: Target chunk size in tokens.
        chunk_overlap: Overlap between adjacent chunks in tokens.
        dedup_threshold: Jaccard threshold above which a chunk is a duplicate.

    Returns:
        Deduplicated list of ChunkResult objects.
    """
    # Lazy import to avoid triggering transformers at module level
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: PLC0415

    # Approximate: 1 token ≈ 4 characters for English/Italian mixed text
    # Legal-document-aware separators: prefer splitting at article/section
    # boundaries before falling back to generic paragraph/sentence splits.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size * 4,
        chunk_overlap=chunk_overlap * 4,
        separators=[
            "\nTITOLO ",   # title boundaries (e.g. "TITOLO IV RAPPORTO DI LAVORO")
            "\nCapo ",     # chapter boundaries (e.g. "Capo I Costituzione...")
            "\nArt. ",     # article boundaries (most common in legal text)
            "\nArt.",      # article without space (D.Lgs. format)
            "\n\n",        # double newline (paragraph)
            "\n",          # single newline
            ". ",          # sentence
            " ",           # word
            "",            # character (last resort)
        ],
        length_function=len,
    )

    all_chunks: list[ChunkResult] = []
    global_index = 0

    # Group pages by source document and join them before splitting
    for source_file, doc_pages in _group_pages_by_source(pages).items():
        # Build joined text and track page boundaries
        joined_text = ""
        page_boundaries: list[tuple[int, PageDocument]] = []
        for page in doc_pages:
            page_boundaries.append((len(joined_text), page))
            joined_text += page.text + "\n"

        raw_chunks = splitter.split_text(joined_text)
        char_cursor = 0

        for raw_text in raw_chunks:
            # Locate approximate char offsets within the joined text
            start = joined_text.find(raw_text[:40], char_cursor)
            if start == -1:
                start = char_cursor
            end = start + len(raw_text)
            char_cursor = max(char_cursor, start + 1)

            # Map offset back to the original page
            page = _find_page_for_offset(start, page_boundaries)

            chunk = ChunkResult(
                text=raw_text,
                chunk_id=str(uuid.uuid4()),
                chunk_index=global_index,
                char_start=start,
                char_end=end,
                parent_metadata=page.metadata,
            )
            all_chunks.append(chunk)
            global_index += 1

    total_before = len(all_chunks)
    all_chunks = _deduplicate(all_chunks, dedup_threshold)
    duplicates_removed = total_before - len(all_chunks)

    avg_size = (
        sum(len(c.text) for c in all_chunks) / len(all_chunks) if all_chunks else 0
    )
    logger.info(
        "chunking_complete",
        total_chunks=len(all_chunks),
        duplicates_removed=duplicates_removed,
        avg_chunk_chars=round(avg_size),
    )
    return all_chunks
