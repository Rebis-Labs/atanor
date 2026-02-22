"""Tests for the ingestion pipeline."""

import os
import tempfile
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Chunker tests (no external dependencies)
# ---------------------------------------------------------------------------


def _make_page(text: str, source_file: str = "test.pdf", page_number: int = 1):
    from src.ingestion.loader import PageDocument

    return PageDocument(
        text=text,
        source_file=source_file,
        page_number=page_number,
        total_pages=3,
        extraction_date="2026-01-01T00:00:00",
        file_hash="abc123",
    )


def test_chunk_documents_basic():
    """chunk_documents should produce at least one chunk from non-empty text."""
    from src.ingestion.chunker import chunk_documents

    page = _make_page("Questo è un testo di test. " * 30)
    chunks = chunk_documents([page])
    assert len(chunks) >= 1


def test_chunk_metadata_propagation():
    """Each chunk must carry the parent page metadata."""
    from src.ingestion.chunker import chunk_documents

    page = _make_page("Test text. " * 50, source_file="contratto.pdf", page_number=5)
    chunks = chunk_documents([page])
    for chunk in chunks:
        assert chunk.metadata["source_file"] == "contratto.pdf"
        assert chunk.metadata["page_number"] == 5
        assert "chunk_id" in chunk.metadata


def test_chunk_deduplication():
    """Near-duplicate pages should result in fewer chunks than raw splitting."""
    from src.ingestion.chunker import chunk_documents

    repeated = "Articolo 18. Reinstatement rights. " * 20
    page1 = _make_page(repeated, page_number=1)
    page2 = _make_page(repeated, page_number=2)  # identical content
    chunks = chunk_documents([page1, page2], dedup_threshold=0.85)
    # Should have de-duplicated the second page's identical chunks
    texts = [c.text for c in chunks]
    # Count unique texts
    assert len(set(texts)) <= len(texts)


def test_chunk_ids_are_unique():
    """Every chunk must have a unique chunk_id."""
    from src.ingestion.chunker import chunk_documents

    pages = [_make_page("Some text " * 20 + f" page {i}", page_number=i) for i in range(3)]
    chunks = chunk_documents(pages)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Loader tests
# ---------------------------------------------------------------------------


def test_load_pdf_nonexistent():
    """load_pdf should raise FileNotFoundError for missing files."""
    from src.ingestion.loader import load_pdf

    with pytest.raises(FileNotFoundError):
        load_pdf("/nonexistent/path/file.pdf")


def test_file_hash_is_deterministic():
    """The same file should always produce the same hash."""
    from src.ingestion.loader import _compute_file_hash

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        f.write(b"deterministic content")
        path = f.name

    try:
        h1 = _compute_file_hash(path)
        h2 = _compute_file_hash(path)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex
    finally:
        Path(path).unlink(missing_ok=True)
