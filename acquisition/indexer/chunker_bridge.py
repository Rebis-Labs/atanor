"""Bridge between the acquisition pipeline and ATANOR's existing chunking module.

Converts ArticleUnit objects into ChunkResult objects using domain-specific
chunking parameters, preferring article boundaries over blind token windowing.
"""

from __future__ import annotations

import uuid
from typing import Any

from acquisition.models.schemas import ArticleUnit
from src.ingestion.chunker import ChunkResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Default chunking params (overridden per-domain from domain_config.yaml)
_DEFAULT_CHUNK_SIZE = 800  # tokens
_DEFAULT_CHUNK_OVERLAP = 200  # tokens
_CHARS_PER_TOKEN = 4


def chunk_articles(
    articles: list[ArticleUnit],
    source_id: str,
    domain: str,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
    extra_metadata: dict[str, Any] | None = None,
) -> list[ChunkResult]:
    """Convert legislation ArticleUnit objects into ChunkResult objects.

    Strategy:
    - Short articles (≤ chunk_size tokens): keep as a single chunk.
    - Long articles: split by comma (paragraph) boundaries, respecting overlap.

    Each chunk inherits article-level metadata for precise attribution.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    max_chars = chunk_size * _CHARS_PER_TOKEN
    overlap_chars = chunk_overlap * _CHARS_PER_TOKEN

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    all_chunks: list[ChunkResult] = []
    global_index = 0

    for article in articles:
        article_meta = {
            "source_type": "legislation",
            "source_id": source_id,
            "domain": domain,
            "article_number": article.article_number,
            "article_title": article.title,
            **(extra_metadata or {}),
            **(article.metadata or {}),
        }

        text = article.text
        if not text.strip():
            continue

        if len(text) <= max_chars:
            # Short article — single chunk
            all_chunks.append(ChunkResult(
                text=text.strip(),
                chunk_id=f"acq_{source_id}_art{article.article_number}",
                chunk_index=global_index,
                char_start=0,
                char_end=len(text),
                parent_metadata=article_meta,
            ))
            global_index += 1
        else:
            # Long article — split
            raw_chunks = splitter.split_text(text)
            for part_idx, chunk_text in enumerate(raw_chunks):
                all_chunks.append(ChunkResult(
                    text=chunk_text.strip(),
                    chunk_id=f"acq_{source_id}_art{article.article_number}_p{part_idx + 1}",
                    chunk_index=global_index,
                    char_start=0,
                    char_end=len(chunk_text),
                    parent_metadata={
                        **article_meta,
                        "article_part": part_idx + 1,
                    },
                ))
                global_index += 1

    logger.info(
        "chunker_bridge_complete",
        source_id=source_id,
        articles=len(articles),
        chunks=len(all_chunks),
    )
    return all_chunks
