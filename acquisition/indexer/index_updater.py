"""Upsert and delete chunks in ATANOR's ChromaDB collections.

Handles both legislation (atanor_{domain}_{tenant}) and jurisprudence
(atanor_{domain}_{tenant}_juris) collections.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

import config as main_config
from acquisition.models.database import DocumentRegistry, get_session
from acquisition.models.schemas import ChangeDelta
from src.ingestion.chunker import ChunkResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_collection(
    domain_id: str,
    tenant_id: str = "default",
    *,
    jurisprudence: bool = False,
) -> chromadb.Collection:
    """Get or create a ChromaDB collection.

    Legislation: atanor_{domain_id}_{tenant_id}
    Jurisprudence: atanor_{domain_id}_{tenant_id}_juris
    """
    Path(main_config.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=main_config.CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    suffix = "_juris" if jurisprudence else ""
    name = f"atanor_{domain_id}_{tenant_id}{suffix}"
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def upsert_chunks(
    chunks: list[ChunkResult],
    domain_id: str,
    tenant_id: str = "default",
    *,
    jurisprudence: bool = False,
    delta: ChangeDelta | None = None,
) -> int:
    """Embed and upsert chunks into ChromaDB.

    If a ChangeDelta is provided, only chunks for added/modified articles
    are processed.  Old chunks for modified/deleted articles are removed first.

    Returns the number of chunks upserted.
    """
    from src.ingestion.embedder import _get_model

    collection = get_collection(domain_id, tenant_id, jurisprudence=jurisprudence)
    model = _get_model()

    # If delta provided, remove stale chunks first
    if delta:
        _remove_stale_chunks(collection, delta)
        # Filter chunks to only include added/modified articles
        changed_arts = set(delta.added_articles + delta.modified_articles)
        if changed_arts:
            chunks = [
                c for c in chunks
                if c.metadata.get("article_number", "") in changed_arts
                or c.metadata.get("chunk_type") in ("massima", "section")  # juris chunks pass through
            ]

    if not chunks:
        logger.info("no_chunks_to_upsert", domain=domain_id)
        return 0

    # Embed and upsert in batches
    batch_size = 100
    total = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

        collection.upsert(
            ids=[c.chunk_id for c in batch],
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=[c.metadata for c in batch],
        )
        total += len(batch)

    # Update document registry
    _update_registry(
        source_id=chunks[0].metadata.get("source_id", ""),
        domain=domain_id,
        collection_name=collection.name,
        chunk_count=total,
        jurisprudence=jurisprudence,
    )

    logger.info(
        "index_update_complete",
        domain=domain_id,
        collection=collection.name,
        chunks_upserted=total,
    )
    return total


def remove_source_chunks(
    source_id: str,
    domain_id: str,
    tenant_id: str = "default",
    *,
    jurisprudence: bool = False,
) -> int:
    """Remove all chunks for a given source_id from the collection."""
    collection = get_collection(domain_id, tenant_id, jurisprudence=jurisprudence)

    # ChromaDB where filter on metadata
    results = collection.get(
        where={"source_id": source_id},
        include=[],
    )
    ids = results["ids"]
    if ids:
        collection.delete(ids=ids)
        logger.info("source_chunks_removed", source_id=source_id, count=len(ids))
    return len(ids)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _remove_stale_chunks(collection: chromadb.Collection, delta: ChangeDelta) -> None:
    """Remove chunks for modified and deleted articles."""
    stale_articles = set(delta.modified_articles + delta.deleted_articles)
    if not stale_articles:
        return

    for art_num in stale_articles:
        results = collection.get(
            where={"article_number": art_num},
            include=[],
        )
        ids = results["ids"]
        if ids:
            collection.delete(ids=ids)

    logger.debug(
        "stale_chunks_removed",
        source_id=delta.source_id,
        articles=len(stale_articles),
    )


def _update_registry(
    source_id: str,
    domain: str,
    collection_name: str,
    chunk_count: int,
    jurisprudence: bool,
) -> None:
    """Update the document registry after indexing."""
    if not source_id:
        return

    session = get_session()
    try:
        row = session.query(DocumentRegistry).filter_by(source_id=source_id).first()
        if row:
            row.chunk_count = chunk_count
            row.collection_name = collection_name
            row.last_crawled = datetime.now(UTC)
        else:
            session.add(DocumentRegistry(
                source_id=source_id,
                domain=domain,
                source_type="jurisprudence" if jurisprudence else "legislation",
                chunk_count=chunk_count,
                collection_name=collection_name,
                last_crawled=datetime.now(UTC),
            ))
        session.commit()
    finally:
        session.close()
