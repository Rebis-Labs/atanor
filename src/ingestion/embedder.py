"""Embedding pipeline: BAAI/bge-m3 → ChromaDB (local, private, idempotent)."""

import time
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings
from tqdm import tqdm

import config
from src.ingestion.chunker import ChunkResult, chunk_documents
from src.ingestion.loader import PageDocument, load_directory, load_pdf
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Module-level model cache — loaded once per process
_model: Optional[Any] = None


def _get_model():
    """Load and cache the BAAI/bge-m3 embedding model (lazy import)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # lazy import
        import src.utils.torch_compat  # noqa: F401 — patch torch.load CVE check for torch <2.6
        logger.info("loading_embedding_model", model=config.EMBEDDING_MODEL)
        _model = SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE)
        logger.info("embedding_model_loaded", model=config.EMBEDDING_MODEL)
    return _model


def _get_collection(
    domain_id: str,
    tenant_id: str = "default",
) -> chromadb.Collection:
    """
    Return (or create) the ChromaDB collection for a given domain + tenant.

    Collection naming: atanor_{domain_id}_{tenant_id}
    """
    Path(config.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    collection_name = f"atanor_{domain_id}_{tenant_id}"
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def _already_ingested(collection: chromadb.Collection, file_hash: str) -> bool:
    """Check whether documents with this file hash are already in the collection."""
    results = collection.get(where={"file_hash": file_hash}, limit=1)
    return len(results["ids"]) > 0


def embed_chunks(
    chunks: list[ChunkResult],
    domain_id: str,
    tenant_id: str = "default",
    batch_size: int = 100,
) -> int:
    """
    Embed a list of ChunkResult objects and store them in ChromaDB.

    Skips chunks whose file_hash is already present (idempotent).

    Args:
        chunks: Chunks to embed.
        domain_id: Domain identifier (e.g. 'labor_law').
        tenant_id: Tenant identifier for collection isolation.
        batch_size: Number of chunks to embed per batch.

    Returns:
        Number of new chunks actually stored.
    """
    if not chunks:
        return 0

    model = _get_model()
    collection = _get_collection(domain_id, tenant_id)

    # Group chunks by file_hash and skip files already ingested
    new_chunks: list[ChunkResult] = []
    seen_hashes: set[str] = set()
    for chunk in chunks:
        h = chunk.metadata.get("file_hash", "")
        if h in seen_hashes:
            new_chunks.append(chunk)
            continue
        if _already_ingested(collection, h):
            logger.info("file_already_ingested", file_hash=h[:8])
            seen_hashes.add(h)
        else:
            seen_hashes.add(h)
            new_chunks.append(chunk)

    if not new_chunks:
        logger.info("all_files_already_ingested")
        return 0

    stored = 0
    for i in tqdm(range(0, len(new_chunks), batch_size), desc="Embedding batches"):
        batch = new_chunks[i : i + batch_size]
        texts = [c.text for c in batch]

        t0 = time.time()
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        elapsed = time.time() - t0

        collection.add(
            ids=[c.chunk_id for c in batch],
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=[c.metadata for c in batch],
        )
        stored += len(batch)
        logger.debug(
            "batch_embedded",
            batch_size=len(batch),
            elapsed_s=round(elapsed, 2),
        )

    logger.info(
        "embedding_complete",
        collection=collection.name,
        chunks_stored=stored,
    )
    return stored


def ingest_file(
    file_path: str,
    domain_id: str,
    tenant_id: str = "default",
    uploaded_by: str = "system",
    original_filename: Optional[str] = None,
) -> dict:
    """
    Full ingestion pipeline for a single PDF: load → chunk → embed.

    Returns a summary dict with pages, chunks, and duplicates_skipped.
    """
    pages: list[PageDocument] = load_pdf(
        file_path, uploaded_by=uploaded_by, domain=domain_id,
        original_filename=original_filename,
    )
    chunks = chunk_documents(pages)
    stored = embed_chunks(chunks, domain_id=domain_id, tenant_id=tenant_id)

    return {
        "file": file_path,
        "pages_extracted": len(pages),
        "chunks_created": len(chunks),
        "chunks_stored": stored,
        "chunks_skipped": len(chunks) - stored,
    }


def ingest_directory(
    directory: str,
    domain_id: str,
    tenant_id: str = "default",
    uploaded_by: str = "system",
) -> dict:
    """
    Full ingestion pipeline for all PDFs in a directory.

    Returns an aggregate summary dict.
    """
    pages = load_directory(directory, uploaded_by=uploaded_by, domain=domain_id)
    if not pages:
        return {"pages_extracted": 0, "chunks_created": 0, "chunks_stored": 0}

    chunks = chunk_documents(pages)
    stored = embed_chunks(chunks, domain_id=domain_id, tenant_id=tenant_id)

    return {
        "directory": directory,
        "pages_extracted": len(pages),
        "chunks_created": len(chunks),
        "chunks_stored": stored,
        "chunks_skipped": len(chunks) - stored,
    }
