"""Dual-collection retriever: queries both legislation and jurisprudence.

Extends ATANOR's HybridRetriever to support multi-collection queries.
This module lives in acquisition/ to avoid modifying src/retrieval/retriever.py
(owned by the core-improvements branch). At merge time, the CRAG graph can
import DualCollectionRetriever as a drop-in replacement.

Usage:
    retriever = DualCollectionRetriever("criminal_law", include_jurisprudence=True)
    results = retriever.retrieve("Come si applica l'art. 2043 c.c.?")
    # Results include both legislation chunks and jurisprudence massime/sections
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import chromadb
from chromadb.config import Settings

import config
from src.retrieval.retriever import (
    HybridRetriever,
    RetrievalResult,
    _dense_retrieve,
    _get_collection,
    _reciprocal_rank_fusion,
    _sparse_retrieve,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_juris_collection(domain_id: str, tenant_id: str) -> chromadb.Collection:
    """Get the jurisprudence collection for a domain."""
    Path(config.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    name = f"atanor_{domain_id}_{tenant_id}_juris"
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


class DualCollectionRetriever(HybridRetriever):
    """Extends HybridRetriever to query both legislation and jurisprudence collections.

    The `sources` parameter controls which collections to query:
    - 'legislation': only the legislation collection (default HybridRetriever behavior)
    - 'jurisprudence': only the _juris collection
    - 'both': query both and merge with RRF (default)
    """

    def __init__(
        self,
        domain_id: str,
        tenant_id: str = "default",
        *,
        include_jurisprudence: bool = True,
    ) -> None:
        super().__init__(domain_id, tenant_id)
        self.include_jurisprudence = include_jurisprudence
        self._juris_collection: Optional[chromadb.Collection] = None

    @property
    def juris_collection(self) -> chromadb.Collection:
        if self._juris_collection is None:
            self._juris_collection = _get_juris_collection(self.domain_id, self.tenant_id)
        return self._juris_collection

    def switch_domain(self, domain_id: str, tenant_id: str = "default") -> None:
        super().switch_domain(domain_id, tenant_id)
        self._juris_collection = None

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
        top_n: int = config.TOP_K_FINAL,
        *,
        sources: Literal["legislation", "jurisprudence", "both"] = "both",
    ) -> list[RetrievalResult]:
        """Retrieve from legislation, jurisprudence, or both collections.

        Args:
            query: The user's question.
            top_k: Candidates per retriever per collection.
            top_n: Final number of documents to return.
            sources: Which collections to query.

        Returns:
            Sorted list of RetrievalResult objects (best first).
        """
        all_dense: list[tuple[str, dict, float]] = []
        all_sparse: list[tuple[str, dict, float]] = []

        # Legislation collection
        if sources in ("legislation", "both"):
            leg_results = self._retrieve_from_collection(
                query, self.collection, top_k, "legislation",
            )
            all_dense.extend(leg_results["dense"])
            all_sparse.extend(leg_results["sparse"])

        # Jurisprudence collection
        if self.include_jurisprudence and sources in ("jurisprudence", "both"):
            juris_count = self.juris_collection.count()
            if juris_count > 0:
                juris_results = self._retrieve_from_collection(
                    query, self.juris_collection, top_k, "jurisprudence",
                )
                all_dense.extend(juris_results["dense"])
                all_sparse.extend(juris_results["sparse"])
            else:
                logger.debug(
                    "juris_collection_empty",
                    domain=self.domain_id,
                )

        if not all_dense and not all_sparse:
            logger.warning(
                "dual_retriever_empty",
                domain=self.domain_id,
                sources=sources,
            )
            return []

        # Fuse all results together with RRF
        fused = _reciprocal_rank_fusion(
            all_dense, all_sparse, k=config.RRF_K, top_n=top_n,
        )

        logger.info(
            "dual_retrieval_complete",
            query_preview=query[:60],
            sources=sources,
            dense_total=len(all_dense),
            sparse_total=len(all_sparse),
            fused_returned=len(fused),
        )
        return fused

    def retrieve_by_judgment_id(
        self,
        judgment_id: str,
        chunk_type: str | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve all chunks for a specific judgment (for deep-reading follow-up).

        This enables the two-stage retrieval pattern:
        1. User asks a question → retriever finds massima chunks
        2. User asks to "approfondire" → retrieve motivi/section chunks by judgment_id
        """
        where_filter: dict[str, Any] = {"judgment_id": judgment_id}
        if chunk_type:
            where_filter = {
                "$and": [
                    {"judgment_id": judgment_id},
                    {"chunk_type": chunk_type},
                ]
            }

        try:
            results = self.juris_collection.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.warning("judgment_lookup_failed", judgment_id=judgment_id, error=str(exc))
            return []

        retrieval_results = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            retrieval_results.append(
                RetrievalResult(
                    text=doc,
                    metadata=meta,
                    retrieval_score=1.0,  # direct lookup, no scoring
                    retrieval_method="judgment_id_lookup",
                )
            )

        return retrieval_results

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _retrieve_from_collection(
        query: str,
        collection: chromadb.Collection,
        top_k: int,
        source_label: str,
    ) -> dict[str, list[tuple[str, dict, float]]]:
        """Run dense + sparse retrieval on a single collection."""
        dense = _dense_retrieve(query, collection, top_k)

        corpus_raw = collection.get(include=["documents", "metadatas"])
        all_texts = corpus_raw["documents"]
        all_metas = corpus_raw["metadatas"]

        sparse = _sparse_retrieve(query, all_texts, all_metas, top_k)

        # Tag each result with source_type so we know where it came from
        dense_tagged = [
            (text, {**meta, "source_type": meta.get("source_type", source_label)}, score)
            for text, meta, score in dense
        ]
        sparse_tagged = [
            (text, {**meta, "source_type": meta.get("source_type", source_label)}, score)
            for text, meta, score in sparse
        ]

        return {"dense": dense_tagged, "sparse": sparse_tagged}
