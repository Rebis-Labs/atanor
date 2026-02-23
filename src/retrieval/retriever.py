"""Hybrid retrieval: dense (ChromaDB) + sparse (BM25) fused with RRF."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Module-level caches
_model: Optional[Any] = None


def _get_model() -> Any:
    """Lazy-load SentenceTransformer to avoid triggering transformers import at module level."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # lazy import
        import src.utils.torch_compat  # noqa: F401 — patch torch.load CVE check for torch <2.6
        _model = SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE)
    return _model


@dataclass
class RetrievalResult:
    """A single retrieved document with provenance."""

    text: str
    metadata: dict[str, Any]
    retrieval_score: float
    retrieval_method: str  # 'dense' | 'sparse' | 'both'

    @property
    def source_file(self) -> str:
        return self.metadata.get("source_file", "unknown")

    @property
    def page_number(self) -> int:
        return self.metadata.get("page_number", 0)

    @property
    def chunk_id(self) -> str:
        return self.metadata.get("chunk_id", "")


def _get_collection(domain_id: str, tenant_id: str) -> chromadb.Collection:
    Path(config.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    name = f"atanor_{domain_id}_{tenant_id}"
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def _dense_retrieve(
    query: str,
    collection: chromadb.Collection,
    top_k: int,
) -> list[tuple[str, dict, float]]:
    """
    Dense retrieval via ChromaDB cosine similarity.

    Returns list of (text, metadata, score) tuples ordered by similarity.
    """
    model = _get_model()
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    # ChromaDB cosine distance: similarity = 1 - distance
    distances = results["distances"][0]
    scores = [1.0 - d for d in distances]

    return list(zip(docs, metas, scores))


def _sparse_retrieve(
    query: str,
    all_docs: list[str],
    all_metas: list[dict],
    top_k: int,
) -> list[tuple[str, dict, float]]:
    """
    Sparse retrieval via BM25Okapi.

    Tokenises both corpus and query by whitespace. Returns top-k ranked results.
    """
    tokenised_corpus = [d.lower().split() for d in all_docs]
    bm25 = BM25Okapi(tokenised_corpus)
    tokenised_query = query.lower().split()
    scores = bm25.get_scores(tokenised_query)

    ranked = sorted(
        zip(all_docs, all_metas, scores),
        key=lambda x: x[2],
        reverse=True,
    )
    return ranked[:top_k]


def _reciprocal_rank_fusion(
    dense_results: list[tuple[str, dict, float]],
    sparse_results: list[tuple[str, dict, float]],
    k: int = config.RRF_K,
    top_n: int = config.TOP_K_FINAL,
) -> list[RetrievalResult]:
    """
    Merge dense and sparse results using Reciprocal Rank Fusion.

    score(d) = Σ_i  1 / (k + rank_i(d))
    where ranks are 1-indexed and only assigned when the document appears.
    """
    # Map chunk_id → cumulative RRF score and method tracking
    rrf_scores: dict[str, float] = {}
    method_tracker: dict[str, set[str]] = {}
    doc_registry: dict[str, tuple[str, dict]] = {}  # chunk_id → (text, meta)

    def _chunk_key(text: str, meta: dict) -> str:
        return meta.get("chunk_id") or text[:64]

    for rank, (text, meta, _) in enumerate(dense_results, start=1):
        key = _chunk_key(text, meta)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
        method_tracker.setdefault(key, set()).add("dense")
        doc_registry[key] = (text, meta)

    for rank, (text, meta, _) in enumerate(sparse_results, start=1):
        key = _chunk_key(text, meta)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
        method_tracker.setdefault(key, set()).add("sparse")
        doc_registry[key] = (text, meta)

    sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_n]

    results = []
    for key in sorted_keys:
        text, meta = doc_registry[key]
        methods = method_tracker[key]
        method_label = "both" if len(methods) > 1 else next(iter(methods))
        results.append(
            RetrievalResult(
                text=text,
                metadata=meta,
                retrieval_score=round(rrf_scores[key], 6),
                retrieval_method=method_label,
            )
        )
    return results


class HybridRetriever:
    """
    Domain-aware hybrid retriever combining dense + BM25 + RRF.

    Re-loads the full corpus from ChromaDB on each retrieve call for BM25
    (acceptable at document scale; can be cached as an optimization).
    """

    def __init__(self, domain_id: str, tenant_id: str = "default") -> None:
        self.domain_id = domain_id
        self.tenant_id = tenant_id
        self._collection: Optional[chromadb.Collection] = None

    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            self._collection = _get_collection(self.domain_id, self.tenant_id)
        return self._collection

    def switch_domain(self, domain_id: str, tenant_id: str = "default") -> None:
        """Hot-swap the active domain/tenant without recreating the retriever."""
        self.domain_id = domain_id
        self.tenant_id = tenant_id
        self._collection = None

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
        top_n: int = config.TOP_K_FINAL,
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-n most relevant chunks for *query* using hybrid RRF.

        Args:
            query: The user's question (possibly rewritten).
            top_k: Candidates per retriever before fusion.
            top_n: Final number of documents to return.

        Returns:
            Sorted list of RetrievalResult objects (best first).
        """
        n_docs = self.collection.count()
        if n_docs == 0:
            logger.warning("empty_collection", domain=self.domain_id, tenant=self.tenant_id)
            return []

        # --- Dense retrieval ---
        dense = _dense_retrieve(query, self.collection, top_k)

        # --- Fetch full corpus for BM25 ---
        corpus_raw = self.collection.get(include=["documents", "metadatas"])
        all_texts = corpus_raw["documents"]
        all_metas = corpus_raw["metadatas"]

        # --- Sparse retrieval ---
        sparse = _sparse_retrieve(query, all_texts, all_metas, top_k)

        # --- Fuse ---
        fused = _reciprocal_rank_fusion(dense, sparse, k=config.RRF_K, top_n=top_n)

        logger.info(
            "retrieval_complete",
            query_preview=query[:60],
            dense_hits=len(dense),
            sparse_hits=len(sparse),
            fused_returned=len(fused),
        )
        return fused
