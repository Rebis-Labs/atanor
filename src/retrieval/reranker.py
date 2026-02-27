"""Cross-encoder reranker (optional, enabled via config.ENABLE_RERANKER)."""

from typing import Any, Optional

import config
from src.retrieval.retriever import RetrievalResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

_reranker: Optional[Any] = None


def _get_reranker() -> Any:
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder  # lazy import
        logger.info("loading_reranker", model=config.RERANKER_MODEL)
        _reranker = CrossEncoder(config.RERANKER_MODEL)
    return _reranker


def rerank(
    query: str,
    results: list[RetrievalResult],
    top_n: int = config.TOP_K_FINAL,
) -> list[RetrievalResult]:
    """
    Rerank *results* using a cross-encoder model.

    If ENABLE_RERANKER is False (default), returns the input unchanged.

    Args:
        query: The user's question.
        results: Candidate documents from the hybrid retriever.
        top_n: Number of documents to return after reranking.

    Returns:
        Reranked (and possibly truncated) list of RetrievalResult objects.
    """
    if not config.ENABLE_RERANKER or not results:
        return results[:top_n]

    reranker = _get_reranker()
    pairs = [[query, r.text] for r in results]
    scores = reranker.predict(pairs)

    reranked = sorted(
        zip(results, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    threshold = config.RERANKER_SCORE_THRESHOLD
    final = []
    for result, score in reranked[:top_n]:
        if float(score) < threshold:
            continue
        result.retrieval_score = float(score)
        final.append(result)

    # Always keep at least 1 document (the highest-scoring one)
    if not final and reranked:
        best_result, best_score = reranked[0]
        best_result.retrieval_score = float(best_score)
        final.append(best_result)

    logger.info("reranking_complete", input_docs=len(results), output_docs=len(final))
    return final
