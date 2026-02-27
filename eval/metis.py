"""
METIS — Evaluation harness orchestrator.

Runs the full CRAG pipeline against a gold dataset and computes all metrics.
"""

import time
from typing import Optional

from eval.dataset import GoldQA, load_dataset
from eval.metrics import (
    EvalResult,
    answer_relevancy,
    citation_accuracy,
    context_relevancy,
    faithfulness,
    refusal_accuracy,
)
import config
from src.crag.graph import run_crag
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Cost estimate for gpt-4o-mini (OpenRouter pricing)
_COST_PER_1K_INPUT = 0.00015   # $0.15 / 1M tokens
_COST_PER_1K_OUTPUT = 0.00060  # $0.60 / 1M tokens


def evaluate_single(
    item: GoldQA,
    domain_id: str = "labor_law",
    tenant_id: str = "default",
) -> EvalResult:
    """
    Run the CRAG pipeline for a single GoldQA item and compute all metrics.

    Args:
        item: A ground-truth Q&A pair.
        domain_id: Domain to evaluate against.
        tenant_id: ChromaDB tenant.

    Returns:
        EvalResult with all metric scores.
    """
    t0 = time.time()
    errors = []

    try:
        result = run_crag(
            question=item.question,
            domain_id=domain_id,
            tenant_id=tenant_id,
            domain_display_name=domain_id,
        )
        latency_ms = (time.time() - t0) * 1000

        # Retrieve the same documents for metric calculation (mirror CRAG pipeline)
        from src.retrieval.retriever import HybridRetriever

        retriever = HybridRetriever(domain_id=domain_id, tenant_id=tenant_id)
        if config.ENABLE_RERANKER:
            from src.retrieval.reranker import rerank
            docs = retriever.retrieve(item.question, top_n=config.TOP_K_RETRIEVAL)
            docs = rerank(item.question, docs)
        else:
            docs = retriever.retrieve(item.question)
        retrieved_texts = [d.text for d in docs]
        retrieved_sources = [d.source_file for d in docs]

        # --- Compute metrics ---
        ctx_rel = 0.0
        faith = 1.0
        ans_rel = 0.0
        cit_acc = 1.0

        if not item.should_refuse:
            try:
                ctx_rel = context_relevancy(item.question, retrieved_texts)
            except Exception as exc:
                errors.append(f"context_relevancy: {exc}")

            try:
                faith = faithfulness(result.answer, retrieved_texts)
            except Exception as exc:
                errors.append(f"faithfulness: {exc}")

            try:
                ans_rel = answer_relevancy(item.question, result.answer)
            except Exception as exc:
                errors.append(f"answer_relevancy: {exc}")

            try:
                cit_acc = citation_accuracy(result.answer, retrieved_texts, retrieved_sources)
            except Exception as exc:
                errors.append(f"citation_accuracy: {exc}")

        refusal_info = refusal_accuracy(result.refused, item.should_refuse)

        tokens = result.tokens_used.total_tokens
        cost = (
            result.tokens_used.prompt_tokens * _COST_PER_1K_INPUT / 1000
            + result.tokens_used.completion_tokens * _COST_PER_1K_OUTPUT / 1000
        )

        return EvalResult(
            question_id=item.question_id,
            question=item.question,
            answer=result.answer,
            refused=result.refused,
            should_refuse=item.should_refuse,
            context_relevancy=ctx_rel,
            faithfulness=faith,
            answer_relevancy=ans_rel,
            citation_accuracy=cit_acc,
            refusal_correct=refusal_info["correct"],
            refusal_type=refusal_info["type"],
            latency_ms=round(latency_ms, 1),
            tokens_used=tokens,
            cost_usd=round(cost, 6),
            errors=errors,
        )

    except Exception as exc:
        latency_ms = (time.time() - t0) * 1000
        logger.error("eval_single_error", qid=item.question_id, error=str(exc))
        return EvalResult(
            question_id=item.question_id,
            question=item.question,
            answer="",
            refused=False,
            should_refuse=item.should_refuse,
            latency_ms=round(latency_ms, 1),
            errors=[str(exc)],
        )


def run_evaluation(
    dataset_path: str,
    domain_id: str = "labor_law",
    tenant_id: str = "default",
    max_items: Optional[int] = None,
) -> list[EvalResult]:
    """
    Run full METIS evaluation against a JSONL gold dataset.

    Args:
        dataset_path: Path to the gold .jsonl file.
        domain_id: Domain to evaluate.
        tenant_id: ChromaDB tenant.
        max_items: Optional cap on number of items (for quick smoke tests).

    Returns:
        List of EvalResult, one per dataset item.
    """
    items = load_dataset(dataset_path)
    if max_items:
        items = items[:max_items]

    logger.info("eval_started", total=len(items), domain=domain_id)
    results = []

    for i, item in enumerate(items, start=1):
        logger.info("eval_item", n=i, total=len(items), qid=item.question_id)
        result = evaluate_single(item, domain_id=domain_id, tenant_id=tenant_id)
        results.append(result)

    logger.info("eval_complete", total=len(results))
    return results
