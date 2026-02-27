"""Document relevance grading using LLM-as-judge."""

import json
import time
from dataclasses import dataclass

from langchain_openai import ChatOpenAI

import config
from src.generation.prompts import (
    ANSWER_CHECK_PROMPT,
    GRADING_PROMPT,
    HALLUCINATION_PROMPT,
)
from src.retrieval.retriever import RetrievalResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class GradeResult:
    """Relevance grade for a single retrieved document."""

    chunk_id: str
    relevant: bool
    reason: str
    latency_ms: float


def _get_grader_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.GRADING_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0,
        max_tokens=256,
    )


def _parse_json_response(text: str, key: str) -> bool:
    """Parse a boolean key from LLM JSON output, defaulting to True on failure."""
    try:
        data = json.loads(text.strip())
        return bool(data.get(key, True))
    except (json.JSONDecodeError, AttributeError):
        # If JSON is malformed, be permissive (don't discard docs unnecessarily)
        logger.warning("json_parse_failed", text=text[:100])
        return True


def grade_documents(
    question: str,
    documents: list[RetrievalResult],
) -> list[GradeResult]:
    """
    Grade each document for relevance to the question using the grading LLM.

    Args:
        question: The user's question.
        documents: Retrieved document candidates.

    Returns:
        List of GradeResult, one per document.
    """
    grader = _get_grader_llm()
    results: list[GradeResult] = []

    for doc in documents:
        prompt_messages = GRADING_PROMPT.format_messages(
            question=question,
            document=doc.text[:3000],  # truncate to save tokens
        )
        t0 = time.time()
        try:
            response = grader.invoke(prompt_messages)
            latency_ms = (time.time() - t0) * 1000
            raw = response.content.strip()

            try:
                data = json.loads(raw)
                relevant = bool(data.get("relevant", True))
                reason = data.get("reason", "")
            except json.JSONDecodeError:
                relevant = True
                reason = "parse_error"

            results.append(
                GradeResult(
                    chunk_id=doc.chunk_id,
                    relevant=relevant,
                    reason=reason,
                    latency_ms=round(latency_ms, 1),
                )
            )
            logger.debug(
                "doc_graded",
                chunk_id=doc.chunk_id[:8],
                relevant=relevant,
                reason=reason[:60],
            )
        except Exception as exc:
            logger.error("grading_failed", chunk_id=doc.chunk_id[:8], error=str(exc))
            # Be permissive on errors
            results.append(
                GradeResult(chunk_id=doc.chunk_id, relevant=True, reason="error", latency_ms=0)
            )

    n_relevant = sum(1 for r in results if r.relevant)
    logger.info("grading_complete", total=len(results), relevant=n_relevant)
    return results


def check_hallucination(context: str, answer: str) -> bool:
    """
    Check whether the answer is grounded in the provided context.

    Returns True if the answer is grounded, False if it contains hallucinations.
    """
    grader = _get_grader_llm()
    prompt_messages = HALLUCINATION_PROMPT.format_messages(context=context, answer=answer)
    try:
        response = grader.invoke(prompt_messages)
        return _parse_json_response(response.content, "grounded")
    except Exception as exc:
        logger.error("hallucination_check_failed", error=str(exc))
        return True  # Be permissive on error


def check_answer_quality(question: str, answer: str) -> bool:
    """
    Check whether the answer adequately addresses the question.

    Returns True if the answer is sufficient, False if it misses the point.
    """
    grader = _get_grader_llm()
    prompt_messages = ANSWER_CHECK_PROMPT.format_messages(question=question, answer=answer)
    try:
        response = grader.invoke(prompt_messages)
        return _parse_json_response(response.content, "addresses_question")
    except Exception as exc:
        logger.error("answer_check_failed", error=str(exc))
        return True
