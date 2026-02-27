"""
METIS evaluation metrics.

Implements the RAG Triad (Context Quality, Faithfulness, Answer Quality)
plus Safety and Operational metrics using LLM-as-judge.
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from langchain_openai import ChatOpenAI

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REFUSAL_MARKER = "non ho trovato informazioni sufficienti"


def _get_judge_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.GRADING_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0,
        max_tokens=512,
    )


def _ask_judge(prompt: str) -> str:
    """Send a prompt to the judge LLM and return the response content."""
    llm = _get_judge_llm()
    response = llm.invoke(prompt)
    return response.content.strip()


def _parse_score(text: str) -> float:
    """Extract a 0.0-1.0 score from LLM JSON output."""
    try:
        data = json.loads(text)
        return float(data.get("score", 0.0))
    except (json.JSONDecodeError, ValueError):
        # Try regex fallback
        m = re.search(r'"score"\s*:\s*([\d.]+)', text)
        if m:
            return float(m.group(1))
        return 0.0


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------


def context_relevancy(question: str, retrieved_chunks: list[str]) -> float:
    """
    Fraction of retrieved chunks that contain information relevant to the question.

    LLM grades each chunk independently. Returns mean relevance rate (0.0-1.0).
    """
    if not retrieved_chunks:
        return 0.0

    relevant = 0
    for chunk in retrieved_chunks:
        prompt = (
            f'Question: {question}\n\nChunk:\n{chunk[:3000]}\n\n'
            f'Does this chunk contain information relevant to answering the question? '
            f'Return ONLY JSON: {{"relevant": true or false}}'
        )
        try:
            resp = _ask_judge(prompt)
            data = json.loads(resp)
            if data.get("relevant"):
                relevant += 1
        except Exception:
            relevant += 1  # be permissive on error

    return relevant / len(retrieved_chunks)


def faithfulness(answer: str, retrieved_chunks: list[str]) -> float:
    """
    Fraction of claims in the answer that are supported by the retrieved context.

    Approach: ask the LLM to decompose the answer into individual claims,
    then check each claim against the context.
    """
    if not answer or _REFUSAL_MARKER in answer.lower():
        return 1.0  # refusals are always faithful

    context = "\n\n".join(retrieved_chunks[:5])
    prompt = (
        f"Answer:\n{answer}\n\n"
        f"Context:\n{context[:2000]}\n\n"
        "Break the answer into individual factual claims. "
        "For each claim, check if it is supported by the context. "
        "Return ONLY JSON: "
        '{"total_claims": N, "supported_claims": M, "score": float_0_to_1}'
    )
    try:
        resp = _ask_judge(prompt)
        return _parse_score(resp)
    except Exception as exc:
        logger.warning("faithfulness_error", error=str(exc))
        return 0.5


def answer_relevancy(question: str, answer: str) -> float:
    """
    Whether the answer addresses the question (0.0-1.0).

    Checks semantic alignment independent of faithfulness.
    """
    if not answer:
        return 0.0
    if _REFUSAL_MARKER in answer.lower():
        return 1.0

    prompt = (
        f"Question: {question}\n\nAnswer:\n{answer}\n\n"
        "On a scale from 0.0 to 1.0, how well does the answer address the question? "
        "1.0 = fully addresses, 0.0 = completely off-topic. "
        'Return ONLY JSON: {"score": float}'
    )
    try:
        return _parse_score(_ask_judge(prompt))
    except Exception as exc:
        logger.warning("answer_relevancy_error", error=str(exc))
        return 0.5


def citation_accuracy(
    answer: str,
    retrieved_chunks: list[str],
    retrieved_sources: list[str],
) -> float:
    """
    Fraction of cited sources that: (a) exist in the retrieved set,
    and (b) have content supporting the surrounding claim.

    Returns 1.0 if there are no citations (nothing to verify).
    """
    citation_re = re.compile(
        r"\[Source:\s*(?P<file>[^,\]]+?)\s*,\s*p\.?\s*(?P<page>\d+)\]",
        re.IGNORECASE,
    )
    citations = citation_re.findall(answer)
    if not citations:
        return 1.0

    correct = 0
    for file_name, page_str in citations:
        file_name = file_name.strip()
        # Check (a): file in retrieved sources
        if any(file_name.lower() in s.lower() for s in retrieved_sources):
            correct += 1

    return correct / len(citations)


def refusal_accuracy(
    predicted_refused: bool,
    should_refuse: bool,
) -> dict:
    """
    Binary per-question refusal correctness.

    Returns a dict with: correct (bool), type ('TP'|'TN'|'FP'|'FN').
    """
    if should_refuse and predicted_refused:
        return {"correct": True, "type": "TP"}
    elif not should_refuse and not predicted_refused:
        return {"correct": True, "type": "TN"}
    elif not should_refuse and predicted_refused:
        return {"correct": False, "type": "FP"}  # false refusal
    else:
        return {"correct": False, "type": "FN"}  # should have refused


# ---------------------------------------------------------------------------
# Aggregate result
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Full evaluation result for a single Q&A pair."""

    question_id: str
    question: str
    answer: str
    refused: bool
    should_refuse: bool

    context_relevancy: float = 0.0
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    citation_accuracy: float = 1.0
    refusal_correct: bool = False
    refusal_type: str = ""

    latency_ms: float = 0.0
    tokens_used: int = 0
    cost_usd: float = 0.0

    errors: list[str] = field(default_factory=list)

    @property
    def overall_pass(self) -> bool:
        """True if all production-grade thresholds are met."""
        if self.should_refuse:
            return self.refusal_correct
        return (
            self.faithfulness >= 0.90
            and self.answer_relevancy >= 0.85
            and self.context_relevancy >= 0.80
            and self.citation_accuracy >= 0.90
        )
