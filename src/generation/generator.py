"""LLM generation with citations, streaming, and Pydantic result models."""

import re
import time
from typing import Generator, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

import config
from src.generation.prompts import RAG_PROMPT
from src.retrieval.retriever import RetrievalResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """A single inline citation extracted from the answer."""

    source_file: str
    page_number: int
    raw: str  # The raw citation string e.g. "[Source: file.pdf, p.3]"


class TokenUsage(BaseModel):
    """Token consumption breakdown."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class GenerationResult(BaseModel):
    """Full result of a single generation turn."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 1.0
    refused: bool = False
    model_used: str = config.GENERATION_MODEL
    tokens_used: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    conversation_turn: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CITATION_RE = re.compile(
    r"\[Source:\s*(?P<file>[^,\]]+?)\s*,\s*p\.?\s*(?P<page>\d+)\]",
    re.IGNORECASE,
)

_REFUSAL_MARKER = "Non ho trovato informazioni sufficienti"


def _parse_citations(text: str) -> list[Citation]:
    """Extract [Source: ..., p.N] citations from the answer text."""
    citations = []
    for m in _CITATION_RE.finditer(text):
        citations.append(
            Citation(
                source_file=m.group("file").strip(),
                page_number=int(m.group("page")),
                raw=m.group(0),
            )
        )
    return citations


def _format_context(docs: list[RetrievalResult]) -> str:
    """Format retrieved documents into a context block for the prompt."""
    if not docs:
        return "(No documents retrieved)"
    parts = []
    for i, doc in enumerate(docs, start=1):
        parts.append(
            f"[Document {i}]\n"
            f"Source: {doc.source_file}, p.{doc.page_number}\n"
            f"Relevance score: {doc.retrieval_score:.4f}\n\n"
            f"{doc.text}"
        )
    return "\n\n---\n\n".join(parts)


def _build_chat_history(history: list[dict]) -> list:
    """Convert ConversationTurn dicts to LangChain message objects."""
    messages = []
    for turn in history:
        if turn.get("role") == "user":
            messages.append(HumanMessage(content=turn["content"]))
        elif turn.get("role") == "assistant":
            messages.append(AIMessage(content=turn["content"]))
    return messages


def _get_llm(temperature: float = 0.1) -> ChatOpenAI:
    """Instantiate the ChatOpenAI client pointing at OpenRouter."""
    return ChatOpenAI(
        model=config.GENERATION_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=temperature,
        max_tokens=1500,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate(
    question: str,
    documents: list[RetrievalResult],
    domain_display_name: str,
    chat_history: Optional[list[dict]] = None,
    conversation_turn: int = 0,
    domain_system_prompt: str = "",
) -> GenerationResult:
    """
    Generate an answer grounded in the provided documents.

    Args:
        question: The user's question.
        documents: Retrieved and (optionally) reranked documents.
        domain_display_name: Human-readable domain name injected into system prompt.
        chat_history: Last N turns as list of {role, content} dicts.
        conversation_turn: Current turn index for result tracking.
        domain_system_prompt: Optional domain-specific system prompt override.

    Returns:
        GenerationResult with answer, citations, and usage metadata.
    """
    if not config.OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not set. Add it to your .env file.")

    llm = _get_llm()
    context = _format_context(documents) if documents else "(No documents retrieved)"
    history_messages = _build_chat_history(chat_history or [])

    domain_label = f"{domain_display_name}. {domain_system_prompt}".strip()

    prompt_messages = RAG_PROMPT.format_messages(
        domain=domain_label,
        context=context,
        chat_history=history_messages,
        question=question,
    )

    t0 = time.time()
    try:
        response: AIMessage = llm.invoke(prompt_messages)
        latency_ms = (time.time() - t0) * 1000

        answer = response.content.strip()
        usage = response.response_metadata.get("token_usage", {})

        citations = _parse_citations(answer)
        refused = _REFUSAL_MARKER.lower() in answer.lower()

        logger.info(
            "generation_complete",
            latency_ms=round(latency_ms),
            refused=refused,
            citations=len(citations),
            turn=conversation_turn,
        )

        return GenerationResult(
            answer=answer,
            citations=citations,
            confidence=0.0 if refused else 1.0,
            refused=refused,
            model_used=config.GENERATION_MODEL,
            tokens_used=TokenUsage(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            ),
            latency_ms=round(latency_ms, 1),
            conversation_turn=conversation_turn,
        )

    except Exception as exc:
        latency_ms = (time.time() - t0) * 1000
        logger.error("generation_failed", error=str(exc))
        raise


def stream_generate(
    question: str,
    documents: list[RetrievalResult],
    domain_display_name: str,
    chat_history: Optional[list[dict]] = None,
    domain_system_prompt: str = "",
) -> Generator[str, None, None]:
    """
    Stream the LLM response token-by-token (for Streamlit st.write_stream).

    Yields string chunks as they arrive from the model.
    """
    if not config.OPENROUTER_API_KEY:
        yield "⚠️ OPENROUTER_API_KEY not configured."
        return

    llm = _get_llm()
    context = _format_context(documents) if documents else "(No documents retrieved)"
    history_messages = _build_chat_history(chat_history or [])

    prompt_messages = RAG_PROMPT.format_messages(
        domain=domain_display_name,
        context=context,
        chat_history=history_messages,
        question=question,
    )

    try:
        for chunk in llm.stream(prompt_messages):
            if chunk.content:
                yield chunk.content
    except Exception as exc:
        logger.error("stream_generation_failed", error=str(exc))
        yield f"\n\n⚠️ Generation error: {exc}"
