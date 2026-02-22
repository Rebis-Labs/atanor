"""Query rewriting node for the CRAG graph."""

from langchain_openai import ChatOpenAI

import config
from src.generation.prompts import REWRITE_PROMPT
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.GRADING_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.3,
        max_tokens=256,
    )


def rewrite_query(original_query: str) -> str:
    """
    Rewrite *original_query* to improve retrieval recall.

    Logs the original → rewritten pair for debugging.

    Returns:
        The rewritten query string (same language as input).
    """
    llm = _get_llm()
    prompt_messages = REWRITE_PROMPT.format_messages(question=original_query)
    try:
        response = llm.invoke(prompt_messages)
        rewritten = response.content.strip()
        logger.info(
            "query_rewritten",
            original=original_query[:80],
            rewritten=rewritten[:80],
        )
        return rewritten
    except Exception as exc:
        logger.error("rewrite_failed", error=str(exc))
        return original_query  # Fall back to original on failure
