"""LLM-based massima extraction for judgments without official massime.

Uses OpenRouter (same as ATANOR generation) to summarize the legal
principle from the motivi section.  Results are cached in SQLite to
avoid re-generation.
"""

from __future__ import annotations

from datetime import UTC, datetime

from acquisition.acq_config import MASSIMA_MAX_TOKENS, MASSIMA_MIN_MOTIVI_TOKENS, MASSIMA_MODEL
from acquisition.models.database import MassimaCache, get_session
from acquisition.models.schemas import ArticleCitedRef, JudgmentParsed, MassimaResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MASSIMA_PROMPT = """\
Sei un giurista esperto. Dalla seguente sentenza, estrai la massima \
(principio di diritto) in massimo 3 frasi.

La massima deve:
1. Enunciare il principio generale di diritto applicato.
2. Citare gli articoli di legge applicati (es. art. 2043 c.c.).
3. Indicare l'esito della decisione (accoglie/rigetta).

Rispondi SOLO con la massima, nessuna premessa o spiegazione aggiuntiva.

---
TESTO DELLA SENTENZA:
{text}
"""


async def extract_massima(parsed: JudgmentParsed) -> MassimaResult | None:
    """Extract or generate the massima for a parsed judgment.

    Returns the official massima if available, otherwise generates one
    via LLM.  Returns None if the judgment is too short to be meaningful.
    """
    # Use official massima if available
    if parsed.raw.has_official_massima and parsed.raw.official_massima:
        return MassimaResult(
            judgment_id=parsed.judgment_id,
            text=parsed.raw.official_massima,
            articoli_citati=parsed.articoli_citati,
            esito=parsed.raw.esito,
            is_official=True,
            is_generated=False,
            confidence=1.0,
        )

    # Check cache
    cached = _get_cached(parsed.judgment_id)
    if cached:
        return cached

    # Get source text (prefer motivi section)
    source_text = parsed.sections.get("motivi", "")
    if not source_text:
        source_text = parsed.raw.full_text

    # Skip trivial decisions
    token_estimate = len(source_text.split())
    if token_estimate < MASSIMA_MIN_MOTIVI_TOKENS:
        logger.debug(
            "massima_skip_short",
            judgment_id=parsed.judgment_id,
            tokens=token_estimate,
        )
        return None

    # Truncate to keep cost down (~4000 tokens max input)
    source_text = source_text[:16000]

    # Generate via LLM
    massima_text = await _call_llm(source_text)
    if not massima_text:
        return None

    result = MassimaResult(
        judgment_id=parsed.judgment_id,
        text=massima_text,
        articoli_citati=parsed.articoli_citati,
        esito=parsed.raw.esito,
        is_official=False,
        is_generated=True,
        generation_model=MASSIMA_MODEL,
        confidence=0.85,
        generated_at=datetime.now(UTC),
    )

    # Cache the result
    _cache_massima(result)

    return result


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------


async def _call_llm(text: str) -> str | None:
    """Call OpenRouter LLM for massima generation."""
    import config as main_config

    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=MASSIMA_MODEL,
            openai_api_key=main_config.OPENROUTER_API_KEY,
            openai_api_base=main_config.OPENROUTER_BASE_URL,
            temperature=0,
            max_tokens=MASSIMA_MAX_TOKENS,
        )
        prompt = _MASSIMA_PROMPT.format(text=text)
        response = await llm.ainvoke(prompt)
        return response.content.strip()

    except Exception as exc:
        logger.error("massima_llm_failed", error=str(exc))
        return None


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def _get_cached(judgment_id: str) -> MassimaResult | None:
    """Check if we already generated a massima for this judgment."""
    try:
        session = get_session()
        row = session.query(MassimaCache).filter_by(judgment_id=judgment_id).first()
        session.close()
        if row:
            return MassimaResult(
                judgment_id=judgment_id,
                text=row.massima_text,
                is_official=row.is_official,
                is_generated=not row.is_official,
                generation_model=row.generation_model,
                confidence=row.confidence,
            )
    except Exception:
        pass
    return None


def _cache_massima(result: MassimaResult) -> None:
    """Store a generated massima in the cache."""
    try:
        session = get_session()
        existing = session.query(MassimaCache).filter_by(judgment_id=result.judgment_id).first()
        if not existing:
            session.add(MassimaCache(
                judgment_id=result.judgment_id,
                massima_text=result.text,
                is_official=result.is_official,
                generation_model=result.generation_model,
                confidence=result.confidence,
            ))
            session.commit()
        session.close()
    except Exception as exc:
        logger.warning("massima_cache_write_failed", error=str(exc))
