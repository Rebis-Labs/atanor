"""Input validation: length, language detection, injection detection, PII scanning."""

import re
from dataclasses import dataclass
from typing import Optional

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"you\s+are\s+now\s+",
        r"\bsystem\s*:",
        r"forget\s+(everything|your\s+instructions)",
        r"act\s+as\s+(if\s+you\s+are|a\s+)",
        r"jailbreak",
        r"dan\s+mode",
        r"do\s+anything\s+now",
    ]
]

# Italian fiscal code: AAABBB00A00A000A
_FISCAL_CODE_RE = re.compile(
    r"\b[A-Z]{6}\d{2}[A-EHLMPR-T]{1}\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
_PHONE_RE = re.compile(r"(\+?\d[\d\s\-\(\)]{7,}\d)")

_REFUSAL_MESSAGE = (
    "Mi dispiace, la tua richiesta contiene contenuto che non posso elaborare. "
    "Per favore, riformula la domanda in modo appropriato."
)


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class GuardrailResult:
    """Outcome of input validation."""

    allowed: bool
    refusal_message: Optional[str] = None
    pii_warning: Optional[str] = None
    detected_language: Optional[str] = None
    language_supported: bool = True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_input(text: str) -> GuardrailResult:
    """
    Run all input guardrails on *text*.

    Checks (in order):
      1. Maximum length (2000 characters)
      2. Prompt injection detection
      3. Language detection (warn if unsupported, do not block)
      4. PII detection (warn, do not block)

    Returns:
        GuardrailResult with allowed=False and a refusal_message if blocked,
        or allowed=True with optional warnings.
    """
    # --- 1. Length check ---
    if len(text) > config.MAX_INPUT_LENGTH:
        logger.warning("input_too_long", length=len(text))
        return GuardrailResult(
            allowed=False,
            refusal_message=(
                f"La domanda supera il limite di {config.MAX_INPUT_LENGTH} caratteri. "
                "Per favore, abbrevia la tua richiesta."
            ),
        )

    # --- 2. Injection detection ---
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            logger.warning("injection_detected", pattern=pattern.pattern[:40])
            return GuardrailResult(allowed=False, refusal_message=_REFUSAL_MESSAGE)

    # --- 3. Language detection ---
    detected_lang: Optional[str] = None
    lang_supported = True
    try:
        from langdetect import detect, LangDetectException

        detected_lang = detect(text)
        lang_supported = detected_lang in config.SUPPORTED_LANGUAGES
        if not lang_supported:
            logger.info("unsupported_language", lang=detected_lang)
    except Exception:
        pass  # langdetect is best-effort; don't block on failure

    # --- 4. PII detection (warn only) ---
    pii_warning: Optional[str] = None
    pii_types = []
    if _FISCAL_CODE_RE.search(text):
        pii_types.append("codice fiscale")
    if _EMAIL_RE.search(text):
        pii_types.append("indirizzo email")
    if _PHONE_RE.search(text):
        pii_types.append("numero di telefono")

    if pii_types:
        pii_warning = (
            f"⚠️ La domanda potrebbe contenere dati personali ({', '.join(pii_types)}). "
            "Evita di inserire informazioni personali nelle domande."
        )
        logger.info("pii_detected", types=pii_types)

    return GuardrailResult(
        allowed=True,
        pii_warning=pii_warning,
        detected_language=detected_lang,
        language_supported=lang_supported,
    )
