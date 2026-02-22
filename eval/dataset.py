"""Gold evaluation dataset loader and schema."""

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from src.utils.logger import get_logger

logger = get_logger(__name__)


class GoldQA(BaseModel):
    """A single ground-truth Q&A pair for evaluation."""

    question_id: str
    question: str
    expected_answer: str                       # Reference answer for scoring
    expected_sources: list[str] = Field(default_factory=list)   # Expected source filenames
    expected_pages: list[int] = Field(default_factory=list)     # Expected page numbers
    should_refuse: bool = False                # True if KB should not answer
    domain: str = "labor_law"
    language: str = "it"
    difficulty: str = "medium"                 # easy | medium | hard


def load_dataset(path: str) -> list[GoldQA]:
    """
    Load a JSONL evaluation dataset.

    Each line must be a JSON object matching the GoldQA schema.
    Lines starting with '#' are treated as comments and skipped.

    Args:
        path: Path to the .jsonl file.

    Returns:
        List of GoldQA objects.
    """
    p = Path(path)
    if not p.exists():
        logger.warning("dataset_not_found", path=str(p))
        return []

    items = []
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                items.append(GoldQA(**json.loads(line)))
            except Exception as exc:
                logger.warning("dataset_parse_error", line=i, error=str(exc))

    logger.info("dataset_loaded", path=str(p), n=len(items))
    return items
