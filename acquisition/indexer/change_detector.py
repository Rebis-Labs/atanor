"""Article-level change detection for minimizing re-embedding costs.

Compares article hashes between the newly crawled version and the
previously stored version.  Only changed articles are re-chunked and
re-embedded, saving ~99% of embedding costs on routine updates.
"""

from __future__ import annotations

from datetime import UTC, datetime

from acquisition.acq_config import HUMAN_REVIEW_THRESHOLD
from acquisition.models.database import DocumentRegistry, get_session
from acquisition.models.schemas import ArticleUnit, ChangeDelta
from src.utils.logger import get_logger

logger = get_logger(__name__)


def detect_changes(
    source_id: str,
    new_articles: list[ArticleUnit],
) -> ChangeDelta:
    """Compare new article hashes against stored hashes from last crawl.

    Returns a ChangeDelta describing which articles were added, modified,
    deleted, or unchanged.
    """
    new_hashes = {art.article_number: art.content_hash for art in new_articles}

    # Load stored hashes from DB
    old_hashes = _load_stored_hashes(source_id)

    added = [num for num in new_hashes if num not in old_hashes]
    deleted = [num for num in old_hashes if num not in new_hashes]
    modified = [
        num for num in new_hashes
        if num in old_hashes and new_hashes[num] != old_hashes[num]
    ]
    unchanged = [
        num for num in new_hashes
        if num in old_hashes and new_hashes[num] == old_hashes[num]
    ]

    total_old = len(old_hashes)
    total_changed = len(added) + len(modified) + len(deleted)

    # Flag for human review if >50% of articles changed
    requires_review = False
    review_reason = None
    if total_old > 0 and total_changed / max(total_old, len(new_hashes)) > HUMAN_REVIEW_THRESHOLD:
        requires_review = True
        review_reason = (
            f"{total_changed}/{max(total_old, len(new_hashes))} articles changed "
            f"({total_changed / max(total_old, len(new_hashes)):.0%}). "
            "Possible major reform or parsing error."
        )
        logger.warning(
            "change_delta_review_required",
            source_id=source_id,
            reason=review_reason,
        )

    delta = ChangeDelta(
        source_id=source_id,
        added_articles=added,
        modified_articles=modified,
        deleted_articles=deleted,
        unchanged_articles=unchanged,
        requires_human_review=requires_review,
        review_reason=review_reason,
    )

    logger.info(
        "change_detection_complete",
        source_id=source_id,
        added=len(added),
        modified=len(modified),
        deleted=len(deleted),
        unchanged=len(unchanged),
        requires_review=requires_review,
    )

    return delta


def save_article_hashes(source_id: str, articles: list[ArticleUnit], domain: str) -> None:
    """Store the current article hashes in the document registry."""
    hashes = {art.article_number: art.content_hash for art in articles}

    session = get_session()
    try:
        row = session.query(DocumentRegistry).filter_by(source_id=source_id).first()
        if row:
            row.article_hashes = hashes
            row.last_crawled = datetime.now(UTC)
            row.last_changed = datetime.now(UTC)
            row.current_hash = _combined_hash(hashes)
        else:
            session.add(DocumentRegistry(
                source_id=source_id,
                domain=domain,
                article_hashes=hashes,
                current_hash=_combined_hash(hashes),
                last_crawled=datetime.now(UTC),
                last_changed=datetime.now(UTC),
            ))
        session.commit()
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_stored_hashes(source_id: str) -> dict[str, str]:
    """Load article hashes from the document registry."""
    session = get_session()
    try:
        row = session.query(DocumentRegistry).filter_by(source_id=source_id).first()
        if row and row.article_hashes:
            return row.article_hashes
        return {}
    finally:
        session.close()


def _combined_hash(hashes: dict[str, str]) -> str:
    """Create a single hash representing all article hashes."""
    import hashlib
    combined = "|".join(f"{k}:{v}" for k, v in sorted(hashes.items()))
    return hashlib.sha256(combined.encode()).hexdigest()
