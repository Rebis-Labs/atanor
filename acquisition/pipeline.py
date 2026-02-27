"""End-to-end acquisition pipeline: crawl → process → detect changes → index.

This is the main orchestrator that ties together crawlers, processors,
change detection, and indexing.  Can be called per-source, per-domain,
or for all sources.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from acquisition.crawlers.base import BaseCrawler
from acquisition.crawlers.cnel import CNELCrawler
from acquisition.crawlers.corte_cost import CorteCostituzionaleCrawler
from acquisition.crawlers.gazzetta import GazzettaCrawler
from acquisition.crawlers.mit_portal import MITPortalCrawler
from acquisition.crawlers.normattiva import NormattivaCrawler
from acquisition.crawlers.openga import OpenGACrawler
from acquisition.crawlers.sentenzeweb import SentenzeWebCrawler
from acquisition.indexer.change_detector import detect_changes, save_article_hashes
from acquisition.indexer.chunker_bridge import chunk_articles
from acquisition.indexer.index_updater import upsert_chunks
from acquisition.models.database import CrawlLog, SourceHealth, get_session, init_db
from acquisition.models.schemas import CrawlResult, CrawlStatus, SourceConfig
from acquisition.processors.article_splitter import split_by_article, split_ccnl_sections
from acquisition.processors.cleaner import clean_judgment_text, clean_legal_text
from acquisition.processors.judgment_chunker import chunk_judgment
from acquisition.processors.judgment_parser import parse_judgment
from acquisition.processors.massima_extractor import extract_massima
from acquisition.processors.metadata_enricher import extract_metadata
from acquisition.registry import get_source_by_id, get_sources_by_domain, load_registry
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Crawler registry: maps crawler type names to classes
_CRAWLERS: dict[str, type[BaseCrawler]] = {
    "normattiva": NormattivaCrawler,
    "cnel": CNELCrawler,
    "gazzetta": GazzettaCrawler,
    "mit_portal": MITPortalCrawler,
    "openga": OpenGACrawler,
    "corte_cost": CorteCostituzionaleCrawler,
    "sentenzeweb": SentenzeWebCrawler,
}


async def run_source_pipeline(source: SourceConfig) -> CrawlResult:
    """Run the full pipeline for a single source: crawl → process → index."""
    init_db()

    logger.info("pipeline_start", source_id=source.source_id, crawler=source.crawler)

    # Get the appropriate crawler
    crawler_cls = _CRAWLERS.get(source.crawler)
    if not crawler_cls:
        logger.error("unknown_crawler", crawler=source.crawler)
        return CrawlResult(
            source_id=source.source_id,
            status=CrawlStatus.FAILED,
            error_message=f"Unknown crawler type: {source.crawler}",
        )

    crawler = crawler_cls()

    # Step 1: Crawl
    result = await crawler.execute(source)

    if result.status == CrawlStatus.FAILED:
        _log_crawl(result, source)
        _update_health(source.source_id, success=False)
        return result

    if result.status == CrawlStatus.NO_CHANGE:
        _log_crawl(result, source)
        return result

    # Step 2: Route to legislation or jurisprudence processing
    if source.source_type == "jurisprudence":
        await _process_jurisprudence(result, source)
    else:
        _process_legislation(result, source)

    # Step 3: Log and update health
    _log_crawl(result, source)
    _update_health(source.source_id, success=True)

    logger.info(
        "pipeline_complete",
        source_id=source.source_id,
        status=result.status.value,
        duration=result.duration_seconds,
    )
    return result


# ---------------------------------------------------------------------------
# Legislation pipeline
# ---------------------------------------------------------------------------


def _process_legislation(result: CrawlResult, source: SourceConfig) -> None:
    """Process a legislation crawl result: clean → split → detect changes → chunk → index."""
    text = result.raw_text
    if not text:
        return

    # Clean
    text = clean_legal_text(text)

    # Extract metadata
    metadata = extract_metadata(text, source)

    # Split by article
    if source.crawler == "cnel":
        articles = split_ccnl_sections(text)
    else:
        articles = split_by_article(text)

    result.articles_found = len(articles)

    # Detect changes
    delta = detect_changes(source.source_id, articles)

    if not delta.added_articles and not delta.modified_articles and not delta.deleted_articles:
        result.status = CrawlStatus.NO_CHANGE
        return

    if delta.requires_human_review:
        result.status = CrawlStatus.PARTIAL
        logger.warning(
            "human_review_required",
            source_id=source.source_id,
            reason=delta.review_reason,
        )
        # Still index, but flag it

    # Chunk (using domain-specific params)
    chunks = chunk_articles(
        articles,
        source_id=source.source_id,
        domain=source.domain,
        extra_metadata=metadata,
    )

    # Index
    domain = source.domain
    upsert_chunks(chunks, domain, delta=delta)

    # Save new hashes
    save_article_hashes(source.source_id, articles, domain)


# ---------------------------------------------------------------------------
# Jurisprudence pipeline
# ---------------------------------------------------------------------------


async def _process_jurisprudence(result: CrawlResult, source: SourceConfig) -> None:
    """Process a jurisprudence crawl result: parse → extract massima → chunk → index."""
    # For jurisprudence, the raw_text may contain JSONL of JudgmentRaw objects
    # (from OpenGA, etc.) or a path to the JSONL file. The crawlers store
    # JudgmentRaw objects in JSONL format.
    import json

    from acquisition.models.schemas import JudgmentRaw

    judgments: list[JudgmentRaw] = []

    # Try to load from raw_content_path (JSONL)
    if result.raw_content_path:
        try:
            with open(result.raw_content_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        judgments.append(JudgmentRaw.model_validate_json(line))
        except Exception as exc:
            logger.warning("jsonl_load_failed", path=result.raw_content_path, error=str(exc))

    if not judgments:
        return

    # Process each judgment
    total_chunks = 0
    domains = source.domains or [source.domain]

    for raw_judgment in judgments:
        # Clean
        raw_judgment.full_text = clean_judgment_text(raw_judgment.full_text)

        # Parse sections
        parsed = parse_judgment(raw_judgment)

        # Extract/generate massima
        massima = await extract_massima(parsed)

        # Chunk (dual strategy)
        chunks = chunk_judgment(parsed, massima)

        # Index into each relevant domain's juris collection
        for domain in domains:
            if domain:
                count = upsert_chunks(chunks, domain, jurisprudence=True)
                total_chunks += count

    result.articles_found = len(judgments)
    logger.info(
        "jurisprudence_pipeline_complete",
        source_id=source.source_id,
        judgments=len(judgments),
        chunks=total_chunks,
    )


# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------


async def crawl_source(source_id: str) -> CrawlResult:
    """Run pipeline for a single source by ID."""
    source = get_source_by_id(source_id)
    if not source:
        return CrawlResult(
            source_id=source_id,
            status=CrawlStatus.FAILED,
            error_message=f"Source not found: {source_id}",
        )
    return await run_source_pipeline(source)


async def crawl_domain(domain: str) -> list[CrawlResult]:
    """Run pipeline for all sources in a domain."""
    sources = get_sources_by_domain(domain)
    results = []
    for source in sources:
        result = await run_source_pipeline(source)
        results.append(result)
    return results


async def crawl_all() -> list[CrawlResult]:
    """Run pipeline for ALL registered sources."""
    registry = load_registry()
    results = []
    for group in registry.values():
        for source in group:
            result = await run_source_pipeline(source)
            results.append(result)
    return results


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------


def _log_crawl(result: CrawlResult, source: SourceConfig) -> None:
    """Write a crawl log entry to the database."""
    session = get_session()
    try:
        session.add(CrawlLog(
            source_id=result.source_id,
            started_at=result.timestamp,
            completed_at=datetime.now(UTC),
            status=result.status.value,
            content_hash=result.content_hash,
            articles_added=result.articles_found,
            error_message=result.error_message,
            duration_seconds=result.duration_seconds,
        ))
        session.commit()
    except Exception as exc:
        logger.warning("crawl_log_write_failed", error=str(exc))
    finally:
        session.close()


def _update_health(source_id: str, success: bool) -> None:
    """Update source health tracking."""
    session = get_session()
    try:
        row = session.query(SourceHealth).filter_by(source_id=source_id).first()
        if row:
            if success:
                row.consecutive_failures = 0
                row.last_success = datetime.now(UTC)
            else:
                row.consecutive_failures += 1
        else:
            session.add(SourceHealth(
                source_id=source_id,
                consecutive_failures=0 if success else 1,
                last_success=datetime.now(UTC) if success else None,
                is_active=True,
            ))
        session.commit()
    except Exception as exc:
        logger.warning("health_update_failed", error=str(exc))
    finally:
        session.close()
