"""APScheduler job definitions for scheduled crawling."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from acquisition.acq_config import SCHEDULER_TIMEZONE
from acquisition.models.schemas import ScheduleType
from acquisition.pipeline import run_source_pipeline
from acquisition.registry import get_sources_by_schedule, load_registry
from src.utils.logger import get_logger

logger = get_logger(__name__)


def daily_gazzetta_check() -> None:
    """06:00 every day — check Gazzetta Ufficiale for new legislation."""
    logger.info("scheduled_job_start", job="daily_gazzetta_check")
    registry = load_registry()
    gazzetta_sources = [
        s for s in registry["legislation"] if s.crawler == "gazzetta"
    ]
    for source in gazzetta_sources:
        asyncio.run(run_source_pipeline(source))


def weekly_normattiva_crawl() -> None:
    """03:00 every Sunday — crawl all weekly Normattiva sources."""
    logger.info("scheduled_job_start", job="weekly_normattiva_crawl")
    sources = get_sources_by_schedule(ScheduleType.WEEKLY)
    for source in sources:
        asyncio.run(run_source_pipeline(source))


def monthly_crawl() -> None:
    """03:00 first Sunday of month — crawl CNEL, MIT, monthly jurisprudence."""
    logger.info("scheduled_job_start", job="monthly_crawl")
    sources = get_sources_by_schedule(ScheduleType.MONTHLY)
    for source in sources:
        asyncio.run(run_source_pipeline(source))


def setup_scheduler():
    """Configure and return an APScheduler instance with all jobs."""
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BackgroundScheduler(timezone=SCHEDULER_TIMEZONE)

    scheduler.add_job(
        daily_gazzetta_check,
        CronTrigger(hour=6, minute=0),
        id="daily_gazzetta",
        name="Daily Gazzetta Ufficiale check",
    )

    scheduler.add_job(
        weekly_normattiva_crawl,
        CronTrigger(day_of_week="sun", hour=3, minute=0),
        id="weekly_normattiva",
        name="Weekly Normattiva legislation crawl",
    )

    scheduler.add_job(
        monthly_crawl,
        CronTrigger(day="1-7", day_of_week="sun", hour=3, minute=0),
        id="monthly_sources",
        name="Monthly CNEL/MIT/jurisprudence crawl",
    )

    logger.info("scheduler_configured", jobs=len(scheduler.get_jobs()))
    return scheduler
