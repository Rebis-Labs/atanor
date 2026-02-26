"""Load and query the source registry (source_registry.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml

from acquisition.acq_config import SOURCE_REGISTRY_PATH
from acquisition.models.schemas import CrawlerParams, ScheduleType, SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

_registry_cache: dict[str, list[SourceConfig]] | None = None


def load_registry(path: Path | None = None) -> dict[str, list[SourceConfig]]:
    """Load source registry from YAML.

    Returns a dict with keys 'legislation' and 'jurisprudence',
    each containing a list of SourceConfig objects.
    """
    global _registry_cache
    if _registry_cache is not None:
        return _registry_cache

    p = path or SOURCE_REGISTRY_PATH
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    registry: dict[str, list[SourceConfig]] = {
        "legislation": [],
        "jurisprudence": [],
    }

    for entry in raw.get("legislation", []):
        config = _parse_source(entry, source_type="legislation")
        registry["legislation"].append(config)

    for entry in raw.get("jurisprudence", []):
        config = _parse_source(entry, source_type="jurisprudence")
        registry["jurisprudence"].append(config)

    total = len(registry["legislation"]) + len(registry["jurisprudence"])
    logger.info(
        "registry_loaded",
        legislation=len(registry["legislation"]),
        jurisprudence=len(registry["jurisprudence"]),
        total=total,
    )

    _registry_cache = registry
    return registry


def get_sources_by_domain(domain: str) -> list[SourceConfig]:
    """Get all sources (legislation + jurisprudence) for a given domain."""
    registry = load_registry()
    sources = []
    for src in registry["legislation"]:
        if src.domain == domain:
            sources.append(src)
    for src in registry["jurisprudence"]:
        if src.domain == domain or (src.domains and domain in src.domains):
            sources.append(src)
    return sources


def get_sources_by_schedule(schedule: ScheduleType) -> list[SourceConfig]:
    """Get all sources matching a given schedule type."""
    registry = load_registry()
    return [
        src
        for group in registry.values()
        for src in group
        if src.schedule == schedule
    ]


def get_source_by_id(source_id: str) -> SourceConfig | None:
    """Look up a single source by its ID."""
    registry = load_registry()
    for group in registry.values():
        for src in group:
            if src.source_id == source_id:
                return src
    return None


def _parse_source(entry: dict, source_type: str) -> SourceConfig:
    """Parse a YAML entry into a SourceConfig."""
    crawler_params = entry.get("crawler_params", {})

    schedule_raw = entry.get("schedule", "weekly")
    try:
        schedule = ScheduleType(schedule_raw)
    except ValueError:
        schedule = ScheduleType.WEEKLY

    return SourceConfig(
        source_id=entry["source_id"],
        domain=entry.get("domain", ""),
        display_name=entry.get("display_name", entry["source_id"]),
        crawler=entry.get("crawler", ""),
        crawler_params=CrawlerParams(**crawler_params),
        schedule=schedule,
        priority=entry.get("priority", 1),
        expected_articles=entry.get("expected_articles"),
        last_known_update=entry.get("last_known_update"),
        notes=entry.get("notes"),
        source_type=source_type,
        license=entry.get("license"),
        domains=entry.get("domains"),
        base_url=entry.get("base_url"),
    )
