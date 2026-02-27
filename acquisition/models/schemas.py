"""Pydantic v2 schemas for the acquisition pipeline (legislation + jurisprudence)."""

from __future__ import annotations

import enum
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CrawlStatus(str, enum.Enum):
    SUCCESS = "success"
    NO_CHANGE = "no_change"
    FAILED = "failed"
    PARTIAL = "partial"


class ScheduleType(str, enum.Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    MANUAL = "manual"


# ---------------------------------------------------------------------------
# Source registry models (deserialized from source_registry.yaml)
# ---------------------------------------------------------------------------


class CrawlerParams(BaseModel):
    """Parameters passed to a specific crawler implementation."""

    tipo_atto: str | None = None
    numero: int | None = None
    anno: int | None = None
    data: str | None = None
    formato_export: str = "txt"
    multivigenza: bool = True
    # CNEL-specific
    sector_code: str | None = None
    contract_name: str | None = None
    # Generic HTTP download
    url: str | None = None
    type: str | None = None
    # OpenGA-specific
    resource_format: str | None = None
    # SentenzeWeb / Corte Cost
    rate_limit_seconds: int = 2
    respect_robots_txt: bool = True
    has_official_massime: bool = False

    model_config = {"extra": "allow"}


class SourceConfig(BaseModel):
    """A single entry in the source registry."""

    source_id: str
    domain: str
    display_name: str
    crawler: str  # crawler type key: 'normattiva', 'cnel', 'gazzetta', 'mit_portal', 'openga', etc.
    crawler_params: CrawlerParams = Field(default_factory=CrawlerParams)
    schedule: ScheduleType = ScheduleType.WEEKLY
    priority: int = 1
    expected_articles: int | None = None
    last_known_update: str | None = None
    notes: str | None = None
    # Jurisprudence-specific
    source_type: Literal["legislation", "jurisprudence"] = "legislation"
    license: str | None = None
    domains: list[str] | None = None  # multi-domain sources (jurisprudence)
    base_url: str | None = None


# ---------------------------------------------------------------------------
# Crawl results
# ---------------------------------------------------------------------------


class CrawlResult(BaseModel):
    """Output of a single crawl attempt."""

    source_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: CrawlStatus
    content_hash: str | None = None
    raw_content_path: str | None = None
    raw_text: str | None = None
    error_message: str | None = None
    duration_seconds: float = 0.0
    articles_found: int = 0


# ---------------------------------------------------------------------------
# Legislation models (Module 5.4)
# ---------------------------------------------------------------------------


class ArticleUnit(BaseModel):
    """A single article extracted from a legal text."""

    article_number: str  # "1", "2-bis", "143-quater"
    title: str = ""
    text: str
    commi: list[str] = Field(default_factory=list)
    content_hash: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class AcquiredDocument(BaseModel):
    """A fully processed document ready for indexing."""

    source_id: str
    domain: str
    raw_text: str
    articles: list[ArticleUnit] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str = ""
    acquired_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ChangeDelta(BaseModel):
    """Result of comparing old vs. new article hashes."""

    source_id: str
    added_articles: list[str] = Field(default_factory=list)
    modified_articles: list[str] = Field(default_factory=list)
    deleted_articles: list[str] = Field(default_factory=list)
    unchanged_articles: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    review_reason: str | None = None


# ---------------------------------------------------------------------------
# Jurisprudence models (Module 5.4b)
# ---------------------------------------------------------------------------


class ArticleCitedRef(BaseModel):
    """A reference to a legislative article cited in a judgment."""

    atto: str  # e.g. "Codice Civile", "D.Lgs. 81/2008"
    articolo: str  # e.g. "2043"
    comma: str | None = None


class JudgmentCitedRef(BaseModel):
    """A reference to another judgment cited in a judgment."""

    court: str
    number: str
    year: int


class JudgmentRaw(BaseModel):
    """Raw judgment data as received from a crawler."""

    source: Literal["openga", "sentenzeweb", "corte_cost", "bdp", "manual"]
    source_id: str
    court: str
    court_section: str | None = None
    judgment_type: Literal["sentenza", "ordinanza", "decreto", "parere"] = "sentenza"
    number: str
    year: int
    date_published: date | None = None
    materia: str | None = None
    esito: str | None = None
    parties_anonymized: str | None = None
    full_text: str
    full_text_source: Literal["digital", "ocr", "html_parsed", "csv"] = "digital"
    ocr_confidence: float | None = None
    has_official_massima: bool = False
    official_massima: str | None = None
    url: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    crawled_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class JudgmentParsed(BaseModel):
    """A judgment after section-level parsing."""

    judgment_id: str
    raw: JudgmentRaw
    sections: dict[str, str] = Field(default_factory=dict)
    section_confidence: float = 0.0
    articoli_citati: list[ArticleCitedRef] = Field(default_factory=list)
    sentenze_citate: list[JudgmentCitedRef] = Field(default_factory=list)
    judges: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    parsed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MassimaResult(BaseModel):
    """A massima (legal principle summary) for a judgment."""

    judgment_id: str
    text: str
    articoli_citati: list[ArticleCitedRef] = Field(default_factory=list)
    esito: str | None = None
    is_official: bool = False
    is_generated: bool = False
    generation_model: str | None = None
    confidence: float = 1.0
    generated_at: datetime | None = None
