"""SQLAlchemy models for crawl metadata, audit trail, and change tracking."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "acquisition" / "acquisition.db"


class Base(DeclarativeBase):
    pass


class CrawlLog(Base):
    """Full audit entry per crawl attempt."""

    __tablename__ = "crawl_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_id = Column(String, nullable=False, index=True)
    started_at = Column(DateTime, default=lambda: datetime.now(UTC))
    completed_at = Column(DateTime, nullable=True)
    status = Column(String, nullable=False)  # success | no_change | failed | partial
    content_hash = Column(String, nullable=True)
    articles_added = Column(Integer, default=0)
    articles_modified = Column(Integer, default=0)
    articles_deleted = Column(Integer, default=0)
    error_message = Column(Text, nullable=True)
    duration_seconds = Column(Float, default=0.0)


class DocumentRegistry(Base):
    """Tracks the current state of each indexed source document."""

    __tablename__ = "document_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_id = Column(String, nullable=False, unique=True, index=True)
    domain = Column(String, nullable=False)
    source_type = Column(String, default="legislation")  # legislation | jurisprudence
    current_hash = Column(String, nullable=True)
    article_hashes = Column(JSON, nullable=True)  # {article_num: sha256}
    last_crawled = Column(DateTime, nullable=True)
    last_changed = Column(DateTime, nullable=True)
    chunk_count = Column(Integer, default=0)
    collection_name = Column(String, nullable=True)


class SourceHealth(Base):
    """Operational health tracking per source."""

    __tablename__ = "source_health"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_id = Column(String, nullable=False, unique=True, index=True)
    consecutive_failures = Column(Integer, default=0)
    last_success = Column(DateTime, nullable=True)
    avg_crawl_duration = Column(Float, default=0.0)
    is_active = Column(Boolean, default=True)


class JudgmentRegistry(Base):
    """Tracks indexed jurisprudence judgments."""

    __tablename__ = "judgment_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    judgment_id = Column(String, nullable=False, unique=True, index=True)
    source = Column(String, nullable=False)  # openga, sentenzeweb, etc.
    court = Column(String, nullable=False)
    number = Column(String, nullable=False)
    year = Column(Integer, nullable=False)
    domain = Column(String, nullable=False)
    content_hash = Column(String, nullable=True)
    has_massima = Column(Boolean, default=False)
    massima_is_official = Column(Boolean, default=False)
    chunk_count = Column(Integer, default=0)
    indexed_at = Column(DateTime, default=lambda: datetime.now(UTC))


class MassimaCache(Base):
    """Cache for LLM-generated massime to avoid re-generation."""

    __tablename__ = "massima_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    judgment_id = Column(String, nullable=False, unique=True, index=True)
    massima_text = Column(Text, nullable=False)
    is_official = Column(Boolean, default=False)
    generation_model = Column(String, nullable=True)
    confidence = Column(Float, default=1.0)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


# ---------------------------------------------------------------------------
# Engine & session factory
# ---------------------------------------------------------------------------


def get_engine(db_path: Path | None = None):
    """Create or return the SQLAlchemy engine."""
    path = db_path or _DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path}", echo=False)


def init_db(db_path: Path | None = None) -> None:
    """Create all tables if they don't exist."""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)


def get_session(db_path: Path | None = None) -> Session:
    """Return a new SQLAlchemy session."""
    engine = get_engine(db_path)
    factory = sessionmaker(bind=engine)
    return factory()
