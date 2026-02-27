"""Configuration for the acquisition pipeline.

Reads from environment variables with sensible defaults. Does NOT modify
the main ATANOR config.py — this is a separate config namespace to avoid
cross-branch conflicts.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ACQ_BASE_DIR = Path(__file__).resolve().parent.parent
ACQ_DATA_DIR = ACQ_BASE_DIR / "data" / "acquisition"
ACQ_RAW_DIR = ACQ_DATA_DIR / "raw"  # downloaded raw files
ACQ_DB_PATH = ACQ_DATA_DIR / "acquisition.db"
SOURCE_REGISTRY_PATH = Path(__file__).resolve().parent / "source_registry.yaml"

# ---------------------------------------------------------------------------
# Normattiva Open Data API (no key required)
# ---------------------------------------------------------------------------
NORMATTIVA_BASE_URL = "https://api.normattiva.it/t/normattiva.api/bff-opendata/v1/api/v1"
NORMATTIVA_EXPORT_POLL_INTERVAL = 5  # seconds between poll attempts
NORMATTIVA_EXPORT_POLL_MAX = 60  # max seconds to wait for export

# ---------------------------------------------------------------------------
# CNEL
# ---------------------------------------------------------------------------
CNEL_BASE_URL = "https://www.cnel.it"
CNEL_TIMEOUT = 30  # seconds

# ---------------------------------------------------------------------------
# OpenGA (administrative justice open data)
# ---------------------------------------------------------------------------
OPENGA_BASE_URL = "https://openga.giustizia-amministrativa.it"

# ---------------------------------------------------------------------------
# Corte Costituzionale
# ---------------------------------------------------------------------------
CORTE_COST_BASE_URL = "https://www.cortecostituzionale.it"

# ---------------------------------------------------------------------------
# SentenzeWeb (Cassazione)
# ---------------------------------------------------------------------------
SENTENZEWEB_BASE_URL = "https://www.italgiure.giustizia.it/sncass"

# ---------------------------------------------------------------------------
# Crawl behaviour
# ---------------------------------------------------------------------------
DEFAULT_RATE_LIMIT = 2.0  # seconds between requests per domain
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0  # exponential backoff multiplier
REQUEST_TIMEOUT = 30  # seconds
USER_AGENT = "ATANOR-Legal-ETL/1.0 (academic research; polite crawler)"

# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------
HUMAN_REVIEW_THRESHOLD = 0.50  # flag if >50% of articles changed in one crawl

# ---------------------------------------------------------------------------
# Massima extraction (LLM)
# ---------------------------------------------------------------------------
MASSIMA_MODEL = os.getenv("MASSIMA_MODEL", "openai/gpt-4o-mini")
MASSIMA_MIN_MOTIVI_TOKENS = 200  # skip massima generation for trivial decisions
MASSIMA_MAX_TOKENS = 300

# ---------------------------------------------------------------------------
# OCR (optional, for pre-2016 scanned PDFs)
# ---------------------------------------------------------------------------
OCR_ENGINE = os.getenv("OCR_ENGINE", "tesseract")  # 'tesseract' | 'easyocr'
OCR_MIN_CONFIDENCE = 0.70

# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
SCHEDULER_TIMEZONE = "Europe/Rome"
