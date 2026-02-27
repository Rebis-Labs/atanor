"""Central configuration for ATANOR. All tuneable parameters live here."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_RAW_DIR = str(BASE_DIR / "data" / "raw")
CHROMA_PERSIST_DIR = str(BASE_DIR / "data" / "processed" / "chroma")
AUDIT_LOG_DIR = str(BASE_DIR / "data" / "audit")
DOMAIN_CONFIG_PATH = str(BASE_DIR / "domain_config.yaml")

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = "BAAI/bge-m3"
EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "cpu")  # cpu | mps | cuda
GENERATION_MODEL: str = "openai/gpt-4o-mini"
GRADING_MODEL: str = "openai/gpt-4o-mini"
RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 600          # tokens
CHUNK_OVERLAP: int = 120       # tokens
DEDUP_THRESHOLD: float = 0.90  # Jaccard similarity above which chunks are duplicates

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K_RETRIEVAL: int = 10   # candidates from each retriever (dense + BM25)
TOP_K_FINAL: int = 3        # documents returned after RRF / reranking
RRF_K: int = 60             # RRF constant (standard)

# ---------------------------------------------------------------------------
# CRAG
# ---------------------------------------------------------------------------
MAX_CRAG_REWRITES: int = 2

# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
CONVERSATION_BUFFER_SIZE: int = 5  # turns kept per session

# ---------------------------------------------------------------------------
# Upload limits
# ---------------------------------------------------------------------------
MAX_UPLOAD_SIZE_MB: int = 50
MAX_TOTAL_UPLOAD_SIZE_MB: int = 500

# ---------------------------------------------------------------------------
# Feature flags
# ---------------------------------------------------------------------------
ENABLE_RERANKER: bool = True  # cross-encoder reranking
RERANKER_SCORE_THRESHOLD: float = 0.0  # drop chunks scoring below this

# ---------------------------------------------------------------------------
# Language support
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES: list[str] = ["it", "en", "pt", "de"]
MAX_INPUT_LENGTH: int = 2000

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# ---------------------------------------------------------------------------
# LangSmith / tracing (optional)
# ---------------------------------------------------------------------------
LANGSMITH_TRACING: str = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_ENDPOINT: str = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "Atanor")
