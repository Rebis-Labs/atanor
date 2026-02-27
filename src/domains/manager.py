"""Domain configuration loader and active-domain switcher."""

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pydantic model for a domain config entry
# ---------------------------------------------------------------------------


class ChunkingParams(BaseModel):
    chunk_size: int = config.CHUNK_SIZE
    chunk_overlap: int = config.CHUNK_OVERLAP


class DomainSource(BaseModel):
    name: str
    type: str  # 'manual_upload' | 'crawler'


class DomainConfig(BaseModel):
    domain_id: str
    display_name: str
    collection_prefix: str
    system_prompt_override: str = ""
    include_jurisprudence: bool = False
    chunking_params: ChunkingParams = Field(default_factory=ChunkingParams)
    eval_dataset: str = ""
    sources: list[DomainSource] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class DomainManager:
    """
    Loads domain definitions from domain_config.yaml and provides
    a domain switcher for the retriever and prompt system.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        self._config_path = config_path or config.DOMAIN_CONFIG_PATH
        self._domains: dict[str, DomainConfig] = {}
        self._active_domain_id: str = ""
        self._load()

    def _load(self) -> None:
        """Parse domain_config.yaml and register all domain definitions."""
        path = Path(self._config_path)
        if not path.exists():
            logger.warning("domain_config_not_found", path=str(path))
            return

        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        for domain_id, data in (raw.get("domains") or {}).items():
            data.setdefault("domain_id", domain_id)
            try:
                self._domains[domain_id] = DomainConfig(**data)
            except Exception as exc:
                logger.error("domain_parse_error", domain_id=domain_id, error=str(exc))

        logger.info("domains_loaded", count=len(self._domains), ids=list(self._domains))

        if self._domains and not self._active_domain_id:
            self._active_domain_id = next(iter(self._domains))

    def list_domains(self) -> list[DomainConfig]:
        """Return all registered domain configurations."""
        return list(self._domains.values())

    def get_domain(self, domain_id: str) -> Optional[DomainConfig]:
        """Return a specific domain config by ID."""
        return self._domains.get(domain_id)

    def set_active_domain(self, domain_id: str) -> DomainConfig:
        """
        Switch the active domain.

        Args:
            domain_id: The domain to activate.

        Returns:
            The activated DomainConfig.

        Raises:
            KeyError: If domain_id is not registered.
        """
        if domain_id not in self._domains:
            raise KeyError(f"Unknown domain: {domain_id!r}. Known: {list(self._domains)}")
        self._active_domain_id = domain_id
        domain = self._domains[domain_id]
        logger.info("domain_switched", domain_id=domain_id, display=domain.display_name)
        return domain

    @property
    def active(self) -> Optional[DomainConfig]:
        """Return the currently active DomainConfig."""
        return self._domains.get(self._active_domain_id)

    @property
    def active_id(self) -> str:
        return self._active_domain_id


# Module-level singleton
_manager: Optional[DomainManager] = None


def get_domain_manager() -> DomainManager:
    """Return the singleton DomainManager (loaded once per process)."""
    global _manager
    if _manager is None:
        _manager = DomainManager()
    return _manager
