"""Abstract base crawler with shared rate-limiting, retry, and audit logic."""

from __future__ import annotations

import asyncio
import hashlib
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime

import httpx

from acquisition.acq_config import (
    DEFAULT_RATE_LIMIT,
    MAX_RETRIES,
    REQUEST_TIMEOUT,
    RETRY_BACKOFF_BASE,
    USER_AGENT,
)
from acquisition.models.schemas import CrawlResult, CrawlStatus, SourceConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BaseCrawler(ABC):
    """Base class for all acquisition crawlers.

    Provides rate-limiting, exponential-backoff retry, content hashing,
    and structured crawl logging. Subclasses implement ``crawl`` and
    ``check_update``.
    """

    def __init__(self, rate_limit: float = DEFAULT_RATE_LIMIT) -> None:
        self.rate_limit = rate_limit
        self._last_request_time: float = 0.0

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def crawl(self, source: SourceConfig) -> CrawlResult:
        """Download document from source, return raw content."""

    @abstractmethod
    async def check_update(self, source: SourceConfig) -> bool:
        """Check if source has been updated since last crawl."""

    # ------------------------------------------------------------------
    # Shared HTTP helpers
    # ------------------------------------------------------------------

    async def _rate_limit_wait(self) -> None:
        """Enforce minimum interval between requests (polite crawling)."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self.rate_limit:
            await asyncio.sleep(self.rate_limit - elapsed)
        self._last_request_time = time.monotonic()

    async def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        timeout: float = REQUEST_TIMEOUT,
    ) -> httpx.Response:
        """Make an HTTP request with rate-limiting and retry."""
        default_headers = {"User-Agent": USER_AGENT}
        if headers:
            default_headers.update(headers)

        last_exc: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            await self._rate_limit_wait()
            try:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                    response = await client.request(
                        method, url, params=params, headers=default_headers,
                    )

                if response.status_code == 429:
                    wait = RETRY_BACKOFF_BASE ** attempt
                    logger.warning("rate_limited", url=url, retry_in=wait)
                    await asyncio.sleep(wait)
                    continue

                response.raise_for_status()
                return response

            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                last_exc = exc
                wait = RETRY_BACKOFF_BASE ** attempt
                logger.warning(
                    "request_failed",
                    url=url,
                    attempt=attempt,
                    error=str(exc),
                    retry_in=wait,
                )
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(wait)

        raise last_exc or RuntimeError(f"Request to {url} failed after {MAX_RETRIES} retries")

    async def _get(self, url: str, **kwargs) -> httpx.Response:
        return await self._request("GET", url, **kwargs)

    async def _post(self, url: str, **kwargs) -> httpx.Response:
        return await self._request("POST", url, **kwargs)

    # ------------------------------------------------------------------
    # Content hashing
    # ------------------------------------------------------------------

    @staticmethod
    def compute_hash(content: str | bytes) -> str:
        """SHA-256 hash of content."""
        if isinstance(content, str):
            content = content.encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    # ------------------------------------------------------------------
    # Crawl execution wrapper
    # ------------------------------------------------------------------

    async def execute(self, source: SourceConfig) -> CrawlResult:
        """Run the crawl with timing, error handling, and logging."""
        start = datetime.now(UTC)
        t0 = time.monotonic()

        try:
            result = await self.crawl(source)
            result.duration_seconds = round(time.monotonic() - t0, 2)
            logger.info(
                "crawl_complete",
                source_id=source.source_id,
                status=result.status.value,
                duration=result.duration_seconds,
                articles=result.articles_found,
            )
            return result

        except Exception as exc:
            duration = round(time.monotonic() - t0, 2)
            logger.error(
                "crawl_failed",
                source_id=source.source_id,
                error=str(exc),
                duration=duration,
            )
            return CrawlResult(
                source_id=source.source_id,
                timestamp=start,
                status=CrawlStatus.FAILED,
                error_message=str(exc),
                duration_seconds=duration,
            )
