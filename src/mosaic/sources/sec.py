"""Rate-aware client for first-party SEC EDGAR endpoints."""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections.abc import Mapping
from typing import Any

import httpx

from mosaic.domain.identifiers import normalize_cik
from mosaic.domain.models import Company

DATA_BASE_URL = "https://data.sec.gov"
ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


class SECClientError(RuntimeError):
    pass


class SECIdentityError(SECClientError):
    pass


class AsyncRateLimiter:
    """A simple serialized limiter with a strict average request interval."""

    def __init__(self, requests_per_second: float, *, clock: Any = time.monotonic) -> None:
        if not 0 < requests_per_second <= 10:
            raise ValueError("SEC request rate must be in (0, 10]")
        self._interval = 1 / requests_per_second
        self._clock = clock
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = self._clock()
            wait_seconds = max(0.0, self._next_allowed - now)
            if wait_seconds:
                await asyncio.sleep(wait_seconds)
            self._next_allowed = max(self._clock(), self._next_allowed) + self._interval


class SECClient:
    def __init__(
        self,
        *,
        user_agent: str,
        requests_per_second: float = 8,
        timeout_seconds: float = 30,
        max_retries: int = 3,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not _valid_user_agent(user_agent):
            raise SECIdentityError(
                "MOSAIC_SEC_USER_AGENT must identify the application and a real contact email"
            )
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)
        self._owns_client = client is None
        self._headers = {
            "User-Agent": user_agent.strip(),
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
        }
        self._limiter = AsyncRateLimiter(requests_per_second)
        self._max_retries = max_retries

    async def __aenter__(self) -> SECClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def get_json(self, url: str) -> dict[str, Any]:
        response = await self._get(url)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SECClientError(f"SEC returned invalid JSON for {url}") from exc
        if not isinstance(payload, dict):
            raise SECClientError(f"SEC returned a non-object JSON payload for {url}")
        return payload

    async def get_bytes(self, url: str) -> bytes:
        return (await self._get(url)).content

    async def fetch_ticker_map(self) -> dict[str, Company]:
        payload = await self.get_json(TICKER_MAP_URL)
        companies: dict[str, Company] = {}
        for raw_record in payload.values():
            if not isinstance(raw_record, Mapping):
                continue
            ticker = str(raw_record.get("ticker", "")).upper()
            title = str(raw_record.get("title", "")).strip()
            cik = raw_record.get("cik_str")
            if ticker and title and cik is not None:
                companies[ticker] = Company(cik=cik, ticker=ticker, name=title)
        return companies

    async def fetch_submissions(self, cik: str | int) -> dict[str, Any]:
        canonical = normalize_cik(cik)
        return await self.get_json(f"{DATA_BASE_URL}/submissions/CIK{canonical}.json")

    async def fetch_company_facts(self, cik: str | int) -> dict[str, Any]:
        canonical = normalize_cik(cik)
        return await self.get_json(f"{DATA_BASE_URL}/api/xbrl/companyfacts/CIK{canonical}.json")

    async def fetch_filing_document(
        self, cik: str | int, accession: str, primary_document: str
    ) -> bytes:
        return await self.get_bytes(filing_document_url(cik, accession, primary_document))

    async def _get(self, url: str) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            await self._limiter.acquire()
            try:
                response = await self._client.get(url, headers=self._headers, follow_redirects=True)
                if response.status_code not in TRANSIENT_STATUS_CODES:
                    response.raise_for_status()
                    return response
                last_error = SECClientError(
                    f"SEC transient response {response.status_code} for {url}"
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
            except httpx.HTTPStatusError as exc:
                raise SECClientError(
                    f"SEC request failed with {exc.response.status_code} for {url}"
                ) from exc

            if attempt < self._max_retries:
                retry_after = _retry_after_seconds(response) if "response" in locals() else None
                backoff = retry_after if retry_after is not None else 0.25 * (2**attempt)
                await asyncio.sleep(backoff + random.uniform(0, backoff * 0.1))

        raise SECClientError(f"SEC request exhausted retries for {url}") from last_error


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw_value = response.headers.get("Retry-After")
    if raw_value is None:
        return None
    try:
        return min(float(raw_value), 60.0)
    except ValueError:
        return None


def _valid_user_agent(value: str) -> bool:
    return bool(value and re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", value))


def filing_document_url(cik: str | int, accession: str, primary_document: str) -> str:
    cik_digits = str(int(normalize_cik(cik)))
    accession_digits = accession.replace("-", "")
    if not re.fullmatch(r"\d{18}", accession_digits):
        raise SECClientError("accession must contain exactly 18 digits")
    if "/" in primary_document or "\\" in primary_document:
        raise SECClientError("primary document must be a basename")
    return f"{ARCHIVES_BASE_URL}/{cik_digits}/{accession_digits}/{primary_document}"
