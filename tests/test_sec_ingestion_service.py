from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from mosaic.domain.models import Company
from mosaic.ingestion.sec import SECIngestionResult, SECIngestionService, select_recent_filings
from mosaic.sources.sec import SECClient
from mosaic.storage.memory import InMemoryEvidenceStore


def test_select_recent_filings_limits_each_requested_form() -> None:
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["a", "b", "c", "d"],
                "filingDate": ["2026-04-01", "2026-01-01", "2025-11-01", "2025-09-01"],
                "form": ["10-Q", "8-K", "10-K", "10-Q"],
                "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
            }
        }
    }

    selected = select_recent_filings(
        submissions,
        forms=("10-K", "10-Q"),
        limit_per_form=1,
    )

    assert [(item.form, item.accession) for item in selected] == [
        ("10-Q", "a"),
        ("10-K", "c"),
    ]


@pytest.mark.asyncio
async def test_sec_ingestion_is_stable_and_filters_fact_history() -> None:
    ticker_payload = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
    accession = "0000320193-26-000001"
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": [accession, "0000320193-26-000002"],
                "filingDate": ["2026-01-30", "2026-02-01"],
                "form": ["10-Q", "8-K"],
                "primaryDocument": ["aapl-20251227.htm", "aapl-8k.htm"],
            }
        }
    }
    company_facts = {
        "cik": 320193,
        "facts": {
            "us-gaap": {
                "Revenue": {
                    "label": "Revenue",
                    "units": {
                        "USD": [
                            {
                                "start": "2025-09-28",
                                "end": "2025-12-27",
                                "val": 100,
                                "accn": accession,
                                "fy": 2026,
                                "fp": "Q1",
                                "form": "10-Q",
                                "filed": "2026-01-30",
                            },
                            {
                                "start": "2015-01-01",
                                "end": "2015-03-31",
                                "val": 10,
                                "accn": "0000320193-15-000001",
                                "fy": 2015,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2015-04-20",
                            },
                        ]
                    },
                }
            }
        },
    }
    html = b"""
    <html><body><h1>Item 2. Management Discussion</h1>
    <p>Quarterly revenue increased as demand for services remained resilient.</p>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files/company_tickers.json":
            return httpx.Response(200, json=ticker_payload)
        if request.url.path.endswith("/submissions/CIK0000320193.json"):
            return httpx.Response(200, json=submissions)
        if request.url.path.endswith("/api/xbrl/companyfacts/CIK0000320193.json"):
            return httpx.Response(200, json=company_facts)
        if request.url.path.endswith("/aapl-20251227.htm"):
            return httpx.Response(200, content=html)
        return httpx.Response(404, content=json.dumps({"error": "unexpected"}).encode())

    transport = httpx.MockTransport(handler)
    store = InMemoryEvidenceStore()
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = SECClient(
            user_agent="Mosaic tests test@example.com",
            requests_per_second=10,
            client=http_client,
        )
        service = SECIngestionService(client=client, store=store)
        first = await service.ingest("aapl", limit_per_form=1, fact_years=5)
        second = await service.ingest("AAPL", limit_per_form=1, fact_years=5)

    assert first.filing_evidence_count == 1
    assert first.fact_evidence_count == 1
    assert first.changed_evidence_count == 2
    assert second.changed_evidence_count == 0
    assert len(store.list_for_company("320193")) == 2


@pytest.mark.asyncio
async def test_batch_ingestion_deduplicates_and_preserves_independent_failures() -> None:
    class TickerClient:
        async def fetch_ticker_map(self) -> dict[str, Company]:
            return {
                "AAPL": Company(cik="320193", ticker="AAPL", name="Apple Inc."),
                "NKE": Company(cik="320187", ticker="NKE", name="NIKE, Inc."),
            }

    service = SECIngestionService(  # type: ignore[arg-type]
        client=TickerClient(), store=InMemoryEvidenceStore()
    )
    success = SECIngestionResult(
        company=Company(cik="320193", ticker="AAPL", name="Apple Inc."),
        filings=(),
        filing_evidence_count=0,
        fact_evidence_count=0,
        stored_evidence_count=0,
        changed_evidence_count=0,
    )
    service._ingest_company = AsyncMock(  # type: ignore[method-assign]
        side_effect=[success, RuntimeError("company-specific failure")]
    )

    result = await service.ingest_batch(("aapl", "AAPL", "nke", "missing"))

    assert result.requested_tickers == ("AAPL", "NKE", "MISSING")
    assert tuple(item.company.ticker for item in result.results) == ("AAPL",)
    assert [(item.ticker, item.error_type) for item in result.failures] == [
        ("NKE", "RuntimeError"),
        ("MISSING", "UnknownTicker"),
    ]
