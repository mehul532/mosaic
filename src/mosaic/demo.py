"""Deterministic public-like fixtures for local demos and CI."""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone
from decimal import Decimal

from mosaic.domain.identifiers import stable_id
from mosaic.domain.models import FactEvidence, NewsEvidence, SourceRef, TextEvidence

DEMO_PARSER_VERSION = "demo-v1"


def demo_evidence() -> list[TextEvidence | FactEvidence | NewsEvidence]:
    retrieved_at = datetime(2026, 1, 31, tzinfo=timezone.utc)
    filing_source = _source(
        "https://example.invalid/aapl/10-q",
        "demo-aapl-10q-v1",
        retrieved_at,
        accession="0000320193-26-000001",
        form="10-Q",
        filed_at=date(2026, 1, 30),
    )
    news_source = _source(
        "https://example.invalid/news/services-growth",
        "demo-news-v1",
        retrieved_at,
    )
    records: list[TextEvidence | FactEvidence | NewsEvidence] = []
    text_inputs = (
        (
            "Services",
            "Services revenue increased year over year, supported by continued growth "
            "in paid subscriptions.",
        ),
        (
            "Risk Factors",
            "Gross margin could face pressure from product mix, component costs, and "
            "foreign exchange movements.",
        ),
    )
    for section, text in text_inputs:
        records.append(
            TextEvidence(
                evidence_id=stable_id("txt", filing_source.source_id, section, text),
                company_cik="0000320193",
                source=filing_source,
                text=text,
                section_path=("10-Q", section),
            )
        )
    records.append(
        FactEvidence(
            evidence_id=stable_id(
                "fac",
                "0000320193",
                "us-gaap",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "USD",
                date(2025, 12, 27),
                Decimal("124300000000"),
            ),
            company_cik="0000320193",
            source=filing_source,
            taxonomy="us-gaap",
            concept="RevenueFromContractWithCustomerExcludingAssessedTax",
            label="Net sales",
            value=Decimal("124300000000"),
            unit="USD",
            period_start=date(2025, 9, 28),
            period_end=date(2025, 12, 27),
            fiscal_year=2026,
            fiscal_period="Q1",
            frame="CY2025Q4",
        )
    )
    headline = "Apple services momentum remains a focus after quarterly results"
    records.append(
        NewsEvidence(
            evidence_id=stable_id("nws", news_source.source_id, headline),
            company_cik="0000320193",
            source=news_source,
            headline=headline,
            excerpt="Investors focused on services growth and product gross margins.",
            publisher="Demo Financial Wire",
            published_at=datetime(2026, 1, 31, 12, tzinfo=timezone.utc),
            license_class="demo_fixture",
        )
    )
    return records


def _source(
    url: str,
    content: str,
    retrieved_at: datetime,
    *,
    accession: str | None = None,
    form: str | None = None,
    filed_at: date | None = None,
) -> SourceRef:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return SourceRef(
        source_id=stable_id("src", url, digest),
        source_url=url,
        retrieved_at=retrieved_at,
        content_sha256=digest,
        accession=accession,
        form=form,
        filed_at=filed_at,
        parser_version=DEMO_PARSER_VERSION,
    )
