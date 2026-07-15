from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

from mosaic.domain.models import TableEvidence, TextEvidence
from mosaic.ingestion.filings import FilingParser
from mosaic.ingestion.xbrl import CompanyFactsNormalizer


def test_filing_parser_preserves_sections_tables_and_stable_ids() -> None:
    html = b"""
    <html><body>
      <h1>Item 1. Business</h1>
      <p>The company develops products and services for customers in several markets worldwide.</p>
      <h2>Item 1A. Risk Factors</h2>
      <p>Demand could decline if economic conditions deteriorate or customer preferences change.</p>
      <table><tr><th>Metric</th><th>2026</th></tr><tr><td>Revenue</td><td>100</td></tr></table>
    </body></html>
    """
    parser = FilingParser(max_chunk_characters=500)
    kwargs = {
        "company_cik": "320193",
        "source_url": "https://example.invalid/filing.htm",
        "accession": "0000320193-26-000001",
        "form": "10-K",
        "filed_at": date(2026, 1, 30),
        "retrieved_at": datetime(2026, 1, 31, tzinfo=timezone.utc),
    }
    first = parser.parse(html, **kwargs)
    second = parser.parse(html, **kwargs)

    assert [record.evidence_id for record in first] == [record.evidence_id for record in second]
    assert any(
        isinstance(record, TextEvidence) and "Risk Factors" in record.section_path[-1]
        for record in first
    )
    table = next(record for record in first if isinstance(record, TableEvidence))
    assert table.columns == ("Metric", "2026")
    assert table.rows == (("Revenue", "100"),)


def test_company_facts_normalizer_retains_dimensions_and_deduplicates() -> None:
    record = {
        "start": "2025-09-28",
        "end": "2025-12-27",
        "val": 100,
        "accn": "0000320193-26-000001",
        "fy": 2026,
        "fp": "Q1",
        "form": "10-Q",
        "filed": "2026-01-30",
        "frame": "CY2025Q4",
    }
    payload = {
        "cik": 320193,
        "facts": {
            "us-gaap": {
                "Revenue": {
                    "label": "Revenue",
                    "units": {"USD": [record, dict(record)]},
                }
            }
        },
    }
    facts = CompanyFactsNormalizer().normalize(
        payload,
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        retrieved_at=datetime(2026, 1, 31, tzinfo=timezone.utc),
    )

    assert len(facts) == 1
    assert facts[0].value == Decimal("100")
    assert facts[0].period_start == date(2025, 9, 28)
    assert facts[0].period_end == date(2025, 12, 27)
    assert facts[0].source.accession == "0000320193-26-000001"
