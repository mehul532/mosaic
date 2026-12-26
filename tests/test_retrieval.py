from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mosaic.demo import demo_evidence
from mosaic.domain.models import FactEvidence, TextEvidence
from mosaic.retrieval.hybrid import HybridRetriever
from mosaic.storage.memory import InMemoryEvidenceStore


def test_hybrid_retrieval_records_component_ranks() -> None:
    records = demo_evidence()
    store = InMemoryEvidenceStore(records)
    hits = HybridRetriever(store).search(
        company_cik="320193",
        query="What was net sales revenue for the period?",
        top_k=3,
    )
    fact = next(record for record in records if isinstance(record, FactEvidence))
    assert hits[0].evidence_id == fact.evidence_id
    assert hits[0].lexical_rank is not None
    assert hits[0].dense_rank is not None
    assert hits[0].reranker_score is not None


def test_retrieval_never_crosses_company_boundary() -> None:
    records = demo_evidence()
    original = next(record for record in records if isinstance(record, TextEvidence))
    other = original.model_copy(update={"evidence_id": "txt_other", "company_cik": "0000789019"})
    store = InMemoryEvidenceStore([*records, other])
    hits = HybridRetriever(store).search(
        company_cik="0000320193",
        query=other.text,
        top_k=10,
    )
    assert "txt_other" not in {hit.evidence_id for hit in hits}


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (datetime(2020, 1, 1, tzinfo=timezone.utc), set()),
        (datetime(2026, 1, 30, 23, tzinfo=timezone.utc), set()),
        (datetime(2026, 1, 31, 1, tzinfo=timezone(timedelta(hours=9))), set()),
        (datetime(2026, 1, 31, tzinfo=timezone.utc), {"text", "fact"}),
        (datetime(2026, 2, 1), {"text", "fact", "news"}),
        (None, {"text", "fact", "news"}),
    ],
    ids=["years-before", "filing-day", "filing-day-in-utc", "day-after-filing", "naive", "no-date"],
)
def test_as_of_hides_evidence_published_on_or_after_that_day(
    as_of: datetime | None, expected: set[str]
) -> None:
    store = InMemoryEvidenceStore(demo_evidence())
    hits = HybridRetriever(store).search(
        company_cik="320193",
        query="revenue services momentum margin risks sentiment",
        as_of=as_of,
    )
    records = store.get_many(hit.evidence_id for hit in hits)
    assert {record.kind.value for record in records} == expected
