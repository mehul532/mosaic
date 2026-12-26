from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.api.app import create_app
from mosaic.config import Settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import FactEvidence, ResearchRequest, RunStatus, SpecialistLens
from mosaic.storage.memory import InMemoryEvidenceStore, InMemoryRunStore


def _service(with_evidence: bool = True) -> ResearchService:
    return ResearchService(
        evidence_store=InMemoryEvidenceStore(demo_evidence() if with_evidence else ()),
        run_store=InMemoryRunStore(),
        resolver=StaticCompanyResolver(),
        provider=DeterministicModelProvider(),
        settings=Settings(environment="test"),
    )


def test_graph_completes_grounded_demo_with_parallel_specialists() -> None:
    service = _service()
    report = service.run(
        ResearchRequest(
            ticker="AAPL",
            question="What do revenue, services momentum, margin risks, and sentiment suggest?",
        )
    )
    assert report.status == RunStatus.completed
    assert report.metrics.groundedness == 1
    assert report.metrics.citation_coverage == 1
    assert report.metrics.revisions == 0
    assert len(report.claims) == 4
    events = service.run_store.list_events(report.run_id)
    assert {event.node for event in events} >= {
        "fundamentals",
        "bull",
        "bear",
        "sentiment",
        "verify_claim",
        "finalize",
    }


def test_graph_caps_revisions_and_returns_partial_report() -> None:
    report = _service(with_evidence=False).run(
        ResearchRequest(ticker="AAPL", question="What supports the investment case today?")
    )
    assert report.status == RunStatus.partial
    assert report.metrics.revisions == 3
    assert not report.claims
    assert all(section.insufficient_evidence for section in report.sections)


def test_readme_refusal_example_returns_a_partial_report() -> None:
    report = _service().run(ResearchRequest(ticker="AAPL", question="Who audits the company?"))
    assert report.status == RunStatus.partial
    assert all(section.insufficient_evidence for section in report.sections)


@pytest.mark.parametrize(
    ("period_start", "expected"),
    [
        (date(2025, 9, 28), "for the period from 2025-09-28 through 2026-03-28."),
        (None, "as of 2026-03-28."),
    ],
    ids=["six-months", "balance-sheet"],
)
def test_reported_figure_states_the_whole_period(period_start: date | None, expected: str) -> None:
    fact = next(record for record in demo_evidence() if isinstance(record, FactEvidence))
    period = {"period_start": period_start, "period_end": date(2026, 3, 28)}
    draft = DeterministicModelProvider().draft(
        run_id="run",
        lens=SpecialistLens.fundamentals,
        request=ResearchRequest(ticker="AAPL", question="What were net sales?"),
        evidence=[fact.model_copy(update=period)],
    )
    assert draft.claims[0].text.endswith(expected)


def test_as_of_report_does_not_use_later_filings() -> None:
    report = _service().run(
        ResearchRequest(
            ticker="AAPL",
            question="What do revenue, services momentum, margin risks, and sentiment suggest?",
            as_of=datetime(2020, 1, 1, tzinfo=timezone.utc),
        )
    )
    assert report.data_snapshot_at.year == 2020
    assert report.status == RunStatus.partial
    assert not report.claims


def test_api_contract_and_run_lookup() -> None:
    client = TestClient(create_app(_service()))
    assert client.get("/healthz").json()["status"] == "ok"
    response = client.post(
        "/v1/research",
        json={
            "ticker": "AAPL",
            "question": "What do revenue, services momentum, margin risks, and sentiment suggest?",
        },
    )
    assert response.status_code == 200
    run_id = response.json()["run_id"]
    assert client.get(f"/v1/research/{run_id}").status_code == 200
    events = client.get(f"/v1/research/{run_id}/events").json()
    assert events[-1]["node"] == "finalize"


def test_api_rejects_unresolved_ticker() -> None:
    client = TestClient(create_app(_service()))
    response = client.post(
        "/v1/research",
        json={"ticker": "ZZZZ", "question": "What evidence supports this company?"},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("path", ["/v1/research/not-a-uuid", "/v1/research/not-a-uuid/events"])
def test_api_rejects_a_malformed_run_id(path: str) -> None:
    assert TestClient(create_app(_service())).get(path).status_code == 422


def test_api_rejects_a_nul_character_that_postgres_cannot_store() -> None:
    response = TestClient(create_app(_service())).post(
        "/v1/research", json={"ticker": "AAPL", "question": "What are the risks\x00 today?"}
    )
    assert response.status_code == 422


def test_api_allows_configured_frontend_origin() -> None:
    client = TestClient(create_app(_service()))
    response = client.options(
        "/v1/research",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_unimplemented_model_provider_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOSAIC_LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError, match="llm_provider"):
        Settings(environment="test")
