from __future__ import annotations

import os

import psycopg
import pytest

from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.config import Settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import Company, ResearchRequest, RunStatus
from mosaic.retrieval.postgres import PostgresHybridRetriever
from mosaic.storage.checkpoints import PostgresCheckpointStore
from mosaic.storage.postgres import (
    PostgresDatabase,
    PostgresEvidenceStore,
    PostgresRunStore,
    psycopg_dsn,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def database() -> PostgresDatabase:
    database_url = os.getenv("MOSAIC_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("set MOSAIC_TEST_DATABASE_URL to an isolated PostgreSQL database")
    if not database_url.rsplit("/", 1)[-1].startswith("mosaic_test"):
        pytest.fail("MOSAIC_TEST_DATABASE_URL must target a database named mosaic_test*")
    database = PostgresDatabase(database_url)
    database.apply_migrations()
    database.open()
    with psycopg.connect(psycopg_dsn(database_url), autocommit=True) as connection:
        connection.execute(
            "TRUNCATE predictions, run_events, research_runs, evidence, "
            "source_artifacts, companies CASCADE"
        )
    yield database
    database.close()


def test_postgres_evidence_retrieval_runs_and_checkpoints(database: PostgresDatabase) -> None:
    company = Company(cik="320193", ticker="AAPL", name="Apple Inc.")
    evidence_store = PostgresEvidenceStore(database)
    evidence_store.register_company(company)
    evidence = demo_evidence()

    assert evidence_store.upsert(evidence) == len(evidence)
    assert evidence_store.upsert(evidence) == 0
    assert evidence_store.get(evidence[0].evidence_id) == evidence[0]
    assert len(evidence_store.get_many(item.evidence_id for item in evidence)) == len(evidence)

    retriever = PostgresHybridRetriever(database)
    hits = retriever.search(
        company_cik=company.cik,
        query="revenue services momentum margin risks sentiment",
        top_k=4,
    )
    assert len(hits) == 4
    assert {hit.evidence_id for hit in hits} == {item.evidence_id for item in evidence}

    checkpoint_store = PostgresCheckpointStore(database)
    checkpoint_store.setup()
    run_store = PostgresRunStore(database)
    service = ResearchService(
        evidence_store=evidence_store,
        run_store=run_store,
        resolver=StaticCompanyResolver(),
        provider=DeterministicModelProvider(),
        settings=Settings(
            environment="test",
            storage_backend="postgres",
            database_url=database.dsn,
        ),
        retriever=retriever,
        checkpointer=checkpoint_store.saver,
    )
    report = service.run(
        ResearchRequest(
            ticker="AAPL",
            question="What do revenue, services momentum, margin risks, and sentiment suggest?",
            top_k=4,
        )
    )

    assert report.status == RunStatus.completed
    assert run_store.get_report(report.run_id) == report
    assert run_store.list_events(report.run_id)[-1].node == "finalize"
    checkpoint = checkpoint_store.saver.get_tuple({"configurable": {"thread_id": report.run_id}})
    assert checkpoint is not None
