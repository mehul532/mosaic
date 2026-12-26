from __future__ import annotations

import asyncio
import os
from datetime import datetime
from unittest.mock import AsyncMock

import psycopg
import pytest
from fastapi.testclient import TestClient

from mosaic import cli
from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.api.app import create_app
from mosaic.config import Settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import Company, ResearchRequest, RunStatus
from mosaic.evals.benchmark import run_paired_benchmark
from mosaic.evals.contracts import CitationReference, RetrievalEvalCase
from mosaic.evals.manifest import build_corpus_snapshot, validate_retrieval_manifest
from mosaic.ingestion.sec import SECIngestionService
from mosaic.retrieval.embedding_build import build_evidence_embeddings
from mosaic.retrieval.embeddings import HashingEmbeddingProvider
from mosaic.retrieval.postgres import PostgresHybridRetriever
from mosaic.storage.checkpoints import PostgresCheckpointStore
from mosaic.storage.postgres import (
    PostgresDatabase,
    PostgresEvidenceStore,
    PostgresRunStore,
    psycopg_dsn,
)

pytestmark = pytest.mark.integration


class AlternateHashingProvider(HashingEmbeddingProvider):
    model_key = "test-hashing-alternate@d1024"
    model_id = "test-hashing-alternate"
    revision = "d1024"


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
            "TRUNCATE predictions, run_events, research_runs, evidence_embeddings, "
            "embedding_models, evidence, source_artifacts, companies CASCADE"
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
    first_build = build_evidence_embeddings(database, HashingEmbeddingProvider())
    second_build = build_evidence_embeddings(database, HashingEmbeddingProvider())
    alternate_build = build_evidence_embeddings(database, AlternateHashingProvider())
    assert first_build.processed_embeddings == len(evidence)
    assert first_build.coverage == 1
    assert second_build.processed_embeddings == 0
    assert alternate_build.processed_embeddings == len(evidence)
    with database.pool.connection() as connection:
        model_counts = connection.execute(
            """
            SELECT model_key, count(*) AS embeddings
            FROM evidence_embeddings GROUP BY model_key ORDER BY model_key
            """
        ).fetchall()
    assert {row["model_key"]: int(row["embeddings"]) for row in model_counts} == {
        "mosaic-hashing-v1@d1024": len(evidence),
        "test-hashing-alternate@d1024": len(evidence),
    }

    retriever = PostgresHybridRetriever(database)
    hits = retriever.search(
        company_cik=company.cik,
        query="revenue services momentum margin risks sentiment",
        top_k=4,
    )
    assert len(hits) == 4
    assert {hit.evidence_id for hit in hits} == {item.evidence_id for item in evidence}
    for day, kinds in (("2026-01-30", set()), ("2026-01-31", {"text", "fact"})):
        known = retriever.search(
            company_cik=company.cik,
            query="revenue services momentum margin risks sentiment",
            as_of=datetime.fromisoformat(f"{day}T00:00:00+00:00"),
        )
        records = evidence_store.get_many(hit.evidence_id for hit in known)
        assert {record.kind.value for record in records} == kinds
    alternate_hits = PostgresHybridRetriever(
        database,
        embedder=AlternateHashingProvider(),
        embedding_model_key="test-hashing-alternate@d1024",
    ).search(
        company_cik=company.cik,
        query="revenue services momentum margin risks sentiment",
        top_k=4,
    )
    assert [hit.evidence_id for hit in alternate_hits] == [hit.evidence_id for hit in hits]
    record = evidence[0]
    benchmark_case = RetrievalEvalCase(
        case_id="paired_fixture",
        snapshot_id="fixture-snapshot",
        ticker="AAPL",
        company_cik=company.cik,
        question="What supported services revenue growth?",
        question_type="single_fact",
        expected_answer="Continued paid subscription growth.",
        gold_evidence_ids=(record.evidence_id,),
        citations=(
            CitationReference(
                evidence_id=record.evidence_id,
                source_id=record.source.source_id,
                accession=record.source.accession,
                form=record.source.form,
                filed_at=record.source.filed_at,
                section_path=record.section_path,
                page=record.page,
            ),
        ),
        reviewer_status="source_verified",
    )
    benchmark = run_paired_benchmark(
        database=database,
        cases=[benchmark_case],
        baseline_provider=HashingEmbeddingProvider(),
        candidate_provider=AlternateHashingProvider(),
        manifest_digest="0" * 64,
        k=4,
    )
    assert benchmark.provisional
    assert benchmark.recommendation == "retain_baseline"
    assert benchmark.delta.recall_at_k == 0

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
    client = TestClient(create_app(service))
    assert client.get(f"/v1/research/{report.run_id}").status_code == 200
    assert client.get("/v1/research/not-a-uuid").status_code == 422
    assert run_store.list_events(report.run_id)[-1].node == "finalize"
    checkpoint = checkpoint_store.saver.get_tuple({"configurable": {"thread_id": report.run_id}})
    assert checkpoint is not None


def test_manifest_validation_detects_source_metadata_and_snapshot_drift(
    database: PostgresDatabase,
) -> None:
    company = Company(cik="320193", ticker="AAPL", name="Apple Inc.")
    store = PostgresEvidenceStore(database)
    store.register_company(company)
    evidence = demo_evidence()
    store.upsert(evidence)
    snapshot = build_corpus_snapshot(database, ("AAPL",))
    record = evidence[0]
    case = RetrievalEvalCase(
        case_id="fixture_case",
        snapshot_id=snapshot.snapshot_id,
        ticker="AAPL",
        company_cik=company.cik,
        question="What supported services revenue growth?",
        question_type="single_fact",
        expected_answer="Continued paid subscription growth.",
        gold_evidence_ids=(record.evidence_id,),
        citations=(
            CitationReference(
                evidence_id=record.evidence_id,
                source_id=record.source.source_id,
                accession=record.source.accession,
                form=record.source.form,
                filed_at=record.source.filed_at,
                section_path=record.section_path,
                page=record.page,
            ),
        ),
        reviewer_status="source_verified",
    )

    valid = validate_retrieval_manifest(
        [case], database=database, snapshot=snapshot, enforce_distribution=False
    )
    assert valid.valid

    store.upsert([record.model_copy(update={"evidence_id": "txt_snapshot_drift"})])
    drifted = validate_retrieval_manifest(
        [case], database=database, snapshot=snapshot, enforce_distribution=False
    )
    assert not drifted.valid
    assert "database corpus has drifted" in drifted.issues[0]


def test_synthetic_demo_and_sec_evidence_cannot_share_a_database(
    database: PostgresDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(environment="test", sec_user_agent="Mosaic Test research@example.com")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    ingest = AsyncMock()
    monkeypatch.setattr(SECIngestionService, "ingest", ingest)
    options = {"forms": ("10-K",), "limit_per_form": 1, "fact_years": 1}

    cli._seed_demo(database.dsn)
    with pytest.raises(SystemExit, match="synthetic"):
        asyncio.run(cli._ingest_sec("AAPL", **options, database_url=database.dsn))
    ingest.assert_not_awaited()

    with database.pool.connection() as connection:
        connection.execute("UPDATE source_artifacts SET parser_version = 'filing-html-v1'")
    with pytest.raises(SystemExit, match="synthetic"):
        cli._seed_demo(database.dsn)
