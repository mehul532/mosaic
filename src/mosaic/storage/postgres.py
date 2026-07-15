"""Durable PostgreSQL repositories for evidence, runs, and company resolution."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import TypeAdapter

from mosaic.domain.identifiers import normalize_cik
from mosaic.domain.models import Company, Evidence, ResearchReport, RunEvent
from mosaic.retrieval.hybrid import HashingEmbedder, evidence_text

_EVIDENCE_ADAPTER: TypeAdapter[Evidence] = TypeAdapter(Evidence)


def psycopg_dsn(database_url: str) -> str:
    """Translate SQLAlchemy-style URLs to a DSN understood by Psycopg."""

    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


class PostgresDatabase:
    """Own a connection pool and provide explicit schema setup/teardown hooks."""

    def __init__(self, database_url: str, *, min_size: int = 1, max_size: int = 8) -> None:
        self.dsn = psycopg_dsn(database_url)
        self.pool = ConnectionPool(
            self.dsn,
            min_size=min_size,
            max_size=max_size,
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
            configure=_configure_connection,
        )

    def open(self) -> None:
        self.pool.open(wait=True)

    def close(self) -> None:
        self.pool.close()

    def apply_migrations(self, migration_dir: Path | None = None) -> None:
        source_checkout = Path(__file__).resolve().parents[3] / "migrations"
        directory = migration_dir or (
            Path.cwd() / "migrations" if (Path.cwd() / "migrations").is_dir() else source_checkout
        )
        migrations = sorted(directory.glob("*.sql"))
        if not migrations:
            raise FileNotFoundError(f"no SQL migrations found in {directory}")
        with psycopg.connect(self.dsn, autocommit=True) as connection:
            for migration in migrations:
                connection.execute(migration.read_text(encoding="utf-8"), prepare=False)


def _configure_connection(connection: psycopg.Connection[Any]) -> None:
    register_vector(connection)


class PostgresEvidenceStore:
    """Store typed evidence as JSONB plus searchable text and pinned embeddings."""

    def __init__(
        self,
        database: PostgresDatabase,
        *,
        embedding_dimensions: int = 1024,
        embedding_model: str = "mosaic-hashing-v1",
        embedding_revision: str | None = None,
    ) -> None:
        self.database = database
        self._embedder = HashingEmbedder(dimensions=embedding_dimensions)
        self._embedding_model = embedding_model
        self._embedding_revision = (
            embedding_revision or f"{embedding_model}-d{embedding_dimensions}"
        )

    def register_company(self, company: Company) -> None:
        with self.database.pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO companies (cik, ticker, name)
                VALUES (%s, %s, %s)
                ON CONFLICT (cik) DO UPDATE
                SET ticker = EXCLUDED.ticker, name = EXCLUDED.name
                """,
                (company.cik, company.ticker, company.name),
            )

    def link_source_artifact(self, source_id: str, object_key: str) -> None:
        with self.database.pool.connection() as connection:
            cursor = connection.execute(
                "UPDATE source_artifacts SET object_key = %s WHERE source_id = %s",
                (object_key, source_id),
            )
        if cursor.rowcount != 1:
            raise KeyError(f"source artifact {source_id} was not stored")

    def upsert(self, records: Iterable[Evidence]) -> int:
        materialized = list(records)
        if not materialized:
            return 0
        source_rows = {record.source.source_id: record for record in materialized}
        changed = 0
        with self.database.pool.connection() as connection, connection.transaction():
            for record in source_rows.values():
                source = record.source
                connection.execute(
                    """
                    INSERT INTO source_artifacts (
                        source_id, company_cik, kind, source_url, retrieved_at,
                        content_sha256, accession, form, filed_at, parser_version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id) DO UPDATE SET
                        retrieved_at = GREATEST(
                            source_artifacts.retrieved_at, EXCLUDED.retrieved_at
                        )
                    """,
                    (
                        source.source_id,
                        record.company_cik,
                        record.kind.value,
                        str(source.source_url) if source.source_url else None,
                        source.retrieved_at,
                        source.content_sha256,
                        source.accession,
                        source.form,
                        source.filed_at,
                        source.parser_version,
                    ),
                )
            for record in materialized:
                body = record.model_dump(mode="json")
                search_text = evidence_text(record)
                embedding = self._embedder.embed(search_text)
                cursor = connection.execute(
                    """
                    INSERT INTO evidence (
                        evidence_id, source_id, company_cik, kind, body, search_text,
                        embedding, embedding_model, embedding_revision, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (evidence_id) DO UPDATE SET
                        source_id = EXCLUDED.source_id,
                        company_cik = EXCLUDED.company_cik,
                        kind = EXCLUDED.kind,
                        body = EXCLUDED.body,
                        search_text = EXCLUDED.search_text,
                        embedding = EXCLUDED.embedding,
                        embedding_model = EXCLUDED.embedding_model,
                        embedding_revision = EXCLUDED.embedding_revision
                    WHERE
                        (evidence.body #- '{source,retrieved_at}' #- '{created_at}')
                            IS DISTINCT FROM
                        (EXCLUDED.body #- '{source,retrieved_at}' #- '{created_at}')
                        OR evidence.search_text IS DISTINCT FROM EXCLUDED.search_text
                        OR evidence.embedding_model IS DISTINCT FROM EXCLUDED.embedding_model
                        OR evidence.embedding_revision IS DISTINCT FROM EXCLUDED.embedding_revision
                    RETURNING evidence_id
                    """,
                    (
                        record.evidence_id,
                        record.source.source_id,
                        record.company_cik,
                        record.kind.value,
                        Jsonb(body),
                        search_text,
                        embedding,
                        self._embedding_model,
                        self._embedding_revision,
                        record.created_at,
                    ),
                )
                if cursor.fetchone() is not None:
                    changed += 1
        return changed

    def get(self, evidence_id: str) -> Evidence | None:
        with self.database.pool.connection() as connection:
            row = connection.execute(
                "SELECT body FROM evidence WHERE evidence_id = %s", (evidence_id,)
            ).fetchone()
        return _EVIDENCE_ADAPTER.validate_python(row["body"]) if row else None

    def get_many(self, evidence_ids: Iterable[str]) -> list[Evidence]:
        ordered_ids = list(evidence_ids)
        if not ordered_ids:
            return []
        with self.database.pool.connection() as connection:
            rows = connection.execute(
                "SELECT evidence_id, body FROM evidence WHERE evidence_id = ANY(%s)",
                (ordered_ids,),
            ).fetchall()
        by_id = {row["evidence_id"]: _EVIDENCE_ADAPTER.validate_python(row["body"]) for row in rows}
        return [by_id[evidence_id] for evidence_id in ordered_ids if evidence_id in by_id]

    def list_for_company(self, company_cik: str) -> list[Evidence]:
        canonical = normalize_cik(company_cik)
        with self.database.pool.connection() as connection:
            rows = connection.execute(
                "SELECT body FROM evidence WHERE company_cik = %s ORDER BY evidence_id",
                (canonical,),
            ).fetchall()
        return [_EVIDENCE_ADAPTER.validate_python(row["body"]) for row in rows]


class PostgresRunStore:
    """Persist run lifecycle, ordered events, and terminal reports."""

    def __init__(self, database: PostgresDatabase) -> None:
        self.database = database

    def begin_run(
        self,
        *,
        run_id: str,
        company: Company,
        question: str,
        data_snapshot_at: datetime,
        max_revisions: int,
        provider_name: str,
    ) -> None:
        with self.database.pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO research_runs (
                    run_id, company_cik, question, data_snapshot_at, status,
                    graph_version, prompt_version, retrieval_version, model_routes, budget
                )
                VALUES (%s, %s, %s, %s, 'running', %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO NOTHING
                """,
                (
                    run_id,
                    company.cik,
                    question,
                    data_snapshot_at,
                    "mosaic-graph-v1",
                    "deterministic-v1",
                    "hybrid-rrf-v1",
                    Jsonb({"provider": provider_name}),
                    Jsonb({"max_revisions": max_revisions}),
                ),
            )

    def next_event_sequence(self, run_id: str) -> int:
        with self.database.pool.connection() as connection:
            row = connection.execute(
                """
                SELECT COALESCE(MAX(sequence) + 1, 0) AS next_sequence
                FROM run_events WHERE run_id = %s
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return 0
        return int(row["next_sequence"])

    def fail_run(self, run_id: str, detail: str) -> None:
        with self.database.pool.connection() as connection:
            connection.execute(
                """
                UPDATE research_runs
                SET status = 'failed', completed_at = now(), budget = budget || %s
                WHERE run_id = %s
                """,
                (Jsonb({"failure": detail[:2_000]}), run_id),
            )

    def save_report(self, report: ResearchReport) -> None:
        with self.database.pool.connection() as connection:
            cursor = connection.execute(
                """
                UPDATE research_runs SET
                    status = %s,
                    report = %s,
                    completed_at = now(),
                    graph_version = %s,
                    prompt_version = %s,
                    retrieval_version = %s,
                    model_routes = %s
                WHERE run_id = %s
                """,
                (
                    report.status.value,
                    Jsonb(report.model_dump(mode="json")),
                    report.versions.graph,
                    report.versions.prompts,
                    report.versions.retrieval,
                    Jsonb({"route": report.versions.model_routes}),
                    report.run_id,
                ),
            )
        if cursor.rowcount != 1:
            raise KeyError(f"research run {report.run_id} was not initialized")

    def get_report(self, run_id: str) -> ResearchReport | None:
        with self.database.pool.connection() as connection:
            row = connection.execute(
                "SELECT report FROM research_runs WHERE run_id = %s AND report IS NOT NULL",
                (run_id,),
            ).fetchone()
        return ResearchReport.model_validate(row["report"]) if row else None

    def append_event(self, event: RunEvent) -> None:
        with self.database.pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO run_events (run_id, sequence, occurred_at, node, event, detail)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    event.run_id,
                    event.sequence,
                    event.occurred_at,
                    event.node,
                    event.event,
                    event.detail,
                ),
            )

    def list_events(self, run_id: str) -> list[RunEvent]:
        with self.database.pool.connection() as connection:
            rows = connection.execute(
                """
                SELECT sequence, run_id::text AS run_id, occurred_at, node, event, detail
                FROM run_events WHERE run_id = %s ORDER BY sequence
                """,
                (run_id,),
            ).fetchall()
        return [RunEvent.model_validate(row) for row in rows]


class PostgresCompanyResolver:
    def __init__(self, database: PostgresDatabase) -> None:
        self.database = database

    def resolve(self, ticker: str) -> Company | None:
        with self.database.pool.connection() as connection:
            row = connection.execute(
                "SELECT cik, ticker, name FROM companies WHERE upper(ticker) = upper(%s)",
                (ticker,),
            ).fetchone()
        return Company.model_validate(row) if row else None
