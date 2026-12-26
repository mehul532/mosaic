"""Durable PostgreSQL repositories for evidence, runs, and company resolution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import TypeAdapter

from mosaic.domain.identifiers import normalize_cik
from mosaic.domain.models import Company, Evidence, ResearchReport, RunEvent
from mosaic.retrieval.hybrid import evidence_text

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
    """Store typed evidence and search text independently from embedding versions."""

    def __init__(self, database: PostgresDatabase) -> None:
        self.database = database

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
                cursor = connection.execute(
                    """
                    INSERT INTO evidence (
                        evidence_id, source_id, company_cik, kind, body, search_text, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (evidence_id) DO UPDATE SET
                        source_id = EXCLUDED.source_id,
                        company_cik = EXCLUDED.company_cik,
                        kind = EXCLUDED.kind,
                        body = EXCLUDED.body,
                        search_text = EXCLUDED.search_text
                    WHERE
                        (evidence.body #- '{source,retrieved_at}' #- '{created_at}')
                            IS DISTINCT FROM
                        (EXCLUDED.body #- '{source,retrieved_at}' #- '{created_at}')
                        OR evidence.search_text IS DISTINCT FROM EXCLUDED.search_text
                    RETURNING evidence_id
                    """,
                    (
                        record.evidence_id,
                        record.source.source_id,
                        record.company_cik,
                        record.kind.value,
                        Jsonb(body),
                        search_text,
                        record.created_at,
                    ),
                )
                if cursor.fetchone() is not None:
                    changed += 1
        return changed

    def parser_versions(self) -> set[str]:
        """Return the parsers behind the stored sources, which tell demo from SEC evidence."""

        with self.database.pool.connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT parser_version FROM source_artifacts"
            ).fetchall()
        return {str(row["parser_version"]) for row in rows}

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


@dataclass(frozen=True)
class PendingEmbedding:
    evidence_id: str
    search_text: str
    search_text_sha256: str


@dataclass(frozen=True)
class EmbeddingWrite:
    evidence_id: str
    search_text_sha256: str
    embedding: np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True)
class EmbeddingCoverage:
    total_evidence: int
    current_embeddings: int

    @property
    def complete(self) -> bool:
        return self.total_evidence == self.current_embeddings


class PostgresEmbeddingStore:
    """Persist multiple embedding spaces without mixing their vector geometry."""

    def __init__(self, database: PostgresDatabase) -> None:
        self.database = database

    def register_model(
        self,
        *,
        model_key: str,
        provider: str,
        model_id: str,
        revision: str,
        dimensions: int,
        normalized: bool,
        configuration: dict[str, Any],
    ) -> None:
        identity = (provider, model_id, revision, dimensions, normalized)
        with self.database.pool.connection() as connection, connection.transaction():
            existing = connection.execute(
                """
                SELECT provider, model_id, revision, dimensions, normalized
                FROM embedding_models WHERE model_key = %s
                """,
                (model_key,),
            ).fetchone()
            if existing is not None:
                stored = (
                    existing["provider"],
                    existing["model_id"],
                    existing["revision"],
                    int(existing["dimensions"]),
                    bool(existing["normalized"]),
                )
                if stored != identity:
                    raise ValueError(f"model key {model_key!r} is already registered differently")
                connection.execute(
                    "UPDATE embedding_models SET configuration = %s WHERE model_key = %s",
                    (Jsonb(configuration), model_key),
                )
                return
            connection.execute(
                """
                INSERT INTO embedding_models (
                    model_key, provider, model_id, revision, dimensions,
                    normalized, configuration
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    model_key,
                    provider,
                    model_id,
                    revision,
                    dimensions,
                    normalized,
                    Jsonb(configuration),
                ),
            )

    def next_pending(
        self,
        *,
        model_key: str,
        batch_size: int,
        company_ciks: tuple[str, ...] = (),
    ) -> list[PendingEmbedding]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        company_filter = ""
        parameters: list[Any] = [model_key]
        if company_ciks:
            company_filter = "AND e.company_cik = ANY(%s)"
            parameters.append(list(company_ciks))
        parameters.append(batch_size)
        with self.database.pool.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    e.evidence_id,
                    e.search_text,
                    encode(digest(e.search_text, 'sha256'), 'hex') AS search_text_sha256
                FROM evidence AS e
                LEFT JOIN evidence_embeddings AS ee
                  ON ee.evidence_id = e.evidence_id AND ee.model_key = %s
                WHERE (
                    ee.evidence_id IS NULL
                    OR ee.search_text_sha256 IS DISTINCT FROM
                       encode(digest(e.search_text, 'sha256'), 'hex')
                )
                {company_filter}
                -- Group similarly sized inputs so transformer batches do not
                -- pad every row to an unrelated long table or filing chunk.
                ORDER BY
                    CASE e.kind
                        WHEN 'text' THEN 0
                        WHEN 'table' THEN 1
                        ELSE 2
                    END,
                    length(e.search_text),
                    e.evidence_id
                LIMIT %s
                """,
                parameters,
            ).fetchall()
        return [
            PendingEmbedding(
                evidence_id=str(row["evidence_id"]),
                search_text=str(row["search_text"]),
                search_text_sha256=str(row["search_text_sha256"]),
            )
            for row in rows
        ]

    def upsert(
        self,
        *,
        model_key: str,
        dimensions: int,
        normalized: bool,
        rows: Iterable[EmbeddingWrite],
    ) -> int:
        materialized = list(rows)
        if not materialized:
            return 0
        with self.database.pool.connection() as connection, connection.transaction():
            for row in materialized:
                if row.embedding.shape != (dimensions,):
                    raise ValueError(
                        f"embedding for {row.evidence_id} has shape {row.embedding.shape}"
                    )
                connection.execute(
                    """
                    INSERT INTO evidence_embeddings (
                        model_key, evidence_id, search_text_sha256, dimensions,
                        normalized, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (model_key, evidence_id) DO UPDATE SET
                        search_text_sha256 = EXCLUDED.search_text_sha256,
                        dimensions = EXCLUDED.dimensions,
                        normalized = EXCLUDED.normalized,
                        embedding = EXCLUDED.embedding,
                        updated_at = now()
                    """,
                    (
                        model_key,
                        row.evidence_id,
                        row.search_text_sha256,
                        dimensions,
                        normalized,
                        row.embedding,
                    ),
                )
        return len(materialized)

    def coverage(self, *, model_key: str, company_ciks: tuple[str, ...] = ()) -> EmbeddingCoverage:
        company_filter = ""
        parameters: list[Any] = [model_key]
        if company_ciks:
            company_filter = "WHERE e.company_cik = ANY(%s)"
            parameters.append(list(company_ciks))
        with self.database.pool.connection() as connection:
            row = connection.execute(
                f"""
                SELECT
                    count(*) AS total_evidence,
                    count(*) FILTER (
                        WHERE ee.evidence_id IS NOT NULL
                          AND ee.search_text_sha256 =
                              encode(digest(e.search_text, 'sha256'), 'hex')
                    ) AS current_embeddings
                FROM evidence AS e
                LEFT JOIN evidence_embeddings AS ee
                  ON ee.evidence_id = e.evidence_id AND ee.model_key = %s
                {company_filter}
                """,
                parameters,
            ).fetchone()
        if row is None:
            return EmbeddingCoverage(total_evidence=0, current_embeddings=0)
        return EmbeddingCoverage(
            total_evidence=int(row["total_evidence"]),
            current_embeddings=int(row["current_embeddings"]),
        )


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
