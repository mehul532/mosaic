"""Mosaic command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.config import Settings, get_settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import ResearchRequest
from mosaic.evals.runner import load_cases, run_retrieval_eval, write_report
from mosaic.retrieval.hybrid import HybridRetriever
from mosaic.storage.memory import InMemoryEvidenceStore, InMemoryRunStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mosaic")
    subcommands = parser.add_subparsers(dest="command", required=True)

    demo = subcommands.add_parser("demo", help="run the credential-free fixture demo")
    demo.add_argument(
        "--question",
        default="What do current revenue, services momentum, margin risks, and sentiment suggest?",
    )

    evaluate = subcommands.add_parser("eval", help="run the deterministic retrieval eval")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--min-recall", type=float, default=0.8)
    evaluate.add_argument("--min-mrr", type=float, default=0.8)
    evaluate.add_argument("--output", type=Path)

    database = subcommands.add_parser(
        "db-setup", help="apply PostgreSQL and LangGraph checkpoint schemas"
    )
    database.add_argument("--database-url")

    seed = subcommands.add_parser(
        "seed-demo", help="load deterministic AAPL evidence into PostgreSQL"
    )
    seed.add_argument("--database-url")

    ingest = subcommands.add_parser(
        "ingest-sec", help="ingest recent filings and structured facts from SEC EDGAR"
    )
    ingest.add_argument("ticker")
    ingest.add_argument("--forms", nargs="+", default=["10-K", "10-Q"])
    ingest.add_argument("--limit-per-form", type=int, default=3)
    ingest.add_argument("--fact-years", type=int, default=5)
    ingest.add_argument("--database-url")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "demo":
        research_report = _demo_service().run(
            ResearchRequest(ticker="AAPL", question=args.question)
        )
        print(json.dumps(research_report.model_dump(mode="json"), indent=2))
        return
    if args.command == "eval":
        store = InMemoryEvidenceStore(demo_evidence())
        eval_report = run_retrieval_eval(
            HybridRetriever(store),
            load_cases(args.manifest),
            k=args.k,
        )
        if args.output:
            write_report(eval_report, args.output)
        print(json.dumps(eval_report.model_dump(mode="json"), indent=2))
        if eval_report.recall_at_k < args.min_recall or eval_report.mrr < args.min_mrr:
            raise SystemExit(1)
        return
    if args.command == "db-setup":
        _setup_database(args.database_url)
        return
    if args.command == "seed-demo":
        _seed_demo(args.database_url)
        return
    if args.command == "ingest-sec":
        asyncio.run(
            _ingest_sec(
                args.ticker,
                forms=tuple(args.forms),
                limit_per_form=args.limit_per_form,
                fact_years=args.fact_years,
                database_url=args.database_url,
            )
        )


def _demo_service() -> ResearchService:
    return ResearchService(
        evidence_store=InMemoryEvidenceStore(demo_evidence()),
        run_store=InMemoryRunStore(),
        resolver=StaticCompanyResolver(),
        provider=DeterministicModelProvider(),
        settings=Settings(environment="test"),
    )


def _setup_database(database_url: str | None) -> None:
    from mosaic.storage.checkpoints import PostgresCheckpointStore
    from mosaic.storage.postgres import PostgresDatabase

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        PostgresCheckpointStore(database).setup()
    finally:
        database.close()
    print(json.dumps({"status": "ok", "database": "schema-ready"}, indent=2))


def _seed_demo(database_url: str | None) -> None:
    from mosaic.domain.models import Company
    from mosaic.storage.postgres import PostgresDatabase, PostgresEvidenceStore

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        store = PostgresEvidenceStore(
            database,
            embedding_dimensions=settings.embedding_dimensions,
            embedding_model=settings.embedding_model,
        )
        store.register_company(Company(cik="320193", ticker="AAPL", name="Apple Inc."))
        changed = store.upsert(demo_evidence())
    finally:
        database.close()
    print(json.dumps({"status": "ok", "changed_evidence": changed}, indent=2))


async def _ingest_sec(
    ticker: str,
    *,
    forms: tuple[str, ...],
    limit_per_form: int,
    fact_years: int,
    database_url: str | None,
) -> None:
    from mosaic.ingestion.sec import SECIngestionService
    from mosaic.sources.sec import SECClient
    from mosaic.storage.artifacts import FileArtifactStore
    from mosaic.storage.postgres import PostgresDatabase, PostgresEvidenceStore

    settings = get_settings()
    if not settings.sec_user_agent:
        raise SystemExit(
            "Set MOSAIC_SEC_USER_AGENT to an application name and real contact email "
            "before contacting SEC EDGAR."
        )
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        store = PostgresEvidenceStore(
            database,
            embedding_dimensions=settings.embedding_dimensions,
            embedding_model=settings.embedding_model,
        )
        async with SECClient(
            user_agent=settings.sec_user_agent,
            requests_per_second=settings.sec_requests_per_second,
            timeout_seconds=settings.sec_timeout_seconds,
        ) as client:
            result = await SECIngestionService(
                client=client,
                store=store,
                artifact_store=FileArtifactStore(settings.artifact_path),
            ).ingest(
                ticker,
                forms=forms,
                limit_per_form=limit_per_form,
                fact_years=fact_years,
            )
    finally:
        database.close()
    print(json.dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
