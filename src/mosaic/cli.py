"""Mosaic command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.config import Settings, get_settings
from mosaic.demo import DEMO_PARSER_VERSION, demo_evidence
from mosaic.domain.models import ResearchRequest
from mosaic.evals.ablation import (
    run_retrieval_ablation,
    write_ablation_json,
    write_ablation_markdown,
)
from mosaic.evals.benchmark import (
    manifest_sha256,
    run_paired_benchmark,
    write_benchmark_json,
    write_benchmark_markdown,
)
from mosaic.evals.claims import load_claim_manifest, run_claim_eval
from mosaic.evals.manifest import (
    build_corpus_snapshot,
    load_snapshot,
    validate_retrieval_manifest,
    write_snapshot,
)
from mosaic.evals.runner import load_cases, run_retrieval_eval, write_report
from mosaic.retrieval.embedding_build import build_evidence_embeddings
from mosaic.retrieval.embeddings import (
    BASELINE_MODEL_KEY,
    BGE_M3_MODEL_KEY,
    build_embedding_provider,
)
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

    evaluate_claims = subcommands.add_parser(
        "eval-claims", help="measure how often the claim checker is wrong"
    )
    evaluate_claims.add_argument("manifest", type=Path)
    evaluate_claims.add_argument("--max-false-approvals", type=int, default=0)
    evaluate_claims.add_argument("--output", type=Path)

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
    _add_ingestion_arguments(ingest, batch=False)

    ingest_batch = subcommands.add_parser(
        "ingest-sec-batch", help="ingest a SEC basket with independent failure reporting"
    )
    _add_ingestion_arguments(ingest_batch, batch=True)
    ingest_batch.add_argument("--output", type=Path)
    ingest_batch.add_argument("--snapshot-output", type=Path)

    embed = subcommands.add_parser(
        "embed-evidence", help="materialize one versioned embedding space"
    )
    embed.add_argument("--model-key", choices=(BASELINE_MODEL_KEY, BGE_M3_MODEL_KEY), required=True)
    embed.add_argument("--tickers", nargs="+")
    embed.add_argument("--batch-size", type=int, default=16)
    embed.add_argument("--device", default="auto")
    embed.add_argument("--database-url")

    validate = subcommands.add_parser(
        "validate-eval-manifest", help="validate citations against a frozen corpus"
    )
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--snapshot", type=Path, required=True)
    validate.add_argument("--database-url")
    validate.add_argument("--allow-nonstandard-distribution", action="store_true")

    benchmark = subcommands.add_parser(
        "benchmark-retrieval", help="compare two embedding spaces on one frozen manifest"
    )
    benchmark.add_argument("manifest", type=Path)
    benchmark.add_argument("--snapshot", type=Path, required=True)
    benchmark.add_argument("--baseline-key", default=BASELINE_MODEL_KEY)
    benchmark.add_argument("--candidate-key", default=BGE_M3_MODEL_KEY)
    benchmark.add_argument("--k", type=int, default=5)
    benchmark.add_argument("--candidate-limit", type=int, default=40)
    benchmark.add_argument("--device", default="auto")
    benchmark.add_argument("--batch-size", type=int, default=16)
    benchmark.add_argument(
        "--output-json", type=Path, default=Path("evals/benchmarks/embedding-v1.json")
    )
    benchmark.add_argument(
        "--output-markdown", type=Path, default=Path("evals/benchmarks/embedding-v1.md")
    )
    benchmark.add_argument("--database-url")

    ablation = subcommands.add_parser(
        "ablate-retrieval", help="isolate lexical, dense, and fusion retrieval stages"
    )
    ablation.add_argument("manifest", type=Path)
    ablation.add_argument("--snapshot", type=Path, required=True)
    ablation.add_argument("--baseline-key", default=BASELINE_MODEL_KEY)
    ablation.add_argument("--candidate-key", default=BGE_M3_MODEL_KEY)
    ablation.add_argument("--k", type=int, default=5)
    ablation.add_argument("--candidate-limit", type=int, default=40)
    ablation.add_argument("--device", default="auto")
    ablation.add_argument("--batch-size", type=int, default=16)
    ablation.add_argument(
        "--output-json", type=Path, default=Path("evals/benchmarks/retrieval-ablation-v1.json")
    )
    ablation.add_argument(
        "--output-markdown",
        type=Path,
        default=Path("evals/benchmarks/retrieval-ablation-v1.md"),
    )
    ablation.add_argument("--database-url")
    return parser


def _add_ingestion_arguments(parser: argparse.ArgumentParser, *, batch: bool) -> None:
    parser.add_argument("tickers" if batch else "ticker", nargs="+" if batch else None)
    parser.add_argument("--forms", nargs="+", default=["10-K", "10-Q"])
    parser.add_argument("--limit-per-form", type=int, default=3)
    parser.add_argument("--fact-years", type=int, default=5)
    parser.add_argument("--database-url")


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
            model_key=BASELINE_MODEL_KEY,
        )
        if args.output:
            write_report(eval_report, args.output)
        print(json.dumps(eval_report.model_dump(mode="json"), indent=2))
        if eval_report.recall_at_k < args.min_recall or eval_report.mrr < args.min_mrr:
            raise SystemExit(1)
        return
    if args.command == "eval-claims":
        claim_report = run_claim_eval(load_claim_manifest(args.manifest))
        if args.output:
            write_report(claim_report, args.output)
        print(json.dumps(claim_report.model_dump(mode="json"), indent=2))
        if claim_report.overall.false_claims_approved > args.max_false_approvals:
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
        return
    if args.command == "ingest-sec-batch":
        has_failures = asyncio.run(
            _ingest_sec_batch(
                tuple(args.tickers),
                forms=tuple(args.forms),
                limit_per_form=args.limit_per_form,
                fact_years=args.fact_years,
                database_url=args.database_url,
                output=args.output,
                snapshot_output=args.snapshot_output,
            )
        )
        if has_failures:
            raise SystemExit(1)
        return
    if args.command == "embed-evidence":
        _embed_evidence(
            model_key=args.model_key,
            tickers=tuple(args.tickers or ()),
            batch_size=args.batch_size,
            device=args.device,
            database_url=args.database_url,
        )
        return
    if args.command == "validate-eval-manifest":
        _validate_manifest(
            args.manifest,
            snapshot_path=args.snapshot,
            database_url=args.database_url,
            enforce_distribution=not args.allow_nonstandard_distribution,
        )
        return
    if args.command == "benchmark-retrieval":
        _benchmark_retrieval(
            args.manifest,
            snapshot_path=args.snapshot,
            baseline_key=args.baseline_key,
            candidate_key=args.candidate_key,
            k=args.k,
            candidate_limit=args.candidate_limit,
            batch_size=args.batch_size,
            device=args.device,
            output_json=args.output_json,
            output_markdown=args.output_markdown,
            database_url=args.database_url,
        )
        return
    if args.command == "ablate-retrieval":
        _ablate_retrieval(
            args.manifest,
            snapshot_path=args.snapshot,
            baseline_key=args.baseline_key,
            candidate_key=args.candidate_key,
            k=args.k,
            candidate_limit=args.candidate_limit,
            batch_size=args.batch_size,
            device=args.device,
            output_json=args.output_json,
            output_markdown=args.output_markdown,
            database_url=args.database_url,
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
    from mosaic.retrieval.embeddings import HashingEmbeddingProvider
    from mosaic.storage.postgres import PostgresDatabase, PostgresEvidenceStore

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        store = PostgresEvidenceStore(database)
        _require_unmixed(not store.parser_versions() - {DEMO_PARSER_VERSION})
        company = Company(cik="320193", ticker="AAPL", name="Apple Inc.")
        store.register_company(company)
        changed = store.upsert(demo_evidence())
        embeddings = build_evidence_embeddings(
            database, HashingEmbeddingProvider(), company_ciks=(company.cik,)
        )
    finally:
        database.close()
    print(
        json.dumps(
            {
                "status": "ok",
                "changed_evidence": changed,
                "processed_embeddings": embeddings.processed_embeddings,
            },
            indent=2,
        )
    )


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
    _require_sec_identity(settings)
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        store = PostgresEvidenceStore(database)
        _require_unmixed(DEMO_PARSER_VERSION not in store.parser_versions())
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


async def _ingest_sec_batch(
    tickers: tuple[str, ...],
    *,
    forms: tuple[str, ...],
    limit_per_form: int,
    fact_years: int,
    database_url: str | None,
    output: Path | None,
    snapshot_output: Path | None,
) -> bool:
    from mosaic.ingestion.sec import SECIngestionService
    from mosaic.sources.sec import SECClient
    from mosaic.storage.artifacts import FileArtifactStore
    from mosaic.storage.postgres import PostgresDatabase, PostgresEvidenceStore

    settings = get_settings()
    _require_sec_identity(settings)
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        store = PostgresEvidenceStore(database)
        _require_unmixed(DEMO_PARSER_VERSION not in store.parser_versions())
        async with SECClient(
            user_agent=settings.sec_user_agent,
            requests_per_second=settings.sec_requests_per_second,
            timeout_seconds=settings.sec_timeout_seconds,
        ) as client:
            result = await SECIngestionService(
                client=client,
                store=store,
                artifact_store=FileArtifactStore(settings.artifact_path),
            ).ingest_batch(
                tickers,
                forms=forms,
                limit_per_form=limit_per_form,
                fact_years=fact_years,
            )
        successful_tickers = tuple(item.company.ticker for item in result.results)
        snapshot = (
            build_corpus_snapshot(database, successful_tickers) if successful_tickers else None
        )
        idempotent = bool(result.results) and all(
            item.changed_evidence_count == 0 for item in result.results
        )
        populated = snapshot is not None and all(
            company.evidence_count > 0 for company in snapshot.companies
        )
        snapshot_frozen = bool(snapshot and not result.failures and idempotent and populated)
        if snapshot_output and snapshot_frozen and snapshot is not None:
            write_snapshot(snapshot, snapshot_output)
        payload: dict[str, Any] = {
            **result.model_dump(mode="json"),
            "snapshot": snapshot.model_dump(mode="json") if snapshot else None,
            "snapshot_frozen": snapshot_frozen,
            "snapshot_reason": (
                None
                if snapshot_frozen
                else "rerun after all tickers are populated and succeed with zero changed evidence"
            ),
        }
    finally:
        database.close()
    if output:
        _write_json(payload, output)
    print(json.dumps(payload, indent=2))
    return bool(result.failures)


def _embed_evidence(
    *,
    model_key: str,
    tickers: tuple[str, ...],
    batch_size: int,
    device: str,
    database_url: str | None,
) -> None:
    from mosaic.storage.postgres import PostgresDatabase

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        company_ciks = _resolve_company_ciks(database, tickers)
        provider = build_embedding_provider(
            model_key,
            cache_path=settings.hf_cache_path,
            device=device,
            batch_size=batch_size,
        )
        result = build_evidence_embeddings(
            database,
            provider,
            batch_size=batch_size,
            company_ciks=company_ciks,
        )
    finally:
        database.close()
    print(json.dumps(result.model_dump(mode="json"), indent=2))


def _validate_manifest(
    manifest: Path,
    *,
    snapshot_path: Path,
    database_url: str | None,
    enforce_distribution: bool,
) -> None:
    from mosaic.storage.postgres import PostgresDatabase

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        report = validate_retrieval_manifest(
            load_cases(manifest),
            database=database,
            snapshot=load_snapshot(snapshot_path),
            enforce_distribution=enforce_distribution,
        )
    finally:
        database.close()
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    if not report.valid:
        raise SystemExit(1)


def _benchmark_retrieval(
    manifest: Path,
    *,
    snapshot_path: Path,
    baseline_key: str,
    candidate_key: str,
    k: int,
    candidate_limit: int,
    batch_size: int,
    device: str,
    output_json: Path,
    output_markdown: Path,
    database_url: str | None,
) -> None:
    from mosaic.storage.postgres import PostgresDatabase, PostgresEmbeddingStore

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        cases = load_cases(manifest)
        validation = validate_retrieval_manifest(
            cases,
            database=database,
            snapshot=load_snapshot(snapshot_path),
        )
        if not validation.valid:
            print(json.dumps(validation.model_dump(mode="json"), indent=2))
            raise SystemExit(1)
        company_ciks = tuple(dict.fromkeys(case.company_cik for case in cases))
        embedding_store = PostgresEmbeddingStore(database)
        incomplete = []
        for model_key in (baseline_key, candidate_key):
            coverage = embedding_store.coverage(model_key=model_key, company_ciks=company_ciks)
            if not coverage.complete:
                incomplete.append(
                    f"{model_key}: {coverage.current_embeddings}/{coverage.total_evidence}"
                )
        if incomplete:
            detail = ", ".join(incomplete)
            raise SystemExit(f"embedding coverage is incomplete; run embed-evidence ({detail})")
        baseline = build_embedding_provider(
            baseline_key,
            cache_path=settings.hf_cache_path,
            device=device,
            batch_size=batch_size,
        )
        candidate = build_embedding_provider(
            candidate_key,
            cache_path=settings.hf_cache_path,
            device=device,
            batch_size=batch_size,
        )
        report = run_paired_benchmark(
            database=database,
            cases=cases,
            baseline_provider=baseline,
            candidate_provider=candidate,
            manifest_digest=manifest_sha256(manifest),
            k=k,
            candidate_limit=candidate_limit,
        )
    finally:
        database.close()
    write_benchmark_json(report, output_json)
    write_benchmark_markdown(report, output_markdown)
    print(json.dumps(report.model_dump(mode="json"), indent=2))


def _ablate_retrieval(
    manifest: Path,
    *,
    snapshot_path: Path,
    baseline_key: str,
    candidate_key: str,
    k: int,
    candidate_limit: int,
    batch_size: int,
    device: str,
    output_json: Path,
    output_markdown: Path,
    database_url: str | None,
) -> None:
    from mosaic.storage.postgres import PostgresDatabase, PostgresEmbeddingStore

    settings = get_settings()
    database = PostgresDatabase(database_url or settings.database_url)
    database.apply_migrations()
    database.open()
    try:
        cases = load_cases(manifest)
        validation = validate_retrieval_manifest(
            cases,
            database=database,
            snapshot=load_snapshot(snapshot_path),
        )
        if not validation.valid:
            print(json.dumps(validation.model_dump(mode="json"), indent=2))
            raise SystemExit(1)
        company_ciks = tuple(dict.fromkeys(case.company_cik for case in cases))
        embedding_store = PostgresEmbeddingStore(database)
        for model_key in (baseline_key, candidate_key):
            coverage = embedding_store.coverage(model_key=model_key, company_ciks=company_ciks)
            if not coverage.complete:
                raise SystemExit(
                    "embedding coverage is incomplete; run embed-evidence "
                    f"({model_key}: {coverage.current_embeddings}/{coverage.total_evidence})"
                )
        baseline = build_embedding_provider(
            baseline_key,
            cache_path=settings.hf_cache_path,
            device=device,
            batch_size=batch_size,
        )
        candidate = build_embedding_provider(
            candidate_key,
            cache_path=settings.hf_cache_path,
            device=device,
            batch_size=batch_size,
        )
        report = run_retrieval_ablation(
            database=database,
            cases=cases,
            baseline_provider=baseline,
            candidate_provider=candidate,
            manifest_digest=manifest_sha256(manifest),
            k=k,
            candidate_limit=candidate_limit,
        )
    finally:
        database.close()
    write_ablation_json(report, output_json)
    write_ablation_markdown(report, output_markdown)
    print(json.dumps(report.model_dump(mode="json"), indent=2))


def _resolve_company_ciks(database: Any, tickers: tuple[str, ...]) -> tuple[str, ...]:
    if not tickers:
        return ()
    requested = tuple(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
    with database.pool.connection() as connection:
        rows = connection.execute(
            "SELECT cik, ticker FROM companies WHERE upper(ticker) = ANY(%s)",
            (list(requested),),
        ).fetchall()
    by_ticker = {str(row["ticker"]).upper(): str(row["cik"]) for row in rows}
    missing = sorted(set(requested) - set(by_ticker))
    if missing:
        raise ValueError(f"unknown or un-ingested tickers: {', '.join(missing)}")
    return tuple(by_ticker[ticker] for ticker in requested)


def _require_sec_identity(settings: Settings) -> None:
    if not settings.sec_user_agent:
        raise SystemExit(
            "Set MOSAIC_SEC_USER_AGENT to an application name and real contact email "
            "before contacting SEC EDGAR."
        )


def _require_unmixed(unmixed: bool) -> None:
    if not unmixed:
        raise SystemExit(
            "The seed-demo records are synthetic but filed under Apple's real CIK. "
            "Keep them and SEC evidence in separate databases."
        )


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
