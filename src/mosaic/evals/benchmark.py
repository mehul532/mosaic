"""Paired PostgreSQL retrieval benchmark with a single changed embedding variable."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mosaic.evals.contracts import RetrievalEvalCase, ReviewerStatus
from mosaic.evals.runner import EvalReport, run_retrieval_eval
from mosaic.retrieval.embeddings import EmbeddingProvider
from mosaic.retrieval.hybrid import LexicalCrossEncoder
from mosaic.retrieval.postgres import PostgresHybridRetriever
from mosaic.storage.postgres import EmbeddingCoverage, PostgresDatabase, PostgresEmbeddingStore


class BenchmarkConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_key: str
    model_id: str
    revision: str
    provider: str
    dimensions: int
    normalized: bool
    device: str
    embedding_coverage: float
    current_embeddings: int
    total_evidence: int
    lexical_retrieval: str = "postgres-websearch-v1"
    fusion: str = "rrf-k60"
    reranker: str = "mosaic-lexical-v1"
    candidate_limit: int = 40
    exact_dense_search: bool = True


class MetricDelta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    recall_at_k: float
    mrr: float
    context_precision_at_k: float
    all_required_at_k: float


class PairedBenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    snapshot_id: str
    manifest_sha256: str
    provisional: bool
    k: int
    baseline_configuration: BenchmarkConfiguration
    candidate_configuration: BenchmarkConfiguration
    baseline: EvalReport
    candidate: EvalReport
    delta: MetricDelta
    recommendation: Literal["recommend_candidate", "retain_baseline"]
    recommendation_reasons: tuple[str, ...]
    environment: dict[str, str]


def manifest_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_paired_benchmark(
    *,
    database: PostgresDatabase,
    cases: list[RetrievalEvalCase],
    baseline_provider: EmbeddingProvider,
    candidate_provider: EmbeddingProvider,
    manifest_digest: str,
    k: int = 5,
    rrf_k: int = 60,
    candidate_limit: int = 40,
) -> PairedBenchmarkReport:
    if not cases:
        raise ValueError("benchmark manifest cannot be empty")
    company_ciks = tuple(dict.fromkeys(case.company_cik for case in cases))
    embedding_store = PostgresEmbeddingStore(database)
    baseline_coverage = embedding_store.coverage(
        model_key=baseline_provider.model_key, company_ciks=company_ciks
    )
    candidate_coverage = embedding_store.coverage(
        model_key=candidate_provider.model_key, company_ciks=company_ciks
    )
    baseline_config = _configuration(
        baseline_provider, baseline_coverage, candidate_limit=candidate_limit
    )
    candidate_config = _configuration(
        candidate_provider, candidate_coverage, candidate_limit=candidate_limit
    )
    reranker = LexicalCrossEncoder()
    baseline_report = run_retrieval_eval(
        PostgresHybridRetriever(
            database,
            embedder=baseline_provider,
            embedding_model_key=baseline_provider.model_key,
            reranker=reranker,
            rrf_k=rrf_k,
            candidate_limit=candidate_limit,
        ),
        cases,
        k=k,
        model_key=baseline_provider.model_key,
    )
    candidate_report = run_retrieval_eval(
        PostgresHybridRetriever(
            database,
            embedder=candidate_provider,
            embedding_model_key=candidate_provider.model_key,
            reranker=reranker,
            rrf_k=rrf_k,
            candidate_limit=candidate_limit,
        ),
        cases,
        k=k,
        model_key=candidate_provider.model_key,
    )
    delta = MetricDelta(
        recall_at_k=candidate_report.recall_at_k - baseline_report.recall_at_k,
        mrr=candidate_report.mrr - baseline_report.mrr,
        context_precision_at_k=(
            candidate_report.context_precision_at_k - baseline_report.context_precision_at_k
        ),
        all_required_at_k=(candidate_report.all_required_at_k - baseline_report.all_required_at_k),
    )
    reasons: list[str] = []
    if delta.recall_at_k <= 0:
        reasons.append("candidate did not improve overall Recall@k")
    if delta.mrr < -0.01:
        reasons.append("candidate MRR regressed by more than 0.01")
    if delta.context_precision_at_k < -0.01:
        reasons.append("candidate context precision regressed by more than 0.01")
    for question_type, baseline_slice in baseline_report.by_question_type.items():
        candidate_slice = candidate_report.by_question_type.get(question_type)
        type_delta = (
            candidate_slice.recall_at_k - baseline_slice.recall_at_k
            if candidate_slice is not None
            else -1.0
        )
        if type_delta < -0.05:
            reasons.append(f"candidate Recall@k regressed for {question_type} by more than 0.05")
    if not baseline_coverage.complete:
        reasons.append("baseline embedding coverage is incomplete")
    if not candidate_coverage.complete:
        reasons.append("candidate embedding coverage is incomplete")
    recommendation = "retain_baseline" if reasons else "recommend_candidate"
    return PairedBenchmarkReport(
        snapshot_id=cases[0].snapshot_id,
        manifest_sha256=manifest_digest,
        provisional=any(case.reviewer_status != ReviewerStatus.human_approved for case in cases),
        k=k,
        baseline_configuration=baseline_config,
        candidate_configuration=candidate_config,
        baseline=baseline_report,
        candidate=candidate_report,
        delta=delta,
        recommendation=recommendation,
        recommendation_reasons=tuple(reasons),
        environment=_environment(),
    )


def write_benchmark_markdown(report: PairedBenchmarkReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    label = "Provisional" if report.provisional else "Human-approved"
    rows = (
        (
            "Recall@k",
            report.baseline.recall_at_k,
            report.candidate.recall_at_k,
            report.delta.recall_at_k,
        ),
        ("MRR", report.baseline.mrr, report.candidate.mrr, report.delta.mrr),
        (
            "ID context precision@k",
            report.baseline.context_precision_at_k,
            report.candidate.context_precision_at_k,
            report.delta.context_precision_at_k,
        ),
        (
            "All required@k",
            report.baseline.all_required_at_k,
            report.candidate.all_required_at_k,
            report.delta.all_required_at_k,
        ),
    )
    table = "\n".join(
        f"| {name} | {baseline:.4f} | {candidate:.4f} | {delta:+.4f} |"
        for name, baseline, candidate, delta in rows
    )
    reasons = (
        "\n".join(f"- {reason}" for reason in report.recommendation_reasons)
        or "- Candidate passed the predeclared promotion rule."
    )
    content = f"""# Mosaic embedding benchmark v1

Status: **{label}**  
Snapshot: `{report.snapshot_id}`  
Manifest SHA-256: `{report.manifest_sha256}`  
Recommendation: **{report.recommendation}**

| Metric | {report.baseline.model_key} | {report.candidate.model_key} | Delta |
|---|---:|---:|---:|
{table}

## Decision evidence

{reasons}

## Fixed retrieval configuration

- PostgreSQL web-search lexical retrieval
- Exact pgvector cosine search inside the company and model embedding space
- RRF `k=60`, candidate limit `{report.candidate_configuration.candidate_limit}`,
  final `k={report.k}`
- Mosaic lexical reranker v1

The candidate is the only changed retrieval variable. This report is not a
trading-performance claim.
"""
    path.write_text(content, encoding="utf-8")


def write_benchmark_json(report: PairedBenchmarkReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def _configuration(
    provider: EmbeddingProvider, coverage: EmbeddingCoverage, *, candidate_limit: int
) -> BenchmarkConfiguration:
    ratio = coverage.current_embeddings / coverage.total_evidence if coverage.total_evidence else 1
    return BenchmarkConfiguration(
        model_key=provider.model_key,
        model_id=provider.model_id,
        revision=provider.revision,
        provider=provider.provider,
        dimensions=provider.dimensions,
        normalized=provider.normalized,
        device=provider.device,
        embedding_coverage=ratio,
        current_embeddings=coverage.current_embeddings,
        total_evidence=coverage.total_evidence,
        candidate_limit=candidate_limit,
    )


def _environment() -> dict[str, str]:
    packages = ("mosaic-research", "numpy", "pgvector", "sentence-transformers", "torch")
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result
