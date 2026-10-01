"""Stage-isolated retrieval ablation over one frozen golden manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mosaic.evals.contracts import RetrievalEvalCase, ReviewerStatus
from mosaic.evals.runner import EvalReport, run_retrieval_eval
from mosaic.retrieval.embeddings import EmbeddingProvider
from mosaic.retrieval.postgres import PostgresHybridRetriever
from mosaic.storage.postgres import PostgresDatabase


class AblationRun(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    model_key: str | None
    lexical_enabled: bool
    dense_enabled: bool
    fusion: str
    reranker: Literal["disabled"] = "disabled"
    report: EvalReport


class RetrievalAblationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    snapshot_id: str
    manifest_sha256: str
    provisional: bool
    k: int
    candidate_limit: int
    rrf_k: int
    runs: tuple[AblationRun, ...]


def run_retrieval_ablation(
    *,
    database: PostgresDatabase,
    cases: list[RetrievalEvalCase],
    baseline_provider: EmbeddingProvider,
    candidate_provider: EmbeddingProvider,
    manifest_digest: str,
    k: int = 5,
    candidate_limit: int = 40,
    rrf_k: int = 60,
) -> RetrievalAblationReport:
    """Measure lexical, dense, and fused candidate stages without reranking."""

    if not cases:
        raise ValueError("ablation manifest cannot be empty")
    specifications = (
        ("lexical-only", baseline_provider, True, False, "none"),
        ("dense-only-hashing", baseline_provider, False, True, "none"),
        ("dense-only-bge-m3", candidate_provider, False, True, "none"),
        ("fused-hashing", baseline_provider, True, True, f"rrf-k{rrf_k}"),
        ("fused-bge-m3", candidate_provider, True, True, f"rrf-k{rrf_k}"),
    )
    runs: list[AblationRun] = []
    for stage, provider, lexical_enabled, dense_enabled, fusion in specifications:
        report = run_retrieval_eval(
            PostgresHybridRetriever(
                database,
                embedder=provider,
                embedding_model_key=provider.model_key,
                rrf_k=rrf_k,
                candidate_limit=candidate_limit,
                lexical_enabled=lexical_enabled,
                dense_enabled=dense_enabled,
                apply_reranker=False,
            ),
            cases,
            k=k,
            model_key=stage,
        )
        runs.append(
            AblationRun(
                stage=stage,
                model_key=provider.model_key if dense_enabled else None,
                lexical_enabled=lexical_enabled,
                dense_enabled=dense_enabled,
                fusion=fusion,
                report=report,
            )
        )
    return RetrievalAblationReport(
        snapshot_id=cases[0].snapshot_id,
        manifest_sha256=manifest_digest,
        provisional=any(case.reviewer_status != ReviewerStatus.human_approved for case in cases),
        k=k,
        candidate_limit=candidate_limit,
        rrf_k=rrf_k,
        runs=tuple(runs),
    )


def write_ablation_json(report: RetrievalAblationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def write_ablation_markdown(report: RetrievalAblationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = "\n".join(
        f"| {run.stage} | {run.report.recall_at_k:.4f} | "
        f"{run.report.mrr:.4f} | {run.report.context_precision_at_k:.4f} | "
        f"{run.report.all_required_at_k:.4f} |"
        for run in report.runs
    )
    question_types = sorted(
        {question_type for run in report.runs for question_type in run.report.by_question_type}
    )
    slices = "\n".join(
        f"| {run.stage} | {question_type} | "
        f"{run.report.by_question_type[question_type].recall_at_k:.4f} | "
        f"{run.report.by_question_type[question_type].mrr:.4f} | "
        f"{run.report.by_question_type[question_type].context_precision_at_k:.4f} |"
        for run in report.runs
        for question_type in question_types
    )
    status = "Provisional" if report.provisional else "Human-approved"
    content = f"""# Mosaic retrieval stage ablation v1

Status: **{status}**  
Snapshot: `{report.snapshot_id}`  
Manifest SHA-256: `{report.manifest_sha256}`

All runs disable the lexical reranker. Company filtering, search text, candidate
limit `{report.candidate_limit}`, RRF constant `{report.rrf_k}`, and final depth
`{report.k}` remain fixed.

| Stage | Recall@{report.k} | MRR | ID context precision@{report.k} | All required@{report.k} |
|---|---:|---:|---:|---:|
{overall}

## By question type

| Stage | Type | Recall@{report.k} | MRR | ID context precision@{report.k} |
|---|---|---:|---:|---:|
{slices}
"""
    path.write_text(content, encoding="utf-8")
