"""Golden-manifest retrieval runner with auditable per-stage output."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from mosaic.evals.contracts import RetrievalEvalCase
from mosaic.evals.metrics import (
    all_required_at_k,
    context_precision_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)
from mosaic.retrieval.hybrid import Retriever


class EvalRetrievalHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    dense_score: float | None = None
    lexical_score: float | None = None
    fused_score: float
    reranker_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    final_rank: int = Field(ge=1)


class EvalCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    ticker: str
    question_type: str
    retrieved_ids: tuple[str, ...]
    hits: tuple[EvalRetrievalHit, ...]
    recall_at_k: float
    reciprocal_rank: float
    context_precision_at_k: float
    all_required_at_k: float
    latency_ms: float = Field(ge=0)


class EvalSlice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cases: int = Field(ge=0)
    recall_at_k: float
    mrr: float
    context_precision_at_k: float
    all_required_at_k: float


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_key: str
    k: int = Field(ge=1)
    cases: int
    recall_at_k: float
    mrr: float
    context_precision_at_k: float
    all_required_at_k: float
    latency_p50_ms: float = Field(ge=0)
    latency_p95_ms: float = Field(ge=0)
    by_company: dict[str, EvalSlice]
    by_question_type: dict[str, EvalSlice]
    results: tuple[EvalCaseResult, ...]


def load_cases(path: Path) -> list[RetrievalEvalCase]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(RetrievalEvalCase.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"invalid eval case on line {line_number}: {exc}") from exc
    return cases


def run_retrieval_eval(
    retriever: Retriever,
    cases: list[RetrievalEvalCase],
    *,
    k: int = 5,
    model_key: str = "in-memory",
) -> EvalReport:
    results: list[EvalCaseResult] = []
    retrieved_by_case: list[list[str]] = []
    relevant_by_case: list[tuple[str, ...]] = []
    for case in cases:
        started = perf_counter()
        hits = retriever.search(
            company_cik=case.company_cik,
            query=case.question,
            top_k=k,
        )
        latency_ms = (perf_counter() - started) * 1_000
        retrieved = [hit.evidence_id for hit in hits]
        retrieved_by_case.append(retrieved)
        relevant_by_case.append(case.gold_evidence_ids)
        reciprocal = next(
            (
                1 / rank
                for rank, item in enumerate(retrieved, start=1)
                if item in case.gold_evidence_ids
            ),
            0.0,
        )
        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                ticker=case.ticker,
                question_type=case.question_type.value,
                retrieved_ids=tuple(retrieved),
                hits=tuple(
                    EvalRetrievalHit(
                        evidence_id=hit.evidence_id,
                        dense_score=hit.dense_score,
                        lexical_score=hit.lexical_score,
                        fused_score=hit.fused_score,
                        reranker_score=hit.reranker_score,
                        dense_rank=hit.dense_rank,
                        lexical_rank=hit.lexical_rank,
                        final_rank=rank,
                    )
                    for rank, hit in enumerate(hits, start=1)
                ),
                recall_at_k=recall_at_k(retrieved, case.gold_evidence_ids, k),
                reciprocal_rank=reciprocal,
                context_precision_at_k=context_precision_at_k(retrieved, case.gold_evidence_ids, k),
                all_required_at_k=all_required_at_k(retrieved, case.gold_evidence_ids, k),
                latency_ms=latency_ms,
            )
        )
    overall = _slice(results)
    latencies = sorted(result.latency_ms for result in results)
    return EvalReport(
        model_key=model_key,
        k=k,
        cases=len(results),
        recall_at_k=overall.recall_at_k,
        mrr=(
            mean_reciprocal_rank(retrieved_by_case, relevant_by_case) if retrieved_by_case else 0.0
        ),
        context_precision_at_k=overall.context_precision_at_k,
        all_required_at_k=overall.all_required_at_k,
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
        by_company=_group_slices(results, "ticker"),
        by_question_type=_group_slices(results, "question_type"),
        results=tuple(results),
    )


def write_report(report: BaseModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def _slice(results: list[EvalCaseResult]) -> EvalSlice:
    if not results:
        return EvalSlice(
            cases=0,
            recall_at_k=0,
            mrr=0,
            context_precision_at_k=0,
            all_required_at_k=0,
        )
    count = len(results)
    return EvalSlice(
        cases=count,
        recall_at_k=sum(result.recall_at_k for result in results) / count,
        mrr=sum(result.reciprocal_rank for result in results) / count,
        context_precision_at_k=sum(result.context_precision_at_k for result in results) / count,
        all_required_at_k=sum(result.all_required_at_k for result in results) / count,
    )


def _group_slices(results: list[EvalCaseResult], attribute: str) -> dict[str, EvalSlice]:
    grouped: defaultdict[str, list[EvalCaseResult]] = defaultdict(list)
    for result in results:
        grouped[str(getattr(result, attribute))].append(result)
    return {key: _slice(items) for key, items in sorted(grouped.items())}


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    index = (len(values) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    fraction = index - lower
    return values[lower] + (values[upper] - values[lower]) * fraction
