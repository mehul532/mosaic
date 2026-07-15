"""Golden-manifest retrieval runner with machine-readable output."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from mosaic.evals.metrics import mean_reciprocal_rank, recall_at_k
from mosaic.retrieval.hybrid import HybridRetriever


class RetrievalEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    company_cik: str
    question: str
    gold_evidence_ids: tuple[str, ...] = Field(min_length=1)
    question_type: str
    reviewer_status: str


class EvalCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    retrieved_ids: tuple[str, ...]
    recall_at_k: float
    reciprocal_rank: float


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cases: int
    recall_at_k: float
    mrr: float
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
    retriever: HybridRetriever, cases: list[RetrievalEvalCase], *, k: int = 5
) -> EvalReport:
    results = []
    retrieved_by_case = []
    relevant_by_case = []
    for case in cases:
        hits = retriever.search(
            company_cik=case.company_cik,
            query=case.question,
            top_k=k,
        )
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
                retrieved_ids=tuple(retrieved),
                recall_at_k=recall_at_k(retrieved, case.gold_evidence_ids, k),
                reciprocal_rank=reciprocal,
            )
        )
    average_recall = sum(item.recall_at_k for item in results) / len(results) if results else 0
    return EvalReport(
        cases=len(results),
        recall_at_k=average_recall,
        mrr=mean_reciprocal_rank(retrieved_by_case, relevant_by_case),
        results=tuple(results),
    )


def write_report(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
