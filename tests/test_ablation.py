from __future__ import annotations

from typing import Any

import pytest

import mosaic.evals.ablation as ablation_module
from mosaic.evals.ablation import run_retrieval_ablation
from mosaic.evals.contracts import CitationReference, RetrievalEvalCase
from mosaic.evals.runner import EvalReport
from mosaic.retrieval.embeddings import HashingEmbeddingProvider


class CandidateProvider(HashingEmbeddingProvider):
    model_key = "candidate@pinned"


def test_ablation_isolates_channels_and_disables_reranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configurations: list[dict[str, Any]] = []

    class FakeRetriever:
        def __init__(self, _database: object, **kwargs: Any) -> None:
            configurations.append(kwargs)

    def fake_eval(
        _retriever: object,
        _cases: list[RetrievalEvalCase],
        *,
        k: int,
        model_key: str,
    ) -> EvalReport:
        return EvalReport(
            model_key=model_key,
            k=k,
            cases=1,
            recall_at_k=0,
            mrr=0,
            context_precision_at_k=0,
            all_required_at_k=0,
            latency_p50_ms=0,
            latency_p95_ms=0,
            by_company={},
            by_question_type={},
            results=(),
        )

    monkeypatch.setattr(ablation_module, "PostgresHybridRetriever", FakeRetriever)
    monkeypatch.setattr(ablation_module, "run_retrieval_eval", fake_eval)
    case = RetrievalEvalCase(
        case_id="fixture",
        snapshot_id="snapshot",
        ticker="AAPL",
        company_cik="0000320193",
        question="What happened?",
        question_type="single_fact",
        expected_answer="Something happened.",
        gold_evidence_ids=("evidence",),
        citations=(CitationReference(evidence_id="evidence", source_id="source"),),
        reviewer_status="source_verified",
    )

    report = run_retrieval_ablation(
        database=object(),  # type: ignore[arg-type]
        cases=[case],
        baseline_provider=HashingEmbeddingProvider(),
        candidate_provider=CandidateProvider(),
        manifest_digest="0" * 64,
    )

    assert [run.stage for run in report.runs] == [
        "lexical-only",
        "dense-only-hashing",
        "dense-only-bge-m3",
        "fused-hashing",
        "fused-bge-m3",
    ]
    assert [(config["lexical_enabled"], config["dense_enabled"]) for config in configurations] == [
        (True, False),
        (False, True),
        (False, True),
        (True, True),
        (True, True),
    ]
    assert all(config["apply_reranker"] is False for config in configurations)
