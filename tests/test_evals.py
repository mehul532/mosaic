from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.evals.claims import load_claim_manifest, run_claim_eval
from mosaic.evals.contracts import RetrievalEvalCase
from mosaic.evals.metrics import (
    all_required_at_k,
    classification_scores,
    context_precision_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)


def test_retrieval_metrics() -> None:
    assert recall_at_k(["a", "b"], ["b", "c"], 2) == 0.5
    assert recall_at_k(["a", "b"], ["b"], 2) == 1
    assert context_precision_at_k(["a", "b"], ["b", "c"], 2) == 0.5
    assert all_required_at_k(["a", "b"], ["a", "b"], 2) == 1
    assert all_required_at_k(["a", "b"], ["b", "c"], 2) == 0
    assert mean_reciprocal_rank([["a", "b"], ["x", "y"]], [["b"], ["z"]]) == 0.25


def test_empty_gold_is_rejected() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 1)


def test_verifier_classification_metrics_surface_false_passes() -> None:
    scores = classification_scores(
        ["supported", "supported", "insufficient"],
        ["supported", "contradicted", "supported"],
    )
    assert scores == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_claim_checker_approves_none_of_the_labelled_false_claims() -> None:
    path = Path(__file__).resolve().parents[1] / "evals" / "golden" / "claims_v1.json"
    report = run_claim_eval(load_claim_manifest(path))

    assert (report.overall.false_claims, report.overall.true_claims) == (44, 24)
    assert [item.text for item in report.mistakes if not item.true] == []
    # Four paraphrases and one unusual verb. A checker that rejects everything would score 24.
    assert report.overall.true_claims_rejected == 5


def test_multi_hop_contract_requires_multiple_citations() -> None:
    with pytest.raises(ValueError, match="multi-hop"):
        RetrievalEvalCase.model_validate(
            {
                "case_id": "bad_multi_hop",
                "snapshot_id": "snapshot",
                "ticker": "AAPL",
                "company_cik": "0000320193",
                "question": "How do these two filing sections connect?",
                "question_type": "multi_hop",
                "expected_answer": "They connect.",
                "gold_evidence_ids": ["one"],
                "citations": [{"evidence_id": "one", "source_id": "source"}],
                "reviewer_status": "draft",
            }
        )
