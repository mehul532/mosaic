from __future__ import annotations

import pytest

from mosaic.evals.metrics import classification_scores, mean_reciprocal_rank, recall_at_k


def test_retrieval_metrics() -> None:
    assert recall_at_k(["a", "b"], ["b", "c"], 2) == 0.5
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
