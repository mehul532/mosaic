"""Dependency-light, deterministic retrieval and verifier metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    gold = set(relevant)
    if not gold:
        raise ValueError("relevant ids cannot be empty")
    return len(set(retrieved[:k]) & gold) / len(gold)


def context_precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """ID-based precision over the retrieved context window."""

    gold = set(relevant)
    if not gold:
        raise ValueError("relevant ids cannot be empty")
    context = retrieved[:k]
    return len(set(context) & gold) / len(context) if context else 0.0


def all_required_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    gold = set(relevant)
    if not gold:
        raise ValueError("relevant ids cannot be empty")
    return float(gold.issubset(set(retrieved[:k])))


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    gold = set(relevant)
    if not gold:
        raise ValueError("relevant ids cannot be empty")
    for rank, evidence_id in enumerate(retrieved, start=1):
        if evidence_id in gold:
            return 1 / rank
    return 0.0


def mean_reciprocal_rank(
    retrieved_by_case: Sequence[Sequence[str]], relevant_by_case: Sequence[Iterable[str]]
) -> float:
    if len(retrieved_by_case) != len(relevant_by_case):
        raise ValueError("retrieved and relevant case counts differ")
    if not retrieved_by_case:
        return 0.0
    return sum(
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(retrieved_by_case, relevant_by_case, strict=True)
    ) / len(retrieved_by_case)


def classification_scores(
    predicted: Sequence[str], expected: Sequence[str], *, positive_label: str = "supported"
) -> dict[str, float]:
    if len(predicted) != len(expected):
        raise ValueError("predicted and expected counts differ")
    true_positive = sum(
        actual == positive_label and gold == positive_label
        for actual, gold in zip(predicted, expected, strict=True)
    )
    false_positive = sum(
        actual == positive_label and gold != positive_label
        for actual, gold in zip(predicted, expected, strict=True)
    )
    false_negative = sum(
        actual != positive_label and gold == positive_label
        for actual, gold in zip(predicted, expected, strict=True)
    )
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"precision": precision, "recall": recall, "f1": f1}
