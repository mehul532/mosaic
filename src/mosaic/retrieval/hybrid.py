"""Deterministic hybrid baseline mirroring the production retrieval stages."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timezone
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from mosaic.domain.models import (
    AudioEvidence,
    CalculationEvidence,
    Evidence,
    EvidenceKind,
    FactEvidence,
    NewsEvidence,
    RetrievalHit,
    TableEvidence,
    TextEvidence,
)
from mosaic.storage.protocols import EvidenceStore

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)?")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "with",
}


class Embedder(Protocol):
    def embed(self, text: str) -> NDArray[np.float32]:
        """Return a normalized embedding."""


class CrossEncoder(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document."""


class Retriever(Protocol):
    def search(
        self,
        *,
        company_cik: str,
        query: str,
        top_k: int = 8,
        kinds: Iterable[EvidenceKind] | None = None,
        as_of: datetime | None = None,
    ) -> list[RetrievalHit]:
        """Return ranked evidence references for one canonical company."""


class HashingEmbedder:
    """Dependency-light local baseline; replace with a pinned HF model in production."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be at least 32")
        self.dimensions = dimensions

    def embed(self, text: str) -> NDArray[np.float32]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        tokens = tokenize(text)
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector


class LexicalCrossEncoder:
    """Transparent test reranker using query coverage and ordered phrase matches."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        if not query_set:
            return [0.0] * len(documents)
        phrase = " ".join(query_tokens)
        results = []
        for document in documents:
            document_tokens = tokenize(document)
            document_set = set(document_tokens)
            coverage = len(query_set & document_set) / len(query_set)
            phrase_bonus = 0.15 if phrase and phrase in " ".join(document_tokens) else 0.0
            results.append(min(1.0, coverage + phrase_bonus))
        return results


class HybridRetriever:
    def __init__(
        self,
        store: EvidenceStore,
        *,
        embedder: Embedder | None = None,
        reranker: CrossEncoder | None = None,
        rrf_k: int = 60,
        candidate_limit: int = 40,
    ) -> None:
        self._store = store
        self._embedder = embedder or HashingEmbedder()
        self._reranker = reranker or LexicalCrossEncoder()
        self._rrf_k = rrf_k
        self._candidate_limit = candidate_limit

    def search(
        self,
        *,
        company_cik: str,
        query: str,
        top_k: int = 8,
        kinds: Iterable[EvidenceKind] | None = None,
        as_of: datetime | None = None,
    ) -> list[RetrievalHit]:
        allowed = set(kinds) if kinds is not None else None
        cutoff = known_before(as_of)
        records = [
            record
            for record in self._store.list_for_company(company_cik)
            if (allowed is None or record.kind in allowed)
            and (cutoff is None or _published_before(record, cutoff))
        ]
        if not records:
            return []
        documents = [evidence_text(record) for record in records]
        lexical_scores = _bm25_scores(query, documents)
        query_vector = self._embedder.embed(query)
        dense_scores = [
            max(0.0, float(np.dot(query_vector, self._embedder.embed(document))))
            for document in documents
        ]

        lexical_order = _rank_nonzero(lexical_scores)[: self._candidate_limit]
        dense_order = _rank_nonzero(dense_scores)[: self._candidate_limit]
        lexical_ranks = {index: rank + 1 for rank, index in enumerate(lexical_order)}
        dense_ranks = {index: rank + 1 for rank, index in enumerate(dense_order)}
        candidates = set(lexical_order) | set(dense_order)
        if not candidates:
            return []

        fused_scores = {
            index: (1 / (self._rrf_k + lexical_ranks[index]) if index in lexical_ranks else 0)
            + (1 / (self._rrf_k + dense_ranks[index]) if index in dense_ranks else 0)
            for index in candidates
        }
        fused_order = sorted(candidates, key=lambda index: (-fused_scores[index], index))
        reranker_scores = self._reranker.score(query, [documents[index] for index in fused_order])
        reranker_by_index = dict(zip(fused_order, reranker_scores, strict=True))
        final_order = sorted(
            fused_order,
            key=lambda index: (-reranker_by_index[index], -fused_scores[index], index),
        )[:top_k]
        return [
            RetrievalHit(
                evidence_id=records[index].evidence_id,
                fused_score=fused_scores[index],
                dense_score=dense_scores[index],
                lexical_score=lexical_scores[index],
                reranker_score=reranker_by_index[index],
                dense_rank=dense_ranks.get(index),
                lexical_rank=lexical_ranks.get(index),
                fused_rank=rank + 1,
            )
            for rank, index in enumerate(final_order)
        ]


def known_before(as_of: datetime | None) -> date | None:
    """Return the UTC day whose own filings are not yet known; SEC filing dates carry no time."""

    if as_of is None:
        return None
    return (as_of.astimezone(timezone.utc) if as_of.tzinfo else as_of).date()


def _published_before(record: Evidence, cutoff: date) -> bool:
    published = (
        record.published_at.date() if isinstance(record, NewsEvidence) else record.source.filed_at
    )
    return published is not None and published < cutoff


def evidence_text(record: Evidence) -> str:
    if isinstance(record, TextEvidence):
        return " ".join((*record.section_path, record.text))
    if isinstance(record, TableEvidence):
        rows = (" | ".join(row) for row in record.rows)
        return " ".join(
            filter(
                None, (record.title or "", *record.section_path, " | ".join(record.columns), *rows)
            )
        )
    if isinstance(record, FactEvidence):
        return (
            f"{record.taxonomy} {record.concept} {record.label or ''} {record.value} "
            f"{record.unit} {record.period_end.isoformat()} {record.fiscal_period or ''}"
        )
    if isinstance(record, AudioEvidence):
        return f"{record.speaker or ''} {record.transcript}"
    if isinstance(record, NewsEvidence):
        return f"{record.publisher} {record.headline} {record.excerpt or ''}"
    if isinstance(record, CalculationEvidence):
        return f"{record.metric} {record.formula} {record.value} {record.unit}"
    raise TypeError(f"unknown evidence type: {type(record)!r}")


def tokenize(text: str) -> list[str]:
    expanded = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return [token for token in TOKEN_PATTERN.findall(expanded.lower()) if token not in STOP_WORDS]


def _bm25_scores(query: str, documents: Sequence[str]) -> list[float]:
    tokenized_documents = [tokenize(document) for document in documents]
    query_terms = set(tokenize(query))
    if not query_terms:
        return [0.0] * len(documents)
    document_frequency = Counter(
        term for tokens in tokenized_documents for term in set(tokens) if term in query_terms
    )
    average_length = sum(map(len, tokenized_documents)) / max(1, len(tokenized_documents))
    scores = []
    for tokens in tokenized_documents:
        frequencies = Counter(tokens)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse_document_frequency = math.log(
                1
                + (len(documents) - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            denominator = frequency + 1.2 * (
                1 - 0.75 + 0.75 * len(tokens) / max(1.0, average_length)
            )
            score += inverse_document_frequency * (frequency * 2.2 / denominator)
        scores.append(score)
    maximum = max(scores, default=0.0)
    return [score / maximum for score in scores] if maximum else scores


def _rank_nonzero(scores: Sequence[float]) -> list[int]:
    return sorted(
        (index for index, score in enumerate(scores) if score > 0),
        key=lambda index: (-scores[index], index),
    )
