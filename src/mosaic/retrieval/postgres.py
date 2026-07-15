"""PostgreSQL full-text plus pgvector retrieval with RRF and reranking."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from mosaic.domain.identifiers import normalize_cik
from mosaic.domain.models import EvidenceKind, RetrievalHit
from mosaic.retrieval.hybrid import (
    CrossEncoder,
    HashingEmbedder,
    LexicalCrossEncoder,
)

if TYPE_CHECKING:
    from mosaic.storage.postgres import PostgresDatabase


class PostgresHybridRetriever:
    """Run candidate generation in PostgreSQL and rerank the fused shortlist in-process."""

    def __init__(
        self,
        database: PostgresDatabase,
        *,
        embedding_dimensions: int = 1024,
        reranker: CrossEncoder | None = None,
        rrf_k: int = 60,
        candidate_limit: int = 40,
    ) -> None:
        self._database = database
        self._embedder = HashingEmbedder(dimensions=embedding_dimensions)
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
    ) -> list[RetrievalHit]:
        canonical_cik = normalize_cik(company_cik)
        allowed_kinds = [kind.value for kind in kinds] if kinds is not None else None
        query_embedding = self._embedder.embed(query)
        has_dense_query = bool(np.linalg.norm(query_embedding))
        parameters = {
            "company_cik": canonical_cik,
            "query": query,
            "query_embedding": query_embedding,
            "has_dense_query": has_dense_query,
            "kinds": allowed_kinds,
            "candidate_limit": self._candidate_limit,
            "rrf_k": self._rrf_k,
        }
        with self._database.pool.connection() as connection:
            rows = connection.execute(_HYBRID_QUERY, parameters).fetchall()
        if not rows:
            return []

        reranker_scores = self._reranker.score(query, [str(row["search_text"]) for row in rows])
        scored_rows = list(zip(rows, reranker_scores, strict=True))
        scored_rows.sort(
            key=lambda item: (
                -item[1],
                -float(item[0]["fused_score"]),
                item[0]["evidence_id"],
            )
        )
        return [
            RetrievalHit(
                evidence_id=row["evidence_id"],
                fused_score=float(row["fused_score"]),
                dense_score=(float(row["dense_score"]) if row["dense_score"] is not None else None),
                lexical_score=(
                    float(row["lexical_score"]) if row["lexical_score"] is not None else None
                ),
                reranker_score=float(reranker_score),
                dense_rank=int(row["dense_rank"]) if row["dense_rank"] else None,
                lexical_rank=int(row["lexical_rank"]) if row["lexical_rank"] else None,
                fused_rank=rank + 1,
            )
            for rank, (row, reranker_score) in enumerate(scored_rows[:top_k])
        ]


_HYBRID_QUERY = """
WITH lexical_candidates AS (
    SELECT
        evidence_id,
        ts_rank_cd(textsearch, websearch_to_tsquery('english', %(query)s)) AS lexical_score
    FROM evidence
    WHERE company_cik = %(company_cik)s
      AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s::text[]))
      AND textsearch @@ websearch_to_tsquery('english', %(query)s)
    ORDER BY lexical_score DESC, evidence_id
    LIMIT %(candidate_limit)s
),
lexical AS (
    SELECT
        evidence_id,
        lexical_score,
        row_number() OVER (ORDER BY lexical_score DESC, evidence_id) AS lexical_rank
    FROM lexical_candidates
),
dense_candidates AS (
    SELECT
        evidence_id,
        1 - (embedding <=> %(query_embedding)s) AS dense_score
    FROM evidence
    WHERE company_cik = %(company_cik)s
      AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s::text[]))
      AND embedding IS NOT NULL
      AND %(has_dense_query)s
    ORDER BY embedding <=> %(query_embedding)s, evidence_id
    LIMIT %(candidate_limit)s
),
dense AS (
    SELECT
        evidence_id,
        dense_score,
        row_number() OVER (ORDER BY dense_score DESC, evidence_id) AS dense_rank
    FROM dense_candidates
),
fused AS (
    SELECT
        COALESCE(lexical.evidence_id, dense.evidence_id) AS evidence_id,
        lexical.lexical_score,
        dense.dense_score,
        lexical.lexical_rank,
        dense.dense_rank,
        COALESCE(1.0 / (%(rrf_k)s + lexical.lexical_rank), 0.0)
          + COALESCE(1.0 / (%(rrf_k)s + dense.dense_rank), 0.0) AS fused_score
    FROM lexical
    FULL OUTER JOIN dense USING (evidence_id)
)
SELECT
    fused.evidence_id,
    fused.lexical_score,
    fused.dense_score,
    fused.lexical_rank,
    fused.dense_rank,
    fused.fused_score,
    evidence.search_text
FROM fused
JOIN evidence USING (evidence_id)
ORDER BY fused.fused_score DESC, fused.evidence_id
LIMIT %(candidate_limit)s
"""
