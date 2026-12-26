"""PostgreSQL full-text plus pgvector retrieval with RRF and reranking."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

from mosaic.domain.identifiers import normalize_cik
from mosaic.domain.models import EvidenceKind, RetrievalHit
from mosaic.retrieval.embeddings import (
    BASELINE_MODEL_KEY,
    EmbeddingProvider,
    HashingEmbeddingProvider,
)
from mosaic.retrieval.hybrid import (
    CrossEncoder,
    LexicalCrossEncoder,
    known_before,
)

if TYPE_CHECKING:
    from mosaic.storage.postgres import PostgresDatabase


class PostgresHybridRetriever:
    """Run candidate generation in PostgreSQL and rerank the fused shortlist in-process."""

    def __init__(
        self,
        database: PostgresDatabase,
        *,
        embedder: EmbeddingProvider | None = None,
        embedding_model_key: str = BASELINE_MODEL_KEY,
        reranker: CrossEncoder | None = None,
        rrf_k: int = 60,
        candidate_limit: int = 40,
        lexical_enabled: bool = True,
        dense_enabled: bool = True,
        apply_reranker: bool = True,
    ) -> None:
        if not lexical_enabled and not dense_enabled:
            raise ValueError("at least one retrieval channel must be enabled")
        self._database = database
        self._embedder = embedder or HashingEmbeddingProvider()
        if dense_enabled and self._embedder.model_key != embedding_model_key:
            raise ValueError("query embedder and stored embedding model key must match")
        self._embedding_model_key = embedding_model_key
        self._reranker = reranker or LexicalCrossEncoder()
        self._rrf_k = rrf_k
        self._candidate_limit = candidate_limit
        self._lexical_enabled = lexical_enabled
        self._dense_enabled = dense_enabled
        self._apply_reranker = apply_reranker

    def search(
        self,
        *,
        company_cik: str,
        query: str,
        top_k: int = 8,
        kinds: Iterable[EvidenceKind] | None = None,
        as_of: datetime | None = None,
    ) -> list[RetrievalHit]:
        canonical_cik = normalize_cik(company_cik)
        cutoff = known_before(as_of)
        allowed_kinds = [kind.value for kind in kinds] if kinds is not None else None
        query_embedding = (
            self._embedder.embed_query(query)
            if self._dense_enabled
            else np.zeros(self._embedder.dimensions, dtype=np.float32)
        )
        has_dense_query = self._dense_enabled and bool(np.linalg.norm(query_embedding))
        parameters = {
            "company_cik": canonical_cik,
            "query": query,
            "query_embedding": query_embedding,
            "embedding_model_key": self._embedding_model_key,
            "has_dense_query": has_dense_query,
            "kinds": allowed_kinds,
            "known_before": cutoff.isoformat() if cutoff else None,
            "candidate_limit": self._candidate_limit,
            "rrf_k": self._rrf_k,
            "lexical_enabled": self._lexical_enabled,
        }
        with self._database.pool.connection() as connection:
            rows = connection.execute(_HYBRID_QUERY, parameters).fetchall()
        if not rows:
            return []

        if self._apply_reranker:
            reranker_scores: list[float | None] = list(
                self._reranker.score(query, [str(row["search_text"]) for row in rows])
            )
            scored_rows = list(zip(rows, reranker_scores, strict=True))
            scored_rows.sort(
                key=lambda item: (
                    -float(item[1] if item[1] is not None else 0),
                    -float(item[0]["fused_score"]),
                    item[0]["evidence_id"],
                )
            )
        else:
            scored_rows = [(row, None) for row in rows]
        return [
            RetrievalHit(
                evidence_id=row["evidence_id"],
                fused_score=float(row["fused_score"]),
                dense_score=(float(row["dense_score"]) if row["dense_score"] is not None else None),
                lexical_score=(
                    float(row["lexical_score"]) if row["lexical_score"] is not None else None
                ),
                reranker_score=(float(reranker_score) if reranker_score is not None else None),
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
      AND %(lexical_enabled)s
      AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s::text[]))
      AND (
          %(known_before)s::text IS NULL
          OR COALESCE(
              evidence.body #>> '{source,filed_at}', left(evidence.body ->> 'published_at', 10)
          ) < %(known_before)s
      )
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
dense_pool AS MATERIALIZED (
    SELECT
        embeddings.evidence_id,
        embeddings.embedding
    FROM evidence_embeddings AS embeddings
    JOIN evidence USING (evidence_id)
    WHERE embeddings.model_key = %(embedding_model_key)s
      AND evidence.company_cik = %(company_cik)s
      AND (%(kinds)s::text[] IS NULL OR evidence.kind = ANY(%(kinds)s::text[]))
      AND (
          %(known_before)s::text IS NULL
          OR COALESCE(
              evidence.body #>> '{source,filed_at}', left(evidence.body ->> 'published_at', 10)
          ) < %(known_before)s
      )
      AND %(has_dense_query)s
),
dense_candidates AS (
    SELECT
        evidence_id,
        1 - (embedding <=> %(query_embedding)s) AS dense_score
    FROM dense_pool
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
