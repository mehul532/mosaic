"""Resumable batch materialization for versioned evidence embeddings."""

from __future__ import annotations

from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from mosaic.domain.identifiers import normalize_cik
from mosaic.retrieval.embeddings import EmbeddingProvider
from mosaic.storage.postgres import EmbeddingWrite, PostgresDatabase, PostgresEmbeddingStore

_CHECKPOINT_BATCH_SIZE = 256


class EmbeddingBuildResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_key: str
    model_id: str
    revision: str
    device: str
    dimensions: int
    processed_embeddings: int = Field(ge=0)
    total_evidence: int = Field(ge=0)
    current_embeddings: int = Field(ge=0)
    coverage: float = Field(ge=0, le=1)
    duration_ms: int = Field(ge=0)


def build_evidence_embeddings(
    database: PostgresDatabase,
    provider: EmbeddingProvider,
    *,
    batch_size: int = 16,
    company_ciks: tuple[str, ...] = (),
) -> EmbeddingBuildResult:
    """Build only absent or stale vectors and commit after each batch."""

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    canonical_ciks = tuple(dict.fromkeys(normalize_cik(cik) for cik in company_ciks))
    store = PostgresEmbeddingStore(database)
    store.register_model(
        model_key=provider.model_key,
        provider=provider.provider,
        model_id=provider.model_id,
        revision=provider.revision,
        dimensions=provider.dimensions,
        normalized=provider.normalized,
        configuration=provider.configuration(),
    )
    started = perf_counter()
    processed = 0
    work_batch_size = max(batch_size, _CHECKPOINT_BATCH_SIZE)
    while pending := store.next_pending(
        model_key=provider.model_key,
        batch_size=work_batch_size,
        company_ciks=canonical_ciks,
    ):
        # Providers retain their own inference batch size. A wider work batch
        # amortizes pending-row sorting and transaction overhead while still
        # committing often enough for an interrupted build to resume cheaply.
        vectors = provider.embed_documents([row.search_text for row in pending])
        if len(vectors) != len(pending):
            raise ValueError("embedding provider returned the wrong number of vectors")
        processed += store.upsert(
            model_key=provider.model_key,
            dimensions=provider.dimensions,
            normalized=provider.normalized,
            rows=(
                EmbeddingWrite(
                    evidence_id=row.evidence_id,
                    search_text_sha256=row.search_text_sha256,
                    embedding=vector,
                )
                for row, vector in zip(pending, vectors, strict=True)
            ),
        )
    coverage = store.coverage(model_key=provider.model_key, company_ciks=canonical_ciks)
    duration_ms = int((perf_counter() - started) * 1_000)
    ratio = (
        coverage.current_embeddings / coverage.total_evidence if coverage.total_evidence else 1.0
    )
    return EmbeddingBuildResult(
        model_key=provider.model_key,
        model_id=provider.model_id,
        revision=provider.revision,
        device=provider.device,
        dimensions=provider.dimensions,
        processed_embeddings=processed,
        total_evidence=coverage.total_evidence,
        current_embeddings=coverage.current_embeddings,
        coverage=ratio,
        duration_ms=duration_ms,
    )
