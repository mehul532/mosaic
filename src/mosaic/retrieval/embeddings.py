"""Role-aware, revision-pinned embedding providers."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from mosaic.retrieval.hybrid import HashingEmbedder

BASELINE_MODEL_KEY = "mosaic-hashing-v1@d1024"
BGE_M3_MODEL_ID = "BAAI/bge-m3"
BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_M3_MODEL_KEY = "baai-bge-m3@5617a9f"
EMBEDDING_DIMENSIONS = 1024


class EmbeddingProvider(Protocol):
    """Encode query and document roles while exposing a reproducible model identity."""

    model_key: str
    provider: str
    model_id: str
    revision: str
    dimensions: int
    normalized: bool
    device: str

    def embed_query(self, text: str) -> NDArray[np.float32]: ...

    def embed_documents(self, texts: Sequence[str]) -> list[NDArray[np.float32]]: ...

    def configuration(self) -> dict[str, Any]: ...


class HashingEmbeddingProvider:
    """Credential-free baseline using Mosaic's transparent hashing embedder."""

    model_key = BASELINE_MODEL_KEY
    provider = "hashing"
    model_id = "mosaic-hashing-v1"
    revision = "d1024"
    dimensions = EMBEDDING_DIMENSIONS
    normalized = True
    device = "cpu"

    def __init__(self) -> None:
        self._embedder = HashingEmbedder(dimensions=self.dimensions)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._embedder.embed(text)

    def embed_documents(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        return [self._embedder.embed(text) for text in texts]

    def configuration(self) -> dict[str, Any]:
        return {"algorithm": "blake2b-signed-token-hashing"}


class SentenceTransformerEmbeddingProvider:
    """Lazy optional adapter for pinned Hugging Face sentence-transformer models."""

    provider = "sentence-transformers"
    normalized = True

    def __init__(
        self,
        *,
        model_key: str,
        model_id: str,
        revision: str,
        dimensions: int = EMBEDDING_DIMENSIONS,
        cache_path: Path | None = None,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        if dimensions != EMBEDDING_DIMENSIONS:
            raise ValueError(f"Mosaic currently requires {EMBEDDING_DIMENSIONS} dimensions")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        try:
            sentence_transformers = import_module("sentence_transformers")
        except ImportError as exc:  # pragma: no cover - exercised without the optional extra
            detail = "install Mosaic with the 'ml' extra to use Hugging Face models"
            raise RuntimeError(detail) from exc

        resolved_device = None if device == "auto" else device
        self._model: Any = sentence_transformers.SentenceTransformer(
            model_id,
            revision=revision,
            cache_folder=str(cache_path) if cache_path else None,
            device=resolved_device,
            trust_remote_code=False,
        )
        self.model_key = model_key
        self.model_id = model_id
        self.revision = revision
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.device = str(self._model.device)
        dimension_getter = getattr(self._model, "get_embedding_dimension", None)
        if dimension_getter is None:
            dimension_getter = self._model.get_sentence_embedding_dimension
        actual_dimensions = int(dimension_getter())
        if actual_dimensions != dimensions:
            raise ValueError(
                f"model returned {actual_dimensions} dimensions; expected {dimensions}"
            )

    def embed_query(self, text: str) -> NDArray[np.float32]:
        vectors = self._encode([text])
        return cast(NDArray[np.float32], vectors[0])

    def embed_documents(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        if not texts:
            return []
        return list(self._encode(list(texts)))

    def configuration(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "device": self.device,
            "normalize_embeddings": True,
            "query_instruction": None,
        }

    def _encode(self, texts: list[str]) -> NDArray[np.float32]:
        encoded = self._model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(encoded, dtype=np.float32)
        expected_shape = (len(texts), self.dimensions)
        if vectors.shape != expected_shape:
            raise ValueError(f"embedding shape {vectors.shape} does not match {expected_shape}")
        return vectors


def build_embedding_provider(
    model_key: str,
    *,
    cache_path: Path | None = None,
    device: str = "auto",
    batch_size: int = 16,
) -> EmbeddingProvider:
    """Resolve only the two explicitly supported benchmark configurations."""

    if model_key == BASELINE_MODEL_KEY:
        return HashingEmbeddingProvider()
    if model_key == BGE_M3_MODEL_KEY:
        return SentenceTransformerEmbeddingProvider(
            model_key=BGE_M3_MODEL_KEY,
            model_id=BGE_M3_MODEL_ID,
            revision=BGE_M3_REVISION,
            cache_path=cache_path,
            device=device,
            batch_size=batch_size,
        )
    raise ValueError(f"unsupported embedding model key: {model_key}")
