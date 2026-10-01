from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

import mosaic.retrieval.embeddings as embeddings_module
from mosaic.retrieval.embeddings import (
    BASELINE_MODEL_KEY,
    HashingEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    build_embedding_provider,
)


def test_hashing_provider_is_role_aware_and_normalized() -> None:
    provider = HashingEmbeddingProvider()
    query = provider.embed_query("revenue growth and gross margin")
    documents = provider.embed_documents(["revenue growth", "gross margin"])

    assert provider.model_key == BASELINE_MODEL_KEY
    assert query.shape == (1024,)
    assert len(documents) == 2
    assert np.linalg.norm(query) == pytest.approx(1.0)
    assert all(vector.shape == (1024,) for vector in documents)


def test_unknown_embedding_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported embedding model key"):
        build_embedding_provider("mutable-main-branch")


def test_sentence_transformer_query_is_encoded_without_instruction_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded_inputs: list[list[str]] = []

    class FakeModel:
        device = "cpu"

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def get_embedding_dimension(self) -> int:
            return 1024

        def encode(self, texts: list[str], **_kwargs: object) -> NDArray[np.float32]:
            encoded_inputs.append(texts)
            result = np.zeros((len(texts), 1024), dtype=np.float32)
            result[:, 0] = 1
            return result

    class FakeSentenceTransformers:
        SentenceTransformer = FakeModel

    monkeypatch.setattr(
        embeddings_module,
        "import_module",
        lambda _name: FakeSentenceTransformers,
    )
    provider = SentenceTransformerEmbeddingProvider(
        model_key="test-model",
        model_id="test/model",
        revision="pinned",
    )

    provider.embed_query("What was gross margin?")

    assert encoded_inputs == [["What was gross margin?"]]
    assert provider.configuration()["query_instruction"] is None


def test_postgres_retrieval_requires_at_least_one_channel() -> None:
    from mosaic.retrieval.postgres import PostgresHybridRetriever

    with pytest.raises(ValueError, match="at least one retrieval channel"):
        PostgresHybridRetriever(
            object(),  # type: ignore[arg-type]
            lexical_enabled=False,
            dense_enabled=False,
        )
