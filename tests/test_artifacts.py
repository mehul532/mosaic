from __future__ import annotations

import gzip

import pytest

from mosaic.storage.artifacts import FileArtifactStore


def test_file_artifact_store_is_content_addressed_and_verified(tmp_path) -> None:
    store = FileArtifactStore(tmp_path)
    payload = b"immutable SEC filing bytes"

    first = store.put(payload, media_type="text/html")
    second = store.put(payload, media_type="text/html")

    assert first == second
    assert store.get(first.object_key) == payload
    assert len(list(tmp_path.rglob("*.gz"))) == 1


def test_file_artifact_store_rejects_escape_and_corruption(tmp_path) -> None:
    store = FileArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        store.get("../../outside.gz")

    artifact = store.put(b"original", media_type="application/json")
    path = tmp_path / artifact.object_key
    path.write_bytes(gzip.compress(b"tampered", mtime=0))
    with pytest.raises(ValueError, match="integrity"):
        store.get(artifact.object_key)
