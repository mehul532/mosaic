"""Content-addressed raw artifact storage with integrity checks."""

from __future__ import annotations

import gzip
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class StoredArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    object_key: str
    content_sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)
    media_type: str


class ArtifactStore(Protocol):
    def put(self, payload: bytes, *, media_type: str) -> StoredArtifact:
        """Store bytes by digest and return their immutable object identity."""

    def get(self, object_key: str) -> bytes:
        """Load and verify one stored object."""


class FileArtifactStore:
    """A no-cost local content-addressed store suitable for SEC source snapshots."""

    def __init__(self, root: Path, *, max_object_bytes: int = 100 * 1024 * 1024) -> None:
        self.root = root.resolve()
        self.max_object_bytes = max_object_bytes

    def put(self, payload: bytes, *, media_type: str) -> StoredArtifact:
        if len(payload) > self.max_object_bytes:
            raise ValueError(
                f"artifact is {len(payload)} bytes; limit is {self.max_object_bytes} bytes"
            )
        digest = hashlib.sha256(payload).hexdigest()
        object_key = f"sha256/{digest[:2]}/{digest}.gz"
        destination = self._safe_path(object_key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            compressed = gzip.compress(payload, compresslevel=6, mtime=0)
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{digest}.",
                delete=False,
            ) as temporary:
                temporary.write(compressed)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)
            try:
                os.replace(temporary_path, destination)
            finally:
                temporary_path.unlink(missing_ok=True)
        return StoredArtifact(
            object_key=object_key,
            content_sha256=digest,
            size_bytes=len(payload),
            media_type=media_type,
        )

    def get(self, object_key: str) -> bytes:
        source = self._safe_path(object_key)
        payload = gzip.decompress(source.read_bytes())
        digest = hashlib.sha256(payload).hexdigest()
        expected = Path(object_key).stem
        if digest != expected:
            raise ValueError(f"artifact integrity check failed for {object_key}")
        return payload

    def _safe_path(self, object_key: str) -> Path:
        candidate = (self.root / object_key).resolve()
        if self.root != candidate and self.root not in candidate.parents:
            raise ValueError("artifact object key escapes the configured root")
        return candidate
