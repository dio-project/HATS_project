"""Content-addressed local storage for trusted Layer 2 model artifacts."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path


class Layer2ArtifactStoreError(RuntimeError):
    """Artifact storage or integrity verification failed."""


class Layer2LocalArtifactStore:
    """Atomically store and verify immutable artifacts by SHA-256 digest.

    Pickle artifacts must only be loaded from a trusted store populated by the
    controlled training pipeline. A digest verifies integrity, not authenticity.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_digest(artifact_sha256: str) -> str:
        if not isinstance(artifact_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}",
            artifact_sha256,
        ):
            raise ValueError("artifact_sha256 must be a SHA-256 hex digest")
        return artifact_sha256

    def _path(self, artifact_sha256: str) -> Path:
        digest = self._validate_digest(artifact_sha256)
        return self.root / digest[:2] / f"{digest}.artifact"

    def put(self, artifact: bytes, *, expected_sha256: str | None = None) -> str:
        if not isinstance(artifact, bytes) or not artifact:
            raise ValueError("artifact must be non-empty bytes")
        digest = hashlib.sha256(artifact).hexdigest()
        if expected_sha256 is not None and self._validate_digest(expected_sha256) != digest:
            raise Layer2ArtifactStoreError("artifact bytes do not match the expected digest")

        destination = self._path(digest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            existing = destination.read_bytes()
            if hashlib.sha256(existing).hexdigest() != digest:
                raise Layer2ArtifactStoreError("stored artifact failed integrity verification")
            return digest

        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=".layer2-artifact-",
                delete=False,
            ) as temporary:
                temporary_path = temporary.name
                temporary.write(artifact)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass

        stored = destination.read_bytes()
        if hashlib.sha256(stored).hexdigest() != digest:
            raise Layer2ArtifactStoreError("artifact failed post-write integrity verification")
        return digest

    def get(self, artifact_sha256: str) -> bytes:
        digest = self._validate_digest(artifact_sha256)
        path = self._path(digest)
        try:
            artifact = path.read_bytes()
        except FileNotFoundError as exc:
            raise Layer2ArtifactStoreError(f"artifact {digest} is not stored") from exc
        if hashlib.sha256(artifact).hexdigest() != digest:
            raise Layer2ArtifactStoreError(f"artifact {digest} failed integrity verification")
        return artifact
