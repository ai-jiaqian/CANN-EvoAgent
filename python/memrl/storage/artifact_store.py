"""Content-addressed artifact store (architecture section 14.2).

Layout: ``<root>/sha256/<2-char prefix>/<full hex digest>``.

Writes are crash-safe: write to a temp file in the same directory, fsync,
sha256-hash, then atomically rename into place, then fsync the directory.
Identical content dedupes silently; identical hash with different declared
metadata keeps the original bytes (the hash is the address). Orphaned temp
files can be garbage-collected; an event may never reference a missing
artifact.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from pathlib import Path

from memrl.domain.events import ArtifactRef
from memrl.storage.errors import ArtifactIntegrityError

_CHUNK = 1024 * 1024


class FilesystemArtifactStore:
    """Filesystem implementation of the ``ArtifactStore`` protocol."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root) / "sha256"
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def _path_for(self, sha256: str) -> Path:
        return self._root / sha256[:2] / sha256

    def exists(self, sha256: str) -> bool:
        return self._path_for(sha256).is_file()

    def put(self, data: bytes, *, mime: str, producer: str, schema: str) -> ArtifactRef:
        hasher = hashlib.sha256(data)
        digest = hasher.hexdigest()
        target = self._path_for(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "wb") as tmp:
                    tmp.write(data)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp_name, target)
                self._fsync_dir(target.parent)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
        return ArtifactRef(
            sha256=digest,
            size=len(data),
            mime=mime,
            compression="none",
            producer=producer,
            artifact_schema=schema,
        )

    def put_text(self, text: str, *, mime: str, producer: str, schema: str) -> ArtifactRef:
        return self.put(text.encode("utf-8"), mime=mime, producer=producer, schema=schema)

    def get(self, sha256: str) -> bytes:
        path = self._path_for(sha256)
        if not path.is_file():
            raise KeyError(f"artifact not found: {sha256}")
        return path.read_bytes()

    def verify(self, sha256: str) -> bool:
        path = self._path_for(sha256)
        if not path.is_file():
            raise KeyError(f"artifact not found: {sha256}")
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(_CHUNK):
                hasher.update(chunk)
        if hasher.hexdigest() != sha256:
            raise ArtifactIntegrityError(f"artifact hash mismatch: {sha256}")
        return True

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        if os.name == "posix":
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
