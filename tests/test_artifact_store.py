"""Content-addressed artifact store: dedupe, integrity, crash-safe writes."""

from __future__ import annotations

import hashlib

import pytest

from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.errors import ArtifactIntegrityError


def test_put_get_roundtrip(artifacts: FilesystemArtifactStore) -> None:
    ref = artifacts.put(b"hello world", mime="text/plain", producer="test", schema="t/v1")
    assert ref.sha256 == hashlib.sha256(b"hello world").hexdigest()
    assert ref.size == 11
    assert artifacts.get(ref.sha256) == b"hello world"


def test_identical_content_dedupes(artifacts: FilesystemArtifactStore) -> None:
    ref_a = artifacts.put(b"same", mime="text/plain", producer="a", schema="t/v1")
    ref_b = artifacts.put(b"same", mime="text/plain", producer="b", schema="t/v1")
    assert ref_a.sha256 == ref_b.sha256
    path = artifacts.root / ref_a.sha256[:2] / ref_a.sha256
    assert path.is_file()
    # Only one physical file exists for the digest.
    assert len(list(artifacts.root.rglob("*"))) == 2  # prefix dir + file


def test_put_text_uses_utf8(artifacts: FilesystemArtifactStore) -> None:
    ref = artifacts.put_text("héllo", mime="text/plain", producer="t", schema="t/v1")
    assert artifacts.get(ref.sha256) == "héllo".encode()


def test_verify_detects_tampering(artifacts: FilesystemArtifactStore) -> None:
    ref = artifacts.put(b"integrity", mime="text/plain", producer="t", schema="t/v1")
    assert artifacts.verify(ref.sha256) is True
    path = artifacts.root / ref.sha256[:2] / ref.sha256
    path.write_bytes(b"corrupted")
    with pytest.raises(ArtifactIntegrityError):
        artifacts.verify(ref.sha256)


def test_missing_artifact_raises_keyerror(artifacts: FilesystemArtifactStore) -> None:
    with pytest.raises(KeyError):
        artifacts.get("0" * 64)
    with pytest.raises(KeyError):
        artifacts.verify("0" * 64)


def test_no_temp_files_left_behind(artifacts: FilesystemArtifactStore) -> None:
    artifacts.put(b"x" * 1024, mime="application/octet-stream", producer="t", schema="t/v1")
    leftovers = list(artifacts.root.rglob(".tmp-*"))
    assert leftovers == []


def test_exists(artifacts: FilesystemArtifactStore) -> None:
    ref = artifacts.put(b"present", mime="text/plain", producer="t", schema="t/v1")
    assert artifacts.exists(ref.sha256)
    assert not artifacts.exists("f" * 64)
