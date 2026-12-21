from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

import pytest

from memrl.contracts.static_knowledge import (
    MaterializedStaticKnowledge,
    StaticKnowledgeSnapshot,
    StaticKnowledgeSource,
    StaticKnowledgeSpec,
)
from memrl.static_knowledge import (
    FilesystemStaticKnowledgeSource,
    StaticKnowledgeSourceError,
    filesystem_static_knowledge_factor,
    resolve_filesystem_profile,
    validate_materialized_static_knowledge,
)


def _spec(**updates: object) -> StaticKnowledgeSpec:
    values: dict[str, object] = {
        "profile_id": "cann_910b2_cann900_v1",
        "source_id": "cann_static_external_v1",
        "source_version": "1.0.0",
        "domain": "ascendc",
        "applicability": ["ascend-910b2", "cann-9.0.0", "npu-arch-2201"],
        "provenance": ["installed-cann-9.0.0", "official-public-documentation"],
        "license_classification": "mixed-index-and-redistributable-excerpts",
        "content_policy": "cann-bench-public-safe-v1",
    }
    values.update(updates)
    return StaticKnowledgeSpec.model_validate(values)


def _source_tree(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    (root / "verified-api").mkdir(parents=True)
    (root / "README.md").write_text("# CANN static knowledge\n", encoding="utf-8")
    (root / "verified-api" / "data-copy.md").write_text(
        "DataCopyPad supports non-aligned tails.\n", encoding="utf-8"
    )
    return root


def test_filesystem_source_resolves_stable_independent_snapshot(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    source = FilesystemStaticKnowledgeSource(root)
    first = source.resolve(_spec())
    second = source.resolve(_spec())

    assert isinstance(source, StaticKnowledgeSource)
    assert first == second
    assert [item.relative_path for item in first.files] == [
        "README.md",
        "verified-api/data-copy.md",
    ]
    assert first.files[0].sha256 == hashlib.sha256((root / "README.md").read_bytes()).hexdigest()
    assert source.manifest.plugin_id == "filesystem_static_knowledge_source_v1"
    assert "read_only_materialization" in source.manifest.capabilities


def test_source_identity_and_expected_hash_are_fail_closed(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    source = FilesystemStaticKnowledgeSource(root)
    first = source.resolve(_spec())
    different = source.resolve(_spec(profile_id="another_profile_v1"))
    assert first.snapshot_hash != different.snapshot_hash

    pinned = _spec(expected_snapshot_hash=first.snapshot_hash)
    assert source.resolve(pinned).snapshot_hash == first.snapshot_hash
    with pytest.raises(StaticKnowledgeSourceError, match="expected hash"):
        source.resolve(_spec(expected_snapshot_hash="0" * 64))

    assert filesystem_static_knowledge_factor(None) == {
        "snapshot": "empty",
        "mode": "read_only",
    }
    factor = filesystem_static_knowledge_factor(first)
    assert factor["snapshot"] == first.snapshot_hash
    assert factor["profile_id"] == first.spec.profile_id
    assert factor["source_plugin_id"] == source.component_id


def test_manifest_rejects_unsafe_duplicate_and_invalid_hash() -> None:
    with pytest.raises(ValueError, match="POSIX"):
        _ = StaticKnowledgeSnapshot.model_validate(
            {
                "spec": _spec().model_dump(mode="json"),
                "files": [{"relative_path": "bad\\path", "sha256": "0" * 64, "size_bytes": 0}],
                "snapshot_hash": "0" * 64,
            }
        )


def test_source_rejects_symlink_and_detects_source_mutation(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    source = FilesystemStaticKnowledgeSource(root)
    snapshot = source.resolve(_spec())
    (root / "verified-api" / "data-copy.md").write_text("changed", encoding="utf-8")
    with pytest.raises(StaticKnowledgeSourceError, match="no longer matches"):
        source.validate(snapshot)

    other = tmp_path / "other"
    other.write_text("outside", encoding="utf-8")
    (root / "escape").symlink_to(other)
    with pytest.raises(StaticKnowledgeSourceError, match="symlink"):
        source.resolve(_spec())


def test_materialization_is_read_only_idempotent_and_mutation_checked(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    source = FilesystemStaticKnowledgeSource(root)
    snapshot = source.resolve(_spec())
    destination = tmp_path / "workspace" / "knowledge"

    first = source.materialize(snapshot, destination)
    second = source.materialize(snapshot, destination)
    assert first == second == MaterializedStaticKnowledge(snapshot=snapshot, root=destination)
    assert not (destination.stat().st_mode & stat.S_IWUSR)
    assert not ((destination / "README.md").stat().st_mode & stat.S_IWUSR)
    assert not ((destination / "verified-api").stat().st_mode & stat.S_IWUSR)
    validate_materialized_static_knowledge(first)

    # Test mutation detection even when the test owner can restore write mode.
    (destination / "README.md").chmod(stat.S_IRUSR | stat.S_IWUSR)
    (destination / "README.md").write_text("tampered", encoding="utf-8")
    with pytest.raises(StaticKnowledgeSourceError, match="changed file"):
        validate_materialized_static_knowledge(first)


def test_materialization_detects_missing_and_extra_files(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    source = FilesystemStaticKnowledgeSource(root)
    snapshot = source.resolve(_spec())
    destination = tmp_path / "knowledge"
    materialized = source.materialize(snapshot, destination)

    destination.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    (destination / "README.md").unlink()
    with pytest.raises(StaticKnowledgeSourceError, match="missing file"):
        validate_materialized_static_knowledge(materialized)

    (destination / "README.md").write_text("# CANN static knowledge\n", encoding="utf-8")
    (destination / "extra.md").write_text("extra", encoding="utf-8")
    with pytest.raises(StaticKnowledgeSourceError, match="extra file"):
        validate_materialized_static_knowledge(materialized)


def test_materialization_rejects_writable_file_or_directory(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    source = FilesystemStaticKnowledgeSource(root)
    snapshot = source.resolve(_spec())

    first = source.materialize(snapshot, tmp_path / "mounted-file")
    (first.root / "README.md").chmod(0o644)
    with pytest.raises(StaticKnowledgeSourceError, match="is writable"):
        validate_materialized_static_knowledge(first)

    second = source.materialize(snapshot, tmp_path / "mounted-directory")
    (second.root / "verified-api").chmod(0o755)
    with pytest.raises(StaticKnowledgeSourceError, match="is writable"):
        validate_materialized_static_knowledge(second)


def test_portable_profile_resolves_adjacent_content(tmp_path: Path) -> None:
    root = _source_tree(tmp_path)
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_plugin": "filesystem_static_knowledge_source_v1",
                "content_root": "source",
                "spec": _spec().model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )
    resolved_root, snapshot = resolve_filesystem_profile(profile)
    assert resolved_root == root.resolve()
    assert snapshot == FilesystemStaticKnowledgeSource(root).resolve(_spec())


def test_portable_profile_rejects_traversal_and_unknown_plugin(tmp_path: Path) -> None:
    for content_root, plugin, message in (
        ("../outside", "filesystem_static_knowledge_source_v1", "invalid"),
        ("source", "remote_source_v1", "invalid"),
    ):
        profile = tmp_path / f"{plugin}.json"
        profile.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_plugin": plugin,
                    "content_root": content_root,
                    "spec": _spec().model_dump(mode="json"),
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(StaticKnowledgeSourceError, match=message):
            resolve_filesystem_profile(profile)


def test_checked_in_cann_seed_profile_is_resolved_and_pinned() -> None:
    profile = (
        Path(__file__).parents[1]
        / "examples"
        / "static-knowledge"
        / "cann-9.0.0-ascend910b2-seed-v1"
        / "profile.json"
    )
    root, snapshot = resolve_filesystem_profile(profile)
    assert root.name == "content"
    assert snapshot.spec.domain == "ascendc"
    assert snapshot.spec.content_policy == "cann-bench-public-safe-v1"
    assert snapshot.spec.expected_snapshot_hash == snapshot.snapshot_hash
    assert [item.relative_path for item in snapshot.files] == [
        "EXCLUSIONS.md",
        "README.md",
        "SOURCE_INDEX.md",
        "VERSION_LOCK.md",
        "installed-cann/PATHS.md",
        "official-docs/TOPICS.md",
        "verification/KNOWN_FACTS.md",
    ]


def test_source_files_sort_by_posix_string_not_path_tuple(tmp_path: Path) -> None:
    """A directory and a same-stem file under one parent must not flip order.

    Path-tuple sorting places ``aclnn/x.md`` before the sibling ``aclnn.md``
    while the snapshot contract requires POSIX string order
    (``aclnn.md`` < ``aclnn/x.md`` because "." < "/"). Real corpora contain
    both shapes; resolving them used to raise a snapshot-validation error.
    """
    root = tmp_path / "knowledge"
    (root / "operators" / "aclnn").mkdir(parents=True)
    (root / "operators" / "aclnn" / "sigmoid.md").write_text("a2 card\n", encoding="utf-8")
    (root / "operators" / "aclnn.md").write_text("category note\n", encoding="utf-8")
    snapshot = FilesystemStaticKnowledgeSource(root).resolve(_spec())
    assert [item.relative_path for item in snapshot.files] == [
        "operators/aclnn.md",
        "operators/aclnn/sigmoid.md",
    ]
