"""Deterministic filesystem-backed Static Knowledge source."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from pathlib import Path

from memrl.contracts.static_knowledge import (
    MaterializedStaticKnowledge,
    StaticKnowledgeFile,
    StaticKnowledgeSnapshot,
    StaticKnowledgeSpec,
)
from memrl.domain.base import JsonValue
from memrl.domain.plugin import PluginManifest, PluginSource


class StaticKnowledgeSourceError(RuntimeError):
    """A Static Knowledge source or materialization violated its contract."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_files(root: Path) -> list[StaticKnowledgeFile]:
    if not root.is_dir() or root.is_symlink():
        raise StaticKnowledgeSourceError("Static Knowledge source root must be a real directory")
    files: list[StaticKnowledgeFile] = []
    # Sort by the POSIX relative string, not by Path: tuple comparison puts
    # "dir/child" before the sibling file "dir.md", the opposite of the
    # string order the snapshot contract requires. Real corpora with both a
    # directory and a same-stem file under one parent would otherwise build
    # an unsorted snapshot and fail validation at resolve time.
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise StaticKnowledgeSourceError(f"Static Knowledge symlink is forbidden: {relative!r}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise StaticKnowledgeSourceError(
                f"Static Knowledge special file is forbidden: {relative!r}"
            )
        files.append(
            StaticKnowledgeFile(
                relative_path=relative,
                sha256=_sha256_file(path),
                size_bytes=path.stat().st_size,
            )
        )
    return files


def validate_materialized_static_knowledge(
    materialized: MaterializedStaticKnowledge,
) -> None:
    """Verify exact files and bytes after mount and at Episode teardown."""
    root = materialized.root
    actual = _source_files(root)
    if actual != materialized.snapshot.files:
        expected_by_path = {item.relative_path: item for item in materialized.snapshot.files}
        actual_by_path = {item.relative_path: item for item in actual}
        extras = sorted(actual_by_path.keys() - expected_by_path.keys())
        missing = sorted(expected_by_path.keys() - actual_by_path.keys())
        changed = sorted(
            path
            for path in actual_by_path.keys() & expected_by_path.keys()
            if actual_by_path[path] != expected_by_path[path]
        )
        if extras:
            detail = f"extra file {extras[0]!r}"
        elif missing:
            detail = f"missing file {missing[0]!r}"
        else:
            detail = f"changed file {changed[0]!r}"
        raise StaticKnowledgeSourceError(f"materialized Static Knowledge mismatch: {detail}")
    for path in [root, *sorted(root.rglob("*"))]:
        if stat.S_IMODE(path.stat().st_mode) & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            relative = "." if path == root else path.relative_to(root).as_posix()
            raise StaticKnowledgeSourceError(
                f"materialized Static Knowledge is writable: {relative!r}"
            )


class FilesystemStaticKnowledgeSource:
    """Resolve and copy one local immutable knowledge directory."""

    component_id = "filesystem_static_knowledge_source_v1"
    component_version = "0.1.0"
    interface_version = "1"

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self.component_id,
            version=self.component_version,
            interface_version=self.interface_version,
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="static_knowledge_spec/v1",
            capabilities=[
                "immutable_filesystem_snapshot",
                "exact_manifest_validation",
                "read_only_materialization",
            ],
            deterministic=True,
            replayable=True,
            required_artifact_schemas=["static_knowledge_manifest_json/v1"],
        )

    def resolve(self, spec: StaticKnowledgeSpec) -> StaticKnowledgeSnapshot:
        files = _source_files(self._root)
        snapshot_hash = StaticKnowledgeSnapshot.compute_snapshot_hash(spec, files)
        try:
            return StaticKnowledgeSnapshot(spec=spec, files=files, snapshot_hash=snapshot_hash)
        except ValueError as exc:
            raise StaticKnowledgeSourceError(str(exc)) from exc

    def validate(self, snapshot: StaticKnowledgeSnapshot) -> None:
        resolved = self.resolve(snapshot.spec)
        if resolved != snapshot:
            raise StaticKnowledgeSourceError("Static Knowledge source no longer matches snapshot")

    def materialize(
        self,
        snapshot: StaticKnowledgeSnapshot,
        destination: Path,
    ) -> MaterializedStaticKnowledge:
        self.validate(snapshot)
        if destination.exists():
            if not destination.is_dir() or destination.is_symlink():
                raise StaticKnowledgeSourceError(
                    "Static Knowledge destination must be a real directory"
                )
            materialized = MaterializedStaticKnowledge(snapshot=snapshot, root=destination)
            validate_materialized_static_knowledge(materialized)
            return materialized

        staging = destination.with_name(f".{destination.name}.staging-{os.getpid()}")
        if staging.exists():
            raise StaticKnowledgeSourceError("Static Knowledge staging destination already exists")
        staging.mkdir(parents=True)
        try:
            for item in snapshot.files:
                source = self._root / item.relative_path
                target = staging / item.relative_path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target, follow_symlinks=False)
            for path in sorted(staging.rglob("*"), reverse=True):
                if path.is_symlink():
                    raise StaticKnowledgeSourceError(
                        f"Static Knowledge symlink appeared during copy: "
                        f"{path.relative_to(staging).as_posix()!r}"
                    )
                if path.is_file():
                    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                elif path.is_dir():
                    path.chmod(
                        stat.S_IRUSR
                        | stat.S_IXUSR
                        | stat.S_IRGRP
                        | stat.S_IXGRP
                        | stat.S_IROTH
                        | stat.S_IXOTH
                    )
            staging.chmod(
                stat.S_IRUSR
                | stat.S_IWUSR
                | stat.S_IXUSR
                | stat.S_IRGRP
                | stat.S_IXGRP
                | stat.S_IROTH
                | stat.S_IXOTH
            )
            os.replace(staging, destination)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        destination.chmod(
            stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )
        materialized = MaterializedStaticKnowledge(snapshot=snapshot, root=destination)
        validate_materialized_static_knowledge(materialized)
        return materialized


def filesystem_static_knowledge_factor(
    snapshot: StaticKnowledgeSnapshot | None,
) -> dict[str, JsonValue]:
    """Canonical top-level experiment factor for one filesystem snapshot."""
    if snapshot is None:
        return {"snapshot": "empty", "mode": "read_only"}
    return {
        "source_plugin_id": FilesystemStaticKnowledgeSource.component_id,
        "source_plugin_version": FilesystemStaticKnowledgeSource.component_version,
        "source_interface_version": FilesystemStaticKnowledgeSource.interface_version,
        "profile_id": snapshot.spec.profile_id,
        "source_id": snapshot.spec.source_id,
        "source_version": snapshot.spec.source_version,
        "snapshot": snapshot.snapshot_hash,
        "mode": "read_only",
    }
