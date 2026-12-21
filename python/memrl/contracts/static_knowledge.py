"""Independent Static Knowledge source contracts.

Static Knowledge is immutable experiment input.  It is neither Task-owned data
nor Episodic Memory and never receives reward, credit or utility updates.  A
source plugin resolves one exact snapshot and materializes ordinary read-only
files; Tasks decide whether that snapshot is admissible and where it is mounted.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator, model_validator

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.plugin import PluginManifest

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_SAFE_ID = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}")


def _safe_id(value: str) -> str:
    if not _SAFE_ID.fullmatch(value):
        raise ValueError("Static Knowledge IDs must use lowercase letters, digits, ._- only")
    return value


def _safe_relative_path(value: str) -> str:
    if not value or "\\" in value:
        raise ValueError("Static Knowledge paths must be non-empty POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe Static Knowledge path: {value!r}")
    return path.as_posix()


class StaticKnowledgeSpec(StrictModel):
    """Experiment-facing identity and admission metadata for one source."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    profile_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    applicability: list[str] = Field(min_length=1)
    provenance: list[str] = Field(min_length=1)
    license_classification: str = Field(min_length=1)
    content_policy: str = Field(min_length=1)
    mount_name: str = "knowledge"
    expected_snapshot_hash: Sha256Hex | None = None

    _profile_id_safe = field_validator("profile_id")(_safe_id)
    _source_id_safe = field_validator("source_id")(_safe_id)
    _domain_safe = field_validator("domain")(_safe_id)
    _mount_safe = field_validator("mount_name")(_safe_id)

    @field_validator("applicability", "provenance")
    @classmethod
    def _ordered_unique_nonempty(cls, values: list[str]) -> list[str]:
        if any(not value for value in values):
            raise ValueError("Static Knowledge metadata entries must be non-empty")
        if values != sorted(set(values)):
            raise ValueError("Static Knowledge metadata entries must be sorted and unique")
        return values


class StaticKnowledgeFile(StrictModel):
    """One immutable regular file in a resolved snapshot."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    relative_path: str = Field(min_length=1)
    sha256: Sha256Hex
    size_bytes: int = Field(ge=0)

    _path_safe = field_validator("relative_path")(_safe_relative_path)


class StaticKnowledgeSnapshot(StrictModel):
    """Complete content-addressed identity of a Static Knowledge source."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    spec: StaticKnowledgeSpec
    files: list[StaticKnowledgeFile]
    snapshot_hash: Sha256Hex

    @model_validator(mode="after")
    def _manifest_is_canonical(self) -> StaticKnowledgeSnapshot:
        paths = [item.relative_path for item in self.files]
        if paths != sorted(paths):
            raise ValueError("Static Knowledge files must be sorted by relative path")
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate Static Knowledge relative path")
        expected = self.compute_snapshot_hash(self.spec, self.files)
        if self.snapshot_hash != expected:
            raise ValueError("Static Knowledge snapshot hash does not match its manifest")
        if (
            self.spec.expected_snapshot_hash is not None
            and self.snapshot_hash != self.spec.expected_snapshot_hash
        ):
            raise ValueError("Static Knowledge snapshot does not match the expected hash")
        return self

    @staticmethod
    def compute_snapshot_hash(spec: StaticKnowledgeSpec, files: list[StaticKnowledgeFile]) -> str:
        """Hash semantic source identity plus the complete normalized manifest."""
        spec_payload = spec.model_dump(mode="json")
        spec_payload.pop("expected_snapshot_hash", None)
        payload = {
            "spec": spec_payload,
            "files": [item.model_dump(mode="json") for item in files],
        }
        import hashlib

        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class MaterializedStaticKnowledge(StrictModel):
    """One resolved snapshot materialized as an ordinary read-only file tree."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    snapshot: StaticKnowledgeSnapshot
    root: Path

    @field_validator("root", mode="before")
    @classmethod
    def _root_is_path(cls, value: object) -> Path:
        if not isinstance(value, (str, Path)):
            raise ValueError("materialized Static Knowledge root must be a filesystem path")
        return Path(value)


@runtime_checkable
class StaticKnowledgeSource(Protocol):
    """Task-independent immutable domain/DSL knowledge source plugin."""

    @property
    def manifest(self) -> PluginManifest: ...

    def resolve(self, spec: StaticKnowledgeSpec) -> StaticKnowledgeSnapshot: ...

    def validate(self, snapshot: StaticKnowledgeSnapshot) -> None: ...

    def materialize(
        self,
        snapshot: StaticKnowledgeSnapshot,
        destination: Path,
    ) -> MaterializedStaticKnowledge: ...
