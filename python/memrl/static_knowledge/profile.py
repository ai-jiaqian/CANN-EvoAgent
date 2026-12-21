"""Load a portable filesystem Static Knowledge profile."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, field_validator

from memrl.contracts.static_knowledge import StaticKnowledgeSnapshot, StaticKnowledgeSpec
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.static_knowledge.filesystem import (
    FilesystemStaticKnowledgeSource,
    StaticKnowledgeSourceError,
)


class FilesystemStaticKnowledgeProfile(StrictModel):
    """Portable descriptor whose content root is relative to the profile file."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    source_plugin: Literal["filesystem_static_knowledge_source_v1"] = (
        "filesystem_static_knowledge_source_v1"
    )
    content_root: str = Field(min_length=1)
    spec: StaticKnowledgeSpec

    @field_validator("content_root")
    @classmethod
    def _content_root_is_safe(cls, value: str) -> str:
        if "\\" in value:
            raise ValueError("Static Knowledge content_root must use POSIX separators")
        path = PurePosixPath(value)
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("Static Knowledge content_root must be a safe relative path")
        return path.as_posix()


def resolve_filesystem_profile(
    profile_path: Path,
) -> tuple[Path, StaticKnowledgeSnapshot]:
    """Parse a profile and resolve its exact snapshot from adjacent content."""
    try:
        resolved_profile = profile_path.resolve(strict=True)
        profile = FilesystemStaticKnowledgeProfile.model_validate(
            json.loads(resolved_profile.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StaticKnowledgeSourceError(f"invalid Static Knowledge profile: {exc}") from exc
    root = resolved_profile.parent / profile.content_root
    try:
        resolved_root = root.resolve(strict=True)
        resolved_root.relative_to(resolved_profile.parent)
    except (OSError, ValueError) as exc:
        raise StaticKnowledgeSourceError(
            "Static Knowledge profile content root escapes its directory"
        ) from exc
    source = FilesystemStaticKnowledgeSource(resolved_root)
    return resolved_root, source.resolve(profile.spec)
