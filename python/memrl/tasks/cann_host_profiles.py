"""Strict, versioned host bindings for the CANN Task runtime.

Task semantics stay shared across hosts.  This registry contains only the
paths and capabilities that genuinely differ between the 910B2 formal host
and the ModelArts 910B3 TEST-ONLY host.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, ValidationError, field_validator, model_validator

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json

_VERSIONED_ID = re.compile(r"[a-z0-9][a-z0-9_]*_v[1-9][0-9]*")


class CANNHostProfileError(ValueError):
    """A host-profile registry or lookup is invalid."""


class WorkerProxySpec(StrictModel):
    """Explicit non-secret proxy route for the model preflight and Pi Worker."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    url: str = Field(min_length=1)
    node_preload_script: Path
    no_proxy: str = "127.0.0.1,localhost"

    @field_validator("node_preload_script", mode="before")
    @classmethod
    def _parse_preload_path(cls, value: object) -> object:
        return Path(value) if isinstance(value, str) else value

    @field_validator("url")
    @classmethod
    def _proxy_url_is_safe(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname is None
            or parsed.port is None
            or parsed.username
            or parsed.password
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("worker proxy must be credential-free http://host:port")
        return value

    @field_validator("node_preload_script")
    @classmethod
    def _preload_is_repo_relative(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("node_preload_script must be a safe repository-relative path")
        return value


class CANNHostProfileSpec(StrictModel):
    """One immutable host capability/path binding."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    hardware: Literal["ascend_910b2", "ascend_910b3"]
    evidence_level: Literal["formal", "test_only"]
    namespace_sandbox: bool
    evaluator_operator_isolation: Literal["subprocess_per_op"]
    trusted_operational_root: Path
    workspace_parent: Path
    snapshot_root: Path
    static_knowledge_root: Path
    cann_set_env_script: Path
    evaluator_python: Path
    evaluator_lane_root: Path | None = None
    worker_node_binary: Path | None = None
    tmp_root: Path
    sandbox_build_launcher: Path
    evaluator_launcher: Path
    extra_ld_library_path: Path | None = None
    worker_proxy: WorkerProxySpec | None = None

    @field_validator(
        "workspace_parent",
        "trusted_operational_root",
        "snapshot_root",
        "static_knowledge_root",
        "cann_set_env_script",
        "evaluator_python",
        "evaluator_lane_root",
        "worker_node_binary",
        "tmp_root",
        "sandbox_build_launcher",
        "evaluator_launcher",
        "extra_ld_library_path",
        mode="before",
    )
    @classmethod
    def _parse_paths(cls, value: object) -> object:
        return Path(value) if isinstance(value, str) else value

    @field_validator(
        "workspace_parent",
        "trusted_operational_root",
        "snapshot_root",
        "static_knowledge_root",
        "cann_set_env_script",
        "evaluator_python",
        "evaluator_lane_root",
        "worker_node_binary",
        "tmp_root",
        "extra_ld_library_path",
    )
    @classmethod
    def _host_path_is_absolute(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("host filesystem paths must be absolute")
        return value

    @field_validator("sandbox_build_launcher", "evaluator_launcher")
    @classmethod
    def _launcher_is_repo_relative(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("host launchers must be safe repository-relative paths")
        return value

    @model_validator(mode="after")
    def _claim_level_matches_sandbox(self) -> CANNHostProfileSpec:
        if self.evidence_level == "formal" and not self.namespace_sandbox:
            raise ValueError("formal CANN host profiles require namespace sandboxing")
        if self.worker_proxy is not None and self.evidence_level != "test_only":
            raise ValueError("the current formal profile must not depend on an egress proxy")
        if self.evaluator_lane_root is not None and self.evidence_level != "test_only":
            raise ValueError("device-local evaluator lanes are currently TEST-ONLY")
        if self.worker_node_binary is not None and self.evidence_level != "test_only":
            raise ValueError("an explicit Worker Node binary is currently TEST-ONLY")
        return self


class CANNHostProfileRegistry(StrictModel):
    """Complete host-profile registry document."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    profiles: dict[str, CANNHostProfileSpec]

    @field_validator("profiles")
    @classmethod
    def _ids_are_versioned(
        cls, value: dict[str, CANNHostProfileSpec]
    ) -> dict[str, CANNHostProfileSpec]:
        for profile_id in value:
            if not _VERSIONED_ID.fullmatch(profile_id):
                raise ValueError("host profile IDs must be lowercase versioned names ending in _vN")
        return value


@dataclass(frozen=True)
class LoadedCANNHostProfileRegistry:
    path: Path
    registry: CANNHostProfileRegistry
    registry_sha256: str


@dataclass(frozen=True)
class ResolvedCANNHostProfile:
    profile_id: str
    spec: CANNHostProfileSpec
    entry_sha256: str
    registry_sha256: str

    def repository_path(self, root: Path, relative: Path) -> Path:
        return (root / relative).resolve()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CANNHostProfileError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_cann_host_profile_registry(path: Path) -> LoadedCANNHostProfileRegistry:
    """Load exact registry bytes and reject malformed or duplicate input."""
    try:
        raw = path.read_bytes()
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
        registry = CANNHostProfileRegistry.model_validate(parsed)
    except CANNHostProfileError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise CANNHostProfileError(f"invalid CANN host profile registry: {exc}") from exc
    return LoadedCANNHostProfileRegistry(
        path=path,
        registry=registry,
        registry_sha256=hashlib.sha256(raw).hexdigest(),
    )


def resolve_cann_host_profile(
    loaded: LoadedCANNHostProfileRegistry, profile_id: str
) -> ResolvedCANNHostProfile:
    """Resolve one exact profile and bind its canonical content hash."""
    try:
        spec = loaded.registry.profiles[profile_id]
    except KeyError as exc:
        raise CANNHostProfileError(f"unknown CANN host profile: {profile_id}") from exc
    entry = canonical_json(spec.model_dump(mode="json")).encode("utf-8")
    return ResolvedCANNHostProfile(
        profile_id=profile_id,
        spec=spec,
        entry_sha256=hashlib.sha256(entry).hexdigest(),
        registry_sha256=loaded.registry_sha256,
    )


def cann_host_profile_provenance(profile: ResolvedCANNHostProfile) -> dict[str, Any]:
    """Non-secret provenance persisted with every planned or real run."""
    return {
        "profile_id": profile.profile_id,
        "entry_sha256": profile.entry_sha256,
        "registry_sha256": profile.registry_sha256,
        "hardware": profile.spec.hardware,
        "evidence_level": profile.spec.evidence_level,
        "namespace_sandbox": profile.spec.namespace_sandbox,
        "evaluator_operator_isolation": profile.spec.evaluator_operator_isolation,
        "evaluator_lane_mode": (
            "per_device_venv"
            if profile.spec.evaluator_lane_root is not None
            else "launcher_default"
        ),
    }
