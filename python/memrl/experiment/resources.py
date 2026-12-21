"""Strict versioned deployment and experiment-budget resource registry.

The registry is a non-secret resolution source. A run persists both the exact
resolved entry and its canonical hash, so later registry edits cannot rewrite
the meaning of historical evidence.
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
from memrl.storage.vectors import VectorDtype

_VERSIONED_ID = re.compile(r"[a-z0-9][a-z0-9_]*_v[1-9][0-9]*")
_SAFE_LOOKUP = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

#: Mirrors the Worker/profile contract: lower-snake non-secret key names.
_EXTENSION_KEY = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CREDENTIAL_LIKE_KEY_MARKERS = ("auth", "cookie", "token", "key", "secret", "session", "security")


class ResourceRegistryError(ValueError):
    """Registry loading or ID resolution failed without exposing secrets."""


def _versioned_id(value: str) -> str:
    if not _VERSIONED_ID.fullmatch(value):
        raise ValueError("resource IDs must be lowercase versioned names ending in _vN")
    return value


class DeploymentSpec(StrictModel):
    """One non-secret, versioned model-service binding."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    endpoint: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    credential_id: str = Field(min_length=1)
    tensor_parallel_size: int = Field(gt=0)
    context_length: int = Field(gt=0)
    default_max_tokens: int = Field(gt=0)
    reasoning_parser: str = Field(min_length=1)
    tool_call_parser: str = Field(min_length=1)
    preflight_mode: Literal["self_hosted_strict", "external_authenticated_models"] = (
        "self_hosted_strict"
    )
    health_path: str | None = "/health"
    models_path: str = "/v1/models"
    #: Non-secret fields merged into every chat-completion request body (for
    #: example OpenRouter provider routing); hashed into the entry identity.
    request_body_extension: dict[str, Any] | None = None

    @field_validator("request_body_extension")
    @classmethod
    def _extension_keys_valid(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        for name in value:
            if not _EXTENSION_KEY.fullmatch(name):
                raise ValueError(f"request body extension key {name!r} is not a safe name")
            if any(marker in name for marker in _CREDENTIAL_LIKE_KEY_MARKERS):
                raise ValueError(f"extension key {name!r} may carry credentials and is forbidden")
        return value

    @field_validator("endpoint")
    @classmethod
    def _endpoint_is_safe_openai_root(cls, value: str) -> str:
        parsed = urlsplit(value)
        common_invalid = bool(
            not parsed.hostname
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        )
        loopback_http = bool(
            parsed.scheme == "http"
            and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS
            and parsed.port is not None
            and parsed.path == "/v1"
        )
        external_https = bool(
            parsed.scheme == "https" and parsed.path in ("", "/v1", "/api/v1", "/api/paas/v4")
        )
        if common_invalid or not (loopback_http or external_https):
            raise ValueError(
                "deployment endpoint must be loopback HTTP /v1 or an HTTPS OpenAI root"
            )
        return value

    @field_validator("credential_id")
    @classmethod
    def _credential_is_safe_lookup(cls, value: str) -> str:
        if not _SAFE_LOOKUP.fullmatch(value):
            raise ValueError("credential_id must be a safe non-secret lookup name")
        return value

    @field_validator("health_path", "models_path")
    @classmethod
    def _probe_path_is_absolute(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith("/") or "?" in value or "#" in value:
            raise ValueError("probe paths must be absolute paths without query or fragment")
        return value

    @model_validator(mode="after")
    def _preflight_is_consistent(self) -> DeploymentSpec:
        parsed = urlsplit(self.endpoint)
        if self.default_max_tokens > self.context_length:
            raise ValueError("default_max_tokens must not exceed context_length")
        if self.preflight_mode == "self_hosted_strict":
            if parsed.scheme != "http" or self.health_path is None:
                raise ValueError("self-hosted deployments require loopback HTTP and health_path")
        elif parsed.scheme != "https" or self.health_path is not None:
            raise ValueError("external deployments require HTTPS and health_path=null")
        return self


class BudgetProfileSpec(StrictModel):
    """One versioned per-Episode Engine budget; null means audited but uncapped."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    max_agent_turns: int | None = Field(default=None, gt=0)
    max_input_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    max_tool_calls: int | None = Field(default=None, gt=0)
    max_wall_time_seconds: float | None = Field(default=None, gt=0)

    def values(self) -> dict[str, int | float | None]:
        return {
            "max_agent_turns": self.max_agent_turns,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_tool_calls": self.max_tool_calls,
            "max_wall_time_seconds": self.max_wall_time_seconds,
        }


class EmbeddingDeploymentSpec(StrictModel):
    """One non-secret OpenAI-compatible embedding-service binding."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    endpoint: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    credential_id: str = Field(min_length=1)
    context_length: int = Field(gt=0)
    dimension: int = Field(gt=0)
    dtype: VectorDtype = "f4"
    normalized: Literal[True] = True
    encoding_format: Literal["float"] = "float"
    max_batch_size: int = Field(default=32, gt=0)
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    embeddings_path: str = "/embeddings"
    models_path: str = "/v1/models"

    @field_validator("endpoint")
    @classmethod
    def _endpoint_is_safe_openai_root(cls, value: str) -> str:
        parsed = urlsplit(value)
        common_invalid = bool(
            not parsed.hostname
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        )
        loopback_http = bool(
            parsed.scheme == "http"
            and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS
            and parsed.port is not None
            and parsed.path == "/v1"
        )
        external_https = bool(parsed.scheme == "https" and parsed.path in ("", "/v1"))
        if common_invalid or not (loopback_http or external_https):
            raise ValueError("embedding endpoint must be loopback HTTP /v1 or an HTTPS OpenAI root")
        return value

    @field_validator("credential_id")
    @classmethod
    def _credential_is_safe_lookup(cls, value: str) -> str:
        if not _SAFE_LOOKUP.fullmatch(value):
            raise ValueError("credential_id must be a safe non-secret lookup name")
        return value

    @field_validator("embeddings_path", "models_path")
    @classmethod
    def _probe_path_is_absolute(cls, value: str) -> str:
        if not value.startswith("/") or "?" in value or "#" in value:
            raise ValueError("embedding paths must be absolute without query or fragment")
        return value


class ExperimentResourceRegistry(StrictModel):
    """Complete non-secret registry document."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    deployments: dict[str, DeploymentSpec]
    embeddings: dict[str, EmbeddingDeploymentSpec] = Field(default_factory=dict)
    budgets: dict[str, BudgetProfileSpec]

    @field_validator("deployments", "embeddings", "budgets")
    @classmethod
    def _ids_are_versioned(cls, value: dict[str, Any]) -> dict[str, Any]:
        for resource_id in value:
            _versioned_id(resource_id)
        return value


@dataclass(frozen=True)
class LoadedResourceRegistry:
    """Validated registry plus the hash of its exact source bytes."""

    path: Path
    registry: ExperimentResourceRegistry
    registry_sha256: str


@dataclass(frozen=True)
class ResolvedDeployment:
    deployment_id: str
    spec: DeploymentSpec
    entry_sha256: str
    registry_sha256: str


@dataclass(frozen=True)
class ResolvedBudgetProfile:
    budget_profile_id: str
    spec: BudgetProfileSpec
    entry_sha256: str
    registry_sha256: str

    @property
    def values(self) -> dict[str, int | float | None]:
        return self.spec.values()


@dataclass(frozen=True)
class ResolvedEmbeddingDeployment:
    embedding_deployment_id: str
    spec: EmbeddingDeploymentSpec
    entry_sha256: str
    registry_sha256: str


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ResourceRegistryError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _entry_sha256(value: StrictModel) -> str:
    encoded = canonical_json(value.model_dump(mode="json")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_resource_registry(path: Path) -> LoadedResourceRegistry:
    """Load exact JSON bytes, reject duplicate keys, and strictly validate."""
    try:
        raw = path.read_bytes()
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
        registry = ExperimentResourceRegistry.model_validate(parsed)
    except ResourceRegistryError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise ResourceRegistryError(f"invalid experiment resource registry: {exc}") from exc
    return LoadedResourceRegistry(
        path=path.resolve(),
        registry=registry,
        registry_sha256=hashlib.sha256(raw).hexdigest(),
    )


def resolve_deployment(loaded: LoadedResourceRegistry, deployment_id: str) -> ResolvedDeployment:
    """Resolve an exact deployment ID; aliases and fallback are forbidden."""
    try:
        spec = loaded.registry.deployments[deployment_id]
    except KeyError as exc:
        raise ResourceRegistryError(f"unknown deployment_id: {deployment_id}") from exc
    return ResolvedDeployment(
        deployment_id=deployment_id,
        spec=spec,
        entry_sha256=_entry_sha256(spec),
        registry_sha256=loaded.registry_sha256,
    )


def resolve_budget_profile(
    loaded: LoadedResourceRegistry, budget_profile_id: str
) -> ResolvedBudgetProfile:
    """Resolve an exact budget profile ID; aliases and fallback are forbidden."""
    try:
        spec = loaded.registry.budgets[budget_profile_id]
    except KeyError as exc:
        raise ResourceRegistryError(f"unknown budget_profile_id: {budget_profile_id}") from exc
    return ResolvedBudgetProfile(
        budget_profile_id=budget_profile_id,
        spec=spec,
        entry_sha256=_entry_sha256(spec),
        registry_sha256=loaded.registry_sha256,
    )


def resolve_embedding_deployment(
    loaded: LoadedResourceRegistry, embedding_deployment_id: str
) -> ResolvedEmbeddingDeployment:
    """Resolve one exact neural Embedding Provider ID; aliases are forbidden."""
    try:
        spec = loaded.registry.embeddings[embedding_deployment_id]
    except KeyError as exc:
        raise ResourceRegistryError(
            f"unknown embedding_deployment_id: {embedding_deployment_id}"
        ) from exc
    return ResolvedEmbeddingDeployment(
        embedding_deployment_id=embedding_deployment_id,
        spec=spec,
        entry_sha256=_entry_sha256(spec),
        registry_sha256=loaded.registry_sha256,
    )
