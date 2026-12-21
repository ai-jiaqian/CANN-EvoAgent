"""Plugin manifest models.

External plugins register under exactly three entry-point groups:
``memrl.task_suites``, ``memrl.agent_runtimes`` and
``memrl.memory_components`` (architecture section 18). Manifests are pinned
into run manifests; incompatible versions fail at startup.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel


class PluginSource(StrictModel):
    """Provenance of a plugin's code."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    distribution: str = Field(min_length=1)
    source_hash: str = Field(min_length=1)


class PluginManifest(StrictModel):
    """Versioned plugin manifest shared by all plugin kinds."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    plugin_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    interface_version: str = Field(min_length=1)
    source: PluginSource
    config_schema: str = Field(min_length=1)
    capabilities: list[str] = Field(default_factory=list)
    deterministic: bool
    replayable: bool
    required_artifact_schemas: list[str] = Field(default_factory=list)
