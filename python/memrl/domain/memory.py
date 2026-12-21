"""Memory domain models.

Memory content is immutable (architecture section 8): a ``MemoryEntry`` is
created once and never updated in place. Utility, status, relations,
retrieval keys and embeddings are separate projections over the same
``memory_id``. Reflection/merge/compression produce new entries linked via
``Lineage``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, NewType

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.outcome import OutcomeRef
from memrl.domain.task import InstanceId, SuiteId

#: Unique identifier of a memory entry.
MemoryId = NewType("MemoryId", str)
#: Unique identifier of a retrieval key projection row.
RetrievalKeyId = NewType("RetrievalKeyId", str)
#: sha256 hex digest of canonical memory content.
ContentHash = NewType("ContentHash", str)


class MemoryKind(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Memory content kinds."""

    EPISODE = "episode"
    PROCEDURE = "procedure"
    REFLECTION = "reflection"
    WARNING = "warning"
    COMPOSITE = "composite"


class MemoryStatus(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Lifecycle status of a memory entry."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    TOMBSTONED = "tombstoned"


class MemoryProvenance(StrictModel):
    """Where a memory entry came from."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    suite_id: SuiteId
    instance_id: InstanceId
    episode_id: str = Field(min_length=1)
    event_range: tuple[int, int]
    outcome_ref: OutcomeRef | None = None


class Lineage(StrictModel):
    """Derivation links between immutable memory entries."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    derived_from: list[MemoryId] = Field(default_factory=list)
    supersedes: list[MemoryId] = Field(default_factory=list)
    merged_from: list[MemoryId] = Field(default_factory=list)


class MemoryEntry(StrictModel):
    """Immutable memory content record.

    ``memory_id`` is derived from ``content_hash`` plus schema and namespace
    so identical content dedupes deterministically within a store.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    memory_id: MemoryId
    kind: MemoryKind
    namespace: str = Field(min_length=1)
    payload_ref: str = Field(min_length=64, max_length=64)
    searchable_view_ref: str = Field(min_length=64, max_length=64)
    renderable_view_ref: str = Field(min_length=64, max_length=64)
    provenance: MemoryProvenance
    lineage: Lineage = Field(default_factory=Lineage)
    created_seq: int = Field(ge=0)
    content_hash: ContentHash = Field(min_length=64, max_length=64)


class RetrievalKey(StrictModel):
    """Projection: one searchable key attached to a memory entry."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    retrieval_key_id: RetrievalKeyId
    memory_id: MemoryId
    namespace: str = Field(min_length=1)
    key_type: str = Field(min_length=1)
    text_ref: str | None = Field(default=None, min_length=64, max_length=64)
    embedding_ref: str | None = Field(default=None, min_length=64, max_length=64)
    index_version: str = Field(min_length=1)
    created_seq: int = Field(ge=0)


class EmbeddingRef(StrictModel):
    """Persisted embedding vector with full reproducibility metadata."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    embedding_ref: str = Field(min_length=64, max_length=64)
    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    dtype: str = Field(min_length=1)
    normalized: bool
    vector_hash: str = Field(min_length=64, max_length=64)
    created_seq: int = Field(ge=0)


class UtilityEstimate(StrictModel):
    """Utility projection for one (memory, learner, context) triple.

    ``context_key`` is ``"global"`` in v1; task/state-conditioned utility can
    be added later without migrating memory content.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    memory_id: MemoryId
    learner_id: str = Field(min_length=1)
    learner_version: str = Field(min_length=1)
    context_key: str = Field(default="global", min_length=1)
    value: float
    visits: int = Field(ge=0)
    state_json: str = ""
    updated_seq: int = Field(ge=0)


class MemoryRelation(StrictModel):
    """Directed relation between memory entries."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    source_id: MemoryId
    relation: str = Field(min_length=1)
    target_id: MemoryId
    created_seq: int = Field(ge=0)


class MemoryStatusProjection(StrictModel):
    """Current lifecycle status of a memory entry."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    memory_id: MemoryId
    status: MemoryStatus
    reason: str = ""
    event_id: str = Field(min_length=1)
    updated_seq: int = Field(ge=0)
