"""Typed payloads for projection-bearing canonical events.

Only these event types mutate projections; every other canonical event is
an audit record. The same payload models drive (a) the SQLite reducers at
commit time, (b) checkpoint export, and (c) deterministic replay, so all
three paths interpret events identically.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator

from memrl.contracts.storage import IndexOperation
from memrl.contracts.storage import IndexOutboxEntry as IndexOutboxRecord
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, utc_aware

__all__ = [
    "BudgetConsumedPayload",
    "BudgetEventRecord",
    "CheckpointWrittenPayload",
    "DecisionPointOpenedPayload",
    "EmbeddingPayload",
    "EpisodeCompletedPayload",
    "EpisodePreparedPayload",
    "IndexOperation",
    "IndexOutboxRecord",
    "MemoriesCommittedPayload",
    "MemoryBankSeededPayload",
    "RetrievalDecisionPayload",
    "RunStartedPayload",
    "UtilitiesUpdatedPayload",
]
from memrl.domain.episode import DecisionPoint, Episode, EpisodeStatus, Run
from memrl.domain.memory import (
    EmbeddingRef,
    MemoryEntry,
    MemoryRelation,
    MemoryStatusProjection,
    RetrievalKey,
    UtilityEstimate,
)


class RunStartedPayload(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    run: Run


class EpisodePreparedPayload(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode: Episode


class EpisodeCompletedPayload(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    status: EpisodeStatus


class DecisionPointOpenedPayload(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    decision_point: DecisionPoint


class RetrievalDecisionPayload(StrictModel):
    """Audit record for one recall/selection/render stage of a decision point."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    decision_point_id: str = Field(min_length=1)
    record: dict[str, Any] = Field(default_factory=dict)


class EmbeddingPayload(StrictModel):
    """Embedding plus its vector, staged for the index outbox."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    ref: EmbeddingRef
    index_version: str = Field(min_length=1)
    vector: list[float]


class MemoriesCommittedPayload(StrictModel):
    """Atomic memory mutation set committed in one episode transaction."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    entries: list[MemoryEntry] = Field(default_factory=list)
    retrieval_keys: list[RetrievalKey] = Field(default_factory=list)
    embeddings: list[EmbeddingPayload] = Field(default_factory=list)
    relations: list[MemoryRelation] = Field(default_factory=list)
    status_changes: list[MemoryStatusProjection] = Field(default_factory=list)


class RecoveryCheckpointDeltaPayload(StrictModel):
    """One accepted recovery checkpoint replayed over a newer formal base."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    source_run_id: str = Field(min_length=1)
    source_checkpoint_id: str = Field(min_length=1)
    source_checkpoint_manifest_hash: str = Field(min_length=64, max_length=64)
    source_up_to_seq: int = Field(ge=0)


class MemoryBankSeededPayload(MemoriesCommittedPayload):
    """Canonical initialization of an independent Memory bank.

    The source checkpoint remains immutable audit evidence. All projections are
    namespace-remapped into the destination Run and committed by this single
    idempotent event before the first Episode is admitted.
    """

    source_run_id: str = Field(min_length=1)
    source_checkpoint_id: str = Field(min_length=1)
    source_checkpoint_manifest_hash: str = Field(min_length=64, max_length=64)
    source_up_to_seq: int = Field(ge=0)
    source_namespace: str = Field(min_length=1)
    target_namespace: str = Field(min_length=1)
    utilities: list[UtilityEstimate] = Field(default_factory=list)
    seed_contract_hash: str | None = Field(default=None, min_length=64, max_length=64)
    recovery_deltas: list[RecoveryCheckpointDeltaPayload] = Field(default_factory=list)


class UtilitiesUpdatedPayload(StrictModel):
    """Full replacement estimates for the touched (memory, learner) keys."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    estimates: list[UtilityEstimate] = Field(default_factory=list)


class BudgetConsumedPayload(StrictModel):
    """One canonical budget consumption record.

    Projection-bearing: folded into the ``budget_events`` table at commit
    time and replay. ``kind``/``unit`` are free-form strings at the storage
    layer; well-known kinds live in ``memrl.engine.budget.BudgetKind``.
    ``operation_key`` is the stable caller-chosen identity of the
    consumption; the engine derives the event ``operation_id`` from it, so
    crash resume dedupes by key and never double-charges. Amounts are finite
    and strictly positive.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str | None = None
    kind: str = Field(min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    unit: str = Field(min_length=1)
    operation_key: str = Field(min_length=1)
    detail: dict[str, Any] = Field(default_factory=dict)


class BudgetEventRecord(StrictModel):
    """One persisted budget consumption row (projection state)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    seq: int = Field(gt=0)
    run_id: str = Field(min_length=1)
    episode_id: str | None = None
    kind: str = Field(min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    unit: str = Field(min_length=1)
    operation_key: str = Field(min_length=1)
    detail: dict[str, Any] = Field(default_factory=dict)


class CheckpointWrittenPayload(StrictModel):
    """Checkpoint export record.

    ``up_to_seq`` is the highest canonical event seq covered by the export,
    i.e. every event committed *before* the ``CHECKPOINT_WRITTEN`` event
    itself (the checkpoint event is never part of its own export).
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    checkpoint_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    up_to_seq: int = Field(ge=0)
    manifest_hash: str = Field(min_length=64, max_length=64)
    export_path: str = Field(min_length=1)
    exported_at: datetime

    @field_validator("exported_at")
    @classmethod
    def _exported_at_aware(cls, value: datetime) -> datetime:
        return utc_aware(value)
