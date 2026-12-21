"""Canonical event and artifact reference models.

SQLite append-only events are the canonical runtime truth (architecture
section 14). Each event carries a caller-supplied ``operation_id`` so crash
resume is idempotent, and a store-assigned monotonically increasing
``seq`` logical sequence number.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, NewType

from pydantic import Field, field_validator

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, utc_aware

#: Unique event identifier.
EventId = NewType("EventId", str)
#: Idempotency key for one logical mutation; unique within a store.
OperationId = NewType("OperationId", str)


class EventType(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Canonical event types (architecture section 14.3)."""

    RUN_STARTED = "run_started"
    CONFIG_RESOLVED = "config_resolved"
    CONFIG_CONTINUED = "config_continued"
    SNAPSHOT_BOUND = "snapshot_bound"
    EPISODE_RETRY_DECIDED = "episode_retry_decided"
    EPISODE_RETRY_POLICY_BOUND = "episode_retry_policy_bound"
    EPISODE_BATCH_VIEW_BOUND = "episode_batch_view_bound"
    EPISODE_PREPARED = "episode_prepared"
    WORKSPACE_RESET = "workspace_reset"
    DECISION_POINT_OPENED = "decision_point_opened"
    MEMORY_QUERY_BUILT = "memory_query_built"
    CANDIDATES_RECALLED = "candidates_recalled"
    MEMORIES_SELECTED = "memories_selected"
    MEMORY_CONTEXT_RENDERED = "memory_context_rendered"
    AGENT_REQUEST_RAW = "agent_request_raw"
    AGENT_RESPONSE_RAW = "agent_response_raw"
    AGENT_PROVIDER_TIMEOUT = "agent_provider_timeout"
    AGENT_PROVIDER_REQUEST_ABANDONED = "agent_provider_request_abandoned"
    AGENT_MESSAGE = "agent_message"
    AGENT_PRETERMINATED = "agent_preterminated"
    AGENT_FINISHED = "agent_finished"
    RUNTIME_COMPACTION_STARTED = "runtime_compaction_started"
    RUNTIME_COMPACTION_COMPLETED = "runtime_compaction_completed"
    RUNTIME_COMPACTION_FAILED = "runtime_compaction_failed"
    RUNTIME_ERROR_RAW = "runtime_error_raw"
    TOOL_CALL = "tool_call"
    TOOL_RESULT_RAW = "tool_result_raw"
    WORKSPACE_CHANGED = "workspace_changed"
    EVALUATION_STARTED = "evaluation_started"
    CASE_RESULT_RAW = "case_result_raw"
    TASK_RAW_ARTIFACT = "task_raw_artifact"
    EVALUATION_COMPLETED = "evaluation_completed"
    OUTCOME_CLASSIFIED = "outcome_classified"
    INFRASTRUCTURE_ERROR_CLASSIFIED = "infrastructure_error_classified"
    MEMORY_REFLECTION_REQUEST_RAW = "memory_reflection_request_raw"
    MEMORY_REFLECTION_RESPONSE_RAW = "memory_reflection_response_raw"
    MEMORY_REFLECTION_MESSAGE = "memory_reflection_message"
    MEMORY_REFLECTION_FINISHED = "memory_reflection_finished"
    MEMORY_REFLECTION_ERROR_RAW = "memory_reflection_error_raw"
    EPISODE_LEARNING_PREPARED = "episode_learning_prepared"
    CREDITS_ASSIGNED = "credits_assigned"
    UTILITIES_UPDATED = "utilities_updated"
    MEMORY_FORMATION_SKIPPED = "memory_formation_skipped"
    MEMORY_DRAFTED = "memory_drafted"
    ORGANIZATION_PLANNED = "organization_planned"
    MEMORY_BANK_SEEDED = "memory_bank_seeded"
    MEMORIES_COMMITTED = "memories_committed"
    LOG_COMPLETENESS_VALIDATED = "log_completeness_validated"
    BUDGET_CONSUMED = "budget_consumed"
    EPISODE_TERMINAL_REASON = "episode_terminal_reason"
    CHECKPOINT_WRITTEN = "checkpoint_written"
    EPISODE_COMPLETED = "episode_completed"


class ArtifactRef(StrictModel):
    """Reference to a content-addressed artifact (architecture 14.2)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    sha256: str = Field(min_length=64, max_length=64)
    size: int = Field(ge=0)
    mime: str = Field(min_length=1)
    compression: Literal["none", "zstd", "gzip"] = "none"
    producer: str = Field(min_length=1)
    artifact_schema: str = Field(min_length=1)


class Event(StrictModel):
    """Canonical event payload, before store assignment of ``seq``.

    ``payload`` is a plain JSON object whose schema is implied by
    ``event_type``; parsed events reference raw artifacts by hash, never
    duplicate large payloads.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    event_id: EventId
    operation_id: OperationId
    event_type: EventType
    run_id: str = Field(min_length=1)
    episode_id: str | None = None
    wall_time: datetime
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("wall_time")
    @classmethod
    def _wall_time_aware(cls, value: datetime) -> datetime:
        return utc_aware(value)


class EventEnvelope(StrictModel):
    """Event as stored: payload plus store-assigned logical sequence."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    seq: int = Field(gt=0)
    event: Event

    @property
    def event_id(self) -> EventId:
        return self.event.event_id

    @property
    def event_type(self) -> EventType:
        return self.event.event_type
