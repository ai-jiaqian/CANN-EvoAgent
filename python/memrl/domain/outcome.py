"""Outcome domain models.

The task evaluator produces facts (``OutcomeObservation``); the classifier
assigns ``success`` / ``effective_failure`` / ``infrastructure_error``; the
experiment-level reward mapper turns valid outcomes into scalars. Task truth
and memory-learning reward are kept separate.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, NewType

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel

#: Unique identifier of a recorded outcome (content hash of the observation).
OutcomeRef = NewType("OutcomeRef", str)


class TaskStatus(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Factual outcome status produced by the task evaluator."""

    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"


class FailureClass(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Classified failure category for an episode."""

    SUCCESS = "success"
    EFFECTIVE_FAILURE = "effective_failure"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    #: The agent's submitted work violated a declared anti-cheat red line
    #: (verified enforcement evidence, not a scanner infrastructure fault).
    #: Distinct from effective_failure so red-line episodes stay a separate
    #: validity category in reporting and never silently become zeros.
    RED_LINE_VIOLATION = "red_line_violation"


class CaseResult(StrictModel):
    """Raw per-case verifier result."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    case_id: str = Field(min_length=1)
    status: TaskStatus
    metrics: dict[str, float] = Field(default_factory=dict)
    # Sanitized, evaluator-owned diagnostic facts that are not scalar metrics
    # (for example an error message, dtype or public shape).  Raw evaluator
    # reports remain authoritative; this projection exists so Reflection and
    # Agent-visible Memory do not collapse a failed Case to only ``fail``.
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    raw_artifact_hash: str | None = Field(default=None, min_length=64, max_length=64)


class OutcomeObservation(StrictModel):
    """Factual outcome of an episode, before reward mapping."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    outcome_ref: OutcomeRef
    episode_id: str = Field(min_length=1)
    task_status: TaskStatus
    failure_class: FailureClass
    per_case_results: list[CaseResult] = Field(default_factory=list)
    task_metrics: dict[str, float] = Field(default_factory=dict)
    raw_artifact_hashes: list[str] = Field(default_factory=list)
    failure_evidence: str | None = None
