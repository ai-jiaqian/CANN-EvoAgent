"""Run, episode and decision-point domain models.

A Run is one ``arm x replicate`` from initial state to stop condition. An
Episode is one complete attempt on a TaskInstance. A DecisionPoint is a
point within an episode where memory is selected and injected.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, NewType

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.task import InstanceId, SuiteId

#: Unique identifier of a run.
RunId = NewType("RunId", str)
#: Unique identifier of an episode.
EpisodeId = NewType("EpisodeId", str)
#: Unique identifier of a decision point.
DecisionPointId = NewType("DecisionPointId", str)


class EpisodeStatus(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Terminal and in-flight episode states (architecture section 11)."""

    OPEN = "open"
    COMPLETE = "complete"
    INFRA_ERROR = "infra_error"
    EFFECTIVE_FAILURE = "effective_failure"
    #: Closed after a verified anti-cheat red-line violation: credits and
    #: utility updates apply, but no memories are formed from the episode.
    RED_LINE_VIOLATION = "red_line_violation"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INVALID_LOG = "invalid_log"
    INVALID_PLUGIN = "invalid_plugin"
    CANCELLED = "cancelled"


#: Statuses from which no further transition is possible.
TERMINAL_STATUSES: frozenset[EpisodeStatus] = frozenset(
    {
        EpisodeStatus.COMPLETE,
        EpisodeStatus.INFRA_ERROR,
        EpisodeStatus.EFFECTIVE_FAILURE,
        EpisodeStatus.RED_LINE_VIOLATION,
        EpisodeStatus.BUDGET_EXHAUSTED,
        EpisodeStatus.INVALID_LOG,
        EpisodeStatus.INVALID_PLUGIN,
        EpisodeStatus.CANCELLED,
    }
)


def is_legal_episode_close(current: EpisodeStatus, target: EpisodeStatus) -> bool:
    """Episode close transitions: ``OPEN`` -> any terminal status, exactly once.

    Episodes are prepared in ``OPEN`` status and closed exactly once into a
    terminal status (architecture section 11). Closing an already-terminal
    episode, or "closing" into ``OPEN``, is illegal and fail-closed.
    """
    return current is EpisodeStatus.OPEN and target in TERMINAL_STATUSES


class Run(StrictModel):
    """One arm x replicate execution from initial state to stop condition."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    run_id: RunId
    experiment_id: str
    arm_id: str
    replicate_index: int = Field(ge=0)
    config_resolved_hash: str = Field(min_length=64, max_length=64)


class EpisodeSpec(StrictModel):
    """Input describing one episode attempt before it starts."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    run_id: RunId
    suite_id: SuiteId
    instance_id: InstanceId
    epoch_index: int = Field(ge=0)
    episode_index: int = Field(ge=0)
    seed: int = Field(ge=0)


class Episode(StrictModel):
    """Projection row for an episode."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: EpisodeId
    spec: EpisodeSpec
    status: EpisodeStatus
    opened_seq: int = Field(ge=0)
    closed_seq: int | None = None


class DecisionPoint(StrictModel):
    """Projection row for one memory selection/injection point."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    decision_point_id: DecisionPointId
    episode_id: EpisodeId
    kind: str = Field(min_length=1)
    ordinal: int = Field(ge=0)
    opened_seq: int = Field(ge=0)
    closed_seq: int | None = None
