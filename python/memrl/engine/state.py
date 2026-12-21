"""Episode state machine (architecture section 11).

Defines the fixed phase order every episode follows, legal transitions,
terminal-status mapping, and the stable per-phase operation-id convention
used for idempotent crash resume. The engine runner (M3 slice B) drives
these phases; this module is the single source of truth for their order.
"""

from __future__ import annotations

from enum import Enum

from memrl.domain.episode import EpisodeStatus
from memrl.domain.outcome import FailureClass
from memrl.engine.errors import InvalidPhaseTransitionError


class EpisodePhase(str, Enum):  # str-enum mixin for py3.10 compatibility
    """One legal state in the episode lifecycle, in execution order."""

    PREPARE = "prepare"
    OPEN_DECISION_POINT = "open_decision_point"
    RECALL = "recall"
    SELECT = "select"
    INJECT = "inject"
    RUN_AGENT = "run_agent"
    EVALUATE = "evaluate"
    CLASSIFY_OUTCOME = "classify_outcome"
    VALIDATE_LOG_COMPLETENESS = "validate_log_completeness"
    ASSIGN_CREDIT = "assign_credit"
    UPDATE_UTILITY = "update_utility"
    FORM_MEMORY = "form_memory"
    ORGANIZE_MEMORY = "organize_memory"
    COMMIT_EPISODE = "commit_episode"
    CHECKPOINT = "checkpoint"
    COMPLETE = "complete"


#: The fixed episode lifecycle (architecture section 11), terminal last.
PHASE_ORDER: tuple[EpisodePhase, ...] = tuple(EpisodePhase)


def assert_legal_transition(current: EpisodePhase, target: EpisodePhase) -> None:
    """Require ``target`` to be exactly the next phase after ``current``.

    Fail-closed: any skip, repeat or reorder raises
    ``InvalidPhaseTransitionError``.
    """
    expected = next_phase(current)
    if target is not expected:
        raise InvalidPhaseTransitionError(
            f"illegal episode phase transition: {current.value} -> {target.value} "
            f"(expected {expected.value})"
        )


def next_phase(current: EpisodePhase) -> EpisodePhase:
    """Return the phase immediately after ``current`` in ``PHASE_ORDER``."""
    index = PHASE_ORDER.index(current)
    if index + 1 >= len(PHASE_ORDER):
        raise InvalidPhaseTransitionError(f"no phase follows terminal phase {current.value}")
    return PHASE_ORDER[index + 1]


def is_terminal_phase(phase: EpisodePhase) -> bool:
    """Whether ``phase`` is the final lifecycle state."""
    return phase is EpisodePhase.COMPLETE


def terminal_status_for_failure(failure_class: FailureClass) -> EpisodeStatus:
    """Map a classified outcome to the episode's terminal status.

    ``SUCCESS`` closes as ``COMPLETE``; effective, red-line and
    infrastructure failures map to their own terminal statuses and never
    masquerade as each other.
    """
    if failure_class is FailureClass.SUCCESS:
        return EpisodeStatus.COMPLETE
    if failure_class is FailureClass.EFFECTIVE_FAILURE:
        return EpisodeStatus.EFFECTIVE_FAILURE
    if failure_class is FailureClass.RED_LINE_VIOLATION:
        return EpisodeStatus.RED_LINE_VIOLATION
    if failure_class is FailureClass.INFRASTRUCTURE_ERROR:
        return EpisodeStatus.INFRA_ERROR
    raise InvalidPhaseTransitionError(f"unknown failure class: {failure_class!r}")


def episode_operation_id(episode_id: str, phase: EpisodePhase, suffix: str = "") -> str:
    """Stable operation id for one phase of one episode.

    Operation ids are deterministic functions of the logical episode and
    phase only — never of wall-clock or random values — so crash resume
    re-applies them idempotently. ``suffix`` disambiguates repeated
    operations within one phase (e.g. per tool call).
    """
    base = f"episode:{episode_id}:{phase.value}"
    return f"{base}:{suffix}" if suffix else base
