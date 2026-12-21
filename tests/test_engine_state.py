"""Episode state machine: phase order, transitions, terminal mapping."""

from __future__ import annotations

import pytest

from memrl.domain.episode import TERMINAL_STATUSES, EpisodeStatus
from memrl.domain.outcome import FailureClass
from memrl.engine.errors import InvalidPhaseTransitionError
from memrl.engine.state import (
    PHASE_ORDER,
    EpisodePhase,
    assert_legal_transition,
    episode_operation_id,
    is_terminal_phase,
    next_phase,
    terminal_status_for_failure,
)


def test_phase_order_matches_architecture() -> None:
    assert [phase.value for phase in PHASE_ORDER] == [
        "prepare",
        "open_decision_point",
        "recall",
        "select",
        "inject",
        "run_agent",
        "evaluate",
        "classify_outcome",
        "validate_log_completeness",
        "assign_credit",
        "update_utility",
        "form_memory",
        "organize_memory",
        "commit_episode",
        "checkpoint",
        "complete",
    ]


def test_next_phase_walks_the_whole_order() -> None:
    current = PHASE_ORDER[0]
    for expected in PHASE_ORDER[1:]:
        assert next_phase(current) is expected
        assert_legal_transition(current, expected)
        current = expected
    assert is_terminal_phase(current)


def test_terminal_phase_has_no_successor() -> None:
    with pytest.raises(InvalidPhaseTransitionError):
        next_phase(EpisodePhase.COMPLETE)


def test_skipping_repeating_and_reversing_are_illegal() -> None:
    with pytest.raises(InvalidPhaseTransitionError):
        assert_legal_transition(EpisodePhase.PREPARE, EpisodePhase.RECALL)
    with pytest.raises(InvalidPhaseTransitionError):
        assert_legal_transition(EpisodePhase.PREPARE, EpisodePhase.PREPARE)
    with pytest.raises(InvalidPhaseTransitionError):
        assert_legal_transition(EpisodePhase.RECALL, EpisodePhase.PREPARE)


def test_terminal_status_mapping() -> None:
    assert terminal_status_for_failure(FailureClass.SUCCESS) is EpisodeStatus.COMPLETE
    assert (
        terminal_status_for_failure(FailureClass.EFFECTIVE_FAILURE)
        is EpisodeStatus.EFFECTIVE_FAILURE
    )
    assert (
        terminal_status_for_failure(FailureClass.INFRASTRUCTURE_ERROR) is EpisodeStatus.INFRA_ERROR
    )
    assert (
        terminal_status_for_failure(FailureClass.RED_LINE_VIOLATION)
        is EpisodeStatus.RED_LINE_VIOLATION
    )
    assert EpisodeStatus.RED_LINE_VIOLATION in TERMINAL_STATUSES


def test_episode_operation_id_is_stable_and_phase_scoped() -> None:
    first = episode_operation_id("ep-1", EpisodePhase.RECALL)
    second = episode_operation_id("ep-1", EpisodePhase.RECALL)
    assert first == second == "episode:ep-1:recall"
    assert first != episode_operation_id("ep-1", EpisodePhase.SELECT)
    assert first != episode_operation_id("ep-2", EpisodePhase.RECALL)
    with_suffix = episode_operation_id("ep-1", EpisodePhase.RUN_AGENT, "tool-call:2")
    assert with_suffix == "episode:ep-1:run_agent:tool-call:2"
