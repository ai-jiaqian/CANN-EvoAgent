"""Learner policies: hand-computed paper Equation 8 golden cases.

Eq. 8 (terminal Monte Carlo): ``Q <- Q + alpha * (reward - Q)``.

Invariants under test (architecture 9.5/11): only actually injected
memories receive credit; infrastructure_error outcomes produce no credit
and no utility update; one episode never updates one memory twice.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import make_context, make_outcome, make_utility
from memrl.contracts.memory import MemoryCredit, MemorySelection
from memrl.domain.memory import MemoryId
from memrl.domain.outcome import FailureClass
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.learner import (
    MonteCarloUtilityConfig,
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    ShapedInjectedCreditPolicy,
    UniformCreditConfig,
    UniformInjectedCreditPolicy,
)


def _selection(*memory_ids: str) -> MemorySelection:
    return MemorySelection(selected=[MemoryId(m) for m in memory_ids])


def _credit(memory_id: str, reward: float, weight: float = 1.0) -> MemoryCredit:
    return MemoryCredit(
        memory_id=MemoryId(memory_id),
        credit_weight=weight,
        reward_component=reward,
        reason="test",
    )


def test_noop_policies_emit_nothing() -> None:
    outcome = make_outcome()
    selection = _selection("mem-1")
    assert NoOpCreditPolicy().assign(selection, [], outcome, make_context()) == []
    assert (
        NoOpUtilityUpdater().update([_credit("mem-1", 1.0)], [make_utility()], make_context()) == []
    )


def test_uniform_credit_only_for_selected_memories() -> None:
    # mem-3 was recalled but NOT injected: it must receive no credit.
    credits = UniformInjectedCreditPolicy().assign(
        _selection("mem-1", "mem-2"), [], make_outcome(), make_context()
    )
    assert [str(c.memory_id) for c in credits] == ["mem-1", "mem-2"]
    for credit in credits:
        assert credit.credit_weight == 1.0
        assert credit.reward_component == 1.0
        assert credit.reason == "injected_uniform"


def test_uniform_credit_effective_failure_maps_negative() -> None:
    outcome = make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE)
    credits = UniformInjectedCreditPolicy().assign(_selection("mem-1"), [], outcome, make_context())
    assert len(credits) == 1
    assert credits[0].reward_component == -1.0


def test_uniform_credit_custom_reward_mapping() -> None:
    policy = UniformInjectedCreditPolicy(
        UniformCreditConfig(success_reward=2.0, failure_reward=-0.5)
    )
    success = policy.assign(_selection("mem-1"), [], make_outcome(), make_context())
    failure = policy.assign(
        _selection("mem-1"),
        [],
        make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE),
        make_context(),
    )
    assert success[0].reward_component == 2.0
    assert failure[0].reward_component == -0.5


def test_infra_outcome_creates_no_credit() -> None:
    outcome = make_outcome(failure_class=FailureClass.INFRASTRUCTURE_ERROR)
    credits = UniformInjectedCreditPolicy().assign(
        _selection("mem-1", "mem-2"), [], outcome, make_context()
    )
    assert credits == []


def test_infra_outcome_creates_no_utility_update() -> None:
    # No credit (infra) -> no commands, even with a populated utility view.
    updater = MonteCarloUtilityUpdater()
    assert updater.update([], [make_utility("mem-1", value=0.7)], make_context()) == []


def test_default_q_init_is_optimistic_and_used_for_first_update() -> None:
    config = MonteCarloUtilityConfig()
    assert DEFAULT_Q_INIT == 0.5
    assert config.initial_value == DEFAULT_Q_INIT
    command = MonteCarloUtilityUpdater(config).update(
        [_credit("mem-new", 1.0)], [], make_context()
    )[0]
    assert command.new_value == pytest.approx(0.55)


def test_monte_carlo_golden_update_equation_8() -> None:
    # Q = 0.5, alpha = 0.1, reward = +1 -> 0.5 + 0.1 * (1 - 0.5) = 0.55
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=0.1))
    commands = updater.update(
        [_credit("mem-1", 1.0)], [make_utility("mem-1", value=0.5, visits=3)], make_context()
    )
    assert len(commands) == 1
    command = commands[0]
    assert str(command.memory_id) == "mem-1"
    assert command.new_value == pytest.approx(0.55)
    assert command.increment_visits == 1
    assert command.learner_id == "monte_carlo"
    assert command.learner_version == "v1"
    assert command.context_key == "global"


def test_monte_carlo_negative_reward_golden() -> None:
    # Q = 0.5, alpha = 0.1, reward = -1 -> 0.5 + 0.1 * (-1 - 0.5) = 0.35
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=0.1))
    commands = updater.update(
        [_credit("mem-1", -1.0)], [make_utility("mem-1", value=0.5)], make_context()
    )
    assert commands[0].new_value == pytest.approx(0.35)


def test_monte_carlo_credit_weight_scales_reward() -> None:
    # Effective reward = weight * component = 0.5; Q = 0, alpha = 1 -> 0.5.
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=1.0))
    commands = updater.update(
        [_credit("mem-1", 1.0, weight=0.5)], [make_utility("mem-1", value=0.0)], make_context()
    )
    assert commands[0].new_value == pytest.approx(0.5)


def test_monte_carlo_alpha_zero_freezes_value() -> None:
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=0.0))
    commands = updater.update(
        [_credit("mem-1", 1.0)], [make_utility("mem-1", value=0.7)], make_context()
    )
    assert commands[0].new_value == pytest.approx(0.7)


def test_monte_carlo_alpha_one_takes_last_reward() -> None:
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=1.0))
    commands = updater.update(
        [_credit("mem-1", -1.0)], [make_utility("mem-1", value=0.7)], make_context()
    )
    assert commands[0].new_value == pytest.approx(-1.0)


def test_monte_carlo_new_memory_uses_declared_initial_value() -> None:
    # No prior estimate: Q0 = initial_value = 0.2, alpha = 0.5, reward = 1
    # -> 0.2 + 0.5 * (1 - 0.2) = 0.6
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=0.5, initial_value=0.2))
    commands = updater.update([_credit("mem-new", 1.0)], [], make_context())
    assert commands[0].new_value == pytest.approx(0.6)


def test_monte_carlo_ignores_other_learner_estimates() -> None:
    # An estimate from a different learner/context must not be read as current Q.
    other = make_utility("mem-1", value=0.9).model_copy(update={"learner_id": "other"})
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=1.0, initial_value=0.0))
    commands = updater.update([_credit("mem-1", 1.0)], [other], make_context())
    assert commands[0].new_value == pytest.approx(1.0)  # from initial_value, not 0.9


def test_monte_carlo_duplicate_credit_in_one_batch_raises() -> None:
    updater = MonteCarloUtilityUpdater()
    with pytest.raises(MemoryPipelineError, match="duplicate credit"):
        updater.update([_credit("mem-1", 1.0), _credit("mem-1", -1.0)], [], make_context())


def test_monte_carlo_config_rejects_out_of_range_alpha() -> None:
    with pytest.raises(ValidationError):
        MonteCarloUtilityConfig(alpha=-0.01)
    with pytest.raises(ValidationError):
        MonteCarloUtilityConfig(alpha=1.01)
    # Boundaries are valid.
    MonteCarloUtilityConfig(alpha=0.0)
    MonteCarloUtilityConfig(alpha=1.0)


# --- shaped_injected_credit_v1: score-shaped credit reward -------------------
#
# The reward component is the terminal_reward_v2 mapping
# ``r = 2 * clamp(score, 0, cap) / cap - 1`` of the verified task score
# (CANN Bench official operator_score, Eq.4); values hand-computed below.


def test_shaped_credit_component_id() -> None:
    assert ShapedInjectedCreditPolicy().component_id == "shaped_injected_credit_v1"


def test_shaped_credit_uses_score_metric() -> None:
    # score 76.71540762491024 -> r = 0.5343081524982048 (see reward tests).
    outcome = make_outcome(task_metrics={"operator_score": 76.71540762491024})
    credits = ShapedInjectedCreditPolicy().assign(
        _selection("mem-1", "mem-2"), [], outcome, make_context()
    )
    assert [str(c.memory_id) for c in credits] == ["mem-1", "mem-2"]
    for credit in credits:
        assert credit.credit_weight == 1.0
        assert credit.reward_component == pytest.approx(0.5343081524982048)
        assert credit.reason == "injected_shaped"


def test_shaped_credit_differentiates_partial_progress() -> None:
    # Compile-pass 19/20 (score 48.5) beats compile-pass 0/20 (score 20.0).
    policy = ShapedInjectedCreditPolicy()
    near = policy.assign(
        _selection("mem-1"),
        [],
        make_outcome(
            failure_class=FailureClass.EFFECTIVE_FAILURE,
            task_metrics={"operator_score": 48.5},
        ),
        make_context(),
    )
    zero = policy.assign(
        _selection("mem-1"),
        [],
        make_outcome(
            failure_class=FailureClass.EFFECTIVE_FAILURE,
            task_metrics={"operator_score": 20.0},
        ),
        make_context(),
    )
    assert near[0].reward_component == pytest.approx(-0.03)
    assert zero[0].reward_component == pytest.approx(-0.6)


def test_shaped_credit_missing_metric_falls_back_to_v1() -> None:
    policy = ShapedInjectedCreditPolicy()
    success = policy.assign(_selection("mem-1"), [], make_outcome(), make_context())
    failure = policy.assign(
        _selection("mem-1"),
        [],
        make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE),
        make_context(),
    )
    assert success[0].reward_component == 1.0
    assert failure[0].reward_component == -1.0


def test_shaped_credit_infra_outcome_creates_no_credit() -> None:
    outcome = make_outcome(
        failure_class=FailureClass.INFRASTRUCTURE_ERROR,
        task_metrics={"operator_score": 90.0},
    )
    credits = ShapedInjectedCreditPolicy().assign(
        _selection("mem-1", "mem-2"), [], outcome, make_context()
    )
    assert credits == []


def test_shaped_credit_feeds_monte_carlo_equation_8() -> None:
    # score 50 -> r = 0; Q = 0.5, alpha = 0.1 -> 0.5 + 0.1 * (0 - 0.5) = 0.45.
    policy = ShapedInjectedCreditPolicy()
    outcome = make_outcome(task_metrics={"operator_score": 50.0})
    credits = policy.assign(_selection("mem-1"), [], outcome, make_context())
    updater = MonteCarloUtilityUpdater(MonteCarloUtilityConfig(alpha=0.1))
    commands = updater.update(credits, [make_utility("mem-1", value=0.5)], make_context())
    assert commands[0].new_value == pytest.approx(0.45)
