"""Terminal reward mapping: success +1, effective -1, infra None."""

from __future__ import annotations

import pytest

from conftest import make_outcome
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.errors import EngineError
from memrl.engine.reward import (
    ShapedTerminalRewardConfig,
    ShapedTerminalRewardMapper,
    TerminalRewardConfig,
    TerminalRewardMapper,
)


def test_default_mapping() -> None:
    mapper = TerminalRewardMapper()
    assert mapper.reward(make_outcome(failure_class=FailureClass.SUCCESS)) == 1.0
    assert mapper.reward(make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE)) == -1.0
    assert mapper.reward(make_outcome(failure_class=FailureClass.INFRASTRUCTURE_ERROR)) is None


def test_infra_maps_to_none_regardless_of_task_status() -> None:
    mapper = TerminalRewardMapper()
    outcome = make_outcome(
        failure_class=FailureClass.INFRASTRUCTURE_ERROR, task_status=TaskStatus.PASS
    )
    assert mapper.reward(outcome) is None


def test_task_status_does_not_override_classified_success() -> None:
    mapper = TerminalRewardMapper()
    outcome = make_outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PARTIAL)
    assert mapper.reward(outcome) == 1.0


def test_custom_config_values() -> None:
    mapper = TerminalRewardMapper(
        TerminalRewardConfig(success_reward=2.0, effective_failure_reward=-0.5)
    )
    assert mapper.reward(make_outcome(failure_class=FailureClass.SUCCESS)) == 2.0
    assert mapper.reward(make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE)) == -0.5


def test_red_line_violation_default_penalty() -> None:
    mapper = TerminalRewardMapper()
    assert mapper.reward(make_outcome(failure_class=FailureClass.RED_LINE_VIOLATION)) == -1.0


def test_red_line_violation_penalty_is_configurable() -> None:
    mapper = TerminalRewardMapper(TerminalRewardConfig(red_line_violation_reward=-2.0))
    assert mapper.reward(make_outcome(failure_class=FailureClass.RED_LINE_VIOLATION)) == -2.0


def test_shaped_red_line_violation_has_no_partial_credit() -> None:
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(
        failure_class=FailureClass.RED_LINE_VIOLATION,
        task_metrics={"operator_score": 95.0},
    )
    # A 95-point hacked candidate still earns -1.0: the score is diagnostic.
    assert mapper.reward(outcome) == -1.0


def test_unknown_failure_class_fails_closed() -> None:
    mapper = TerminalRewardMapper()
    outcome = make_outcome()
    object.__setattr__(outcome, "failure_class", "bogus")
    with pytest.raises(EngineError, match="unknown failure class"):
        mapper.reward(outcome)


def test_mapping_is_pure() -> None:
    mapper = TerminalRewardMapper()
    outcome = make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE)
    assert mapper.reward(outcome) == mapper.reward(outcome) == -1.0


# --- terminal_reward_v2: score-shaped mapping --------------------------------
#
# Hand-computed from ``r = 2 * clamp(score, 0, cap) / cap - 1`` with the
# default cap 100. The score semantics are the CANN Bench official Eq.4
# (compile 0.2 + function 0.3 + performance 0.5, verified against the frozen
# evaluator source 2026-08-17): e.g. compile-only pass scores 20.0, and the
# accepted sigmoid run scored 76.71540762491024.


def test_shaped_component_id_is_v2() -> None:
    assert ShapedTerminalRewardMapper().component_id == "terminal_reward_v2"


def test_shaped_official_score_golden() -> None:
    # r = 2 * 76.71540762491024 / 100 - 1 = 0.5343081524982048
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(task_metrics={"operator_score": 76.71540762491024})
    assert mapper.reward(outcome) == pytest.approx(0.5343081524982048)


def test_shaped_compile_only_score_golden() -> None:
    # Compile passed, zero function/performance axes: score 20 -> r = -0.6.
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(
        failure_class=FailureClass.EFFECTIVE_FAILURE,
        task_status=TaskStatus.FAIL,
        task_metrics={"operator_score": 20.0},
    )
    assert mapper.reward(outcome) == pytest.approx(-0.6)


def test_shaped_score_boundaries() -> None:
    mapper = ShapedTerminalRewardMapper()
    assert mapper.reward(make_outcome(task_metrics={"operator_score": 0.0})) == pytest.approx(-1.0)
    assert mapper.reward(make_outcome(task_metrics={"operator_score": 50.0})) == pytest.approx(0.0)
    assert mapper.reward(make_outcome(task_metrics={"operator_score": 100.0})) == pytest.approx(1.0)


def test_shaped_score_above_cap_is_clamped() -> None:
    # The SOL performance axis is uncapped in the evaluator; the reward
    # clamps excess so one episode cannot blow up the reward scale.
    mapper = ShapedTerminalRewardMapper()
    assert mapper.reward(make_outcome(task_metrics={"operator_score": 130.0})) == pytest.approx(1.0)
    # A raised cap re-admits the excess: r = 2 * 130 / 200 - 1 = 0.3.
    raised = ShapedTerminalRewardMapper(ShapedTerminalRewardConfig(score_cap=200.0))
    assert raised.reward(make_outcome(task_metrics={"operator_score": 130.0})) == pytest.approx(0.3)


def test_shaped_partial_pass_rate_is_differentiated() -> None:
    # 19/20 vs 0/20 (compile passed, no performance): scores 48.5 vs 20.0
    # (Eq.4 function axis 0.3 * pass_rate * 100) -> distinct rewards.
    mapper = ShapedTerminalRewardMapper()
    near = make_outcome(
        failure_class=FailureClass.EFFECTIVE_FAILURE,
        task_status=TaskStatus.FAIL,
        task_metrics={"operator_score": 48.5},
    )
    zero = make_outcome(
        failure_class=FailureClass.EFFECTIVE_FAILURE,
        task_status=TaskStatus.FAIL,
        task_metrics={"operator_score": 20.0},
    )
    assert mapper.reward(near) == pytest.approx(-0.03)
    assert mapper.reward(zero) == pytest.approx(-0.6)
    assert mapper.reward(near) > mapper.reward(zero)


def test_shaped_missing_metric_falls_back_to_v1() -> None:
    mapper = ShapedTerminalRewardMapper()
    assert mapper.reward(make_outcome(failure_class=FailureClass.SUCCESS)) == 1.0
    assert mapper.reward(make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE)) == -1.0


def test_shaped_non_finite_metric_falls_back_to_v1() -> None:
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(task_metrics={"operator_score": float("nan")})
    assert mapper.reward(outcome) == 1.0


def test_shaped_custom_metric_key_and_fallbacks() -> None:
    config = ShapedTerminalRewardConfig(
        score_metric="suite_score",
        fallback_success_reward=0.25,
        fallback_failure_reward=-0.25,
    )
    mapper = ShapedTerminalRewardMapper(config)
    assert mapper.reward(make_outcome(task_metrics={"suite_score": 75.0})) == pytest.approx(0.5)
    assert mapper.reward(make_outcome(failure_class=FailureClass.SUCCESS)) == 0.25
    assert mapper.reward(make_outcome(failure_class=FailureClass.EFFECTIVE_FAILURE)) == -0.25


def test_shaped_infra_maps_to_none_even_with_score() -> None:
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(
        failure_class=FailureClass.INFRASTRUCTURE_ERROR,
        task_status=TaskStatus.PASS,
        task_metrics={"operator_score": 100.0},
    )
    assert mapper.reward(outcome) is None


def test_shaped_unknown_failure_class_fails_closed() -> None:
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(task_metrics={"operator_score": 80.0})
    object.__setattr__(outcome, "failure_class", "bogus")
    with pytest.raises(EngineError, match="unknown failure class"):
        mapper.reward(outcome)


def test_shaped_mapping_is_pure() -> None:
    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(task_metrics={"operator_score": 60.0})
    assert mapper.reward(outcome) == mapper.reward(outcome) == pytest.approx(0.2)
