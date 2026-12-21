"""Terminal reward mapping (architecture section 12).

The reward mapper is a deterministic pure function of the classified
``OutcomeObservation``. Stage-1 CANN semantics: success ``+1``, effective
failure ``-1``, and infrastructure errors map to ``None`` — they must never
produce reward, credit, utility or memory mutations by construction.

Two mapper versions coexist:

- ``terminal_reward_v1`` (``TerminalRewardMapper``): binary ``+1``/``-1``.
- ``terminal_reward_v2`` (``ShapedTerminalRewardMapper``): continuous reward
  derived from a verified task-metric score (for CANN Bench the official
  ``operator_score``, spec Eq.4: compile 0.2 + function 0.3 + performance
  0.5), mapped linearly into ``[-1, +1]``. The official score already
  integrates correctness and performance, so the mapper uses it as the
  single data source instead of composing a custom weighted sum. When the
  metric is absent (harness-level failure without a valid report, or a
  legacy evaluator), the mapper degrades to the v1 fallback values.
"""

from __future__ import annotations

import math
from typing import Literal, Protocol

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.outcome import FailureClass, OutcomeObservation
from memrl.engine.errors import EngineError


class RewardMapper(Protocol):
    """Common contract of terminal reward mappers (pure, deterministic)."""

    component_id: str

    def reward(self, outcome: OutcomeObservation) -> float | None:
        """Return the terminal reward; ``None`` means "no learning signal"."""
        ...


class TerminalRewardConfig(StrictModel):
    """Scalar rewards for the reward-bearing terminal classes."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    success_reward: float = 1.0
    effective_failure_reward: float = -1.0
    #: A verified red-line violation is penalized at least as hard as an
    #: effective failure; configurable for future calibration.
    red_line_violation_reward: float = -1.0


class TerminalRewardMapper:
    """Map a classified outcome to a scalar reward (or None for infra)."""

    component_id = "terminal_reward_v1"

    def __init__(self, config: TerminalRewardConfig | None = None) -> None:
        self._config = config if config is not None else TerminalRewardConfig()

    @property
    def config(self) -> TerminalRewardConfig:
        return self._config

    def reward(self, outcome: OutcomeObservation) -> float | None:
        """Return the terminal reward; ``None`` means "no learning signal".

        ``INFRASTRUCTURE_ERROR`` returns ``None`` regardless of task status:
        an environment/NPU/API fault is not evidence about the agent and can
        never flow into credit or utility updates.
        """
        failure_class = outcome.failure_class
        if failure_class is FailureClass.SUCCESS:
            return self._config.success_reward
        if failure_class is FailureClass.EFFECTIVE_FAILURE:
            return self._config.effective_failure_reward
        if failure_class is FailureClass.RED_LINE_VIOLATION:
            return self._config.red_line_violation_reward
        if failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return None
        raise EngineError(f"unknown failure class: {failure_class!r}")


class ShapedTerminalRewardConfig(StrictModel):
    """Continuous reward from a verified score metric (``terminal_reward_v2``).

    ``reward = 2 * clamp(score, 0, score_cap) / score_cap - 1``. For CANN
    Bench the metric is the official per-operator ``operator_score`` (spec
    Eq.4), whose SOL performance axis is intentionally uncapped above the
    hardware bound; the configurable ``score_cap`` clamps that rare excess
    so one episode cannot blow up the reward scale.

    When the metric is missing or non-finite (no valid evaluator report,
    or a legacy evaluator without scores), the mapper falls back to the
    v1-style scalar rewards so behavior degrades gracefully.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    score_metric: str = Field(default="operator_score", min_length=1)
    score_cap: float = Field(default=100.0, gt=0.0)
    fallback_success_reward: float = 1.0
    fallback_failure_reward: float = -1.0


class ShapedTerminalRewardMapper:
    """Map an outcome to a continuous reward in ``[-1, +1]`` from a score metric."""

    component_id = "terminal_reward_v2"

    def __init__(self, config: ShapedTerminalRewardConfig | None = None) -> None:
        self._config = config if config is not None else ShapedTerminalRewardConfig()

    @property
    def config(self) -> ShapedTerminalRewardConfig:
        return self._config

    def reward(self, outcome: OutcomeObservation) -> float | None:
        """Return the shaped terminal reward; ``None`` means "no learning signal".

        ``INFRASTRUCTURE_ERROR`` returns ``None`` regardless of any score:
        infrastructure faults never flow into credit or utility updates.
        """
        failure_class = outcome.failure_class
        if failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return None
        if failure_class is FailureClass.RED_LINE_VIOLATION:
            # No partial credit for a red-line violation: any numeric score
            # the evaluator produced stays diagnostic evidence only.
            return -1.0
        if failure_class not in (FailureClass.SUCCESS, FailureClass.EFFECTIVE_FAILURE):
            raise EngineError(f"unknown failure class: {failure_class!r}")
        score = outcome.task_metrics.get(self._config.score_metric)
        if score is None or not math.isfinite(score):
            return (
                self._config.fallback_success_reward
                if failure_class is FailureClass.SUCCESS
                else self._config.fallback_failure_reward
            )
        capped = min(max(score, 0.0), self._config.score_cap)
        return 2.0 * capped / self._config.score_cap - 1.0
