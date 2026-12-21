"""Built-in Learners: credit assignment and utility updates (architecture 9.5).

Credit and utility learning are two explicit stages. Invariants enforced
here:

- only memories in the (post-injection) selection receive credit;
- ``infrastructure_error`` outcomes produce no credit and no utility
  update — infrastructure faults never punish or reward memory;
- the Monte Carlo updater implements the paper terminal update
  ``Q <- Q + alpha * (reward - Q)`` (Equation 8) with the initial Q of new
  memories declared in config.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from memrl.contracts.memory import (
    MemoryCredit,
    MemorySelection,
    PipelineContext,
    UtilityCommand,
)
from memrl.contracts.runtime import RuntimeEvent
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.memory import MemoryId, UtilityEstimate
from memrl.domain.outcome import FailureClass, OutcomeObservation
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.errors import MemoryPipelineError

if TYPE_CHECKING:
    from memrl.engine.reward import RewardMapper, ShapedTerminalRewardConfig


class NoOpCreditPolicy:
    """Assign no credit (profiles A and B)."""

    component_id = "noop_credit_v1"

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]:
        return []


class UniformCreditConfig(StrictModel):
    """Reward mapping for valid outcomes; infra errors yield no credit."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    success_reward: float = 1.0
    failure_reward: float = -1.0


class UniformInjectedCreditPolicy:
    """Uniform credit over all actually injected memories (profile C v1).

    The engine must pass the *effective* selection (the memories that
    actually entered the prompt); every selected memory receives
    ``credit_weight = 1.0`` and the mapped episode reward.
    """

    component_id = "uniform_injected_credit_v1"

    def __init__(self, config: UniformCreditConfig | None = None) -> None:
        self._config = config if config is not None else UniformCreditConfig()

    @property
    def config(self) -> UniformCreditConfig:
        return self._config

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]:
        if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return []
        if outcome.failure_class is FailureClass.RED_LINE_VIOLATION:
            # Penalty flows to every injected memory that steered the
            # agent toward the red-line violation; distinct reason so credit
            # provenance separates it from ordinary effective failure.
            reward = self._config.failure_reward
            reason = "injected_red_line_violation"
        elif outcome.failure_class is FailureClass.SUCCESS:
            reward = self._config.success_reward
            reason = "injected_uniform"
        else:
            reward = self._config.failure_reward
            reason = "injected_uniform"
        return [
            MemoryCredit(
                memory_id=memory_id,
                credit_weight=1.0,
                reward_component=reward,
                reason=reason,
            )
            for memory_id in selection.selected
        ]


class ShapedInjectedCreditPolicy:
    """Uniform credit with the score-shaped terminal reward (profile C v2).

    Identical selection semantics to ``UniformInjectedCreditPolicy`` (every
    actually injected memory receives ``credit_weight = 1.0``), but the
    reward component comes from a ``terminal_reward_v2`` mapper — the same
    pure mapping of the verified task score (for CANN Bench the official
    ``operator_score``) — so the episode reward recorded by the engine and
    the reward flowing into credit can never drift apart when both use the
    v2 components. ``infrastructure_error`` outcomes produce no credit.
    """

    component_id = "shaped_injected_credit_v1"

    def __init__(
        self,
        config: ShapedTerminalRewardConfig | None = None,
        reward_mapper: RewardMapper | None = None,
    ) -> None:
        # Lazy import: memrl.engine.runner depends on the memory package, so
        # a module-level import of memrl.engine.reward would be circular.
        from memrl.engine.reward import ShapedTerminalRewardConfig as _Config
        from memrl.engine.reward import ShapedTerminalRewardMapper

        self._config = config if config is not None else _Config()
        self._mapper: RewardMapper = (
            reward_mapper if reward_mapper is not None else ShapedTerminalRewardMapper(self._config)
        )

    @property
    def config(self) -> ShapedTerminalRewardConfig:
        return self._config

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]:
        if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return []
        reward = self._mapper.reward(outcome)
        if reward is None:
            return []
        return [
            MemoryCredit(
                memory_id=memory_id,
                credit_weight=1.0,
                reward_component=reward,
                reason="injected_shaped",
            )
            for memory_id in selection.selected
        ]


class NoOpUtilityUpdater:
    """Emit no utility commands (profiles A and B)."""

    component_id = "noop_utility_v1"

    def update(
        self,
        credits: Sequence[MemoryCredit],
        utility_view: Sequence[UtilityEstimate],
        context: PipelineContext,
    ) -> list[UtilityCommand]:
        return []


class MonteCarloUtilityConfig(StrictModel):
    """Terminal Monte Carlo utility update (paper Equation 8).

    ``initial_value`` is the declared initial Q for memories with no prior
    estimate. ``alpha`` in [0, 1]: 0 freezes Q, 1 makes Q the last reward.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    alpha: float = Field(default=0.1, ge=0.0, le=1.0)
    learner_id: str = Field(default="monte_carlo", min_length=1)
    learner_version: str = Field(default="v1", min_length=1)
    context_key: str = Field(default="global", min_length=1)
    initial_value: float = DEFAULT_Q_INIT


class MonteCarloUtilityUpdater:
    """Terminal Monte Carlo update: ``Q <- Q + alpha * (reward - Q)``.

    The effective reward of a credit is ``credit_weight * reward_component``.
    Empty credit lists (including infra-error episodes) produce no commands.
    Duplicate credits for the same memory in one batch raise (fail-closed):
    one episode must not update one memory twice.
    """

    component_id = "monte_carlo_utility_v1"

    def __init__(self, config: MonteCarloUtilityConfig | None = None) -> None:
        self._config = config if config is not None else MonteCarloUtilityConfig()

    @property
    def config(self) -> MonteCarloUtilityConfig:
        return self._config

    def _current(
        self, utility_view: Sequence[UtilityEstimate], memory_id: str
    ) -> UtilityEstimate | None:
        cfg = self._config
        for estimate in utility_view:
            if (
                estimate.memory_id == memory_id
                and estimate.learner_id == cfg.learner_id
                and estimate.learner_version == cfg.learner_version
                and estimate.context_key == cfg.context_key
            ):
                return estimate
        return None

    def update(
        self,
        credits: Sequence[MemoryCredit],
        utility_view: Sequence[UtilityEstimate],
        context: PipelineContext,
    ) -> list[UtilityCommand]:
        cfg = self._config
        seen: set[str] = set()
        commands: list[UtilityCommand] = []
        for credit in credits:
            memory_id = str(credit.memory_id)
            if memory_id in seen:
                raise MemoryPipelineError(f"duplicate credit for memory {memory_id} in one batch")
            seen.add(memory_id)
            current = self._current(utility_view, memory_id)
            old_value = current.value if current is not None else cfg.initial_value
            reward = credit.credit_weight * credit.reward_component
            new_value = old_value + cfg.alpha * (reward - old_value)
            commands.append(
                UtilityCommand(
                    memory_id=MemoryId(memory_id),
                    learner_id=cfg.learner_id,
                    learner_version=cfg.learner_version,
                    context_key=cfg.context_key,
                    new_value=new_value,
                    increment_visits=1,
                )
            )
        return commands
