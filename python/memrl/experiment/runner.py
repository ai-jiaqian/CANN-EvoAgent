"""Deterministic multi-Run experiment orchestration.

The ExperimentRunner consumes a resolved interleaved schedule and owns the
physical isolation boundary: one SQLite/CAS/checkpoint namespace per
``arm x replicate`` Run.  It binds the full resolved arm config and immutable
Task snapshot before the first Episode, then creates a fresh environment and
runtime for every scheduled Episode and delegates the lifecycle to
:class:`memrl.engine.runner.EpisodeRunner`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import Field, ValidationError

from memrl.contracts.memory import Former, InjectionBudget, MemoryView, ReflectiveFormer
from memrl.contracts.runtime import AgentRuntime, Budget, SessionPolicy
from memrl.contracts.task import MetricSet, TaskSuitePlugin
from memrl.domain.base import JsonValue, StrictModel, canonical_json, new_id
from memrl.domain.episode import TERMINAL_STATUSES, EpisodeSpec, EpisodeStatus, Run, RunId
from memrl.domain.events import Event, EventId, EventType, OperationId
from memrl.domain.memory import MemoryStatus
from memrl.domain.outcome import TaskStatus
from memrl.domain.task import InstanceId, TaskInstance, TaskSnapshot
from memrl.engine.errors import EpisodePaused
from memrl.engine.reward import RewardMapper, ShapedTerminalRewardConfig, TerminalRewardMapper
from memrl.engine.runner import (
    EpisodeDeps,
    EpisodeResult,
    EpisodeRunner,
    PreparedEpisode,
    build_memory_view,
)
from memrl.experiment.concurrency import (
    RunConcurrencyConfig,
    RunResourceLease,
    RunResourcePool,
    RunResourceRequest,
    RunResourceRequirementsFactory,
    RuntimeReplicaLease,
    RuntimeReplicaPool,
)
from memrl.experiment.config import ResolvedArm, ResolvedExperiment
from memrl.experiment.errors import ExperimentError
from memrl.experiment.memory_seed import (
    CheckpointMemorySeed,
    MemorySeedResult,
    apply_checkpoint_memory_seed,
)
from memrl.experiment.retry import (
    BLOCKING_STATUSES,
    RESOLVED_STATUSES,
    EpisodeRetryPolicy,
    LogicalTaskResult,
    RetryTracker,
)
from memrl.experiment.scheduler import ScheduledEpisode, build_schedule, stable_id
from memrl.memory.bfcl_former import BFCLEvidenceFormer
from memrl.memory.cann_direct_former import CANNDirectFormer
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.formers import CANNEvidenceCapsuleFormer, EpisodeCapsuleFormer
from memrl.memory.index import ExactIndexConfig
from memrl.memory.injector import (
    FixedTemplateInjector,
    FixedTemplateInjectorConfig,
    NullInjector,
)
from memrl.memory.learner import (
    MonteCarloUtilityConfig,
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    ShapedInjectedCreditPolicy,
    UniformCreditConfig,
    UniformInjectedCreditPolicy,
)
from memrl.memory.profiles import (
    PROFILE_A_ID,
    PROFILE_B_ID,
    PROFILE_C_ID,
    PROFILE_GROUP_B_ID,
    PROFILE_GROUP_C_ID,
    MemoryProfile,
    group_aware_memrl_value_profile,
    group_aware_similarity_memory_profile,
    memrl_value_profile,
    no_memory_profile,
    similarity_memory_profile,
)
from memrl.memory.recall import (
    GroupAwareRecallConfig,
    GroupAwareSimilarityRecallPolicy,
    NullRecallPolicy,
    SimilarityRecallConfig,
    SimilarityRecallPolicy,
)
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionConfig,
    GroupAwareMemRLValueSelectionPolicy,
    MemRLValueSelectionConfig,
    MemRLValueSelectionPolicy,
    NullSelectionPolicy,
    SimilarityTopKSelectionConfig,
    SimilarityTopKSelectionPolicy,
)
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import export_checkpoint, verify_export_checksums
from memrl.storage.projection import InMemoryProjection, apply_envelope
from memrl.storage.replay import validate_store
from memrl.storage.sqlite_store import SQLiteEventStore, SQLiteWriterLock

ProfileFactory = Callable[
    [ResolvedArm, SQLiteEventStore, FilesystemArtifactStore, QueryEmbedder, ExactIndexConfig],
    MemoryProfile,
]
RuntimeFactory = Callable[[ScheduledEpisode, TaskInstance], AgentRuntime]
ReflectionRuntimeFactory = Callable[[ScheduledEpisode, TaskInstance], AgentRuntime]
EmbedderFactory = Callable[[Run], QueryEmbedder]
AfterEpisodeHook = Callable[[ScheduledEpisode, EpisodeResult], None]
CheckpointPolicy = Literal["episode", "epoch"]
MemorySeedFactory = Callable[[ResolvedArm, Run], CheckpointMemorySeed | None]


class RunContinuation(StrictModel):
    """Verified code-upgrade overlay for an existing immutable Run identity.

    The canonical ``RUN_STARTED`` and initial ``CONFIG_RESOLVED`` records stay
    unchanged.  This attestation authorizes one additional resolved config for
    execution while keeping the original Run projection as the replay anchor.
    """

    schema_version: Literal[1] = 1
    continuation_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    reason: str = Field(min_length=1)
    parent_evidence_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_workspace_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_provenance_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    allowed_provenance_changes: list[str]
    previous_values: dict[str, JsonValue]
    current_values: dict[str, JsonValue]
    parent_provenance_path: str = Field(min_length=1)
    effective_provenance_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    effective_provenance: dict[str, JsonValue]


class RunExecutionSummary(StrictModel):
    """Durable paths and terminal results for one arm x replicate Run."""

    schema_version: Literal[1, 2] = 1
    run_id: str
    arm_id: str
    replicate_index: int
    store_path: str
    artifact_path: str
    checkpoint_path: str
    runtime_replica_id: str | None = None
    resource_requirements: list[RunResourceRequest] = Field(default_factory=list)
    memory_seed: dict[str, JsonValue] | None = None
    episode_results: list[EpisodeResult]
    aggregate_metrics: MetricSet
    logical_task_results: list[LogicalTaskResult] = Field(default_factory=list)
    stopped_after_perfect_epoch: int | None = None


class ExperimentResult(StrictModel):
    """Result of one complete (or fully resumed) experiment schedule."""

    schema_version: Literal[1, 2] = 1
    experiment_id: str
    scheduled_episode_ids: list[str]
    runs: list[RunExecutionSummary]


@dataclass(frozen=True)
class ExperimentDeps:
    """Factories and stable infrastructure used by ExperimentRunner."""

    root: Path
    embedder_factory: EmbedderFactory
    profile_factory: ProfileFactory
    runtime_factory: RuntimeFactory
    reflection_runtime_factory: ReflectionRuntimeFactory | None = None
    concurrency: RunConcurrencyConfig = field(default_factory=RunConcurrencyConfig)
    runtime_replica_pool: RuntimeReplicaPool | None = None
    run_resource_pool: RunResourcePool | None = None
    run_resource_requirements: RunResourceRequirementsFactory | None = None
    reward_mapper: RewardMapper = field(default_factory=TerminalRewardMapper)
    wall_time: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    monotonic: Callable[[], float] | None = None
    index_version: str = "exact_v1"
    checkpoint_policy: CheckpointPolicy = "episode"
    memory_seed_factory: MemorySeedFactory | None = None
    run_continuation: RunContinuation | None = None
    episode_retry: EpisodeRetryPolicy | None = None
    should_pause: Callable[[], bool] = lambda: False
    retry_sleep: Callable[[float], None] = time.sleep
    stop_after_perfect_epoch: bool = False


@dataclass
class _RunContext:
    arm: ResolvedArm
    run: Run
    store_path: Path
    artifact_path: Path
    checkpoint_path: Path
    store: SQLiteEventStore
    writer_lock: SQLiteWriterLock
    artifacts: FilesystemArtifactStore
    embedder: QueryEmbedder
    index_config: ExactIndexConfig
    profile: MemoryProfile
    results: list[EpisodeResult]
    runtime_replica_id: str | None = None
    resource_requirements: tuple[RunResourceRequest, ...] = ()
    memory_seed: CheckpointMemorySeed | None = None
    memory_seed_result: MemorySeedResult | None = None

    def close(self) -> None:
        self.store.close()


#: Recall config keys that bind a utility learner. For arm B the binding is
#: a MemRL-value-only factor; for arm C it is derived from ``memory.utility``.
#: Neither arm may set these leaves directly (they would be silently ignored).
_RECALL_BINDING_KEYS: tuple[str, ...] = (
    "utility_learner_id",
    "utility_learner_version",
    "utility_context_key",
)

#: Null/no-op component ids that arm A leaves may explicitly declare.
_ARM_A_NULL_COMPONENTS: tuple[tuple[str, str], ...] = (
    ("recall", NullRecallPolicy.component_id),
    ("selection", NullSelectionPolicy.component_id),
    ("injector", NullInjector.component_id),
    ("credit", NoOpCreditPolicy.component_id),
    ("utility", NoOpUtilityUpdater.component_id),
)

_ConfigT = TypeVar("_ConfigT", bound=StrictModel)


def abc_profile_factory(
    arm: ResolvedArm,
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    embedder: QueryEmbedder,
    index_config: ExactIndexConfig,
) -> MemoryProfile:
    """Build the declared A/B/C profile from the resolved ``memory`` config.

    Arm names are intentionally irrelevant: the resolved, gate-audited config
    chooses the profile. Every optional mapping leaf under ``memory``
    (``recall``/``selection``/``injector``/``credit``/``utility``/``former``)
    is bound at construction time through the matching Pydantic config class:
    non-mapping leaves, unknown or mismatched ``component_id`` values, unknown
    parameters, and cross-arm factors (value-learning settings on A/B, no-op
    learning on C) all fail closed before any Episode opens.
    """
    memory = _mapping(arm.resolved_config.get("memory"), "memory")
    profile_id = memory.get("profile_id")
    former = _resolve_former(arm, memory)
    if profile_id == PROFILE_A_ID:
        _reject_arm_a_leaves(arm, memory)
        return no_memory_profile(former=former)
    if profile_id == PROFILE_B_ID:
        _require_noop_leaf(arm, memory, "credit", NoOpCreditPolicy.component_id)
        _require_noop_leaf(arm, memory, "utility", NoOpUtilityUpdater.component_id)
        return similarity_memory_profile(
            embedder=embedder,
            vector_source=store,
            index_config=index_config,
            text_source=artifacts,
            recall=_resolve_similarity_recall(arm, memory, value_profile=False),
            selection=_resolve_similarity_selection(arm, memory),
            injector=_resolve_injector(arm, memory),
            former=former,
        )
    if profile_id == PROFILE_C_ID:
        value = _resolve_value_selection(arm, memory)
        utility = _resolve_monte_carlo_utility(arm, memory)
        _check_q_init_binding(arm, value, utility)
        return memrl_value_profile(
            embedder=embedder,
            vector_source=store,
            index_config=index_config,
            text_source=artifacts,
            recall=_resolve_similarity_recall(arm, memory, value_profile=True),
            value=value,
            injector=_resolve_injector(arm, memory),
            credit=_resolve_credit(arm, memory),
            utility=utility,
            former=former,
        )
    if profile_id == PROFILE_GROUP_B_ID:
        _require_noop_leaf(arm, memory, "credit", NoOpCreditPolicy.component_id)
        _require_noop_leaf(arm, memory, "utility", NoOpUtilityUpdater.component_id)
        return group_aware_similarity_memory_profile(
            embedder=embedder,
            vector_source=store,
            index_config=index_config,
            text_source=artifacts,
            recall=_resolve_group_recall(arm, memory, value_profile=False),
            selection=_resolve_similarity_selection(arm, memory),
            injector=_resolve_injector(arm, memory),
            former=former,
        )
    if profile_id == PROFILE_GROUP_C_ID:
        group_value = _resolve_group_value_selection(arm, memory)
        utility = _resolve_monte_carlo_utility(arm, memory)
        _check_q_init_binding(arm, group_value, utility)
        return group_aware_memrl_value_profile(
            embedder=embedder,
            vector_source=store,
            index_config=index_config,
            text_source=artifacts,
            recall=_resolve_group_recall(arm, memory, value_profile=True),
            value=group_value,
            injector=_resolve_injector(arm, memory),
            credit=_resolve_credit(arm, memory),
            utility=utility,
            former=former,
        )
    raise ExperimentError(f"unsupported memory.profile_id for arm {arm.arm_id!r}: {profile_id!r}")


def _leaf(
    arm: ResolvedArm, memory: Mapping[str, JsonValue], name: str
) -> Mapping[str, JsonValue] | None:
    """Return the optional ``memory.<name>`` mapping leaf (None = absent/null)."""
    value = memory.get(name)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ExperimentError(
            f"memory.{name} for arm {arm.arm_id!r} must be an object mapping or null"
        )
    return value


def _component_params(
    arm: ResolvedArm,
    leaf_name: str,
    leaf: Mapping[str, JsonValue],
    allowed_ids: tuple[str, ...],
) -> dict[str, JsonValue]:
    """Validate the optional ``component_id`` and return the remaining params."""
    params = dict(leaf)
    component_id = params.pop("component_id", None)
    if component_id is not None and component_id not in allowed_ids:
        raise ExperimentError(
            f"memory.{leaf_name}.component_id for arm {arm.arm_id!r} must be one of "
            f"{sorted(allowed_ids)}, got {component_id!r}"
        )
    return params


def _parse_config(
    arm: ResolvedArm,
    leaf_name: str,
    params: Mapping[str, JsonValue],
    config_type: type[_ConfigT],
) -> _ConfigT:
    """Parse leaf params through the strict Pydantic config class (fail-closed)."""
    try:
        return config_type.model_validate(dict(params))
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise ExperimentError(
            f"invalid memory.{leaf_name} config for arm {arm.arm_id!r}: {details}"
        ) from exc


def _resolve_similarity_recall(
    arm: ResolvedArm, memory: Mapping[str, JsonValue], *, value_profile: bool
) -> SimilarityRecallConfig | None:
    """Bind ``memory.recall`` to a SimilarityRecallConfig (arms B and C).

    B and C share the same similarity recall semantics: equal resolved leaves
    produce equal configs. The utility learner binding is never configurable
    here — it is a MemRL-value-only factor that arm C derives from
    ``memory.utility`` so recall and learning can never drift apart.
    """
    leaf = _leaf(arm, memory, "recall")
    if leaf is None:
        return None
    params = _component_params(arm, "recall", leaf, (SimilarityRecallPolicy.component_id,))
    bound = [key for key in _RECALL_BINDING_KEYS if key in params]
    if bound:
        reason = (
            "the binding is derived from memory.utility for the MemRL value profile"
            if value_profile
            else "utility learner binding is a MemRL-value-only factor"
        )
        raise ExperimentError(
            f"memory.recall for arm {arm.arm_id!r} must not set {bound}: {reason}"
        )
    return _parse_config(arm, "recall", params, SimilarityRecallConfig)


def _resolve_similarity_selection(
    arm: ResolvedArm, memory: Mapping[str, JsonValue]
) -> SimilarityTopKSelectionConfig | None:
    """Bind ``memory.selection`` to a SimilarityTopKSelectionConfig (arm B)."""
    leaf = _leaf(arm, memory, "selection")
    if leaf is None:
        return None
    params = _component_params(
        arm, "selection", leaf, (SimilarityTopKSelectionPolicy.component_id,)
    )
    return _parse_config(arm, "selection", params, SimilarityTopKSelectionConfig)


def _resolve_group_recall(
    arm: ResolvedArm, memory: Mapping[str, JsonValue], *, value_profile: bool
) -> GroupAwareRecallConfig | None:
    """Bind versioned group-aware recall without changing v1 leaves."""
    leaf = _leaf(arm, memory, "recall")
    if leaf is None:
        return None
    params = _component_params(
        arm, "recall", leaf, (GroupAwareSimilarityRecallPolicy.component_id,)
    )
    bound = [key for key in _RECALL_BINDING_KEYS if key in params]
    if bound:
        reason = (
            "the binding is derived from memory.utility for the group-aware value profile"
            if value_profile
            else "utility learner binding is a MemRL-value-only factor"
        )
        raise ExperimentError(
            f"memory.recall for arm {arm.arm_id!r} must not set {bound}: {reason}"
        )
    return _parse_config(arm, "recall", params, GroupAwareRecallConfig)


def _resolve_value_selection(
    arm: ResolvedArm, memory: Mapping[str, JsonValue]
) -> MemRLValueSelectionConfig | None:
    """Bind ``memory.selection`` to a MemRLValueSelectionConfig (arm C)."""
    leaf = _leaf(arm, memory, "selection")
    if leaf is None:
        return None
    params = _component_params(arm, "selection", leaf, (MemRLValueSelectionPolicy.component_id,))
    return _parse_config(arm, "selection", params, MemRLValueSelectionConfig)


def _resolve_group_value_selection(
    arm: ResolvedArm, memory: Mapping[str, JsonValue]
) -> GroupAwareMemRLValueSelectionConfig | None:
    """Bind the versioned group-aware value-selection leaf."""
    leaf = _leaf(arm, memory, "selection")
    if leaf is None:
        return None
    params = _component_params(
        arm, "selection", leaf, (GroupAwareMemRLValueSelectionPolicy.component_id,)
    )
    return _parse_config(arm, "selection", params, GroupAwareMemRLValueSelectionConfig)


def _resolve_injector(
    arm: ResolvedArm, memory: Mapping[str, JsonValue]
) -> FixedTemplateInjectorConfig | None:
    """Bind ``memory.injector`` to a FixedTemplateInjectorConfig (arms B and C)."""
    leaf = _leaf(arm, memory, "injector")
    if leaf is None:
        return None
    params = _component_params(arm, "injector", leaf, (FixedTemplateInjector.component_id,))
    return _parse_config(arm, "injector", params, FixedTemplateInjectorConfig)


def _resolve_credit(
    arm: ResolvedArm, memory: Mapping[str, JsonValue]
) -> UniformCreditConfig | ShapedTerminalRewardConfig | None:
    """Bind ``memory.credit`` to a credit config (arm C).

    Two credit components are bindable: the binary
    ``uniform_injected_credit_v1`` (``UniformCreditConfig``) and the
    score-shaped ``shaped_injected_credit_v1``
    (``ShapedTerminalRewardConfig``, the same mapping the
    ``terminal_reward_v2`` mapper applies). A leaf without an explicit
    ``component_id`` binds the binary uniform default (backward
    compatible).
    """
    leaf = _leaf(arm, memory, "credit")
    if leaf is None:
        return None
    params = _component_params(
        arm,
        "credit",
        leaf,
        (UniformInjectedCreditPolicy.component_id, ShapedInjectedCreditPolicy.component_id),
    )
    component_id = leaf.get("component_id")
    if component_id == ShapedInjectedCreditPolicy.component_id:
        return _parse_config(arm, "credit", params, ShapedTerminalRewardConfig)
    return _parse_config(arm, "credit", params, UniformCreditConfig)


def _resolve_monte_carlo_utility(
    arm: ResolvedArm, memory: Mapping[str, JsonValue]
) -> MonteCarloUtilityConfig | None:
    """Bind ``memory.utility`` to a MonteCarloUtilityConfig (arm C)."""
    leaf = _leaf(arm, memory, "utility")
    if leaf is None:
        return None
    params = _component_params(arm, "utility", leaf, (MonteCarloUtilityUpdater.component_id,))
    return _parse_config(arm, "utility", params, MonteCarloUtilityConfig)


def _require_noop_leaf(
    arm: ResolvedArm, memory: Mapping[str, JsonValue], name: str, component_id: str
) -> None:
    """Allow ``memory.<name>`` only as null or the bare no-op component (arm B)."""
    leaf = _leaf(arm, memory, name)
    if leaf is None:
        return
    params = _component_params(arm, name, leaf, (component_id,))
    if params:
        raise ExperimentError(
            f"memory.{name} for arm {arm.arm_id!r} must not declare parameters for the "
            f"no-op component {component_id!r}: {sorted(params)}"
        )


def _reject_arm_a_leaves(arm: ResolvedArm, memory: Mapping[str, JsonValue]) -> None:
    """Reject activation-like memory leaves for arm A (``no_memory_v1``).

    Only ``profile_id`` and ``former`` may be present; recall/selection/
    injector/credit/utility must be absent, explicit null, or a bare mapping
    declaring the matching null/no-op component id with no parameters.
    """
    for name, null_id in _ARM_A_NULL_COMPONENTS:
        leaf = _leaf(arm, memory, name)
        if leaf is None:
            continue
        params = dict(leaf)
        component_id = params.pop("component_id", None)
        if component_id != null_id or params:
            raise ExperimentError(
                f"memory.{name} for arm {arm.arm_id!r} is not configurable for profile "
                f"{PROFILE_A_ID!r}: declare null or {{'component_id': {null_id!r}}} only"
            )


def _check_q_init_binding(
    arm: ResolvedArm,
    value: MemRLValueSelectionConfig | GroupAwareMemRLValueSelectionConfig | None,
    utility: MonteCarloUtilityConfig | None,
) -> None:
    """Enforce ``selection.default_utility == utility.initial_value`` for arm C.

    Both default to ``DEFAULT_Q_INIT``; a non-default initial Q is allowed
    only when both leaves explicitly declare the same value.
    """
    selection_q = value.default_utility if value is not None else DEFAULT_Q_INIT
    utility_q = utility.initial_value if utility is not None else DEFAULT_Q_INIT
    if selection_q != utility_q:
        raise ExperimentError(
            f"memory.selection.default_utility ({selection_q}) must equal "
            f"memory.utility.initial_value ({utility_q}) for arm {arm.arm_id!r}"
        )


def _resolve_former(arm: ResolvedArm, memory: Mapping[str, JsonValue]) -> Former | None:
    """Resolve the optional ``memory.former.component_id`` leaf (fail-closed).

    Absent means the profile default (``EpisodeCapsuleFormer``); every arm
    in one experiment resolves the same declared Former so A/B/C differ
    only in the declared experimental factors.
    """
    former_config = _leaf(arm, memory, "former")
    if former_config is None:
        return None
    extra = sorted(key for key in former_config if key not in {"component_id", "reflection"})
    if extra:
        raise ExperimentError(
            f"memory.former for arm {arm.arm_id!r} declares unsupported parameters: {extra}"
        )
    component_id = former_config.get("component_id")
    if component_id == EpisodeCapsuleFormer.component_id:
        if "reflection" in former_config:
            raise ExperimentError(f"memory.former.reflection is unsupported for {component_id!r}")
        return EpisodeCapsuleFormer()
    if component_id == CANNEvidenceCapsuleFormer.component_id:
        reflection = former_config.get("reflection")
        expected_reflection: dict[str, JsonValue] = {
            "mode": "llm",
            "model_source": CANNEvidenceCapsuleFormer.reflection_model_source,
            "prompt_id": CANNEvidenceCapsuleFormer.reflection_prompt_id,
        }
        if reflection is not None and reflection != expected_reflection:
            raise ExperimentError(
                "memory.former.reflection for arm "
                f"{arm.arm_id!r} must equal {expected_reflection!r}"
            )
        return CANNEvidenceCapsuleFormer()
    if component_id == BFCLEvidenceFormer.component_id:
        reflection = former_config.get("reflection")
        expected_reflection = {
            "mode": "llm",
            "model_source": BFCLEvidenceFormer.reflection_model_source,
            "prompt_id": BFCLEvidenceFormer.reflection_prompt_id,
            "thinking_enabled": False,
        }
        if reflection is not None and reflection != expected_reflection:
            raise ExperimentError(
                "memory.former.reflection for arm "
                f"{arm.arm_id!r} must equal {expected_reflection!r}"
            )
        return BFCLEvidenceFormer()
    if component_id == CANNDirectFormer.component_id:
        reflection = former_config.get("reflection")
        expected_direct_reflection: dict[str, JsonValue] = {
            "mode": "llm",
            "model_source": CANNDirectFormer.reflection_model_source,
            "prompt_id": CANNDirectFormer.reflection_prompt_id,
        }
        if reflection is not None and reflection != expected_direct_reflection:
            raise ExperimentError(
                "memory.former.reflection for arm "
                f"{arm.arm_id!r} must equal {expected_direct_reflection!r}"
            )
        return CANNDirectFormer()
    raise ExperimentError(
        f"unsupported memory.former.component_id for arm {arm.arm_id!r}: {component_id!r}"
    )


class ExperimentRunner:
    """Run or resume a resolved experiment in deterministic schedule order."""

    component_id = "experiment_runner_v1"

    def __init__(
        self,
        deps: ExperimentDeps,
        *,
        resolved: ResolvedExperiment,
        suite: TaskSuitePlugin,
        snapshot_config: JsonValue = None,
    ) -> None:
        self._deps = deps
        if deps.checkpoint_policy not in ("episode", "epoch"):
            raise ExperimentError(f"unsupported checkpoint policy: {deps.checkpoint_policy!r}")
        self._resolved = resolved
        self._suite = suite
        self._snapshot = suite.snapshot(snapshot_config)
        self._schedule = build_schedule(resolved)
        self._stopped_epochs: dict[str, int] = {}
        if deps.stop_after_perfect_epoch and (
            deps.episode_retry is None
            or deps.concurrency.episode_batch_size <= 1
            or deps.concurrency.max_active_runs != 1
            or deps.checkpoint_policy != "epoch"
        ):
            raise ExperimentError(
                "perfect-Epoch stop requires retry-enabled batched runs with epoch checkpoints"
            )
        self._epoch_episode_ids: dict[tuple[str, int, int], tuple[str, ...]] = {}
        mutable_epoch_ids: dict[tuple[str, int, int], list[str]] = {}
        for scheduled in self._schedule:
            mutable_epoch_ids.setdefault(
                (scheduled.arm_id, scheduled.replicate_index, scheduled.epoch_index), []
            ).append(scheduled.episode_id)
        self._epoch_episode_ids = {
            key: tuple(episode_ids) for key, episode_ids in mutable_epoch_ids.items()
        }
        self._retry_trackers: dict[str, RetryTracker] = {}
        self._attempt_schedule: dict[str, ScheduledEpisode] = {
            s.episode_id: s for s in self._schedule
        }
        self._instances = self._bind_instances()
        self._validate_snapshot_binding()
        if (
            self._deps.run_resource_requirements is not None
            and self._deps.run_resource_pool is None
        ):
            raise ExperimentError(
                "run_resource_requirements requires ExperimentDeps.run_resource_pool"
            )

    @property
    def snapshot(self) -> TaskSnapshot:
        return self._snapshot

    @property
    def schedule(self) -> list[ScheduledEpisode]:
        return [s for s in self._schedule if self._within_stop_boundary(s)]

    def _within_stop_boundary(self, scheduled: ScheduledEpisode) -> bool:
        stop = self._stopped_epochs.get(scheduled.run_id)
        return stop is None or scheduled.epoch_index <= stop

    def run(self, *, after_episode: AfterEpisodeHook | None = None) -> ExperimentResult:
        """Consume the full schedule; terminal Episodes are resume-safe no-ops.

        The default path preserves the historical global serial schedule.
        Shared-Bank Episode concurrency is explicitly synchronous or rolling;
        independent ``arm x replicate`` Runs may also execute concurrently.
        """
        if self._deps.episode_retry is not None:
            if self._deps.concurrency.episode_batch_size == 1 and (
                self._deps.concurrency.max_active_runs > 1
                or self._deps.runtime_replica_pool is not None
            ):
                return self._run_concurrent(after_episode=after_episode)
            return self._run_with_retry(after_episode=after_episode)
        if self._deps.concurrency.episode_batch_size > 1:
            if self._deps.concurrency.episode_scheduling == "rolling":
                return self._run_rolling(after_episode=after_episode)
            return self._run_batched(after_episode=after_episode)
        if self._deps.concurrency.max_active_runs == 1 and self._deps.runtime_replica_pool is None:
            return self._run_serial(after_episode=after_episode)
        return self._run_concurrent(after_episode=after_episode)

    @property
    def attempt_schedule(self) -> list[ScheduledEpisode]:
        """Original schedule plus durable retry children; root schedule stays fixed."""
        return [s for s in self._attempt_schedule.values() if self._within_stop_boundary(s)]

    def _check_perfect_epoch(self, context: _RunContext, roots: list[ScheduledEpisode]) -> None:
        if not self._deps.stop_after_perfect_epoch:
            return
        tracker = self._retry_trackers[str(context.run.run_id)]
        results = {result.episode_id: result for result in context.results}
        for root in roots:
            result = results.get(tracker.latest(root).episode_id)
            if result is None or result.status is not EpisodeStatus.COMPLETE:
                return
            outcome = result.outcome
            if outcome is None or outcome.task_status is not TaskStatus.PASS:
                return
            if not outcome.per_case_results or any(
                case.status is not TaskStatus.PASS for case in outcome.per_case_results
            ):
                return
        epoch = roots[0].epoch_index
        expected = self._epoch_episode_ids[(context.run.arm_id, context.run.replicate_index, epoch)]
        if set(expected) == {root.episode_id for root in roots}:
            self._stopped_epochs[str(context.run.run_id)] = epoch

    def _run_with_retry(self, *, after_episode: AfterEpisodeHook | None) -> ExperimentResult:
        policy = self._deps.episode_retry
        assert policy is not None
        if self._deps.concurrency.max_active_runs != 1:
            raise ExperimentError("infra retry currently requires max_active_runs=1")
        contexts = self._open_contexts()
        try:
            for context in contexts.values():
                self._bind_run(context)
                self._bind_retry_tracker(context)
            units: list[tuple[_RunContext, list[ScheduledEpisode], bool]] = []
            if self._deps.concurrency.episode_batch_size == 1 and len(contexts) > 1:
                # Preserve the declared interleaved first pass across arms. A failed
                # root leaves its durable retry for the epoch tail, not this turn.
                for (_, epoch), group in groupby(
                    self._schedule, key=lambda s: (s.replicate_index, s.epoch_index)
                ):
                    schedule = list(group)
                    recovering = set()
                    for root in schedule:
                        context = contexts[(root.arm_id, root.replicate_index)]
                        tracker = self._retry_trackers[root.run_id]
                        if epoch in tracker.historical_epochs:
                            continue
                        latest = tracker.latest(root)
                        existing = context.store.get_episode(latest.episode_id)
                        if (
                            existing is not None
                            and existing.status in (BLOCKING_STATUSES | {EpisodeStatus.INFRA_ERROR})
                        ) or (
                            latest.episode_id != root.episode_id
                            and (existing is None or existing.status is EpisodeStatus.OPEN)
                        ):
                            units.append((context, [root], False))
                            recovering.add(root.episode_id)
                    for root in schedule:
                        if root.episode_id not in recovering:
                            units.append(
                                (contexts[(root.arm_id, root.replicate_index)], [root], True)
                            )
                    for context in contexts.values():
                        roots = [s for s in schedule if s.run_id == context.run.run_id]
                        if roots:
                            units.append((context, roots, False))
            else:
                for context in contexts.values():
                    roots = list(self._retry_trackers[str(context.run.run_id)].roots.values())
                    for epoch in sorted({s.epoch_index for s in roots}):
                        units.append((context, [s for s in roots if s.epoch_index == epoch], False))
            for context, epoch_roots, defer_retries in units:
                if not self._within_stop_boundary(epoch_roots[0]):
                    continue
                tracker = self._retry_trackers[str(context.run.run_id)]
                if epoch_roots[0].epoch_index in tracker.historical_epochs:
                    for root in epoch_roots:
                        for attempt in tracker.attempts[root.episode_id]:
                            self._retry_terminal(context, attempt, after_episode)
                    self._check_perfect_epoch(context, epoch_roots)
                    continue
                self._run_retry_epoch(
                    context, epoch_roots, tracker, after_episode, defer_retries=defer_retries
                )
                self._check_perfect_epoch(context, epoch_roots)
            return ExperimentResult(
                schema_version=2,
                experiment_id=self._resolved.experiment_id,
                scheduled_episode_ids=[s.episode_id for s in self.schedule],
                runs=[self._summarize_context(contexts[k]) for k in sorted(contexts)],
            )
        finally:
            for context in contexts.values():
                context.close()

    def _bind_retry_tracker(self, context: _RunContext) -> RetryTracker:
        policy = self._deps.episode_retry
        assert policy is not None
        roots = [s for s in self._schedule if s.run_id == context.run.run_id]
        tracker = RetryTracker(context.store, roots, policy, self._deps.wall_time)
        self._retry_trackers[str(context.run.run_id)] = tracker
        op = f"run:{context.run.run_id}:infra-retry-policy"
        old = context.store.get_operation(OperationId(op))
        payload = policy.model_dump(mode="json")
        if old is not None and old.event.payload != payload:
            raise ExperimentError("infra retry policy changed on resume")
        if old is None:
            with context.store.transaction("bind_retry_policy") as txn:
                txn.append_event(
                    self._event(context, EventType.EPISODE_RETRY_POLICY_BOUND, op, payload)
                )
        for chain in tracker.attempts.values():
            for attempt in chain:
                self._attempt_schedule[attempt.episode_id] = attempt
        return tracker

    def _retry_terminal(
        self,
        context: _RunContext,
        scheduled: ScheduledEpisode,
        after_episode: AfterEpisodeHook | None,
    ) -> EpisodeResult:
        for result in context.results:
            if result.episode_id == scheduled.episode_id:
                return result
        runner = self._make_episode_runner(
            context, scheduled, self._instances[scheduled.instance_id], commit_only=True
        )
        try:
            result = runner.commit_prepared(
                runner.prepare_learning(
                    build_memory_view(context.store, context.index_config.namespace)
                )
            )
        finally:
            runner.close_environment()
        if not any(r.episode_id == result.episode_id for r in context.results):
            context.results.append(result)
        if after_episode is not None:
            after_episode(scheduled, result)
        return result

    def _retry_batch_view(self, context: _RunContext, roots: list[ScheduledEpisode]) -> MemoryView:
        """Persist one immutable read view before a synchronous batch is admitted.

        A legacy batch has no view record. Reconstruct its pre-admission view
        from canonical events; never use sibling/late-epoch learning as input
        to a retry of that batch, and never undo existing learning.
        """
        root_ids = [root.episode_id for root in roots]
        op = f"retry-batch-view:{stable_id(*root_ids)}"
        existing = context.store.get_operation(OperationId(op))
        if existing is not None:
            if (
                existing.event_type is not EventType.EPISODE_BATCH_VIEW_BOUND
                or existing.event.payload.get("root_episode_ids") != root_ids
            ):
                raise ExperimentError("synchronous retry batch identity changed")
            digest = str(existing.event.payload["artifact_sha256"])
            if context.store.get_artifact_ref(digest) is None:
                raise ExperimentError("synchronous retry batch view artifact is unregistered")
            return MemoryView.model_validate_json(context.artifacts.get(digest))
        opened = [
            episode.opened_seq
            for root in roots
            if (episode := context.store.get_episode(root.episode_id)) is not None
        ]
        before_seq = min(opened) if opened else context.store.latest_seq() + 1
        if not opened:
            view = build_memory_view(context.store, context.index_config.namespace)
        else:
            projection = InMemoryProjection()
            for envelope in context.store.iter_events():
                if envelope.seq >= before_seq:
                    break
                apply_envelope(projection, envelope)
            snapshot = projection.snapshot
            entries = sorted(
                (
                    entry
                    for entry in snapshot.memory_entries.values()
                    if entry.namespace == context.index_config.namespace
                ),
                key=lambda entry: str(entry.memory_id),
            )
            ids = {entry.memory_id for entry in entries}
            keys = sorted(
                (key for key in snapshot.retrieval_keys.values() if key.memory_id in ids),
                key=lambda key: (str(key.memory_id), key.created_seq, str(key.retrieval_key_id)),
            )
            active = [
                entry.memory_id
                for entry in sorted(entries, key=lambda e: (e.created_seq, str(e.memory_id)))
                if entry.memory_id not in snapshot.statuses
                or snapshot.statuses[entry.memory_id].status is MemoryStatus.ACTIVE
            ]
            utilities = [
                value for key, value in sorted(snapshot.utilities.items()) if value.memory_id in ids
            ]
            view = MemoryView(
                entries=tuple(entries),
                retrieval_keys=tuple(keys),
                utilities=tuple(utilities),
                active_ids=tuple(active),
            )
        ref = context.artifacts.put_text(
            canonical_json(view),
            mime="application/json",
            producer=self.component_id,
            schema="synchronous_retry_memory_view/v1",
        )
        with context.store.transaction("bind_retry_batch_view") as txn:
            txn.register_artifact(ref)
            txn.append_event(
                self._event(
                    context,
                    EventType.EPISODE_BATCH_VIEW_BOUND,
                    op,
                    {
                        "root_episode_ids": root_ids,
                        "before_seq": before_seq,
                        "artifact_sha256": ref.sha256,
                    },
                )
            )
        return view

    def _run_retry_epoch(
        self,
        context: _RunContext,
        roots: list[ScheduledEpisode],
        tracker: RetryTracker,
        after_episode: AfterEpisodeHook | None,
        lane_lease: RuntimeReplicaLease | None = None,
        stop_admission: threading.Event | None = None,
        *,
        defer_retries: bool = False,
    ) -> None:
        for root in roots:
            latest = tracker.latest(root)
            existing = context.store.get_episode(latest.episode_id)
            if (
                existing is not None
                and existing.status in BLOCKING_STATUSES
                and not (
                    existing.status is EpisodeStatus.CANCELLED
                    and tracker.can_resume_cancelled(latest)
                )
            ):
                raise EpisodePaused(
                    f"unresolved {existing.status.value}: {root.instance_id}; "
                    "explicit recovery required"
                )
        width = self._deps.concurrency.episode_batch_size
        synchronous = self._deps.concurrency.episode_scheduling == "synchronous" and width > 1
        batches = (
            [roots[i : i + width] for i in range(0, len(roots), width)] if synchronous else [roots]
        )
        for batch in batches:
            self._run_retry_window(
                context,
                batch,
                tracker,
                after_episode,
                lane_lease,
                stop_admission,
                defer_retries=defer_retries,
            )

    def _run_retry_window(
        self,
        context: _RunContext,
        roots: list[ScheduledEpisode],
        tracker: RetryTracker,
        after_episode: AfterEpisodeHook | None,
        lane_lease: RuntimeReplicaLease | None = None,
        stop_admission: threading.Event | None = None,
        *,
        defer_retries: bool = False,
    ) -> None:
        window = self._deps.concurrency.episode_batch_size
        synchronous = self._deps.concurrency.episode_scheduling == "synchronous" and window > 1
        pool = None if lane_lease is not None else self._deps.runtime_replica_pool
        if pool is not None and window > pool.total_capacity:
            raise ExperimentError("retry window exceeds runtime replica capacity")
        queue: list[ScheduledEpisode] = []
        first_failure: BaseException | None = None
        resume_roots: set[str] = set()
        # Reconstruct all prior terminal evidence before scheduling unresolved work.
        for root in roots:
            chain = tracker.attempts[root.episode_id]
            for attempt in chain:
                existing = context.store.get_episode(attempt.episode_id)
                if existing is not None and existing.status in TERMINAL_STATUSES:
                    self._retry_terminal(context, attempt, after_episode)
            latest = tracker.latest(root)
            existing = context.store.get_episode(latest.episode_id)
            if existing is None or existing.status is EpisodeStatus.OPEN:
                queue.append(latest)
                if latest.episode_id != root.episode_id:
                    resume_roots.add(root.episode_id)
            elif existing.status is EpisodeStatus.INFRA_ERROR:
                try:
                    child = tracker.next_attempt(latest, resume=True)
                    self._attempt_schedule[child.episode_id] = child
                    queue.append(child)
                    resume_roots.add(root.episode_id)
                except EpisodePaused as exc:
                    first_failure = exc
            elif existing.status is EpisodeStatus.CANCELLED and tracker.can_resume_cancelled(
                latest
            ):
                child = tracker.next_attempt(latest, resume=True)
                self._attempt_schedule[child.episode_id] = child
                queue.append(child)
                resume_roots.add(root.episode_id)
            elif existing.status in BLOCKING_STATUSES:
                first_failure = EpisodePaused(
                    f"unresolved {existing.status.value}: {latest.instance_id}; "
                    "explicit recovery required"
                )
        active: dict[
            Future[PreparedEpisode], tuple[ScheduledEpisode, RuntimeReplicaLease | None]
        ] = {}
        queue.sort(
            key=lambda item: (
                tracker.root_of[item.episode_id] not in resume_roots,
                tracker.roots[tracker.root_of[item.episode_id]].episode_index,
            )
        )
        finished_batch: list[tuple[ScheduledEpisode, PreparedEpisode]] = []
        frozen_view = self._retry_batch_view(context, roots) if synchronous and queue else None

        def commit(scheduled: ScheduledEpisode, prepared: PreparedEpisode) -> None:
            nonlocal first_failure
            try:
                result = self._commit_batched_episode(
                    context, scheduled, self._instances[scheduled.instance_id], prepared
                )
                context.results.append(result)
                if after_episode is not None:
                    after_episode(scheduled, result)
                if result.status is EpisodeStatus.INFRA_ERROR:
                    tracker.consecutive_infra += 1
                    # Persist retry/block even when another in-flight attempt has paused admission.
                    child = tracker.next_attempt(scheduled)
                    self._attempt_schedule[child.episode_id] = child
                    queue.append(child)
                    if tracker.consecutive_infra >= tracker.policy.pause_after_consecutive_infra:
                        raise EpisodePaused(
                            "consecutive infra threshold reached; resume current epoch after repair"
                        )
                elif result.status in BLOCKING_STATUSES:
                    raise EpisodePaused(f"invalid infrastructure evidence: {scheduled.instance_id}")
                else:
                    tracker.consecutive_infra = 0
            except BaseException as exc:
                if first_failure is None:
                    first_failure = exc

        with ThreadPoolExecutor(max_workers=window, thread_name_prefix="memrl-retry") as executor:
            while queue or active:
                if (
                    self._deps.should_pause()
                    or (stop_admission is not None and stop_admission.is_set())
                ) and first_failure is None:
                    first_failure = EpisodePaused("requested pause while scheduling infra retries")
                if first_failure is None and (not synchronous or not active):
                    view = frozen_view or build_memory_view(
                        context.store, context.index_config.namespace
                    )
                    pending_resume = {
                        tracker.root_of[item.episode_id] for item in queue
                    } & resume_roots
                    for scheduled in list(queue):
                        if (
                            pending_resume
                            and tracker.root_of[scheduled.episode_id] not in pending_resume
                        ):
                            continue
                        if (
                            defer_retries
                            and scheduled.episode_id != tracker.root_of[scheduled.episode_id]
                        ):
                            continue
                        if len(active) >= window:
                            break
                        ready = tracker.ready_at(scheduled)
                        if ready is not None and ready > self._deps.wall_time():
                            continue
                        lease = None if pool is None else pool.try_acquire(scheduled.episode_id)
                        if pool is not None and lease is None:
                            break
                        try:
                            future = executor.submit(
                                self._prepare_batched_episode,
                                context,
                                scheduled,
                                self._instances[scheduled.instance_id],
                                view,
                                lane_lease or lease,
                            )
                        except BaseException:
                            if lease is not None:
                                lease.release()
                            raise
                        queue.remove(scheduled)
                        active[future] = (scheduled, lease)
                if not active:
                    if first_failure is not None:
                        break
                    if queue:
                        if defer_retries:
                            break
                        self._deps.retry_sleep(1.0)
                        continue
                    break
                done, _ = wait(active, timeout=1.0, return_when=FIRST_COMPLETED)
                completed: list[tuple[ScheduledEpisode, PreparedEpisode]] = []
                for future in sorted(done, key=lambda f: active[f][0].episode_index):
                    scheduled, lease = active.pop(future)
                    try:
                        completed.append((scheduled, future.result()))
                    except BaseException as exc:
                        if first_failure is None:
                            first_failure = exc
                    finally:
                        if lease is not None:
                            lease.release()
                if synchronous:
                    # Infra is already durably terminal and cannot learn. Handle
                    # its retry now, but retain valid prepared siblings until the
                    # full logical batch can commit in the original root order.
                    for scheduled, prepared in completed:
                        if (
                            prepared.terminal_result is not None
                            and prepared.terminal_result.status not in RESOLVED_STATUSES
                        ):
                            commit(scheduled, prepared)
                        else:
                            finished_batch.append((scheduled, prepared))
                    if active or queue or first_failure is not None:
                        continue
                    completed = sorted(
                        finished_batch,
                        key=lambda item: (
                            tracker.roots[tracker.root_of[item[0].episode_id]].episode_index
                        ),
                    )
                    finished_batch.clear()
                for scheduled, prepared in completed:
                    commit(scheduled, prepared)
                    if synchronous and first_failure is not None:
                        break
        if first_failure is not None:
            raise first_failure
        self._checkpoint_epoch_if_complete(context, roots[-1])

    def _run_batched(self, *, after_episode: AfterEpisodeHook | None) -> ExperimentResult:
        """Run synchronous read-concurrent/write-ordered batches per shared Bank."""
        if self._deps.concurrency.max_active_runs != 1:
            raise ExperimentError(
                "synchronous Episode batching currently requires max_active_runs=1"
            )
        batch_size = self._deps.concurrency.episode_batch_size
        pool = self._deps.runtime_replica_pool
        if pool is not None and batch_size > pool.total_capacity:
            raise ExperimentError(
                f"episode_batch_size {batch_size} exceeds runtime replica capacity "
                f"{pool.total_capacity}"
            )
        contexts = self._open_contexts()
        try:
            for context in contexts.values():
                self._bind_run(context)
            lanes: dict[tuple[str, int], list[ScheduledEpisode]] = {}
            for scheduled in self._schedule:
                lanes.setdefault((scheduled.arm_id, scheduled.replicate_index), []).append(
                    scheduled
                )
            for key in sorted(lanes):
                context = contexts[key]
                episodes = sorted(lanes[key], key=lambda item: item.episode_index)
                epochs: dict[int, list[ScheduledEpisode]] = {}
                for scheduled in episodes:
                    epochs.setdefault(scheduled.epoch_index, []).append(scheduled)
                batches: list[list[ScheduledEpisode]] = []
                for epoch_index in sorted(epochs):
                    epoch_episodes = epochs[epoch_index]
                    batches.extend(
                        epoch_episodes[offset : offset + batch_size]
                        for offset in range(0, len(epoch_episodes), batch_size)
                    )
                for batch in batches:
                    batch_view = build_memory_view(context.store, context.index_config.namespace)
                    leases: list[RuntimeReplicaLease | None] = []
                    try:
                        for scheduled in batch:
                            lease = (
                                None
                                if pool is None
                                else pool.try_acquire(
                                    scheduled.episode_id,
                                    assignment_index=scheduled.episode_index,
                                )
                            )
                            if pool is not None and lease is None:
                                raise ExperimentError(
                                    "runtime replica pool could not admit a complete Episode batch"
                                )
                            leases.append(lease)
                        with ThreadPoolExecutor(
                            max_workers=len(batch),
                            thread_name_prefix="memrl-episode",
                        ) as executor:
                            futures = [
                                executor.submit(
                                    self._prepare_batched_episode,
                                    context,
                                    scheduled,
                                    self._instances[scheduled.instance_id],
                                    batch_view,
                                    lease,
                                )
                                for scheduled, lease in zip(batch, leases, strict=True)
                            ]
                            prepared = [future.result() for future in futures]
                    finally:
                        for lease in leases:
                            if lease is not None:
                                lease.release()

                    for scheduled, pending in zip(batch, prepared, strict=True):
                        result = self._commit_batched_episode(
                            context,
                            scheduled,
                            self._instances[scheduled.instance_id],
                            pending,
                        )
                        context.results.append(result)
                        self._checkpoint_epoch_if_complete(context, scheduled)
                        if after_episode is not None:
                            after_episode(scheduled, result)

            summaries = [self._summarize_context(contexts[key]) for key in sorted(contexts)]
            return ExperimentResult(
                experiment_id=self._resolved.experiment_id,
                scheduled_episode_ids=[episode.episode_id for episode in self._schedule],
                runs=summaries,
            )
        finally:
            for context in contexts.values():
                context.close()

    def _run_rolling(self, *, after_episode: AfterEpisodeHook | None) -> ExperimentResult:
        """Keep at most ``episode_batch_size`` Episodes in flight.

        Rolling has no fixed slot lanes. The first window starts immediately.
        When an Episode finishes prepare, the coordinator writes Memory/Q and
        immediately admits the next not-yet-started Episode from the remaining
        schedule. Inference reads the latest committed Memory view. Replica
        leases prefer an idle runtime. Simultaneous finishes in one wait cycle
        use ``episode_index`` only as a tie-break.
        """
        if self._deps.concurrency.max_active_runs != 1:
            raise ExperimentError("rolling Episode scheduling requires max_active_runs=1")
        window = self._deps.concurrency.episode_batch_size
        pool = self._deps.runtime_replica_pool
        if pool is not None and window > pool.total_capacity:
            raise ExperimentError(
                f"episode_batch_size {window} exceeds runtime replica capacity "
                f"{pool.total_capacity}"
            )
        contexts = self._open_contexts()
        try:
            for context in contexts.values():
                self._bind_run(context)
            lanes: dict[tuple[str, int], list[ScheduledEpisode]] = {}
            for scheduled in self._schedule:
                lanes.setdefault((scheduled.arm_id, scheduled.replicate_index), []).append(
                    scheduled
                )
            for key in sorted(lanes):
                context = contexts[key]
                episodes = sorted(lanes[key], key=lambda item: item.episode_index)
                epochs: dict[int, list[ScheduledEpisode]] = {}
                for scheduled in episodes:
                    epochs.setdefault(scheduled.epoch_index, []).append(scheduled)
                for epoch_index in sorted(epochs):
                    self._run_rolling_epoch(
                        context,
                        sorted(epochs[epoch_index], key=lambda item: item.episode_index),
                        window=window,
                        pool=pool,
                        after_episode=after_episode,
                    )

            summaries = [self._summarize_context(contexts[key]) for key in sorted(contexts)]
            return ExperimentResult(
                experiment_id=self._resolved.experiment_id,
                scheduled_episode_ids=[episode.episode_id for episode in self._schedule],
                runs=summaries,
            )
        finally:
            for context in contexts.values():
                context.close()

    def _run_rolling_epoch(
        self,
        context: _RunContext,
        episodes: list[ScheduledEpisode],
        *,
        window: int,
        pool: RuntimeReplicaPool | None,
        after_episode: AfterEpisodeHook | None,
    ) -> None:
        """Execute one Epoch from a global remaining queue and finish-order commits."""
        if not episodes:
            return
        cursor = 0
        prepared: dict[int, tuple[ScheduledEpisode, PreparedEpisode]] = {}
        committed: set[int] = set()
        first_failure: BaseException | None = None
        active: dict[
            Future[PreparedEpisode],
            tuple[ScheduledEpisode, RuntimeReplicaLease | None],
        ] = {}

        def skip_finished() -> None:
            nonlocal cursor, first_failure
            while cursor < len(episodes):
                scheduled = episodes[cursor]
                existing = context.store.get_episode(scheduled.episode_id)
                if existing is None or existing.status not in TERMINAL_STATUSES:
                    return
                cursor += 1
                committed.add(scheduled.episode_index)
                instance = self._instances[scheduled.instance_id]
                runner = self._make_episode_runner(context, scheduled, instance, commit_only=True)
                try:
                    prepared = runner.prepare_learning(
                        build_memory_view(context.store, context.index_config.namespace)
                    )
                    result = runner.commit_prepared(prepared)
                    context.results.append(result)
                    self._checkpoint_epoch_if_complete(context, scheduled)
                    if after_episode is not None:
                        after_episode(scheduled, result)
                except BaseException as exc:
                    if first_failure is None:
                        first_failure = exc
                    return
                finally:
                    runner.close_environment()

        def admit(executor: ThreadPoolExecutor) -> None:
            nonlocal cursor, first_failure
            if first_failure is not None or len(active) >= window:
                return
            skip_finished()
            if first_failure is not None or cursor >= len(episodes):
                return
            scheduled = episodes[cursor]
            lease = None if pool is None else pool.try_acquire(scheduled.episode_id)
            if pool is not None and lease is None:
                first_failure = ExperimentError(
                    "runtime replica pool had no idle replica for a free rolling Episode"
                )
                return
            cursor += 1
            try:
                view = build_memory_view(context.store, context.index_config.namespace)
                future = executor.submit(
                    self._prepare_batched_episode,
                    context,
                    scheduled,
                    self._instances[scheduled.instance_id],
                    view,
                    lease,
                )
            except BaseException as exc:
                cursor -= 1
                if lease is not None:
                    lease.release()
                if first_failure is None:
                    first_failure = exc
                return
            active[future] = (scheduled, lease)

        def admit_ready(executor: ThreadPoolExecutor) -> None:
            while first_failure is None and len(active) < window:
                before = len(active)
                admit(executor)
                if len(active) == before:
                    return

        try:
            with ThreadPoolExecutor(
                max_workers=window,
                thread_name_prefix="memrl-rolling-episode",
            ) as executor:
                admit_ready(executor)
                while active:
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    just_prepared: list[tuple[ScheduledEpisode, PreparedEpisode]] = []
                    for future in sorted(done, key=lambda item: active[item][0].episode_index):
                        scheduled, lease = active.pop(future)
                        try:
                            pending = future.result()
                        except BaseException as exc:
                            if first_failure is None:
                                first_failure = exc
                        else:
                            prepared[scheduled.episode_index] = (scheduled, pending)
                            just_prepared.append((scheduled, pending))
                        finally:
                            if lease is not None:
                                lease.release()

                    for scheduled, pending in just_prepared:
                        del prepared[scheduled.episode_index]
                        try:
                            result = self._commit_batched_episode(
                                context,
                                scheduled,
                                self._instances[scheduled.instance_id],
                                pending,
                            )
                            context.results.append(result)
                            committed.add(scheduled.episode_index)
                            self._checkpoint_epoch_if_complete(context, scheduled)
                        except BaseException as exc:
                            if first_failure is None:
                                first_failure = exc
                            break
                        if after_episode is not None:
                            try:
                                after_episode(scheduled, result)
                            except BaseException as exc:
                                if first_failure is None:
                                    first_failure = exc
                                break
                        if first_failure is None:
                            admit_ready(executor)

                    admit_ready(executor)
        finally:
            for _scheduled, lease in list(active.values()):
                if lease is not None:
                    lease.release()
            active.clear()

        if first_failure is not None:
            raise first_failure
        expected = {scheduled.episode_index for scheduled in episodes}
        if committed != expected or prepared:
            raise ExperimentError(
                "rolling Episode scheduler ended before completion-order commit drained"
            )

    def _prepare_batched_episode(
        self,
        context: _RunContext,
        scheduled: ScheduledEpisode,
        instance: TaskInstance,
        batch_view: MemoryView,
        lease: RuntimeReplicaLease | None,
    ) -> PreparedEpisode:
        """Prepare one Episode on its own SQLite connection/thread."""
        store = SQLiteEventStore(context.store_path, writer_lock=context.writer_lock)
        artifacts = FilesystemArtifactStore(context.artifact_path)
        embedder = self._deps.embedder_factory(context.run)
        index_config = ExactIndexConfig(
            namespace=scheduled.run_id,
            index_version=self._deps.index_version,
            model_id=embedder.model_id,
            model_version=embedder.model_version,
            dimension=embedder.dimension,
            dtype=embedder.dtype,
        )
        if index_config != context.index_config:
            store.close()
            raise ExperimentError("per-Episode embedder identity drifted inside one Run")
        profile = self._deps.profile_factory(
            context.arm,
            store,
            artifacts,
            embedder,
            index_config,
        )
        runtime_factory = (
            self._deps.runtime_factory if lease is None else lease.replica.runtime_factory
        )
        reflection_factory = self._deps.reflection_runtime_factory
        if lease is not None and lease.replica.reflection_runtime_factory is not None:
            reflection_factory = lease.replica.reflection_runtime_factory
        try:
            runner = self._make_episode_runner(
                context,
                scheduled,
                instance,
                store=store,
                artifacts=artifacts,
                embedder=embedder,
                index_config=index_config,
                profile=profile,
                runtime_factory=runtime_factory,
                reflection_runtime_factory=reflection_factory,
            )
            return runner.prepare_learning(
                batch_view,
                runtime_replica_id=None if lease is None else lease.replica.replica_id,
            )
        finally:
            store.close()

    def _commit_batched_episode(
        self,
        context: _RunContext,
        scheduled: ScheduledEpisode,
        instance: TaskInstance,
        prepared: PreparedEpisode,
    ) -> EpisodeResult:
        """Commit one prepared Episode on the Run-owner thread in finish order."""
        runner = self._make_episode_runner(context, scheduled, instance, commit_only=True)
        try:
            return runner.commit_prepared(prepared)
        finally:
            runner.close_environment()

    def _run_serial(self, *, after_episode: AfterEpisodeHook | None) -> ExperimentResult:
        """Historical global schedule path, retained byte-for-byte in ordering."""
        contexts = self._open_contexts()
        try:
            for context in contexts.values():
                self._bind_run(context)

            for scheduled in self._schedule:
                key = (scheduled.arm_id, scheduled.replicate_index)
                context = contexts[key]
                instance = self._instances[scheduled.instance_id]
                result = self._run_episode(context, scheduled, instance)
                context.results.append(result)
                self._checkpoint_epoch_if_complete(context, scheduled)
                if after_episode is not None:
                    after_episode(scheduled, result)

            summaries = [self._summarize_context(contexts[key]) for key in sorted(contexts)]
            return ExperimentResult(
                experiment_id=self._resolved.experiment_id,
                scheduled_episode_ids=[episode.episode_id for episode in self._schedule],
                runs=summaries,
            )
        finally:
            for context in contexts.values():
                context.close()

    def _run_concurrent(self, *, after_episode: AfterEpisodeHook | None) -> ExperimentResult:
        """Execute independent Run lanes concurrently with bounded admission."""
        lanes: dict[tuple[str, int], list[ScheduledEpisode]] = {}
        for scheduled in self._schedule:
            lanes.setdefault((scheduled.arm_id, scheduled.replicate_index), []).append(scheduled)
        ordered_lanes = list(lanes.items())
        arms = {arm.arm_id: arm for arm in self._resolved.arms}
        stop_admission = threading.Event()
        hook_lock = threading.Lock()
        pending_index = 0
        active: dict[
            Future[RunExecutionSummary | None],
            tuple[int, RuntimeReplicaLease | None, RunResourceLease | None],
        ] = {}
        completed: dict[tuple[str, int], RunExecutionSummary] = {}
        first_failure: BaseException | None = None
        max_workers = min(self._deps.concurrency.max_active_runs, len(ordered_lanes))

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="memrl-run",
        ) as executor:
            while pending_index < len(ordered_lanes) or active:
                while (
                    first_failure is None
                    and pending_index < len(ordered_lanes)
                    and len(active) < max_workers
                ):
                    key, episodes = ordered_lanes[pending_index]
                    lease: RuntimeReplicaLease | None = None
                    if self._deps.runtime_replica_pool is not None:
                        lease = self._deps.runtime_replica_pool.try_acquire(
                            episodes[0].run_id,
                            assignment_index=pending_index,
                        )
                        if lease is None:
                            break
                    resource_lease: RunResourceLease | None = None
                    if self._deps.run_resource_requirements is not None:
                        assert self._deps.run_resource_pool is not None
                        requirements = self._deps.run_resource_requirements(episodes[0])
                        resource_lease = self._deps.run_resource_pool.try_acquire(
                            episodes[0].run_id, requirements
                        )
                        if resource_lease is None:
                            if lease is not None:
                                lease.release()
                            break
                    future = executor.submit(
                        self._execute_run_lane,
                        arms[key[0]],
                        key[1],
                        episodes,
                        lease,
                        resource_lease,
                        stop_admission,
                        hook_lock,
                        after_episode,
                    )
                    active[future] = (pending_index, lease, resource_lease)
                    pending_index += 1

                if not active:
                    if first_failure is not None:
                        break
                    raise ExperimentError(
                        "runtime replica pool admitted no Run despite pending work"
                    )

                done, _pending = wait(active, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda item: active[item][0]):
                    _index, lease, resource_lease = active.pop(future)
                    if lease is not None:
                        lease.release()
                    if resource_lease is not None:
                        resource_lease.release()
                    try:
                        summary = future.result()
                    except BaseException as exc:
                        if first_failure is None:
                            first_failure = exc
                            stop_admission.set()
                    else:
                        if summary is not None:
                            completed[(summary.arm_id, summary.replicate_index)] = summary

        if first_failure is not None:
            raise first_failure
        if len(completed) != len(ordered_lanes):
            raise ExperimentError(
                f"concurrent Run completion mismatch: {len(completed)} != {len(ordered_lanes)}"
            )
        return ExperimentResult(
            schema_version=2 if self._deps.episode_retry is not None else 1,
            experiment_id=self._resolved.experiment_id,
            scheduled_episode_ids=[episode.episode_id for episode in self._schedule],
            runs=[completed[key] for key in sorted(completed)],
        )

    def _execute_run_lane(
        self,
        arm: ResolvedArm,
        replicate: int,
        episodes: list[ScheduledEpisode],
        lease: RuntimeReplicaLease | None,
        resource_lease: RunResourceLease | None,
        stop_admission: threading.Event,
        hook_lock: threading.Lock,
        after_episode: AfterEpisodeHook | None,
    ) -> RunExecutionSummary | None:
        """Own one Run context on one worker thread for its complete lifetime."""
        replica_id = None if lease is None else lease.replica.replica_id
        requirements = () if resource_lease is None else resource_lease.requests
        context = self._open_context(
            arm,
            replicate,
            episodes[0],
            replica_id=replica_id,
            resource_requirements=requirements,
        )
        try:
            self._bind_run(context)
            runtime_factory = (
                self._deps.runtime_factory if lease is None else lease.replica.runtime_factory
            )
            reflection_factory = self._deps.reflection_runtime_factory
            if lease is not None and lease.replica.reflection_runtime_factory is not None:
                reflection_factory = lease.replica.reflection_runtime_factory
            if self._deps.episode_retry is not None:
                tracker = self._bind_retry_tracker(context)

                def persist(scheduled: ScheduledEpisode, result: EpisodeResult) -> None:
                    if after_episode is not None:
                        with hook_lock:
                            after_episode(scheduled, result)

                for epoch in sorted({s.epoch_index for s in episodes}):
                    if stop_admission.is_set():
                        return None
                    roots = [s for s in episodes if s.epoch_index == epoch]
                    if epoch in tracker.historical_epochs:
                        for root in roots:
                            for attempt in tracker.attempts[root.episode_id]:
                                self._retry_terminal(context, attempt, persist)
                    else:
                        self._run_retry_epoch(
                            context,
                            roots,
                            tracker,
                            persist,
                            lane_lease=lease,
                            stop_admission=stop_admission,
                        )
                return self._summarize_context(context)
            for scheduled in episodes:
                if stop_admission.is_set():
                    return None
                instance = self._instances[scheduled.instance_id]
                result = self._run_episode(
                    context,
                    scheduled,
                    instance,
                    runtime_factory=runtime_factory,
                    reflection_runtime_factory=reflection_factory,
                )
                context.results.append(result)
                self._checkpoint_epoch_if_complete(context, scheduled)
                if after_episode is not None:
                    with hook_lock:
                        after_episode(scheduled, result)
            return self._summarize_context(context)
        except BaseException:
            stop_admission.set()
            raise
        finally:
            context.close()

    def _bind_instances(self) -> dict[str, TaskInstance]:
        listed = {
            str(instance.instance_id): instance
            for instance in self._suite.list_instances(self._snapshot)
        }
        missing = [
            instance_id for instance_id in self._resolved.instance_ids if instance_id not in listed
        ]
        if missing:
            raise ExperimentError(f"scheduled Task instances absent from snapshot: {missing}")
        return {instance_id: listed[instance_id] for instance_id in self._resolved.instance_ids}

    def _validate_snapshot_binding(self) -> None:
        for arm in self._resolved.arms:
            task = _mapping(arm.resolved_config.get("task"), "task")
            if task.get("suite_id") != str(self._snapshot.suite.suite_id):
                raise ExperimentError(f"arm {arm.arm_id!r} task suite does not match snapshot")
            if task.get("snapshot_hash") != self._snapshot.snapshot_hash:
                raise ExperimentError(f"arm {arm.arm_id!r} task snapshot hash does not match")

    def _open_contexts(self) -> dict[tuple[str, int], _RunContext]:
        contexts: dict[tuple[str, int], _RunContext] = {}
        try:
            for arm in self._resolved.arms:
                for replicate in range(self._resolved.replicates):
                    scheduled = next(
                        episode
                        for episode in self._schedule
                        if episode.arm_id == arm.arm_id and episode.replicate_index == replicate
                    )
                    contexts[(arm.arm_id, replicate)] = self._open_context(
                        arm, replicate, scheduled
                    )
            return contexts
        except BaseException:
            for context in contexts.values():
                context.close()
            raise

    def _open_context(
        self,
        arm: ResolvedArm,
        replicate: int,
        scheduled: ScheduledEpisode,
        *,
        replica_id: str | None = None,
        resource_requirements: tuple[RunResourceRequest, ...] = (),
    ) -> _RunContext:
        """Open one Run's complete persistence/profile context on its owner thread."""
        desired_run = Run(
            run_id=RunId(scheduled.run_id),
            experiment_id=self._resolved.experiment_id,
            arm_id=arm.arm_id,
            replicate_index=replicate,
            config_resolved_hash=arm.resolved_hash,
        )
        run_root = self._deps.root / "runs" / scheduled.run_id
        store_path = run_root / "events.sqlite"
        artifact_path = run_root / "artifacts"
        checkpoint_path = run_root / "checkpoints"
        writer_lock = threading.RLock()
        store = SQLiteEventStore(store_path, writer_lock=writer_lock)
        try:
            run = desired_run
            if self._deps.run_continuation is not None:
                existing_run = store.read_projection_snapshot().runs.get(str(desired_run.run_id))
                if existing_run is None:
                    raise ExperimentError(
                        "code-upgrade continuation requires an existing Run projection"
                    )
                if (
                    existing_run.experiment_id != desired_run.experiment_id
                    or existing_run.arm_id != desired_run.arm_id
                    or existing_run.replicate_index != desired_run.replicate_index
                ):
                    raise ExperimentError(
                        f"Run identity changed across continuation for {desired_run.run_id}"
                    )
                if existing_run.config_resolved_hash == desired_run.config_resolved_hash:
                    raise ExperimentError(
                        f"code-upgrade continuation is unnecessary for Run {desired_run.run_id}"
                    )
                run = existing_run
            artifacts = FilesystemArtifactStore(artifact_path)
            embedder = self._deps.embedder_factory(run)
            index_config = ExactIndexConfig(
                namespace=scheduled.run_id,
                index_version=self._deps.index_version,
                model_id=embedder.model_id,
                model_version=embedder.model_version,
                dimension=embedder.dimension,
                dtype=embedder.dtype,
            )
            profile = self._deps.profile_factory(arm, store, artifacts, embedder, index_config)
            expected_profile = _mapping(arm.resolved_config.get("memory"), "memory").get(
                "profile_id"
            )
            if profile.profile_id != expected_profile:
                raise ExperimentError(
                    f"profile factory returned {profile.profile_id!r} for arm {arm.arm_id!r}"
                )
            memory_seed = (
                None
                if self._deps.memory_seed_factory is None
                else self._deps.memory_seed_factory(arm, run)
            )
            if memory_seed is not None and profile.profile_id == PROFILE_A_ID:
                raise ExperimentError("no-Memory Arm A cannot be initialized from a checkpoint")
        except BaseException:
            store.close()
            raise
        return _RunContext(
            arm=arm,
            run=run,
            store_path=store_path,
            artifact_path=artifact_path,
            checkpoint_path=checkpoint_path,
            store=store,
            writer_lock=writer_lock,
            artifacts=artifacts,
            embedder=embedder,
            index_config=index_config,
            profile=profile,
            results=[],
            runtime_replica_id=replica_id,
            resource_requirements=resource_requirements,
            memory_seed=memory_seed,
        )

    def _episode_result_rank(self, episode_id: str) -> tuple[int, int]:
        """Keep summary Episode lists in schedule order; Events keep commit order."""

        for scheduled in self._attempt_schedule.values():
            if scheduled.episode_id == episode_id:
                return (scheduled.epoch_index, scheduled.episode_index)
        return (10**9, 10**9)

    def _summarize_context(self, context: _RunContext) -> RunExecutionSummary:
        """Validate one Run's durable evidence and build its terminal summary."""
        report = validate_store(context.store)
        if not report.ok:
            raise ExperimentError(
                f"store validation failed for {context.run.run_id}: {report.issues}"
            )
        checkpoints = context.store.read_projection_snapshot().checkpoints
        stopped_epoch = self._stopped_epochs.get(str(context.run.run_id))
        if self._deps.checkpoint_policy == "epoch":
            expected_checkpoint_ids = {
                self._epoch_checkpoint_id(str(context.run.run_id), epoch_index)
                for arm_id, replicate_index, epoch_index in self._epoch_episode_ids
                if arm_id == context.run.arm_id
                and replicate_index == context.run.replicate_index
                and (stopped_epoch is None or epoch_index <= stopped_epoch)
            }
            checkpoints_match = set(checkpoints) == expected_checkpoint_ids
            expected_checkpoint_count = len(expected_checkpoint_ids)
        else:
            checkpoints_match = len(checkpoints) == len(context.results)
            expected_checkpoint_count = len(context.results)
        if not checkpoints_match:
            raise ExperimentError(
                f"checkpoint count mismatch for {context.run.run_id}: "
                f"{len(checkpoints)} != {expected_checkpoint_count}"
            )
        for checkpoint in checkpoints.values():
            verify_export_checksums(checkpoint.export_path)
        tracker = self._retry_trackers.get(str(context.run.run_id))
        logical = [] if tracker is None else tracker.logical_results()
        if stopped_epoch is not None:
            logical = [row for row in logical if row.epoch_index <= stopped_epoch]
        selected = {row.selected_episode_id for row in logical}
        outcomes = [
            result.outcome
            for result in context.results
            if result.outcome is not None and (tracker is None or result.episode_id in selected)
        ]
        return RunExecutionSummary(
            schema_version=2 if tracker is not None else 1,
            run_id=str(context.run.run_id),
            arm_id=context.run.arm_id,
            replicate_index=context.run.replicate_index,
            store_path=str(context.store_path),
            artifact_path=str(context.artifact_path),
            checkpoint_path=str(context.checkpoint_path),
            runtime_replica_id=context.runtime_replica_id,
            resource_requirements=list(context.resource_requirements),
            memory_seed=(
                None
                if context.memory_seed_result is None
                else {
                    "source_run_id": context.memory_seed_result.source_run_id,
                    "source_checkpoint_id": context.memory_seed_result.source_checkpoint_id,
                    "source_checkpoint_manifest_hash": (
                        context.memory_seed_result.source_checkpoint_manifest_hash
                    ),
                    "source_up_to_seq": context.memory_seed_result.source_up_to_seq,
                    "target_run_id": context.memory_seed_result.target_run_id,
                    "memory_count": context.memory_seed_result.memory_count,
                    "retrieval_key_count": context.memory_seed_result.retrieval_key_count,
                    "utility_count": context.memory_seed_result.utility_count,
                    "seed_contract_hash": context.memory_seed_result.seed_contract_hash,
                    "recovery_checkpoint_manifest_hashes": list(
                        context.memory_seed_result.recovery_checkpoint_manifest_hashes
                    ),
                }
            ),
            episode_results=sorted(
                context.results,
                key=lambda item: self._episode_result_rank(item.episode_id),
            ),
            aggregate_metrics=self._suite.aggregate(outcomes),
            logical_task_results=logical,
            stopped_after_perfect_epoch=stopped_epoch,
        )

    @staticmethod
    def _epoch_checkpoint_id(run_id: str, epoch_index: int) -> str:
        """Return the stable identity of one complete Run/Epoch export."""
        return stable_id("checkpoint", run_id, "epoch", epoch_index)

    def _checkpoint_epoch_if_complete(
        self,
        context: _RunContext,
        scheduled: ScheduledEpisode,
    ) -> None:
        """Export exactly once after every Episode in one Run/Epoch is terminal."""
        if self._deps.checkpoint_policy != "epoch":
            return
        key = (scheduled.arm_id, scheduled.replicate_index, scheduled.epoch_index)
        episode_ids = self._epoch_episode_ids[key]
        tracker = self._retry_trackers.get(str(context.run.run_id))
        if tracker is not None:
            for episode_id in episode_ids:
                latest = tracker.latest(tracker.roots[episode_id])
                episode = context.store.get_episode(latest.episode_id)
                if episode is None or episode.status not in RESOLVED_STATUSES:
                    return
        for episode_id in episode_ids:
            episode = context.store.get_episode(episode_id)
            if episode is None or episode.status not in TERMINAL_STATUSES:
                return
        checkpoint_id = self._epoch_checkpoint_id(str(context.run.run_id), scheduled.epoch_index)
        if context.store.get_checkpoint(checkpoint_id) is not None:
            return
        export_checkpoint(
            context.store,
            run_id=str(context.run.run_id),
            export_dir=(
                context.checkpoint_path
                / str(context.run.run_id)
                / f"epoch-{scheduled.epoch_index:06d}"
            ),
            wall_time=self._deps.wall_time(),
            checkpoint_id=checkpoint_id,
        )

    def _bind_run(self, context: _RunContext) -> None:
        self._validate_execution_binding(context)
        if self._deps.run_continuation is not None:
            self._validate_continuation_parent_binding(context)
        snapshot_is_bound = self._validate_existing_snapshot_binding(context)
        config_ref = context.artifacts.put_text(
            canonical_json(context.arm),
            mime="application/json",
            producer=self.component_id,
            schema="resolved_arm_config/v1",
        )
        experiment_ref = context.artifacts.put_text(
            canonical_json(self._resolved),
            mime="application/json",
            producer=self.component_id,
            schema="resolved_experiment/v1",
        )
        continuation_ref = (
            None
            if self._deps.run_continuation is None
            else context.artifacts.put_text(
                canonical_json(self._deps.run_continuation),
                mime="application/json",
                producer=self.component_id,
                schema="run_continuation/v1",
            )
        )
        snapshot_ref = (
            None
            if snapshot_is_bound
            else context.artifacts.put_text(
                canonical_json(self._snapshot),
                mime="application/json",
                producer=self.component_id,
                schema="task_snapshot/v1",
            )
        )
        with context.store.transaction("bind-run") as txn:
            txn.start_run(
                context.run,
                operation_id=f"run:{context.run.run_id}:start",
                wall_time=self._deps.wall_time(),
            )
            txn.register_artifact(config_ref)
            txn.register_artifact(experiment_ref)
            if continuation_ref is not None:
                txn.register_artifact(continuation_ref)
            if snapshot_ref is not None:
                txn.register_artifact(snapshot_ref)
            config_payload: dict[str, Any] = {
                "artifact_sha256": config_ref.sha256,
                "experiment_artifact_sha256": experiment_ref.sha256,
                "resolved_hash": context.arm.resolved_hash,
                "execution": self._execution_binding_payload(context),
                "differences": [
                    difference.model_dump(mode="json") for difference in context.arm.differences
                ],
            }
            if self._deps.run_continuation is None:
                txn.append_event(
                    self._event(
                        context,
                        EventType.CONFIG_RESOLVED,
                        f"run:{context.run.run_id}:config",
                        config_payload,
                    )
                )
            else:
                assert continuation_ref is not None
                continuation = self._deps.run_continuation
                operation_id = (
                    f"run:{context.run.run_id}:continuation:{continuation.continuation_id}"
                )
                existing_continuation = context.store.get_operation(OperationId(operation_id))
                continuation_payload = {
                    **config_payload,
                    "continuation_artifact_sha256": continuation_ref.sha256,
                    "continuation_id": continuation.continuation_id,
                    "parent_resolved_hash": context.run.config_resolved_hash,
                    "effective_provenance_sha256": continuation.effective_provenance_sha256,
                }
                if existing_continuation is None:
                    txn.append_event(
                        self._event(
                            context,
                            EventType.CONFIG_CONTINUED,
                            operation_id,
                            continuation_payload,
                        )
                    )
                elif (
                    existing_continuation.event.event_type is not EventType.CONFIG_CONTINUED
                    or existing_continuation.event.run_id != str(context.run.run_id)
                    or existing_continuation.event.episode_id is not None
                    or existing_continuation.event.payload != continuation_payload
                ):
                    raise ExperimentError(
                        "committed continuation binding disagrees with the active manifest"
                    )
            if snapshot_ref is not None:
                txn.append_event(
                    self._event(
                        context,
                        EventType.SNAPSHOT_BOUND,
                        f"run:{context.run.run_id}:snapshot",
                        {
                            "artifact_sha256": snapshot_ref.sha256,
                            "snapshot_hash": self._snapshot.snapshot_hash,
                            "suite": self._snapshot.suite.model_dump(mode="json"),
                        },
                    )
                )
        if context.memory_seed is not None:
            context.memory_seed_result = apply_checkpoint_memory_seed(
                store=context.store,
                artifacts=context.artifacts,
                run_id=str(context.run.run_id),
                index_config=context.index_config,
                seed=context.memory_seed,
                wall_time=self._deps.wall_time(),
            )

    def _execution_binding_payload(self, context: _RunContext) -> dict[str, JsonValue]:
        return {
            "max_active_runs": self._deps.concurrency.max_active_runs,
            "episode_batch_size": self._deps.concurrency.episode_batch_size,
            "episode_scheduling": self._deps.concurrency.episode_scheduling,
            "failure_policy": self._deps.concurrency.failure_policy,
            "checkpoint_policy": self._deps.checkpoint_policy,
            "runtime_replica_id": context.runtime_replica_id,
            "resource_requirements": [
                request.model_dump(mode="json") for request in context.resource_requirements
            ],
            "memory_seed_manifest_hash": (
                None if context.memory_seed is None else context.memory_seed.expected_manifest_hash
            ),
            "memory_seed_contract_hash": (
                None if context.memory_seed is None else context.memory_seed.contract_hash
            ),
        }

    def _validate_continuation_parent_binding(self, context: _RunContext) -> None:
        """Bind the overlay to the exact original config Event and CAS bytes."""
        operation_id = f"run:{context.run.run_id}:config"
        matches = [
            envelope
            for envelope in context.store.iter_events()
            if envelope.event_type is EventType.CONFIG_RESOLVED
            and str(envelope.event.operation_id) == operation_id
        ]
        if len(matches) != 1:
            raise ExperimentError(
                f"continuation requires one original config binding for Run {context.run.run_id}"
            )
        payload = matches[0].event.payload
        if payload.get("resolved_hash") != context.run.config_resolved_hash:
            raise ExperimentError(
                f"continuation parent config hash differs for Run {context.run.run_id}"
            )
        artifact_sha256 = payload.get("artifact_sha256")
        if not isinstance(artifact_sha256, str):
            raise ExperimentError(
                f"continuation parent config artifact is malformed for Run {context.run.run_id}"
            )
        try:
            parent_arm = ResolvedArm.model_validate_json(context.artifacts.get(artifact_sha256))
        except (KeyError, ValidationError, ValueError) as exc:
            raise ExperimentError(
                f"continuation parent config artifact is invalid for Run {context.run.run_id}"
            ) from exc
        if (
            parent_arm.arm_id != context.run.arm_id
            or parent_arm.resolved_hash != context.run.config_resolved_hash
        ):
            raise ExperimentError(
                f"continuation parent config artifact differs for Run {context.run.run_id}"
            )

    def _validate_existing_snapshot_binding(self, context: _RunContext) -> bool:
        """Reuse an exact data binding when only operational config moved.

        Some Task plugins retain operational paths in ``TaskSnapshot.config``
        while deriving ``snapshot_hash`` solely from immutable Task data.  A
        copy-on-write crash recovery can therefore move its workspace without
        changing the Task identity.  Re-appending ``SNAPSHOT_BOUND`` would use
        the same operation id with a different audit-artifact hash and be
        correctly rejected by the Event Store.  Preserve the original binding
        instead, after verifying both its event payload and referenced
        artifact against the current immutable data identity.
        """
        operation_id = f"run:{context.run.run_id}:snapshot"
        for envelope in context.store.iter_events():
            if (
                envelope.event_type is not EventType.SNAPSHOT_BOUND
                or str(envelope.event.operation_id) != operation_id
            ):
                continue
            payload = envelope.event.payload
            expected_suite = self._snapshot.suite.model_dump(mode="json")
            if (
                payload.get("snapshot_hash") != self._snapshot.snapshot_hash
                or payload.get("suite") != expected_suite
            ):
                raise ExperimentError(
                    f"Task snapshot changed on resume for Run {context.run.run_id}"
                )
            artifact_sha256 = payload.get("artifact_sha256")
            if not isinstance(artifact_sha256, str):
                raise ExperimentError(
                    f"Task snapshot binding is malformed for Run {context.run.run_id}"
                )
            try:
                bound_snapshot = TaskSnapshot.model_validate_json(
                    context.artifacts.get(artifact_sha256)
                )
            except (KeyError, ValidationError, ValueError) as exc:
                raise ExperimentError(
                    f"Task snapshot artifact is invalid for Run {context.run.run_id}"
                ) from exc
            if (
                bound_snapshot.snapshot_hash != self._snapshot.snapshot_hash
                or bound_snapshot.suite != self._snapshot.suite
            ):
                raise ExperimentError(
                    f"Task snapshot artifact changed on resume for Run {context.run.run_id}"
                )
            return True
        return False

    def _validate_execution_binding(self, context: _RunContext) -> None:
        """Fail closed if resume would move a Run across replicas/resources."""
        operation_id = f"run:{context.run.run_id}:config"
        existing_execution: Mapping[str, JsonValue] | None = None
        for envelope in context.store.iter_events():
            if (
                envelope.event_type is EventType.CONFIG_RESOLVED
                and str(envelope.event.operation_id) == operation_id
            ):
                raw_execution = envelope.event.payload.get("execution")
                if isinstance(raw_execution, dict):
                    existing_execution = raw_execution
                break
        if existing_execution is None:
            return
        existing_replica = existing_execution.get("runtime_replica_id")
        if existing_replica != context.runtime_replica_id:
            raise ExperimentError(
                f"runtime replica changed on resume for Run {context.run.run_id}: "
                f"{existing_replica!r} != {context.runtime_replica_id!r}"
            )
        existing_resources = existing_execution.get("resource_requirements", [])
        current_resources = [
            request.model_dump(mode="json") for request in context.resource_requirements
        ]
        if existing_resources != current_resources:
            raise ExperimentError(
                f"Run resource requirements changed on resume for Run {context.run.run_id}"
            )
        existing_checkpoint_policy = existing_execution.get("checkpoint_policy")
        if (
            existing_checkpoint_policy is not None
            and existing_checkpoint_policy != self._deps.checkpoint_policy
        ):
            raise ExperimentError(
                f"checkpoint policy changed on resume for Run {context.run.run_id}: "
                f"{existing_checkpoint_policy!r} != {self._deps.checkpoint_policy!r}"
            )
        existing_seed_hash = existing_execution.get(
            "memory_seed_contract_hash",
            existing_execution.get("memory_seed_manifest_hash"),
        )
        current_seed_hash = (
            None if context.memory_seed is None else context.memory_seed.contract_hash
        )
        if existing_seed_hash != current_seed_hash:
            raise ExperimentError(f"Memory seed changed on resume for Run {context.run.run_id}")

    def _run_episode(
        self,
        context: _RunContext,
        scheduled: ScheduledEpisode,
        instance: TaskInstance,
        *,
        runtime_factory: RuntimeFactory | None = None,
        reflection_runtime_factory: ReflectionRuntimeFactory | None = None,
    ) -> EpisodeResult:
        return self._make_episode_runner(
            context,
            scheduled,
            instance,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_runtime_factory,
        ).run()

    def _make_episode_runner(
        self,
        context: _RunContext,
        scheduled: ScheduledEpisode,
        instance: TaskInstance,
        *,
        store: SQLiteEventStore | None = None,
        artifacts: FilesystemArtifactStore | None = None,
        embedder: QueryEmbedder | None = None,
        index_config: ExactIndexConfig | None = None,
        profile: MemoryProfile | None = None,
        runtime_factory: RuntimeFactory | None = None,
        reflection_runtime_factory: ReflectionRuntimeFactory | None = None,
        commit_only: bool = False,
    ) -> EpisodeRunner:
        selected_store = store or context.store
        selected_artifacts = artifacts or context.artifacts
        selected_embedder = embedder or context.embedder
        selected_index_config = index_config or context.index_config
        selected_profile = profile or context.profile
        spec = EpisodeSpec(
            run_id=context.run.run_id,
            suite_id=self._snapshot.suite.suite_id,
            instance_id=InstanceId(scheduled.instance_id),
            epoch_index=scheduled.epoch_index,
            episode_index=scheduled.episode_index,
            seed=scheduled.seed,
        )
        environment = self._suite.create_environment(instance, spec)
        try:
            runtime: AgentRuntime | None = None
            reflection_runtime: AgentRuntime | None = None
            if not commit_only:
                selected_runtime_factory = runtime_factory or self._deps.runtime_factory
                runtime = selected_runtime_factory(scheduled, instance)
                self._validate_runtime(context.arm, runtime)
                if isinstance(selected_profile.former, ReflectiveFormer):
                    reflection_factory = (
                        reflection_runtime_factory or self._deps.reflection_runtime_factory
                    )
                    if reflection_factory is None:
                        raise ExperimentError(
                            "reflective Former requires ExperimentDeps.reflection_runtime_factory"
                        )
                    reflection_runtime = reflection_factory(scheduled, instance)
                    self._validate_runtime(context.arm, reflection_runtime)
            budget = Budget.model_validate(
                dict(_mapping(context.arm.resolved_config.get("budget"), "budget"))
            )
            runtime_config = _mapping(context.arm.resolved_config.get("runtime"), "runtime")
            session_value = runtime_config.get("session_policy")
            session_policy = (
                SessionPolicy()
                if session_value is None
                else SessionPolicy.model_validate(
                    dict(_mapping(session_value, "runtime.session_policy"))
                )
            )
            if not session_policy.fresh_session:
                raise ExperimentError("formal ExperimentRunner requires fresh_session=true")
            resource_refs_value = runtime_config.get("resource_refs", [])
            if not isinstance(resource_refs_value, list) or not all(
                isinstance(value, str) and value for value in resource_refs_value
            ):
                raise ExperimentError("runtime.resource_refs must be a list of non-empty strings")
            runtime_resource_refs = [str(value) for value in resource_refs_value]
            memory_config = _mapping(context.arm.resolved_config.get("memory"), "memory")
            injection_value = memory_config.get("injection_budget")
            injection_budget = (
                None
                if injection_value is None
                else InjectionBudget.model_validate(
                    dict(_mapping(injection_value, "memory.injection_budget"))
                )
            )
            learning_budget_value = memory_config.get("learning_budget")
            learning_budget = (
                budget
                if learning_budget_value is None
                else Budget.model_validate(
                    dict(_mapping(learning_budget_value, "memory.learning_budget"))
                )
            )
            deps_kwargs: dict[str, Any] = {}
            if self._deps.monotonic is not None:
                deps_kwargs["monotonic"] = self._deps.monotonic
            episode_deps = EpisodeDeps(
                store=selected_store,
                artifacts=selected_artifacts,
                profile=selected_profile,
                embedder=selected_embedder,
                index_config=selected_index_config,
                injection_budget=injection_budget,
                reward_mapper=self._deps.reward_mapper,
                checkpoint_dir=(
                    context.checkpoint_path if self._deps.checkpoint_policy == "episode" else None
                ),
                reflection_runtime=reflection_runtime,
                wall_time=self._deps.wall_time,
                extra=(
                    {}
                    if self._deps.run_continuation is None
                    else {
                        "run_continuation_id": self._deps.run_continuation.continuation_id,
                    }
                ),
                **deps_kwargs,
            )
            episode_runner = EpisodeRunner(
                episode_deps,
                run=context.run,
                suite_ref=self._snapshot.suite,
                instance_id=scheduled.instance_id,
                epoch_index=scheduled.epoch_index,
                episode_index=scheduled.episode_index,
                episode_id=scheduled.episode_id,
                decision_point_id=scheduled.decision_point_id,
                seed=scheduled.seed,
                environment=environment,
                runtime=runtime,
                budget=budget,
                learning_budget=learning_budget,
                session_policy=session_policy,
                runtime_resource_refs=runtime_resource_refs,
            )
        except BaseException:
            environment.close()
            raise
        return episode_runner

    def _validate_runtime(self, arm: ResolvedArm, runtime: AgentRuntime) -> None:
        runtime_config = _mapping(arm.resolved_config.get("runtime"), "runtime")
        expected_id = runtime_config.get("plugin_id")
        if expected_id != runtime.manifest.plugin_id:
            raise ExperimentError(
                f"runtime plugin mismatch for arm {arm.arm_id!r}: "
                f"expected {expected_id!r}, got {runtime.manifest.plugin_id!r}"
            )
        expected_version = runtime_config.get("version")
        if expected_version is not None and expected_version != runtime.manifest.version:
            raise ExperimentError(f"runtime version mismatch for arm {arm.arm_id!r}")

    def _event(
        self,
        context: _RunContext,
        event_type: EventType,
        operation_id: str,
        payload: dict[str, Any],
    ) -> Event:
        return Event(
            event_id=EventId(new_id()),
            operation_id=OperationId(operation_id),
            event_type=event_type,
            run_id=str(context.run.run_id),
            episode_id=None,
            wall_time=self._deps.wall_time(),
            payload=payload,
        )


def _mapping(value: JsonValue | None, name: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, dict):
        raise ExperimentError(f"resolved config field {name!r} must be an object")
    return value
