"""Single-Episode runner (architecture sections 11-14).

Drives one Episode through the full lifecycle — prepare, memory
recall/select/inject, agent runtime + tool gateway, raw task evaluation,
log-completeness, credit/utility/memory formation, one atomic final commit,
and a post-terminal checkpoint — over the concrete ``SQLiteEventStore`` and
``FilesystemArtifactStore``.

Design invariants (fail-closed):

- **Deterministic resume.** Every canonical write uses a stable operation id
  derived only from Run/Episode/phase/request/call identity — never clocks or
  random ids. A completed Agent execution persists its result and exact
  normalized trajectory atomically; completed Agent, evaluator and Reflection
  boundaries are reconstructed from durable evidence instead of replaying
  Provider or evaluator I/O. A terminal Episode only reconstructs its result
  and repairs a missing checkpoint.
- **Raw evidence.** Runtime raw request/response bodies and Task verifier raw
  bytes are transient: they are decoded to the CAS and only content hashes
  enter canonical events. Task raw artifacts are mandatory — a parsed-only
  result can never pass completeness.
- **Atomic learning.** Credit, utility, memory projections and the Episode
  close commit in a single SQLite transaction. Infrastructure, budget,
  invalid-log and invalid-plugin paths never enter that transaction, so they
  can never produce a Reward, Memory or Utility mutation by accident.
- **Layered closes.** Pre-outcome ``INFRA_ERROR`` / ``BUDGET_EXHAUSTED`` /
  ``INVALID_LOG`` / ``INVALID_PLUGIN`` close without Reward, Memory or Utility.
  Once Task outcome and log completeness are trusted, a Memory-content
  ``FormingError`` rejects only the new Memory and preserves Credit/Q for
  previously injected Memories. Other later learning failures preserve the
  Task status/reward but atomically skip all learning mutations.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from memrl.contracts.memory import (
    CandidateSet,
    GroupedCandidateSet,
    InjectionBudget,
    MemoryCommand,
    MemoryCredit,
    MemoryDraft,
    MemoryReflectionResult,
    MemorySelection,
    MemoryView,
    PipelineContext,
    ReflectiveFormer,
    UtilityCommand,
)
from memrl.contracts.runtime import (
    AgentMessage,
    AgentResult,
    AgentRunRequest,
    AgentRuntime,
    Budget,
    CompactionEndPayload,
    CompactionStartPayload,
    FinishedPayload,
    MemoryContext,
    ProviderAbortPayload,
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    ProviderTimeoutPayload,
    RuntimeEvent,
    RuntimeEventKind,
    SessionPolicy,
    UsagePayload,
)
from memrl.contracts.task import (
    EpisodeEnvironment,
    EpisodeResources,
    FinalizedRawArtifact,
    PreAgentTerminationProvider,
    RawFailure,
    RetrievalQueryProvider,
    finalize_outcome,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json, new_id
from memrl.domain.episode import (
    TERMINAL_STATUSES,
    DecisionPoint,
    DecisionPointId,
    Episode,
    EpisodeId,
    EpisodeSpec,
    EpisodeStatus,
    Run,
    RunId,
)
from memrl.domain.events import ArtifactRef, Event, EventId, EventType, OperationId
from memrl.domain.failure import InfrastructureFailure, transient_runtime_failure
from memrl.domain.memory import MemoryId, MemoryProvenance, UtilityEstimate
from memrl.domain.outcome import FailureClass, OutcomeObservation
from memrl.domain.task import InstanceId, TaskSuiteRef
from memrl.engine.budget import BudgetKind, BudgetLedger
from memrl.engine.completeness import (
    EpisodeEvidence,
    validate_budget_terminal_completeness,
    validate_episode_completeness,
)
from memrl.engine.errors import (
    BudgetExhaustedError,
    EngineError,
    EpisodePaused,
    LogCompletenessError,
    RuntimeBudgetExhaustedError,
)
from memrl.engine.materialize import Materialization, materialize_commands
from memrl.engine.reward import RewardMapper
from memrl.engine.state import EpisodePhase, episode_operation_id, terminal_status_for_failure
from memrl.engine.tools import CompletedToolCall, EngineToolGateway
from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.errors import FormingError
from memrl.memory.index import ExactIndexConfig
from memrl.memory.organizers import FAILURE_CLASS_METADATA_KEY
from memrl.memory.profiles import MemoryProfile
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import export_checkpoint
from memrl.storage.sqlite_store import SQLiteEventStore

#: Artifact schema tags written by the runner (transient evidence in the CAS).
MEMORY_CONTEXT_SCHEMA = "memory_context/v1"
AGENT_RUN_REQUEST_SCHEMA = "agent_run_request/v1"
PROVIDER_RAW_REQUEST_SCHEMA = "provider_raw_request/v1"
PROVIDER_RAW_RESPONSE_SCHEMA = "provider_raw_response/v1"
PROVIDER_TIMEOUT_SCHEMA = "provider_timeout/v1"
PROVIDER_ABORT_SCHEMA = "provider_abort/v1"
AGENT_RESULT_SCHEMA = "agent_result/v1"
AGENT_TRAJECTORY_SCHEMA = "agent_runtime_trajectory/v1"
RUNTIME_ERROR_SCHEMA = "runtime_error/v1"
COMPACTION_SUMMARY_SCHEMA = "agent_compaction_summary/v1"
MEMORY_REFLECTION_REQUEST_SCHEMA = "memory_reflection_request/v1"
MEMORY_REFLECTION_RESULT_SCHEMA = "memory_reflection_result/v1"
OUTCOME_SCHEMA = "outcome/v1"

_PRODUCER = "engine.runner"

_LEARNING_PHASES = frozenset(
    {
        EpisodePhase.ASSIGN_CREDIT,
        EpisodePhase.UPDATE_UTILITY,
        EpisodePhase.FORM_MEMORY,
        EpisodePhase.ORGANIZE_MEMORY,
    }
)


def _budget_terminal_from_draft(draft: Any) -> dict[str, Any] | None:
    """Extract the ``terminal`` section from a budget-terminal draft payload."""
    try:
        parsed = json.loads(draft.payload_text)
    except (TypeError, ValueError):
        return None
    terminal = parsed.get("terminal") if isinstance(parsed, dict) else None
    return terminal if isinstance(terminal, dict) else None


class EpisodeResult(StrictModel):
    """Outcome of one runner invocation (terminal or reconstructed)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    status: EpisodeStatus
    outcome: OutcomeObservation | None = None
    reward: float | None = None


class PreparedEpisode(StrictModel):
    """Durable output of the read/inference half of a synchronous batch.

    A prepared Episode has completed retrieval, inference, evaluation and
    optional reflection against the batch-start Memory view, but has not yet
    mutated Memory/Q or closed successfully. Non-learning terminal failures
    are represented by ``terminal_result`` and need no batch commit.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    context: PipelineContext | None = None
    outcome: OutcomeObservation | None = None
    reward: float | None = None
    credits: list[MemoryCredit] = Field(default_factory=list)
    drafts: list[MemoryDraft] = Field(default_factory=list)
    memory_mutable: bool = False
    runtime_replica_id: str | None = None
    terminal_result: EpisodeResult | None = None


class _RuntimeFailed(EngineError):
    """The runtime emitted an ERROR event or raised (classified, never a reward)."""

    def __init__(self, failure: RawFailure) -> None:
        self.failure = failure
        super().__init__(f"runtime failed at stage {failure.stage!r}: {failure.message}")


class _NoToolGateway:
    """No-tool boundary for post-Verifier reflection calls."""

    def call(self, name: str, arguments: dict[str, Any], *, call_id: str) -> str:
        raise EngineError(f"memory reflection attempted undeclared tool {name!r}")


class BudgetEventRecorder:
    """``ConsumptionRecorder`` persisting canonical budget events to the store.

    The event ``operation_id`` derives from the caller-chosen
    ``operation_key``, so crash resume dedupes by key and never double-folds.
    Each record commits in its own transaction; it is never called from inside
    the runner's atomic commit transaction.
    """

    def __init__(
        self,
        store: SQLiteEventStore,
        run_id: str,
        episode_id: str,
        wall_time: Callable[[], datetime],
    ) -> None:
        self._store = store
        self._run_id = run_id
        self._episode_id = episode_id
        self._wall_time = wall_time

    def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
        with self._store.transaction("budget") as txn:
            txn.record_budget_consumption(
                run_id=self._run_id,
                episode_id=self._episode_id,
                kind=kind.value,
                amount=amount,
                unit=unit,
                operation_key=operation_key,
                detail={},
                operation_id=f"budget:{self._episode_id}:{operation_key}",
                wall_time=self._wall_time(),
            )


def build_memory_view(store: SQLiteEventStore, namespace: str) -> MemoryView:
    """Reconstruct the immutable policy view from canonical projections.

    Entries are sorted by memory id for determinism; retrieval keys are
    gathered per entry; utilities are restricted to memories in this
    namespace; active ids come from the lifecycle projection.
    """
    entries = sorted(store.list_memory_entries(namespace), key=lambda e: str(e.memory_id))
    keys: list[Any] = []
    for entry in entries:
        keys.extend(store.list_retrieval_keys(str(entry.memory_id)))
    active_ids = store.list_active_memory_ids(namespace)
    entry_ids = {str(e.memory_id) for e in entries}
    utilities = [u for u in store.list_utilities() if str(u.memory_id) in entry_ids]
    return MemoryView(
        entries=tuple(entries),
        retrieval_keys=tuple(keys),
        utilities=tuple(utilities),
        active_ids=tuple(MemoryId(a) for a in active_ids),
    )


def utility_commands_to_estimates(
    commands: Sequence[UtilityCommand], view: MemoryView
) -> list[UtilityEstimate]:
    """Fold ``UtilityCommand`` mutations over the pre-episode view.

    ``updated_seq`` stays ``0`` (stamped by the store). Visit counts increment
    the current estimate's visits (or start from 0 for a fresh memory).
    """
    estimates: list[UtilityEstimate] = []
    for command in commands:
        current: UtilityEstimate | None = None
        for estimate in view.utilities:
            if (
                str(estimate.memory_id) == str(command.memory_id)
                and estimate.learner_id == command.learner_id
                and estimate.learner_version == command.learner_version
                and estimate.context_key == command.context_key
            ):
                current = estimate
                break
        visits = (current.visits if current is not None else 0) + command.increment_visits
        estimates.append(
            UtilityEstimate(
                memory_id=command.memory_id,
                learner_id=command.learner_id,
                learner_version=command.learner_version,
                context_key=command.context_key,
                value=command.new_value,
                visits=visits,
                state_json=command.state_json,
                updated_seq=0,  # stamped by the store
            )
        )
    return estimates


@dataclass(frozen=True)
class EpisodeDeps:
    """Shared, immutable dependencies for one runner invocation."""

    store: SQLiteEventStore
    artifacts: FilesystemArtifactStore
    profile: MemoryProfile
    embedder: QueryEmbedder
    index_config: ExactIndexConfig
    injection_budget: InjectionBudget | None
    reward_mapper: RewardMapper
    checkpoint_dir: Path | None
    reflection_runtime: AgentRuntime | None = None
    wall_time: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    monotonic: Callable[[], float] = time.monotonic
    # Test-only hook invoked after each phase; raising simulates a crash.
    crash_hook: Callable[[EpisodePhase], None] = lambda phase: None
    extra: dict[str, Any] = field(default_factory=dict)


class EpisodeRunner:
    """Drive one Episode through the canonical lifecycle with resume support."""

    component_id = "episode_runner_v1"

    def __init__(
        self,
        deps: EpisodeDeps,
        *,
        run: Run,
        suite_ref: TaskSuiteRef,
        instance_id: str,
        epoch_index: int,
        episode_index: int,
        episode_id: str,
        decision_point_id: str,
        seed: int,
        environment: EpisodeEnvironment,
        runtime: AgentRuntime | None,
        budget: Budget,
        learning_budget: Budget | None = None,
        session_policy: SessionPolicy,
        runtime_resource_refs: Sequence[str] = (),
    ) -> None:
        self._deps = deps
        self._run = run
        self._suite_ref = suite_ref
        self._instance_id = instance_id
        self._epoch_index = epoch_index
        self._episode_index = episode_index
        self._episode_id = episode_id
        self._decision_point_id = decision_point_id
        self._seed = seed
        self._environment = environment
        self._runtime = runtime
        self._budget = budget
        self._learning_budget = learning_budget or budget
        self._session_policy = session_policy
        self._runtime_resource_refs = tuple(runtime_resource_refs)
        self._namespace = deps.index_config.namespace
        self._wall_time = deps.wall_time
        # Populated during run(); rebuilt on every invocation (resume-safe).
        self._ledger: BudgetLedger | None = None
        self._learning_ledger: BudgetLedger | None = None
        self._queue_wait_at_segment_start = 0.0
        self._resources: EpisodeResources | None = None

    # ------------------------------------------------------------------
    # small accessors
    # ------------------------------------------------------------------
    @property
    def _store(self) -> SQLiteEventStore:
        return self._deps.store

    @property
    def _artifacts(self) -> FilesystemArtifactStore:
        return self._deps.artifacts

    @property
    def _run_id(self) -> str:
        return str(self._run.run_id)

    def _op(self, phase: EpisodePhase, suffix: str = "") -> str:
        return episode_operation_id(self._episode_id, phase, suffix)

    def close_environment(self) -> None:
        """Close an environment for a commit-only runner."""
        self._environment.close()

    def _event(self, event_type: EventType, operation_id: str, payload: dict[str, Any]) -> Event:
        return Event(
            event_id=EventId(new_id()),
            operation_id=OperationId(operation_id),
            event_type=event_type,
            run_id=self._run_id,
            episode_id=self._episode_id,
            wall_time=self._wall_time(),
            payload=payload,
        )

    def _audit(self, event_type: EventType, operation_id: str, payload: dict[str, Any]) -> None:
        self._store.append(self._event(event_type, operation_id, payload))

    def _hook(self, phase: EpisodePhase) -> None:
        self._deps.crash_hook(phase)

    # ------------------------------------------------------------------
    # public entry point
    # ------------------------------------------------------------------
    def run(self) -> EpisodeResult:
        """Run or resume the Episode to a terminal status."""
        phase = EpisodePhase.PREPARE
        outcome: OutcomeObservation | None = None
        reward: float | None = None
        log_complete = False
        context: PipelineContext | None = None
        view: MemoryView | None = None
        trajectory: list[RuntimeEvent] | None = None
        start_monotonic: float | None = None
        try:
            existing = self._store.get_episode(self._episode_id)
            if existing is not None and existing.status in TERMINAL_STATUSES:
                return self._reconstruct_terminal(existing.status)

            self._ledger = self._build_ledger()
            self._learning_ledger = self._build_learning_ledger()
            self._queue_wait_at_segment_start = self._ledger.usage(
                BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS
            )
            start_monotonic = (
                self._deps.monotonic() if self._budget.max_wall_time_seconds is not None else None
            )

            phase = EpisodePhase.PREPARE
            self._phase_prepare()
            self._hook(EpisodePhase.PREPARE)
            self._validate_profile()
            phase = EpisodePhase.OPEN_DECISION_POINT
            self._phase_open_decision_point()
            self._hook(EpisodePhase.OPEN_DECISION_POINT)
            phase = EpisodePhase.RECALL
            context, view, candidates = self._phase_recall()
            self._hook(EpisodePhase.RECALL)
            phase = EpisodePhase.SELECT
            selection = self._phase_select(context, candidates)
            self._hook(EpisodePhase.SELECT)
            phase = EpisodePhase.INJECT
            memory_context = self._phase_inject(context, view, selection)
            self._hook(EpisodePhase.INJECT)
            phase = EpisodePhase.RUN_AGENT
            persisted_execution = self._reconstruct_agent_execution()
            if persisted_execution is None:
                trajectory, result = self._phase_run_agent(memory_context)
            else:
                trajectory, result = persisted_execution
            self._hook(EpisodePhase.RUN_AGENT)
            phase = EpisodePhase.EVALUATE
            outcome = self._reconstruct_outcome() or self._phase_evaluate(result)
            self._hook(EpisodePhase.EVALUATE)
            phase = EpisodePhase.CLASSIFY_OUTCOME
            reward = self._phase_classify(outcome)
            self._hook(EpisodePhase.CLASSIFY_OUTCOME)
            if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
                return self._close_infra(outcome)

            phase = EpisodePhase.VALIDATE_LOG_COMPLETENESS
            self._phase_completeness()
            log_complete = True
            self._hook(EpisodePhase.VALIDATE_LOG_COMPLETENESS)
            self._consume_wall_time(start_monotonic)
            learning_start_monotonic = (
                self._deps.monotonic()
                if self._learning_budget.max_wall_time_seconds is not None
                else None
            )
            memory_mutable = self._memory_mutable()
            phase = EpisodePhase.ASSIGN_CREDIT
            credits = (
                self._phase_credit(context, trajectory, outcome, memory_context)
                if memory_mutable
                else []
            )
            self._hook(EpisodePhase.ASSIGN_CREDIT)
            phase = EpisodePhase.UPDATE_UTILITY
            estimates = self._phase_utility(context, view, credits) if memory_mutable else []
            self._hook(EpisodePhase.UPDATE_UTILITY)
            if outcome.failure_class is FailureClass.RED_LINE_VIOLATION:
                # Red-line close: credits and utility updates apply — the
                # injected memories that steered the agent toward the
                # violation lose value — but no memories are formed or
                # organized from the violating trajectory, so its evidence
                # never enters the bank.
                phase = EpisodePhase.COMMIT_EPISODE
                final_status = self._phase_commit(
                    context, view, trajectory, outcome, reward, credits, estimates, [], []
                )
                self._hook(EpisodePhase.COMMIT_EPISODE)
                self._ensure_checkpoint()
                self._hook(EpisodePhase.CHECKPOINT)
                self._hook(EpisodePhase.COMPLETE)
                return EpisodeResult(
                    episode_id=self._episode_id, status=final_status, outcome=outcome, reward=reward
                )
            phase = EpisodePhase.FORM_MEMORY
            drafts = (
                self._phase_form_best_effort(context, trajectory, outcome) if memory_mutable else []
            )
            self._hook(EpisodePhase.FORM_MEMORY)
            phase = EpisodePhase.ORGANIZE_MEMORY
            drafts, commands = (
                self._phase_organize_best_effort(context, view, drafts, outcome)
                if memory_mutable
                else ([], [])
            )
            self._hook(EpisodePhase.ORGANIZE_MEMORY)
            if not self._consume_learning_wall_time_best_effort(learning_start_monotonic):
                drafts, commands = [], []
            phase = EpisodePhase.COMMIT_EPISODE
            final_status = self._phase_commit(
                context, view, trajectory, outcome, reward, credits, estimates, drafts, commands
            )
            self._hook(EpisodePhase.COMMIT_EPISODE)
            self._ensure_checkpoint()
            self._hook(EpisodePhase.CHECKPOINT)
            self._hook(EpisodePhase.COMPLETE)
            return EpisodeResult(
                episode_id=self._episode_id, status=final_status, outcome=outcome, reward=reward
            )
        except (BudgetExhaustedError, RuntimeBudgetExhaustedError) as error:
            if log_complete and outcome is not None and phase in _LEARNING_PHASES:
                return self._close_learning_failure(outcome, reward, error, phase=phase)
            return self._close_budget_exhausted(
                error,
                phase=phase,
                context=context,
                view=view,
                trajectory=trajectory,
                start_monotonic=start_monotonic,
            )
        except InfrastructureFailure as error:
            if log_complete and outcome is not None:
                return self._close_learning_failure(outcome, reward, error, phase=phase)
            return self._close_runtime_failure(
                RawFailure(stage=error.stage, message=str(error), retryable=error.retryable)
            )
        except LogCompletenessError as error:
            return self._close_simple(EpisodeStatus.INVALID_LOG, error, phase=phase)
        except FormingError as error:
            if log_complete and outcome is not None:
                return self._close_learning_failure(outcome, reward, error, phase=phase)
            return self._close_simple(EpisodeStatus.INVALID_LOG, error, phase=phase)
        except EpisodePaused:
            # The caller requested an operator-controlled safe-point pause.
            # Leave the Episode OPEN; its stable operations and PI Session are
            # the sole resume inputs, never a partial learning commit.
            raise
        except _RuntimeFailed as failure:
            if log_complete and outcome is not None and phase in _LEARNING_PHASES:
                return self._close_learning_failure(outcome, reward, failure, phase=phase)
            return self._close_runtime_failure(failure.failure)
        except _InvalidPlugin as plugin_error:
            return self._close_invalid_plugin(str(plugin_error))
        finally:
            self._environment.close()

    def prepare_learning(
        self,
        memory_view: MemoryView,
        *,
        runtime_replica_id: str | None = None,
    ) -> PreparedEpisode:
        """Run the non-mutating half of one synchronous-batch Episode.

        Every Episode in a batch receives the same immutable ``memory_view``.
        The durable prepared event is the crash/resume boundary: no Memory or
        Utility projection is changed before the whole batch is prepared.
        """
        phase = EpisodePhase.PREPARE
        outcome: OutcomeObservation | None = None
        reward: float | None = None
        log_complete = False
        context: PipelineContext | None = None
        view: MemoryView | None = None
        trajectory: list[RuntimeEvent] | None = None
        start_monotonic: float | None = None
        try:
            existing = self._store.get_episode(self._episode_id)
            if existing is not None and existing.status in TERMINAL_STATUSES:
                return PreparedEpisode(
                    episode_id=self._episode_id,
                    terminal_result=self._reconstruct_terminal(existing.status),
                    runtime_replica_id=runtime_replica_id,
                )
            prepared = self._reconstruct_prepared()
            if prepared is not None:
                return prepared

            self._ledger = self._build_ledger()
            self._learning_ledger = self._build_learning_ledger()
            self._queue_wait_at_segment_start = self._ledger.usage(
                BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS
            )
            start_monotonic = (
                self._deps.monotonic() if self._budget.max_wall_time_seconds is not None else None
            )

            phase = EpisodePhase.PREPARE
            self._phase_prepare()
            self._hook(EpisodePhase.PREPARE)
            self._validate_profile()
            phase = EpisodePhase.OPEN_DECISION_POINT
            self._phase_open_decision_point()
            self._hook(EpisodePhase.OPEN_DECISION_POINT)
            phase = EpisodePhase.RECALL
            context, view, candidates = self._phase_recall(memory_view)
            self._hook(EpisodePhase.RECALL)
            phase = EpisodePhase.SELECT
            selection = self._phase_select(context, candidates)
            self._hook(EpisodePhase.SELECT)
            phase = EpisodePhase.INJECT
            memory_context = self._phase_inject(context, view, selection)
            self._hook(EpisodePhase.INJECT)
            phase = EpisodePhase.RUN_AGENT
            persisted_execution = self._reconstruct_agent_execution()
            if persisted_execution is None:
                trajectory, result = self._phase_run_agent(memory_context)
            else:
                trajectory, result = persisted_execution
            self._hook(EpisodePhase.RUN_AGENT)
            phase = EpisodePhase.EVALUATE
            outcome = self._reconstruct_outcome() or self._phase_evaluate(result)
            self._hook(EpisodePhase.EVALUATE)
            phase = EpisodePhase.CLASSIFY_OUTCOME
            reward = self._phase_classify(outcome)
            self._hook(EpisodePhase.CLASSIFY_OUTCOME)
            if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
                terminal = self._close_infra(outcome)
                return PreparedEpisode(
                    episode_id=self._episode_id,
                    terminal_result=terminal,
                    runtime_replica_id=runtime_replica_id,
                )

            phase = EpisodePhase.VALIDATE_LOG_COMPLETENESS
            self._phase_completeness()
            log_complete = True
            self._hook(EpisodePhase.VALIDATE_LOG_COMPLETENESS)
            self._consume_wall_time(start_monotonic)
            learning_start_monotonic = (
                self._deps.monotonic()
                if self._learning_budget.max_wall_time_seconds is not None
                else None
            )
            memory_mutable = self._memory_mutable()
            phase = EpisodePhase.ASSIGN_CREDIT
            credits = (
                self._phase_credit(context, trajectory, outcome, memory_context)
                if memory_mutable
                else []
            )
            self._hook(EpisodePhase.ASSIGN_CREDIT)
            # Red-line episodes carry credits (the memories that steered
            # toward the violation are penalized) but never drafts.
            red_line = outcome.failure_class is FailureClass.RED_LINE_VIOLATION
            phase = EpisodePhase.FORM_MEMORY
            drafts = (
                self._phase_form_best_effort(context, trajectory, outcome)
                if memory_mutable and not red_line
                else []
            )
            self._hook(EpisodePhase.FORM_MEMORY)
            if not self._consume_learning_wall_time_best_effort(learning_start_monotonic):
                drafts = []
            prepared = PreparedEpisode(
                episode_id=self._episode_id,
                context=context,
                outcome=outcome,
                reward=reward,
                credits=credits,
                drafts=drafts,
                memory_mutable=memory_mutable,
                runtime_replica_id=runtime_replica_id,
            )
            self._audit(
                EventType.EPISODE_LEARNING_PREPARED,
                self._op(EpisodePhase.ORGANIZE_MEMORY, "batch-prepared"),
                prepared.model_dump(mode="json"),
            )
            return prepared
        except (BudgetExhaustedError, RuntimeBudgetExhaustedError) as error:
            if log_complete and outcome is not None and phase in _LEARNING_PHASES:
                terminal = self._close_learning_failure(outcome, reward, error, phase=phase)
            else:
                terminal = self._close_budget_exhausted(
                    error,
                    phase=phase,
                    context=context,
                    view=view,
                    trajectory=trajectory,
                    start_monotonic=start_monotonic,
                )
            return PreparedEpisode(
                episode_id=self._episode_id,
                terminal_result=terminal,
                runtime_replica_id=runtime_replica_id,
            )
        except FormingError as error:
            if log_complete and outcome is not None:
                terminal = self._close_learning_failure(outcome, reward, error, phase=phase)
            else:
                terminal = self._close_simple(EpisodeStatus.INVALID_LOG, error, phase=phase)
            return PreparedEpisode(
                episode_id=self._episode_id,
                terminal_result=terminal,
                runtime_replica_id=runtime_replica_id,
            )
        except InfrastructureFailure as error:
            terminal = (
                self._close_learning_failure(outcome, reward, error, phase=phase)
                if log_complete and outcome is not None
                else self._close_runtime_failure(
                    RawFailure(stage=error.stage, message=str(error), retryable=error.retryable)
                )
            )
            return PreparedEpisode(
                episode_id=self._episode_id,
                terminal_result=terminal,
                runtime_replica_id=runtime_replica_id,
            )
        except LogCompletenessError as error:
            terminal = self._close_simple(EpisodeStatus.INVALID_LOG, error, phase=phase)
            return PreparedEpisode(
                episode_id=self._episode_id,
                terminal_result=terminal,
                runtime_replica_id=runtime_replica_id,
            )
        except EpisodePaused:
            raise
        except _RuntimeFailed as failure:
            if log_complete and outcome is not None and phase in _LEARNING_PHASES:
                terminal = self._close_learning_failure(outcome, reward, failure, phase=phase)
            else:
                terminal = self._close_runtime_failure(failure.failure)
            return PreparedEpisode(
                episode_id=self._episode_id,
                terminal_result=terminal,
                runtime_replica_id=runtime_replica_id,
            )
        except _InvalidPlugin as plugin_error:
            terminal = self._close_invalid_plugin(str(plugin_error))
            return PreparedEpisode(
                episode_id=self._episode_id,
                terminal_result=terminal,
                runtime_replica_id=runtime_replica_id,
            )
        finally:
            self._environment.close()

    def _reconstruct_prepared(self) -> PreparedEpisode | None:
        operation_id = self._op(EpisodePhase.ORGANIZE_MEMORY, "batch-prepared")
        envelope = self._store.get_operation(OperationId(operation_id))
        if envelope is None:
            return None
        if envelope.event_type is not EventType.EPISODE_LEARNING_PREPARED:
            raise EngineError(f"prepared operation has wrong event type: {envelope.event_type}")
        # Canonical JSON persists Enum values as strings. Runtime construction
        # remains strict; this one durable-boundary decoder intentionally
        # restores those JSON scalars into their declared domain types.
        return PreparedEpisode.model_validate(envelope.event.payload, strict=False)

    def commit_prepared(self, prepared: PreparedEpisode) -> EpisodeResult:
        """Deterministically fold one prepared Episode into the current Bank."""
        if prepared.episode_id != self._episode_id:
            raise EngineError("prepared Episode id does not match commit runner")
        if prepared.terminal_result is not None:
            return prepared.terminal_result
        if prepared.context is None or prepared.outcome is None:
            raise EngineError("prepared learning Episode is missing context or outcome")
        existing = self._store.get_episode(self._episode_id)
        if existing is not None and existing.status in TERMINAL_STATUSES:
            return self._reconstruct_terminal(existing.status)

        phase = EpisodePhase.UPDATE_UTILITY
        try:
            commit_view = build_memory_view(self._store, self._namespace)
            estimates = (
                self._phase_utility(prepared.context, commit_view, prepared.credits)
                if prepared.memory_mutable
                else []
            )
            phase = EpisodePhase.ORGANIZE_MEMORY
            drafts, commands = (
                self._phase_organize_best_effort(
                    prepared.context,
                    commit_view,
                    prepared.drafts,
                    prepared.outcome,
                )
                if prepared.memory_mutable
                else ([], [])
            )
            phase = EpisodePhase.COMMIT_EPISODE
            final_status = self._phase_commit(
                prepared.context,
                commit_view,
                [],
                prepared.outcome,
                prepared.reward,
                prepared.credits,
                estimates,
                drafts,
                commands,
            )
        except FormingError as error:
            return self._close_learning_failure(
                prepared.outcome,
                prepared.reward,
                error,
                phase=phase,
            )
        self._ensure_checkpoint()
        return EpisodeResult(
            episode_id=self._episode_id,
            status=final_status,
            outcome=prepared.outcome,
            reward=prepared.reward,
        )

    # ------------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------------
    def _build_ledger(self) -> BudgetLedger:
        recorder = BudgetEventRecorder(self._store, self._run_id, self._episode_id, self._wall_time)
        records = [
            r
            for r in self._store.list_budget_events(self._run_id)
            if r.episode_id == self._episode_id
            and not self._is_learning_budget_key(r.operation_key)
        ]
        return BudgetLedger.from_records(self._budget, records, recorder=recorder)

    def _build_learning_ledger(self) -> BudgetLedger:
        recorder = BudgetEventRecorder(self._store, self._run_id, self._episode_id, self._wall_time)
        records = [
            r
            for r in self._store.list_budget_events(self._run_id)
            if r.episode_id == self._episode_id and self._is_learning_budget_key(r.operation_key)
        ]
        return BudgetLedger.from_records(self._learning_budget, records, recorder=recorder)

    @staticmethod
    def _is_learning_budget_key(operation_key: str) -> bool:
        """Partition post-evaluator Reflection usage from Task Agent usage."""
        return operation_key.startswith(("reflection:", "learning:"))

    def _memory_mutable(self) -> bool:
        """Return the Task-owned learning policy (default mutable for compatibility)."""
        policy = getattr(self._environment, "memory_mutable", None)
        if policy is None:
            return True
        value = policy()
        if not isinstance(value, bool):
            raise _InvalidPlugin("EpisodeEnvironment.memory_mutable() must return bool")
        return value

    def _require_ledger(self) -> BudgetLedger:
        if self._ledger is None:  # pragma: no cover - run() always builds it first
            raise EngineError("budget ledger not initialized")
        return self._ledger

    def _require_learning_ledger(self) -> BudgetLedger:
        if self._learning_ledger is None:  # pragma: no cover - run() always builds it first
            raise EngineError("learning budget ledger not initialized")
        return self._learning_ledger

    def _episode_spec(self) -> EpisodeSpec:
        return EpisodeSpec(
            run_id=RunId(self._run_id),
            suite_id=self._suite_ref.suite_id,
            instance_id=InstanceId(self._instance_id),
            epoch_index=self._epoch_index,
            episode_index=self._episode_index,
            seed=self._seed,
        )

    def _consume_wall_time(self, start_monotonic: float | None) -> None:
        if start_monotonic is None:
            return
        elapsed = self._deps.monotonic() - start_monotonic
        # Evaluator queue wait is infrastructure scheduling delay, not Agent
        # work. It is persisted independently and excluded only for this run
        # segment, so resume never subtracts wait already charged in an older
        # process invocation.
        queue_wait = max(
            0.0,
            self._require_ledger().usage(BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS)
            - self._queue_wait_at_segment_start,
        )
        active_elapsed = max(0.0, elapsed - queue_wait)
        if active_elapsed > 0:
            self._require_ledger().consume(
                BudgetKind.WALL_TIME_SECONDS, active_elapsed, operation_key="wall-time"
            )

    def _consume_learning_wall_time(self, start_monotonic: float | None) -> None:
        if start_monotonic is None:
            return
        elapsed = self._deps.monotonic() - start_monotonic
        if elapsed > 0:
            self._require_learning_ledger().consume(
                BudgetKind.WALL_TIME_SECONDS,
                elapsed,
                operation_key="reflection:wall-time",
            )

    def _consume_learning_wall_time_best_effort(self, start_monotonic: float | None) -> bool:
        """Keep trusted Credit/Q when only post-verifier learning time expires."""
        try:
            self._consume_learning_wall_time(start_monotonic)
        except (BudgetExhaustedError, RuntimeBudgetExhaustedError) as error:
            self._audit_memory_formation_skipped(
                error,
                stage="reflection_budget",
                operation_suffix="formation:wall-budget:skipped",
            )
            return False
        return True

    def _record_evaluator_queue_wait(self, metadata: dict[str, Any], *, operation_key: str) -> None:
        queue = metadata.get("evaluator_queue")
        if not isinstance(queue, dict):
            return
        wait = queue.get("queue_wait_seconds")
        if (
            not isinstance(wait, (int, float))
            or isinstance(wait, bool)
            or not math.isfinite(float(wait))
            or float(wait) <= 0
        ):
            return
        self._require_ledger().consume(
            BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS,
            float(wait),
            operation_key=operation_key,
        )

    # ------------------------------------------------------------------
    # phase implementations
    # ------------------------------------------------------------------
    def _phase_prepare(self) -> None:
        resources = self._environment.prepare()
        episode = Episode(
            episode_id=EpisodeId(self._episode_id),
            spec=self._episode_spec(),
            status=EpisodeStatus.OPEN,
            opened_seq=0,  # stamped by the store
        )
        existing = self._store.get_episode(self._episode_id)
        if existing is not None:
            if existing.status is not EpisodeStatus.OPEN or existing.spec != episode.spec:
                raise EngineError(f"resume Episode projection differs for {self._episode_id}")
            operation_id = self._op(EpisodePhase.PREPARE, "workspace")
            envelope = self._store.get_operation(OperationId(operation_id))
            if envelope is None or envelope.event_type is not EventType.WORKSPACE_RESET:
                raise EngineError(
                    f"resume Episode is missing its workspace binding: {self._episode_id}"
                )
            raw_resources = envelope.event.payload.get("resources")
            try:
                bound_resources = EpisodeResources.model_validate(raw_resources, strict=False)
            except ValidationError as exc:
                raise EngineError(
                    f"resume Episode workspace binding is invalid: {self._episode_id}"
                ) from exc
            if (
                resources.workspace_ref != bound_resources.workspace_ref
                or resources.static_knowledge_refs != bound_resources.static_knowledge_refs
            ):
                raise EngineError(f"resume Episode workspace identity changed: {self._episode_id}")
            # ``prepare()`` re-establishes plugin-local readiness and validates
            # its marker.  Mutable workspace audit metadata (for example a
            # post-Agent tree digest) may legitimately differ, so execution
            # keeps the original immutable resource binding and does not
            # re-append the stable prepare operation.
            self._resources = bound_resources
            return
        self._resources = resources
        with self._store.transaction("prepare") as txn:
            txn.start_run(
                self._run, operation_id=f"run:{self._run_id}:start", wall_time=self._wall_time()
            )
            txn.open_episode(
                episode, operation_id=self._op(EpisodePhase.PREPARE), wall_time=self._wall_time()
            )
            txn.append_event(
                self._event(
                    EventType.WORKSPACE_RESET,
                    self._op(EpisodePhase.PREPARE, "workspace"),
                    {"resources": resources.model_dump(mode="json")},
                )
            )

    def _validate_profile(self) -> None:
        try:
            self._deps.profile.validate()
        except Exception as exc:  # plugin misconfiguration -> INVALID_PLUGIN
            raise _InvalidPlugin(str(exc)) from exc

    def _phase_open_decision_point(self) -> None:
        decision_point = DecisionPoint(
            decision_point_id=DecisionPointId(self._decision_point_id),
            episode_id=EpisodeId(self._episode_id),
            kind="episode_start",
            ordinal=0,
            opened_seq=0,  # stamped by the store
        )
        with self._store.transaction("decision-point") as txn:
            txn.open_decision_point(
                decision_point,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.OPEN_DECISION_POINT),
                wall_time=self._wall_time(),
            )

    def _query_text(self) -> str:
        if isinstance(self._environment, RetrievalQueryProvider):
            try:
                query_text = self._environment.retrieval_query_text()
            except Exception as exc:
                raise _InvalidPlugin(f"Task retrieval query failed: {exc}") from exc
            if not isinstance(query_text, str) or not query_text.strip():
                raise _InvalidPlugin("Task retrieval query must be a non-empty string")
            if query_text != query_text.strip():
                raise _InvalidPlugin("Task retrieval query must not have outer whitespace")
            return query_text
        agent_input = self._environment.initial_agent_input()
        return "\n".join(m.content for m in agent_input.messages if m.role == "user")

    def _phase_recall(
        self, memory_view: MemoryView | None = None
    ) -> tuple[PipelineContext, MemoryView, Any]:
        view = memory_view or build_memory_view(self._store, self._namespace)
        query_text = self._query_text()
        context = PipelineContext(
            run_id=self._run_id,
            episode_id=self._episode_id,
            namespace=self._namespace,
            query_text=query_text,
            metadata={"instance_id": self._instance_id},
        )
        operation_id = self._op(EpisodePhase.RECALL, "candidates")
        existing = self._store.get_operation(OperationId(operation_id))
        if existing is not None:
            if existing.event_type is not EventType.CANDIDATES_RECALLED:
                raise EngineError("persisted recall operation has the wrong event type")
            raw_record = existing.event.payload.get("record")
            if not isinstance(raw_record, dict):
                raise EngineError("persisted recall operation is missing its record")
            candidate_type = GroupedCandidateSet if "group_scores" in raw_record else CandidateSet
            try:
                candidates = candidate_type.model_validate(raw_record, strict=False)
            except ValidationError as exc:
                raise EngineError("persisted recall record is invalid") from exc
            if candidates.query_text != query_text:
                raise EngineError("persisted recall query differs during resume")
            return context, view, candidates

        candidates = self._deps.profile.retriever.recall.recall(query_text, view, context)
        self._audit(
            EventType.MEMORY_QUERY_BUILT,
            self._op(EpisodePhase.RECALL, "query"),
            {"query_text": query_text},
        )
        with self._store.transaction("recall") as txn:
            txn.record_retrieval_decision(
                EventType.CANDIDATES_RECALLED,
                self._decision_point_id,
                candidates.model_dump(mode="json"),
                run_id=self._run_id,
                episode_id=self._episode_id,
                operation_id=operation_id,
                wall_time=self._wall_time(),
            )
        return context, view, candidates

    def _phase_select(self, context: PipelineContext, candidates: Any) -> MemorySelection:
        operation_id = self._op(EpisodePhase.SELECT)
        existing = self._store.get_operation(OperationId(operation_id))
        if existing is not None:
            if existing.event_type is not EventType.MEMORIES_SELECTED:
                raise EngineError("persisted selection operation has the wrong event type")
            raw_record = existing.event.payload.get("record")
            try:
                return MemorySelection.model_validate(raw_record, strict=False)
            except ValidationError as exc:
                raise EngineError("persisted selection record is invalid") from exc
        selection = self._deps.profile.retriever.selection.select(candidates, context)
        with self._store.transaction("select") as txn:
            txn.record_retrieval_decision(
                EventType.MEMORIES_SELECTED,
                self._decision_point_id,
                selection.model_dump(mode="json"),
                run_id=self._run_id,
                episode_id=self._episode_id,
                operation_id=operation_id,
                wall_time=self._wall_time(),
            )
        return selection

    def _phase_inject(
        self, context: PipelineContext, view: MemoryView, selection: MemorySelection
    ) -> MemoryContext:
        operation_id = self._op(EpisodePhase.INJECT)
        existing = self._store.get_operation(OperationId(operation_id))
        if existing is not None:
            if existing.event_type is not EventType.MEMORY_CONTEXT_RENDERED:
                raise EngineError("persisted injection operation has the wrong event type")
            raw_record = existing.event.payload.get("record")
            if not isinstance(raw_record, dict):
                raise EngineError("persisted injection operation is missing its record")
            artifact_sha256 = raw_record.get("artifact_sha256")
            if not isinstance(artifact_sha256, str):
                raise EngineError("persisted injection record is missing its artifact")
            try:
                injected_text = self._artifacts.get(artifact_sha256).decode("utf-8")
                return MemoryContext(
                    injected_text=injected_text,
                    memory_ids=list(raw_record.get("memory_ids", [])),
                    token_count=raw_record.get("token_count"),
                )
            except (KeyError, UnicodeDecodeError, ValidationError) as exc:
                raise EngineError("persisted injection record is invalid") from exc
        memory_context = self._deps.profile.injector.render(
            selection, view, self._deps.injection_budget, context
        )
        ref = self._artifacts.put_text(
            memory_context.injected_text,
            mime="text/plain",
            producer=_PRODUCER,
            schema=MEMORY_CONTEXT_SCHEMA,
        )
        with self._store.transaction("inject") as txn:
            txn.register_artifact(ref)
            txn.record_retrieval_decision(
                EventType.MEMORY_CONTEXT_RENDERED,
                self._decision_point_id,
                {
                    "artifact_sha256": ref.sha256,
                    "memory_ids": list(memory_context.memory_ids),
                    "token_count": memory_context.token_count,
                },
                run_id=self._run_id,
                episode_id=self._episode_id,
                operation_id=operation_id,
                wall_time=self._wall_time(),
            )
        if memory_context.token_count:
            self._require_ledger().consume(
                BudgetKind.MEMORY_INJECTION_TOKENS,
                memory_context.token_count,
                operation_key="memory-injection",
            )
        return memory_context

    # -- RUN_AGENT ------------------------------------------------------
    def _completed_from_events(self) -> list[CompletedToolCall]:
        calls: dict[str, dict[str, Any]] = {}
        results: dict[str, dict[str, Any]] = {}
        for envelope in self._store.iter_episode_events(self._episode_id):
            if envelope.event_type is EventType.TOOL_CALL:
                calls[str(envelope.event.payload["call_id"])] = envelope.event.payload
            elif envelope.event_type is EventType.TOOL_RESULT_RAW:
                results[str(envelope.event.payload["call_id"])] = envelope.event.payload
        completed: list[CompletedToolCall] = []
        for call_id in sorted(set(calls) & set(results)):
            completed.append(
                CompletedToolCall(
                    call_id=call_id,
                    tool_name=str(calls[call_id]["tool_name"]),
                    arguments=calls[call_id]["arguments"],
                    output_text=str(results[call_id]["output_text"]),
                    is_error=bool(results[call_id]["is_error"]),
                    fatal_error=results[call_id].get("error") is not None,
                    infra_retryable=results[call_id]
                    .get("metadata", {})
                    .get("infrastructure_failure", {})
                    .get("retryable"),
                    infra_reason=results[call_id]
                    .get("metadata", {})
                    .get("infrastructure_failure", {})
                    .get("reason", ""),
                )
            )
        return completed

    def _persist_raw(
        self,
        body: bytes,
        *,
        schema: str,
        event_type: EventType,
        operation_id: str,
        payload: dict[str, Any],
        mime: str = "application/json",
    ) -> ArtifactRef:
        ref = self._artifacts.put(body, mime=mime, producer=_PRODUCER, schema=schema)
        with self._store.transaction("raw") as txn:
            txn.register_artifact(ref)
            full_payload = {**payload, "artifact_sha256": ref.sha256}
            txn.append_event(self._event(event_type, operation_id, full_payload))
        return ref

    def _persist_compaction_event(
        self,
        event: RuntimeEvent,
        *,
        phase: EpisodePhase,
        purpose: str,
    ) -> None:
        """Persist one audited Pi compaction boundary and its summary Artifact."""
        if event.kind is RuntimeEventKind.COMPACTION_START:
            started = CompactionStartPayload.model_validate(event.payload)
            self._audit(
                EventType.RUNTIME_COMPACTION_STARTED,
                self._op(phase, f"{purpose}:compaction:{started.compaction_index}:start"),
                {
                    "purpose": purpose,
                    "compaction_index": started.compaction_index,
                    "reason": started.reason,
                },
            )
            return
        ended = CompactionEndPayload.model_validate(event.payload)
        common = {
            "purpose": purpose,
            "compaction_index": ended.compaction_index,
            "reason": ended.reason,
            "aborted": ended.aborted,
            "will_retry": ended.will_retry,
            "tokens_before": ended.tokens_before,
            "estimated_tokens_after": ended.estimated_tokens_after,
            "first_kept_entry_id": ended.first_kept_entry_id,
        }
        if ended.successful:
            assert ended.summary is not None  # enforced by typed payload
            self._persist_raw(
                canonical_json({"schema_version": 1, "summary": ended.summary}).encode("utf-8"),
                schema=COMPACTION_SUMMARY_SCHEMA,
                event_type=EventType.RUNTIME_COMPACTION_COMPLETED,
                operation_id=self._op(
                    phase,
                    f"{purpose}:compaction:{ended.compaction_index}:completed",
                ),
                payload=common,
            )
        else:
            self._audit(
                EventType.RUNTIME_COMPACTION_FAILED,
                self._op(
                    phase,
                    f"{purpose}:compaction:{ended.compaction_index}:failed",
                ),
                {**common, "error_message": ended.error_message},
            )

    def _phase_run_agent(
        self, memory_context: MemoryContext
    ) -> tuple[list[RuntimeEvent], AgentResult]:
        if self._runtime is None:
            raise EngineError("commit-only EpisodeRunner cannot execute an Agent Runtime")
        ledger = self._require_ledger()
        gateway = EngineToolGateway(
            run_id=self._run_id,
            episode_id=self._episode_id,
            bindings=self._environment.tool_bindings(),
            execute=self._environment.execute_tool,
            artifact_store=self._artifacts,
            event_sink=self._store,
            budget=ledger,
            wall_time=self._wall_time,
            completed_calls=self._completed_from_events(),
        )
        agent_input = self._environment.initial_agent_input()
        if self._resources is None:
            raise EngineError("Episode resources are unavailable before Agent execution")
        resume_turn_offset = self._resume_turn_offset()
        resume_compaction_offset = self._resume_compaction_offset()
        if resume_compaction_offset and not resume_turn_offset:
            raise EngineError("resume compaction prefix requires a durable Agent turn")
        continuation_id = self._deps.extra.get("run_continuation_id")
        if continuation_id is not None and not isinstance(continuation_id, str):
            raise EngineError("run_continuation_id must be a string")
        if resume_turn_offset and continuation_id is not None:
            self._abandon_interrupted_provider_request(continuation_id)
        request = AgentRunRequest(
            episode_id=self._episode_id,
            messages=agent_input.messages,
            resource_refs=list(
                dict.fromkeys([*agent_input.resource_refs, *self._runtime_resource_refs])
            ),
            workspace_path=self._resources.workspace_ref,
            memory_context=memory_context,
            tools=gateway.tool_specs,
            budget=self._budget,
            seed=self._seed,
            session_policy=self._session_policy,
            resume_turn_offset=resume_turn_offset,
            resume_compaction_offset=resume_compaction_offset,
            session_resume_mode=(
                "continuation"
                if resume_turn_offset and continuation_id is not None
                else "persisted"
            ),
        )
        request_ref = self._artifacts.put_text(
            canonical_json(request),
            mime="application/json",
            producer=_PRODUCER,
            schema=AGENT_RUN_REQUEST_SCHEMA,
        )
        with self._store.transaction("agent-request") as txn:
            txn.register_artifact(request_ref)
            txn.append_event(
                self._event(
                    EventType.AGENT_REQUEST_RAW,
                    self._op(
                        EpisodePhase.RUN_AGENT,
                        "request"
                        if resume_turn_offset == 0
                        else (
                            f"resume-request:{resume_turn_offset}:"
                            f"compaction:{resume_compaction_offset}"
                        ),
                    ),
                    {
                        "purpose": "assembled_request"
                        if resume_turn_offset == 0
                        else "resume_request",
                        "artifact_sha256": request_ref.sha256,
                        "resume_turn_offset": resume_turn_offset,
                        "resume_compaction_offset": resume_compaction_offset,
                    },
                )
            )

        if resume_turn_offset and isinstance(self._environment, PreAgentTerminationProvider):
            preterminated = self._environment.pre_agent_termination()
            if preterminated is not None:
                if preterminated.episode_id != self._episode_id:
                    raise LogCompletenessError(
                        "pre-Agent termination result has the wrong Episode identity"
                    )
                if preterminated.num_turns != 0:
                    raise LogCompletenessError(
                        "pre-Agent termination result must report zero new turns"
                    )
                result_ref = self._artifacts.put_text(
                    canonical_json(preterminated),
                    mime="application/json",
                    producer=_PRODUCER,
                    schema=AGENT_RESULT_SCHEMA,
                )
                prior_trajectory = self._reconstruct_partial_agent_trajectory()
                trajectory_ref = self._artifacts.put_text(
                    canonical_json([event.model_dump(mode="json") for event in prior_trajectory]),
                    mime="application/json",
                    producer=_PRODUCER,
                    schema=AGENT_TRAJECTORY_SCHEMA,
                )
                with self._store.transaction("agent-preterminated") as txn:
                    txn.register_artifact(result_ref)
                    txn.register_artifact(trajectory_ref)
                    txn.append_event(
                        self._event(
                            EventType.AGENT_PRETERMINATED,
                            self._op(EpisodePhase.RUN_AGENT, "preterminated"),
                            {
                                "finish_reason": preterminated.finish_reason,
                                "artifact_sha256": result_ref.sha256,
                            },
                        )
                    )
                    txn.append_event(
                        self._event(
                            EventType.AGENT_FINISHED,
                            self._op(EpisodePhase.RUN_AGENT, "finished"),
                            {
                                "finish_reason": preterminated.finish_reason,
                                "num_turns": 0,
                                "artifact_sha256": result_ref.sha256,
                                "trajectory_artifact_sha256": trajectory_ref.sha256,
                            },
                        )
                    )
                return prior_trajectory, preterminated

        trajectory: list[RuntimeEvent] = []
        result: AgentResult | None = None
        finished_count = 0
        message_counter = self._resume_message_offset()
        raw_response_counters: dict[str, int] = {}
        try:
            for event in self._runtime.run(request, gateway):
                trajectory.append(event)
                kind = event.kind
                if kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
                    raw_request = ProviderRawRequestPayload.model_validate(event.payload)
                    self._persist_raw(
                        raw_request.body_bytes(),
                        schema=PROVIDER_RAW_REQUEST_SCHEMA,
                        event_type=EventType.AGENT_REQUEST_RAW,
                        operation_id=self._op(
                            EpisodePhase.RUN_AGENT,
                            f"raw-request:{raw_request.request_id}:{raw_request.attempt}",
                        ),
                        payload={
                            "purpose": "provider_raw_request",
                            "request_id": raw_request.request_id,
                            "attempt": raw_request.attempt,
                            "call_kind": raw_request.call_kind,
                            "call_index": raw_request.call_index,
                        },
                    )
                elif kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE:
                    raw_response = ProviderRawResponsePayload.model_validate(event.payload)
                    chunk_index = raw_response_counters.get(raw_response.request_id, 0)
                    raw_response_counters[raw_response.request_id] = chunk_index + 1
                    self._persist_raw(
                        raw_response.body_bytes(),
                        schema=PROVIDER_RAW_RESPONSE_SCHEMA,
                        event_type=EventType.AGENT_RESPONSE_RAW,
                        operation_id=self._op(
                            EpisodePhase.RUN_AGENT,
                            f"raw-response:{raw_response.request_id}:{raw_response.attempt}:{chunk_index}",
                        ),
                        payload={
                            "request_id": raw_response.request_id,
                            "attempt": raw_response.attempt,
                            "status": raw_response.status,
                            "final": raw_response.final,
                            "call_kind": raw_response.call_kind,
                            "call_index": raw_response.call_index,
                        },
                    )
                elif kind is RuntimeEventKind.PROVIDER_TIMEOUT:
                    provider_timeout = ProviderTimeoutPayload.model_validate(event.payload)
                    self._persist_raw(
                        canonical_json(provider_timeout).encode("utf-8"),
                        schema=PROVIDER_TIMEOUT_SCHEMA,
                        event_type=EventType.AGENT_PROVIDER_TIMEOUT,
                        operation_id=self._op(
                            EpisodePhase.RUN_AGENT,
                            "provider-timeout:"
                            f"{provider_timeout.request_id}:{provider_timeout.attempt}",
                        ),
                        payload={
                            "request_id": provider_timeout.request_id,
                            "attempt": provider_timeout.attempt,
                            "timeout_seconds": provider_timeout.timeout_seconds,
                            "reason": provider_timeout.reason,
                        },
                    )
                elif kind is RuntimeEventKind.PROVIDER_ABORT:
                    provider_abort = ProviderAbortPayload.model_validate(event.payload)
                    # Caller-aborted attempts share the existing domain concept
                    # of an abandoned request: request-only evidence, closed
                    # with a typed audit record instead of a fabricated response.
                    self._persist_raw(
                        canonical_json(provider_abort).encode("utf-8"),
                        schema=PROVIDER_ABORT_SCHEMA,
                        event_type=EventType.AGENT_PROVIDER_REQUEST_ABANDONED,
                        operation_id=self._op(
                            EpisodePhase.RUN_AGENT,
                            f"provider-abort:{provider_abort.request_id}:{provider_abort.attempt}",
                        ),
                        payload={
                            "request_id": provider_abort.request_id,
                            "attempt": provider_abort.attempt,
                            "reason": provider_abort.reason,
                        },
                    )
                elif kind is RuntimeEventKind.TURN_START:
                    turn_index = int(event.payload["turn_index"])
                    ledger.consume(BudgetKind.AGENT_TURN, 1, operation_key=f"turn:{turn_index}")
                elif kind in (
                    RuntimeEventKind.COMPACTION_START,
                    RuntimeEventKind.COMPACTION_END,
                ):
                    self._persist_compaction_event(
                        event,
                        phase=EpisodePhase.RUN_AGENT,
                        purpose="agent",
                    )
                elif kind is RuntimeEventKind.MESSAGE:
                    message_counter += 1
                    self._audit(
                        EventType.AGENT_MESSAGE,
                        self._op(EpisodePhase.RUN_AGENT, f"message:{message_counter}"),
                        {"message": event.payload["message"]},
                    )
                elif kind is RuntimeEventKind.TOOL_REQUEST:
                    # Validated for shape; the gateway logged the canonical pair.
                    event.parse_payload()
                elif kind is RuntimeEventKind.TOOL_RESULT:
                    event.parse_payload()
                elif kind is RuntimeEventKind.USAGE:
                    usage = UsagePayload.model_validate(event.payload)
                    if usage.input_tokens:
                        ledger.consume(
                            BudgetKind.INPUT_TOKENS,
                            usage.input_tokens,
                            operation_key=f"usage:{usage.request_id}:input",
                        )
                    if usage.output_tokens:
                        ledger.consume(
                            BudgetKind.OUTPUT_TOKENS,
                            usage.output_tokens,
                            operation_key=f"usage:{usage.request_id}:output",
                        )
                elif kind is RuntimeEventKind.FINISHED:
                    finished = FinishedPayload.model_validate(event.payload)
                    finished_count += 1
                    result = finished.result
                elif kind is RuntimeEventKind.ERROR:
                    event.parse_payload()
                    stage = str(event.payload["stage"])
                    message = str(event.payload["message"])
                    ref = self._persist_raw(
                        canonical_json({"stage": stage, "message": message}).encode("utf-8"),
                        schema=RUNTIME_ERROR_SCHEMA,
                        event_type=EventType.RUNTIME_ERROR_RAW,
                        operation_id=self._op(EpisodePhase.RUN_AGENT, "error"),
                        payload={"stage": stage, "message": message},
                    )
                    raise _RuntimeFailed(
                        RawFailure(
                            stage=stage,
                            message=message,
                            artifact_hashes=[ref.sha256],
                            retryable=True if transient_runtime_failure(stage, message) else None,
                        )
                    )
        except (EpisodePaused, _RuntimeFailed):
            raise
        except (BudgetExhaustedError, RuntimeBudgetExhaustedError):
            raise
        except InfrastructureFailure as exc:
            raise _RuntimeFailed(
                RawFailure(stage=exc.stage, message=str(exc), retryable=exc.retryable)
            ) from exc
        except Exception as exc:
            # A runtime contract violation (e.g. replay divergence): raw
            # evidence of an untrustworthy transcript -> classified below.
            raise _RuntimeFailed(
                RawFailure(stage="runtime", message=f"{type(exc).__name__}: {exc}")
            ) from exc

        if result is None or finished_count == 0:
            raise LogCompletenessError("runtime stream ended without a FINISHED event")
        if finished_count != 1:
            raise LogCompletenessError(
                f"runtime stream expected one FINISHED event, got {finished_count}"
            )

        # The final AgentResult and the exact normalized trajectory form one
        # durable resume boundary.  Register both CAS objects and append the
        # AGENT_FINISHED event in the same SQLite transaction so a process
        # crash can never expose a result without the trajectory needed by
        # credit assignment and Memory formation.
        result_ref = self._artifacts.put_text(
            canonical_json(result),
            mime="application/json",
            producer=_PRODUCER,
            schema=AGENT_RESULT_SCHEMA,
        )
        trajectory_ref = self._artifacts.put_text(
            canonical_json([event.model_dump(mode="json") for event in trajectory]),
            mime="application/json",
            producer=_PRODUCER,
            schema=AGENT_TRAJECTORY_SCHEMA,
        )
        with self._store.transaction("agent-finished") as txn:
            txn.register_artifact(result_ref)
            txn.register_artifact(trajectory_ref)
            txn.append_event(
                self._event(
                    EventType.AGENT_FINISHED,
                    self._op(EpisodePhase.RUN_AGENT, "finished"),
                    {
                        "finish_reason": result.finish_reason,
                        "num_turns": result.num_turns,
                        "artifact_sha256": result_ref.sha256,
                        "trajectory_artifact_sha256": trajectory_ref.sha256,
                    },
                )
            )
        return trajectory, result

    def _abandon_interrupted_provider_request(self, continuation_id: str) -> None:
        """Close exactly one request-only capture at an attested pause boundary.

        No response or timeout is invented. The immutable request artifact stays
        canonical and a distinct audit event records that the operator-stopped
        process could not complete its transport capture. More than one orphan
        indicates a pre-existing evidence defect and remains fail-closed.
        """
        requests: dict[tuple[str, int], str] = {}
        completed: set[tuple[str, int]] = set()
        abandoned: set[tuple[str, int]] = set()
        for envelope in self._store.iter_episode_events(self._episode_id):
            payload = envelope.event.payload
            if envelope.event_type is EventType.AGENT_REQUEST_RAW:
                if payload.get("purpose") != "provider_raw_request":
                    continue
                key = (str(payload["request_id"]), int(payload["attempt"]))
                requests[key] = str(payload["artifact_sha256"])
            elif envelope.event_type in (
                EventType.AGENT_RESPONSE_RAW,
                EventType.AGENT_PROVIDER_TIMEOUT,
            ):
                if (
                    envelope.event_type is EventType.AGENT_PROVIDER_TIMEOUT
                    or payload.get("final") is True
                ):
                    completed.add((str(payload["request_id"]), int(payload["attempt"])))
            elif envelope.event_type is EventType.AGENT_PROVIDER_REQUEST_ABANDONED:
                abandoned.add((str(payload["request_id"]), int(payload["attempt"])))
        orphaned = sorted(set(requests) - completed - abandoned)
        if not orphaned:
            return
        if len(orphaned) != 1:
            raise LogCompletenessError(
                "code-upgrade continuation expected at most one interrupted "
                f"Provider request, got {len(orphaned)}"
            )
        request_id, attempt = orphaned[0]
        artifact_sha256 = requests[(request_id, attempt)]
        if not self._artifacts.exists(artifact_sha256):
            raise LogCompletenessError("interrupted Provider request artifact is missing from CAS")
        self._audit(
            EventType.AGENT_PROVIDER_REQUEST_ABANDONED,
            self._op(
                EpisodePhase.RUN_AGENT,
                f"continuation-abandon:{request_id}:{attempt}",
            ),
            {
                "request_id": request_id,
                "attempt": attempt,
                "artifact_sha256": artifact_sha256,
                "reason": "operator_pause_process_boundary",
                "continuation_id": continuation_id,
                "blocking": False,
            },
        )

    def _reconstruct_partial_agent_trajectory(self) -> list[RuntimeEvent]:
        """Rebuild durable public Agent/Tool evidence before a pretermination boundary.

        Provider request/response bytes and Usage remain separately canonical
        audit artifacts.  Memory formation consumes only assistant messages
        and paired Tool calls/results, so reconstruct exactly those public
        Runtime events in Event sequence order.
        """

        trajectory: list[RuntimeEvent] = []
        for envelope in self._store.iter_episode_events(self._episode_id):
            payload = envelope.event.payload
            if envelope.event_type is EventType.AGENT_MESSAGE:
                trajectory.append(
                    RuntimeEvent(
                        kind=RuntimeEventKind.MESSAGE, payload={"message": payload["message"]}
                    )
                )
            elif envelope.event_type is EventType.TOOL_CALL:
                trajectory.append(
                    RuntimeEvent(
                        kind=RuntimeEventKind.TOOL_REQUEST,
                        payload={
                            "call_id": payload["call_id"],
                            "tool_name": payload["tool_name"],
                            "arguments": payload["arguments"],
                        },
                    )
                )
            elif envelope.event_type is EventType.TOOL_RESULT_RAW:
                trajectory.append(
                    RuntimeEvent(
                        kind=RuntimeEventKind.TOOL_RESULT,
                        payload={
                            "call_id": payload["call_id"],
                            "output_text": payload["output_text"],
                        },
                    )
                )
        return trajectory

    def _reconstruct_agent_execution(
        self,
    ) -> tuple[list[RuntimeEvent], AgentResult] | None:
        """Restore a durably finished Agent call without replaying Provider I/O."""
        finished = [
            envelope
            for envelope in self._store.iter_episode_events(self._episode_id)
            if envelope.event_type is EventType.AGENT_FINISHED
        ]
        if not finished:
            return None
        if len(finished) != 1:
            raise LogCompletenessError(
                f"resume expected one AGENT_FINISHED event, got {len(finished)}"
            )
        payload = finished[0].event.payload
        trajectory_hash = payload.get("trajectory_artifact_sha256")
        if not isinstance(trajectory_hash, str) or not trajectory_hash:
            # Historical open Episodes written before the atomic trajectory
            # boundary cannot be safely reconstructed.  Fail closed instead
            # of issuing a second, potentially divergent Provider request.
            raise LogCompletenessError(
                "durable AGENT_FINISHED event is missing its trajectory artifact"
            )
        result = AgentResult.model_validate_json(
            self._artifacts.get(str(payload["artifact_sha256"]))
        )
        trajectory_json = self._artifacts.get(trajectory_hash)
        trajectory = [
            RuntimeEvent.model_validate(item, strict=False) for item in json.loads(trajectory_json)
        ]
        return trajectory, result

    def _resume_turn_offset(self) -> int:
        """Return the contiguous durable Agent-turn prefix for an OPEN Episode."""
        turns: set[int] = set()
        for record in self._store.list_budget_events(self._run_id):
            if record.episode_id != self._episode_id or record.kind != BudgetKind.AGENT_TURN.value:
                continue
            prefix = "turn:"
            if not record.operation_key.startswith(prefix):
                raise EngineError("agent-turn budget key is not a canonical turn key")
            try:
                turns.add(int(record.operation_key.removeprefix(prefix)))
            except ValueError as exc:
                raise EngineError("agent-turn budget key has an invalid turn index") from exc
        expected = set(range(1, len(turns) + 1))
        if turns != expected:
            raise EngineError("resume requires a contiguous Agent-turn prefix")
        return len(turns)

    def _resume_message_offset(self) -> int:
        """Return the contiguous durable Agent-message prefix for an OPEN Episode."""
        operation_ids = [
            str(envelope.event.operation_id)
            for envelope in self._store.iter_episode_events(self._episode_id)
            if envelope.event.event_type is EventType.AGENT_MESSAGE
        ]
        expected = [
            self._op(EpisodePhase.RUN_AGENT, f"message:{index}")
            for index in range(1, len(operation_ids) + 1)
        ]
        if operation_ids != expected:
            raise EngineError("resume requires a contiguous Agent-message prefix")
        return len(operation_ids)

    def _resume_compaction_offset(self) -> int:
        """Return the contiguous durable compaction prefix for an OPEN Episode."""
        indexes: list[int] = []
        for envelope in self._store.iter_episode_events(self._episode_id):
            if envelope.event_type is not EventType.RUNTIME_COMPACTION_STARTED:
                continue
            value = envelope.event.payload.get("compaction_index")
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise EngineError("resume compaction event has an invalid index")
            indexes.append(value)
        expected = list(range(1, len(indexes) + 1))
        if indexes != expected:
            raise EngineError("resume requires a contiguous compaction prefix")
        return len(indexes)

    # -- EVALUATE -------------------------------------------------------
    def _phase_evaluate(self, result: AgentResult) -> OutcomeObservation:
        self._audit(
            EventType.EVALUATION_STARTED,
            self._op(EpisodePhase.EVALUATE, "started"),
            {"episode_id": self._episode_id},
        )
        evaluation = self._environment.evaluate(
            result, operation_id=self._op(EpisodePhase.EVALUATE)
        )
        # CAS persistence (idempotent) before finalizing the outcome identity.
        persisted: list[tuple[Any, ArtifactRef]] = []
        for raw in evaluation.raw_artifacts:
            ref = self._artifacts.put(
                raw.body_bytes(),
                mime=raw.mime,
                producer=raw.producer,
                schema=raw.artifact_schema,
            )
            persisted.append((raw, ref))
        outcome = finalize_outcome(
            evaluation.draft,
            [
                FinalizedRawArtifact(case_id=raw.case_id, sha256=ref.sha256)
                for raw, ref in persisted
            ],
        )
        outcome_ref = self._artifacts.put_text(
            canonical_json(outcome),
            mime="application/json",
            producer=_PRODUCER,
            schema=OUTCOME_SCHEMA,
        )
        with self._store.transaction("evaluate") as txn:
            for index, (raw, ref) in enumerate(persisted):
                txn.register_artifact(ref)
                label = raw.case_id if raw.case_id is not None else f"episode:{index}"
                txn.append_event(
                    self._event(
                        EventType.TASK_RAW_ARTIFACT,
                        self._op(EpisodePhase.EVALUATE, f"raw:{label}"),
                        {
                            "case_id": raw.case_id,
                            "artifact_sha256": ref.sha256,
                            "artifact_schema": raw.artifact_schema,
                        },
                    )
                )
            txn.register_artifact(outcome_ref)
            evaluation_payload = {
                "outcome": outcome.model_dump(mode="json"),
                "artifact_sha256": outcome_ref.sha256,
            }
            if evaluation.metadata:
                evaluation_payload["task_metadata"] = evaluation.metadata
            txn.append_event(
                self._event(
                    EventType.EVALUATION_COMPLETED,
                    self._op(EpisodePhase.EVALUATE),
                    evaluation_payload,
                )
            )
        self._record_evaluator_queue_wait(
            evaluation.metadata, operation_key="evaluator-queue-wait:final"
        )
        return outcome

    def _phase_classify(self, outcome: OutcomeObservation) -> float | None:
        reward = self._deps.reward_mapper.reward(outcome)
        self._audit(
            EventType.OUTCOME_CLASSIFIED,
            self._op(EpisodePhase.CLASSIFY_OUTCOME),
            {
                "failure_class": outcome.failure_class.value,
                "reward": reward,
                "outcome_ref": str(outcome.outcome_ref),
            },
        )
        return reward

    # -- COMPLETENESS ---------------------------------------------------
    def _build_evidence(self) -> EpisodeEvidence:
        assembled: str | None = None
        raw_requests: list[str] = []
        terminal_responses: list[str] = []
        provider_timeouts: list[str] = []
        finished = 0
        compactions_started = 0
        compactions_completed = 0
        compactions_failed = 0
        compaction_summaries: list[str] = []
        tool_calls: list[str] = []
        tool_results: list[str] = []
        tool_artifacts: list[str] = []
        outcome_hashes: list[str] = []
        memory_context_artifact: str | None = None
        for envelope in self._store.iter_episode_events(self._episode_id):
            payload = envelope.event.payload
            event_type = envelope.event_type
            if event_type is EventType.AGENT_REQUEST_RAW:
                purpose = payload.get("purpose")
                if purpose == "assembled_request":
                    assembled = str(payload["artifact_sha256"])
                elif purpose == "provider_raw_request":
                    raw_requests.append(str(payload["artifact_sha256"]))
            elif event_type is EventType.AGENT_RESPONSE_RAW:
                if payload.get("final"):
                    terminal_responses.append(str(payload["artifact_sha256"]))
            elif event_type is EventType.AGENT_PROVIDER_TIMEOUT:
                provider_timeouts.append(str(payload["artifact_sha256"]))
            elif event_type is EventType.AGENT_FINISHED:
                finished += 1
            elif event_type is EventType.RUNTIME_COMPACTION_STARTED:
                compactions_started += 1
            elif event_type is EventType.RUNTIME_COMPACTION_COMPLETED:
                compactions_completed += 1
                compaction_summaries.append(str(payload["artifact_sha256"]))
            elif event_type is EventType.RUNTIME_COMPACTION_FAILED:
                compactions_failed += 1
            elif event_type is EventType.TOOL_CALL:
                tool_calls.append(str(payload["call_id"]))
            elif event_type is EventType.TOOL_RESULT_RAW:
                tool_results.append(str(payload["call_id"]))
                tool_artifacts.append(str(payload["artifact_sha256"]))
            elif event_type in (EventType.TASK_RAW_ARTIFACT, EventType.EVALUATION_COMPLETED):
                outcome_hashes.append(str(payload["artifact_sha256"]))
            elif event_type is EventType.MEMORY_CONTEXT_RENDERED:
                memory_context_artifact = str(payload["record"]["artifact_sha256"])
        return EpisodeEvidence(
            episode_id=self._episode_id,
            assembled_request_artifact=assembled,
            raw_request_artifacts=raw_requests,
            terminal_response_artifacts=terminal_responses,
            provider_timeout_artifacts=provider_timeouts,
            finished_results=finished,
            compactions_started=compactions_started,
            compactions_completed=compactions_completed,
            compactions_failed=compactions_failed,
            compaction_summary_artifacts=compaction_summaries,
            tool_call_ids=tool_calls,
            tool_result_ids=tool_results,
            tool_result_artifacts=tool_artifacts,
            outcome_artifact_hashes=outcome_hashes,
            memory_context_artifact=memory_context_artifact,
            require_raw_transport=self._session_policy.raw_transport_logging,
        )

    def _phase_completeness(self) -> None:
        evidence = self._build_evidence()
        report = validate_episode_completeness(evidence, artifact_exists=self._artifacts.exists)
        self._audit(
            EventType.LOG_COMPLETENESS_VALIDATED,
            self._op(EpisodePhase.VALIDATE_LOG_COMPLETENESS),
            {"ok": report.ok, "issues": list(report.issues)},
        )
        if not report.ok:
            raise LogCompletenessError("; ".join(report.issues))

    # -- learning / formation (compute-only) ----------------------------
    def _phase_credit(
        self,
        context: PipelineContext,
        trajectory: list[RuntimeEvent],
        outcome: OutcomeObservation,
        memory_context: MemoryContext,
    ) -> list[Any]:
        effective_selection = MemorySelection(
            selected=[MemoryId(mid) for mid in memory_context.memory_ids]
        )
        return self._deps.profile.credit.assign(effective_selection, trajectory, outcome, context)

    def _phase_utility(
        self, context: PipelineContext, view: MemoryView, credits: Sequence[Any]
    ) -> list[UtilityEstimate]:
        commands = self._deps.profile.utility.update(credits, view.utilities, context)
        return utility_commands_to_estimates(commands, view)

    def _phase_form(
        self,
        context: PipelineContext,
        trajectory: list[RuntimeEvent],
        outcome: OutcomeObservation,
    ) -> list[MemoryDraft]:
        former = self._deps.profile.former
        if not isinstance(former, ReflectiveFormer):
            drafts = former.form(trajectory, outcome, context)
        else:
            reflection_runtime = self._deps.reflection_runtime
            if reflection_runtime is None:
                raise FormingError("reflective Former requires a reflection Runtime")
            prompt = former.reflection_prompt(trajectory, outcome, context)
            reflection = self._reconstruct_memory_reflection(reflection_runtime)
            if reflection is None:
                reflection = self._run_memory_reflection(prompt, reflection_runtime)
            drafts = former.form_reflected(trajectory, outcome, context, reflection)
        self._validate_embedding_projection(drafts, context)
        return drafts

    def _phase_form_best_effort(
        self,
        context: PipelineContext,
        trajectory: list[RuntimeEvent],
        outcome: OutcomeObservation,
    ) -> list[MemoryDraft]:
        """Skip only new Memory when post-verifier formation cannot finish."""
        try:
            return self._phase_form(context, trajectory, outcome)
        except (
            FormingError,
            _RuntimeFailed,
            BudgetExhaustedError,
            RuntimeBudgetExhaustedError,
        ) as error:
            if isinstance(error, _RuntimeFailed):
                stage = "reflection_runtime"
                failure_stage = error.failure.stage
            elif isinstance(error, (BudgetExhaustedError, RuntimeBudgetExhaustedError)):
                stage = "reflection_budget"
                failure_stage = None
            else:
                stage = "former"
                failure_stage = None
            self._audit_memory_formation_skipped(
                error,
                stage=stage,
                operation_suffix=f"formation:{stage}:skipped",
                failure_stage=failure_stage,
            )
            return []

    def _audit_memory_formation_skipped(
        self,
        error: BaseException,
        *,
        stage: str,
        operation_suffix: str,
        failure_stage: str | None = None,
    ) -> None:
        former = self._deps.profile.former
        payload: dict[str, Any] = {
            "component_id": getattr(former, "component_id", type(former).__name__),
            "stage": stage,
            "exception_type": type(error).__name__,
            "message": str(error),
            "fallback": "zero_drafts",
            "task_outcome_preserved": True,
            "credit_q_preserved": True,
        }
        if failure_stage is not None:
            payload["failure_stage"] = failure_stage
        self._audit(
            EventType.MEMORY_FORMATION_SKIPPED,
            self._op(EpisodePhase.FORM_MEMORY, operation_suffix),
            payload,
        )

    @staticmethod
    def _validate_embedding_projection(
        drafts: Sequence[MemoryDraft], context: PipelineContext
    ) -> None:
        """Keep retrieval identity Task-anchored and experience-free.

        Byte-equality with the canonical Task retrieval query is required so
        a memory's embedding can never drift with episode content (the
        anti-drift guard). The v2 sentinel-marked lesson digest channel was
        closed on 2026-09-03: retrieval inputs are pure operator information
        on both sides; lessons remain payload/renderable-only.
        """
        for draft in drafts:
            if draft.searchable_text != context.query_text:
                raise FormingError(
                    "Memory searchable_text must equal the canonical Task retrieval query"
                )

    def _run_memory_reflection(
        self,
        prompt: Any,
        runtime: AgentRuntime,
    ) -> MemoryReflectionResult:
        """Run one no-tool post-Verifier reflection with complete raw evidence."""
        if self._resources is None:
            raise FormingError("Episode resources unavailable before memory reflection")
        reflection_episode_id = f"{self._episode_id}:memory-reflection"
        request = AgentRunRequest(
            episode_id=reflection_episode_id,
            messages=[
                AgentMessage(role="system", content=prompt.system_prompt),
                AgentMessage(role="user", content=prompt.user_prompt),
            ],
            resource_refs=[],
            workspace_path=self._resources.workspace_ref,
            memory_context=None,
            tools=[],
            budget=self._learning_budget,
            seed=self._seed,
            session_policy=self._session_policy,
        )
        assembled_ref = self._artifacts.put_text(
            canonical_json(request),
            mime="application/json",
            producer=_PRODUCER,
            schema=MEMORY_REFLECTION_REQUEST_SCHEMA,
        )
        with self._store.transaction("memory-reflection-request") as txn:
            txn.register_artifact(assembled_ref)
            txn.append_event(
                self._event(
                    EventType.MEMORY_REFLECTION_REQUEST_RAW,
                    self._op(EpisodePhase.FORM_MEMORY, "reflection:request"),
                    {
                        "purpose": "assembled_memory_reflection_request",
                        "artifact_sha256": assembled_ref.sha256,
                    },
                )
            )

        ledger = self._require_learning_ledger()
        raw_request_hashes: list[str] = []
        raw_response_hashes: list[str] = []
        response_counters: dict[str, int] = {}
        result: AgentResult | None = None
        result_ref: ArtifactRef | None = None
        finished_count = 0
        message_count = 0
        try:
            for event in runtime.run(request, _NoToolGateway()):
                kind = event.kind
                if kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
                    raw_request = ProviderRawRequestPayload.model_validate(event.payload)
                    ref = self._persist_raw(
                        raw_request.body_bytes(),
                        schema=PROVIDER_RAW_REQUEST_SCHEMA,
                        event_type=EventType.MEMORY_REFLECTION_REQUEST_RAW,
                        operation_id=self._op(
                            EpisodePhase.FORM_MEMORY,
                            "reflection:raw-request:"
                            f"{raw_request.request_id}:{raw_request.attempt}",
                        ),
                        payload={
                            "purpose": "provider_raw_memory_reflection_request",
                            "request_id": raw_request.request_id,
                            "attempt": raw_request.attempt,
                            "call_kind": raw_request.call_kind,
                            "call_index": raw_request.call_index,
                        },
                    )
                    raw_request_hashes.append(ref.sha256)
                elif kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE:
                    raw_response = ProviderRawResponsePayload.model_validate(event.payload)
                    chunk_index = response_counters.get(raw_response.request_id, 0)
                    response_counters[raw_response.request_id] = chunk_index + 1
                    ref = self._persist_raw(
                        raw_response.body_bytes(),
                        schema=PROVIDER_RAW_RESPONSE_SCHEMA,
                        event_type=EventType.MEMORY_REFLECTION_RESPONSE_RAW,
                        operation_id=self._op(
                            EpisodePhase.FORM_MEMORY,
                            "reflection:raw-response:"
                            f"{raw_response.request_id}:{raw_response.attempt}:{chunk_index}",
                        ),
                        payload={
                            "request_id": raw_response.request_id,
                            "attempt": raw_response.attempt,
                            "status": raw_response.status,
                            "final": raw_response.final,
                            "call_kind": raw_response.call_kind,
                            "call_index": raw_response.call_index,
                        },
                    )
                    raw_response_hashes.append(ref.sha256)
                elif kind is RuntimeEventKind.TURN_START:
                    turn_index = int(event.payload["turn_index"])
                    ledger.consume(
                        BudgetKind.AGENT_TURN,
                        1,
                        operation_key=f"reflection:turn:{turn_index}",
                    )
                elif kind in (
                    RuntimeEventKind.COMPACTION_START,
                    RuntimeEventKind.COMPACTION_END,
                ):
                    self._persist_compaction_event(
                        event,
                        phase=EpisodePhase.FORM_MEMORY,
                        purpose="memory_reflection",
                    )
                elif kind is RuntimeEventKind.MESSAGE:
                    message_count += 1
                    self._audit(
                        EventType.MEMORY_REFLECTION_MESSAGE,
                        self._op(
                            EpisodePhase.FORM_MEMORY,
                            f"reflection:message:{message_count}",
                        ),
                        {"message": event.payload["message"]},
                    )
                elif kind in (RuntimeEventKind.TOOL_REQUEST, RuntimeEventKind.TOOL_RESULT):
                    raise FormingError("memory reflection Runtime attempted a tool call")
                elif kind is RuntimeEventKind.USAGE:
                    usage = UsagePayload.model_validate(event.payload)
                    if usage.input_tokens:
                        ledger.consume(
                            BudgetKind.INPUT_TOKENS,
                            usage.input_tokens,
                            operation_key=f"reflection:usage:{usage.request_id}:input",
                        )
                    if usage.output_tokens:
                        ledger.consume(
                            BudgetKind.OUTPUT_TOKENS,
                            usage.output_tokens,
                            operation_key=f"reflection:usage:{usage.request_id}:output",
                        )
                elif kind is RuntimeEventKind.FINISHED:
                    finished = FinishedPayload.model_validate(event.payload)
                    finished_count += 1
                    result = finished.result
                    result_ref = self._persist_raw(
                        canonical_json(result).encode("utf-8"),
                        schema=MEMORY_REFLECTION_RESULT_SCHEMA,
                        event_type=EventType.MEMORY_REFLECTION_FINISHED,
                        operation_id=self._op(EpisodePhase.FORM_MEMORY, "reflection:finished"),
                        payload={
                            "finish_reason": result.finish_reason,
                            "num_turns": result.num_turns,
                        },
                    )
                elif kind is RuntimeEventKind.ERROR:
                    event.parse_payload()
                    stage = str(event.payload["stage"])
                    message = str(event.payload["message"])
                    ref = self._persist_raw(
                        canonical_json({"stage": stage, "message": message}).encode("utf-8"),
                        schema=RUNTIME_ERROR_SCHEMA,
                        event_type=EventType.MEMORY_REFLECTION_ERROR_RAW,
                        operation_id=self._op(EpisodePhase.FORM_MEMORY, "reflection:error"),
                        payload={"stage": stage, "message": message},
                    )
                    raise _RuntimeFailed(
                        RawFailure(
                            stage=stage,
                            message=message,
                            artifact_hashes=[ref.sha256],
                            retryable=True if transient_runtime_failure(stage, message) else None,
                        )
                    )
        except (
            _RuntimeFailed,
            BudgetExhaustedError,
            RuntimeBudgetExhaustedError,
            FormingError,
        ):
            raise
        except Exception as exc:
            raise _RuntimeFailed(
                RawFailure(stage="memory_reflection", message=f"{type(exc).__name__}: {exc}")
            ) from exc

        if result is None or result_ref is None or finished_count != 1:
            raise FormingError(
                f"memory reflection expected one FINISHED event, got {finished_count}"
            )
        if not raw_request_hashes or not raw_response_hashes:
            raise FormingError("memory reflection is missing raw provider transport")
        manifest = runtime.manifest
        try:
            return MemoryReflectionResult(
                final_text=result.final_text,
                runtime_plugin_id=manifest.plugin_id,
                runtime_plugin_version=manifest.version,
                assembled_request_artifact=assembled_ref.sha256,
                raw_request_artifacts=raw_request_hashes,
                raw_response_artifacts=raw_response_hashes,
                result_artifact=result_ref.sha256,
            )
        except ValidationError as exc:
            raise FormingError(f"invalid memory reflection result: {exc}") from exc

    def _reconstruct_memory_reflection(
        self, runtime: AgentRuntime
    ) -> MemoryReflectionResult | None:
        """Restore a completed Reflection call without replaying Provider I/O."""
        assembled: str | None = None
        raw_requests: list[str] = []
        raw_responses: list[str] = []
        result_ref: str | None = None
        for envelope in self._store.iter_episode_events(self._episode_id):
            payload = envelope.event.payload
            if envelope.event_type is EventType.MEMORY_REFLECTION_REQUEST_RAW:
                purpose = payload.get("purpose")
                if purpose == "assembled_memory_reflection_request":
                    assembled = str(payload["artifact_sha256"])
                elif purpose == "provider_raw_memory_reflection_request":
                    raw_requests.append(str(payload["artifact_sha256"]))
            elif envelope.event_type is EventType.MEMORY_REFLECTION_RESPONSE_RAW:
                raw_responses.append(str(payload["artifact_sha256"]))
            elif envelope.event_type is EventType.MEMORY_REFLECTION_FINISHED:
                if result_ref is not None:
                    raise FormingError("multiple durable memory reflection results")
                result_ref = str(payload["artifact_sha256"])
        if result_ref is None:
            return None
        if assembled is None or not raw_requests or not raw_responses:
            raise FormingError("durable memory reflection result has incomplete transport evidence")
        result = AgentResult.model_validate_json(self._artifacts.get(result_ref))
        manifest = runtime.manifest
        return MemoryReflectionResult(
            final_text=result.final_text,
            runtime_plugin_id=manifest.plugin_id,
            runtime_plugin_version=manifest.version,
            assembled_request_artifact=assembled,
            raw_request_artifacts=raw_requests,
            raw_response_artifacts=raw_responses,
            result_artifact=result_ref,
        )

    def _phase_organize(
        self,
        context: PipelineContext,
        view: MemoryView,
        drafts: Sequence[Any],
        outcome: OutcomeObservation,
    ) -> list[MemoryCommand]:
        organizer_context = context.model_copy(
            update={
                "metadata": {
                    **context.metadata,
                    FAILURE_CLASS_METADATA_KEY: outcome.failure_class.value,
                }
            }
        )
        commands = self._deps.profile.organizer.plan(drafts, view, organizer_context)
        for command in commands:
            if command.draft is not None:
                self._validate_embedding_projection([command.draft], context)
        return commands

    def _phase_organize_best_effort(
        self,
        context: PipelineContext,
        view: MemoryView,
        drafts: Sequence[MemoryDraft],
        outcome: OutcomeObservation,
    ) -> tuple[list[MemoryDraft], list[MemoryCommand]]:
        """Drop drafts if the Organizer cannot preserve Memory invariants."""
        try:
            commands = self._phase_organize(context, view, drafts, outcome)
            return list(drafts), commands
        except FormingError as error:
            organizer = self._deps.profile.organizer
            self._audit(
                EventType.MEMORY_FORMATION_SKIPPED,
                self._op(EpisodePhase.ORGANIZE_MEMORY, "formation:skipped"),
                {
                    "component_id": getattr(organizer, "component_id", type(organizer).__name__),
                    "stage": "organizer",
                    "exception_type": type(error).__name__,
                    "message": str(error),
                    "fallback": "zero_drafts",
                    "task_outcome_preserved": True,
                    "credit_q_preserved": True,
                },
            )
            return [], []

    # -- atomic final commit --------------------------------------------
    def _phase_commit(
        self,
        context: PipelineContext,
        view: MemoryView,
        trajectory: list[RuntimeEvent],
        outcome: OutcomeObservation,
        reward: float | None,
        credits: Sequence[Any],
        estimates: Sequence[UtilityEstimate],
        drafts: Sequence[Any],
        commands: Sequence[Any],
    ) -> EpisodeStatus:
        existing_ids = {str(e.memory_id) for e in view.entries}
        seqs = [e.seq for e in self._store.iter_episode_events(self._episode_id)]
        event_range = (min(seqs), max(seqs)) if seqs else (0, 0)
        provenance = MemoryProvenance(
            suite_id=self._suite_ref.suite_id,
            instance_id=InstanceId(self._instance_id),
            episode_id=self._episode_id,
            event_range=event_range,
            outcome_ref=outcome.outcome_ref,
        )
        materialization_error: Exception | None = None
        try:
            materialization = materialize_commands(
                commands,
                embedder=self._deps.embedder,
                index_version=self._deps.index_config.index_version,
                artifact_store=self._artifacts,
                provenance=provenance,
                existing_memory_ids=existing_ids,
            )
        except Exception as error:
            # Materialization is a post-evaluator learning projection. A
            # transport failure, dimension mismatch, or artifact error here
            # must not erase a trusted Task outcome or eligible Credit/Q. Keep
            # the fallback decision in the same atomic terminal transaction so
            # a crash cannot persist "skipped" without also closing exactly
            # once. Unreferenced CAS blobs from a partial attempt are harmless.
            materialization_error = error
            materialization = Materialization()
            drafts = []
            commands = []
        final_status = terminal_status_for_failure(outcome.failure_class)
        with self._store.transaction("commit_episode") as txn:
            if materialization_error is not None:
                embedder = self._deps.embedder
                txn.append_event(
                    self._event(
                        EventType.MEMORY_FORMATION_SKIPPED,
                        self._op(EpisodePhase.COMMIT_EPISODE, "materialization:skipped"),
                        {
                            "component_id": getattr(
                                embedder, "component_id", type(embedder).__name__
                            ),
                            "stage": "materialization",
                            "exception_type": type(materialization_error).__name__,
                            "message": str(materialization_error),
                            "fallback": "zero_drafts",
                            "task_outcome_preserved": True,
                            "credit_q_preserved": True,
                        },
                    )
                )
            txn.append_event(
                self._event(
                    EventType.CREDITS_ASSIGNED,
                    self._op(EpisodePhase.ASSIGN_CREDIT),
                    {
                        "credits": [c.model_dump(mode="json") for c in credits],
                        "reward": reward,
                    },
                )
            )
            if estimates:
                txn.commit_utilities(
                    run_id=self._run_id,
                    episode_id=self._episode_id,
                    operation_id=self._op(EpisodePhase.UPDATE_UTILITY),
                    wall_time=self._wall_time(),
                    estimates=estimates,
                )
            txn.append_event(
                self._event(
                    EventType.MEMORY_DRAFTED,
                    self._op(EpisodePhase.FORM_MEMORY),
                    {"drafts": [d.model_dump(mode="json") for d in drafts]},
                )
            )
            txn.append_event(
                self._event(
                    EventType.ORGANIZATION_PLANNED,
                    self._op(EpisodePhase.ORGANIZE_MEMORY),
                    {"commands": [c.model_dump(mode="json") for c in commands]},
                )
            )
            for ref in materialization.artifacts:
                txn.register_artifact(ref)
            if (
                materialization.entries
                or materialization.retrieval_keys
                or materialization.embeddings
                or materialization.relations
                or materialization.status_changes
            ):
                txn.commit_memories(
                    run_id=self._run_id,
                    episode_id=self._episode_id,
                    operation_id=self._op(EpisodePhase.COMMIT_EPISODE),
                    wall_time=self._wall_time(),
                    entries=materialization.entries,
                    retrieval_keys=materialization.retrieval_keys,
                    embeddings=materialization.embeddings,
                    relations=materialization.relations,
                    status_changes=materialization.status_changes,
                )
            txn.complete_episode(
                self._episode_id,
                final_status,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.COMMIT_EPISODE, "close"),
                wall_time=self._wall_time(),
            )
        return final_status

    # -- checkpoint ------------------------------------------------------
    def _checkpoint_id(self) -> str:
        from memrl.experiment.scheduler import stable_id

        return stable_id("checkpoint", self._run_id, self._episode_id)

    def _ensure_checkpoint(self) -> None:
        if self._deps.checkpoint_dir is None:
            return
        checkpoint_id = self._checkpoint_id()
        if self._store.get_checkpoint(checkpoint_id) is not None:
            return
        export_checkpoint(
            self._store,
            run_id=self._run_id,
            export_dir=self._deps.checkpoint_dir / self._run_id / self._episode_id,
            wall_time=self._wall_time(),
            checkpoint_id=checkpoint_id,
        )

    # -- terminal closes ---------------------------------------------------
    def _close_infra(self, outcome: OutcomeObservation) -> EpisodeResult:
        with self._store.transaction("close_infra") as txn:
            txn.append_event(
                self._event(
                    EventType.INFRASTRUCTURE_ERROR_CLASSIFIED,
                    self._op(EpisodePhase.CLASSIFY_OUTCOME, "infra"),
                    {
                        "failure_class": outcome.failure_class.value,
                        "outcome_ref": str(outcome.outcome_ref),
                    },
                )
            )
            txn.complete_episode(
                self._episode_id,
                EpisodeStatus.INFRA_ERROR,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.COMMIT_EPISODE, "close:infra_error"),
                wall_time=self._wall_time(),
            )
        self._ensure_checkpoint()
        return EpisodeResult(
            episode_id=self._episode_id,
            status=EpisodeStatus.INFRA_ERROR,
            outcome=outcome,
            reward=None,
        )

    def _close_runtime_failure(self, failure: RawFailure) -> EpisodeResult:
        if not failure.artifact_hashes:
            ref = self._persist_raw(
                canonical_json(failure).encode("utf-8"),
                schema=RUNTIME_ERROR_SCHEMA,
                event_type=EventType.RUNTIME_ERROR_RAW,
                operation_id=self._op(EpisodePhase.RUN_AGENT, "error"),
                payload={
                    "stage": failure.stage,
                    "message": failure.message,
                    "retryable": failure.retryable,
                },
            )
            failure = failure.model_copy(update={"artifact_hashes": [ref.sha256]})
        failure_class = (
            FailureClass.INFRASTRUCTURE_ERROR
            if failure.retryable is not None
            else self._environment.classify_infrastructure_error(failure)
        )
        if failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            status = EpisodeStatus.INFRA_ERROR
            audit_type = EventType.INFRASTRUCTURE_ERROR_CLASSIFIED
        else:
            # A non-infra runtime failure means the transcript cannot be
            # trusted; close invalid rather than emit a spurious negative reward.
            status = EpisodeStatus.INVALID_LOG
            audit_type = EventType.LOG_COMPLETENESS_VALIDATED
        with self._store.transaction("close_runtime_failure") as txn:
            txn.append_event(
                self._event(
                    audit_type,
                    self._op(EpisodePhase.RUN_AGENT, f"close:{status.value}"),
                    {
                        "stage": failure.stage,
                        "message": failure.message,
                        "status": status.value,
                        "retryable": failure.retryable,
                        "artifact_hashes": failure.artifact_hashes,
                    },
                )
            )
            txn.complete_episode(
                self._episode_id,
                status,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.COMMIT_EPISODE, f"close:{status.value}"),
                wall_time=self._wall_time(),
            )
        self._ensure_checkpoint()
        return EpisodeResult(episode_id=self._episode_id, status=status, outcome=None, reward=None)

    def _close_learning_failure(
        self,
        outcome: OutcomeObservation,
        reward: float | None,
        error: BaseException,
        *,
        phase: EpisodePhase,
    ) -> EpisodeResult:
        """Preserve a trusted Task result while atomically skipping learning.

        This path is reachable only after the evaluator result and raw-log
        completeness have both passed. No Credit, Utility or Memory projection
        is committed; the terminal reason makes that missing learning explicit.
        """
        status = terminal_status_for_failure(outcome.failure_class)
        with self._store.transaction("close_learning_failure") as txn:
            txn.append_event(
                self._event(
                    EventType.EPISODE_TERMINAL_REASON,
                    self._op(EpisodePhase.COMMIT_EPISODE, f"learning-failed:{phase.value}"),
                    {
                        "exception_type": type(error).__name__,
                        "message": str(error),
                        "phase": phase.value,
                        "status": status.value,
                        "task_outcome_preserved": True,
                        "learning_committed": False,
                    },
                )
            )
            txn.complete_episode(
                self._episode_id,
                status,
                run_id=self._run_id,
                operation_id=self._op(
                    EpisodePhase.COMMIT_EPISODE,
                    f"close:learning-failed:{phase.value}",
                ),
                wall_time=self._wall_time(),
            )
        self._ensure_checkpoint()
        return EpisodeResult(
            episode_id=self._episode_id,
            status=status,
            outcome=outcome,
            reward=reward,
        )

    def _close_simple(
        self,
        status: EpisodeStatus,
        error: BaseException,
        *,
        phase: EpisodePhase,
    ) -> EpisodeResult:
        with self._store.transaction("close_simple") as txn:
            txn.append_event(
                self._event(
                    EventType.EPISODE_TERMINAL_REASON,
                    self._op(EpisodePhase.COMMIT_EPISODE, f"reason:{status.value}"),
                    {
                        "exception_type": type(error).__name__,
                        "message": str(error),
                        "phase": phase.value,
                        "status": status.value,
                        "task_outcome_preserved": False,
                        "learning_committed": False,
                    },
                )
            )
            txn.complete_episode(
                self._episode_id,
                status,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.COMMIT_EPISODE, f"close:{status.value}"),
                wall_time=self._wall_time(),
            )
        self._ensure_checkpoint()
        return EpisodeResult(episode_id=self._episode_id, status=status, outcome=None, reward=None)

    def _close_budget_exhausted(
        self,
        error: BaseException,
        *,
        phase: EpisodePhase,
        context: PipelineContext | None,
        view: MemoryView | None,
        trajectory: list[RuntimeEvent] | None,
        start_monotonic: float | None,
    ) -> EpisodeResult:
        """Close a budget-exhausted Episode preserving near-final evidence.

        Unlike ``_close_simple``, this close attempts a best-effort,
        fail-closed budget-terminal memory formation (2026-08-18): capsules
        built from in-session verifier evidence carry an explicit
        ``budget_exhausted`` cause. The reward/Q ledger is untouched (no
        outcome, no credit, no utility update), and any failure inside the
        memory attempt degrades to a plain terminal close.
        """
        drafts: list[Any] = []
        commands: list[Any] = []
        materialization: Materialization | None = None
        summary: dict[str, Any] = {"status": "skipped", "committed": False}
        attempt = self._budget_memory_best_effort(
            context=context,
            view=view,
            trajectory=trajectory,
            start_monotonic=start_monotonic,
        )
        if attempt is not None:
            drafts, commands, materialization, summary = attempt
        with self._store.transaction("close_budget_exhausted") as txn:
            txn.append_event(
                self._event(
                    EventType.EPISODE_TERMINAL_REASON,
                    self._op(EpisodePhase.COMMIT_EPISODE, "reason:budget_exhausted"),
                    {
                        "exception_type": type(error).__name__,
                        "message": str(error),
                        "phase": phase.value,
                        "status": EpisodeStatus.BUDGET_EXHAUSTED.value,
                        "task_outcome_preserved": False,
                        "learning_committed": bool(summary.get("committed")),
                        "budget_memory": summary,
                    },
                )
            )
            if drafts:
                txn.append_event(
                    self._event(
                        EventType.MEMORY_DRAFTED,
                        self._op(EpisodePhase.FORM_MEMORY, "budget-terminal"),
                        {"drafts": [d.model_dump(mode="json") for d in drafts]},
                    )
                )
                txn.append_event(
                    self._event(
                        EventType.ORGANIZATION_PLANNED,
                        self._op(EpisodePhase.ORGANIZE_MEMORY, "budget-terminal"),
                        {"commands": [c.model_dump(mode="json") for c in commands]},
                    )
                )
            if materialization is not None:
                for ref in materialization.artifacts:
                    txn.register_artifact(ref)
                if (
                    materialization.entries
                    or materialization.retrieval_keys
                    or materialization.embeddings
                    or materialization.relations
                    or materialization.status_changes
                ):
                    txn.commit_memories(
                        run_id=self._run_id,
                        episode_id=self._episode_id,
                        operation_id=self._op(EpisodePhase.COMMIT_EPISODE, "budget-terminal"),
                        wall_time=self._wall_time(),
                        entries=materialization.entries,
                        retrieval_keys=materialization.retrieval_keys,
                        embeddings=materialization.embeddings,
                        relations=materialization.relations,
                        status_changes=materialization.status_changes,
                    )
            txn.complete_episode(
                self._episode_id,
                EpisodeStatus.BUDGET_EXHAUSTED,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.COMMIT_EPISODE, "close:budget_exhausted"),
                wall_time=self._wall_time(),
            )
        self._ensure_checkpoint()
        return EpisodeResult(
            episode_id=self._episode_id,
            status=EpisodeStatus.BUDGET_EXHAUSTED,
            outcome=None,
            reward=None,
        )

    def _budget_memory_best_effort(
        self,
        *,
        context: PipelineContext | None,
        view: MemoryView | None,
        trajectory: list[RuntimeEvent] | None,
        start_monotonic: float | None,
    ) -> tuple[list[Any], list[Any], Materialization | None, dict[str, Any]] | None:
        """Attempt budget-terminal capsule formation; ``None`` means skipped.

        Fail-closed gates: memory must be mutable, the Former must expose
        ``form_budget_terminal``, the episode log must pass the same
        completeness validation as normal learning, and any exception skips
        memory without affecting the terminal close result.
        """
        if not self._memory_mutable():
            return None
        former = self._deps.profile.former
        form_budget_terminal = getattr(former, "form_budget_terminal", None)
        if not callable(form_budget_terminal) or context is None or view is None:
            return None
        if trajectory is None:
            # The budget exception unwinds _phase_run_agent before its
            # return value binds, so rebuild the durable public prefix
            # (assistant messages + tool pairs) from persisted events —
            # the same reconstruction the pretermination boundary uses.
            try:
                trajectory = self._reconstruct_partial_agent_trajectory()
            except Exception:
                return None
            if not trajectory:
                return None
        summary: dict[str, Any] = {
            "status": "skipped",
            "committed": False,
            "component_id": getattr(former, "component_id", type(former).__name__),
        }
        try:
            evidence = self._build_evidence()
            report = validate_budget_terminal_completeness(
                evidence, artifact_exists=self._artifacts.exists
            )
            self._audit(
                EventType.LOG_COMPLETENESS_VALIDATED,
                self._op(EpisodePhase.VALIDATE_LOG_COMPLETENESS, "budget-terminal"),
                {"ok": report.ok, "issues": list(report.issues), "scope": "budget_terminal"},
            )
            if not report.ok:
                summary["status"] = "log_incomplete"
                summary["message"] = "; ".join(report.issues)[:200]
                return [], [], None, summary
        except LogCompletenessError as error:
            summary["status"] = "log_incomplete"
            summary["message"] = str(error)[:200]
            return [], [], None, summary
        try:
            wall_time_seconds = (
                self._deps.monotonic() - start_monotonic if start_monotonic is not None else None
            )
            reflection = self._budget_reflection_best_effort(
                former,
                trajectory,
                context,
                wall_time_seconds=wall_time_seconds,
            )
            if reflection is None:
                summary["reflection"] = "not_run"
            else:
                summary["reflection"] = "complete"
            try:
                drafts = list(
                    form_budget_terminal(
                        trajectory,
                        context,
                        budget_wall_time_seconds=wall_time_seconds,
                        reflection=reflection,
                    )
                )
            except TypeError:
                # Formers predating the reflection parameter keep the
                # deterministic-only budget capsule.
                drafts = list(
                    form_budget_terminal(
                        trajectory, context, budget_wall_time_seconds=wall_time_seconds
                    )
                )
            if not drafts:
                summary["status"] = "no_drafts"
                return [], [], None, summary
            organizer_context = context.model_copy(
                update={
                    "metadata": {
                        **context.metadata,
                        FAILURE_CLASS_METADATA_KEY: "budget_exhausted",
                    }
                }
            )
            commands = self._deps.profile.organizer.plan(drafts, view, organizer_context)
            for command in commands:
                if command.draft is not None:
                    self._validate_embedding_projection([command.draft], context)
            if not commands:
                summary["status"] = "organizer_discarded"
                return drafts, [], None, summary
            seqs = [e.seq for e in self._store.iter_episode_events(self._episode_id)]
            provenance = MemoryProvenance(
                suite_id=self._suite_ref.suite_id,
                instance_id=InstanceId(self._instance_id),
                episode_id=self._episode_id,
                event_range=(min(seqs), max(seqs)) if seqs else (0, 0),
                outcome_ref=None,
            )
            existing_ids = {str(e.memory_id) for e in view.entries}
            materialization = materialize_commands(
                commands,
                embedder=self._deps.embedder,
                index_version=self._deps.index_config.index_version,
                artifact_store=self._artifacts,
                provenance=provenance,
                existing_memory_ids=existing_ids,
            )
            terminal = _budget_terminal_from_draft(drafts[0])
            summary.update(
                {
                    "status": "ok",
                    "committed": bool(materialization.entries),
                    "memory_ids": [str(e.memory_id) for e in materialization.entries],
                    "cause": (terminal or {}).get("cause"),
                    "confidence": (terminal or {}).get("confidence"),
                }
            )
            return drafts, commands, materialization, summary
        except Exception as error:
            return (
                [],
                [],
                None,
                {
                    **summary,
                    "status": f"error:{type(error).__name__}",
                    "message": str(error)[:200],
                },
            )

    def _budget_reflection_best_effort(
        self,
        former: Any,
        trajectory: list[RuntimeEvent],
        context: PipelineContext,
        *,
        wall_time_seconds: float | None,
    ) -> Any:
        """Run one budget-terminal reflection call; ``None`` degrades safely.

        The capsule stays deterministic-only when the Former has no budget
        prompt builder, no reflection Runtime is wired, or the call fails
        (including learning-budget exhaustion mid-reflection).
        """
        budget_prompt_builder = getattr(former, "budget_reflection_prompt", None)
        if not callable(budget_prompt_builder) or self._deps.reflection_runtime is None:
            return None
        try:
            prompt = budget_prompt_builder(
                trajectory, context, budget_wall_time_seconds=wall_time_seconds
            )
            return self._run_memory_reflection(prompt, self._deps.reflection_runtime)
        except Exception:
            return None

    def _close_invalid_plugin(self, reason: str) -> EpisodeResult:
        with self._store.transaction("close_invalid_plugin") as txn:
            txn.append_event(
                self._event(
                    EventType.OUTCOME_CLASSIFIED,
                    self._op(EpisodePhase.PREPARE, "invalid-plugin"),
                    {"reason": reason, "status": EpisodeStatus.INVALID_PLUGIN.value},
                )
            )
            txn.complete_episode(
                self._episode_id,
                EpisodeStatus.INVALID_PLUGIN,
                run_id=self._run_id,
                operation_id=self._op(EpisodePhase.COMMIT_EPISODE, "close:invalid_plugin"),
                wall_time=self._wall_time(),
            )
        self._ensure_checkpoint()
        return EpisodeResult(
            episode_id=self._episode_id,
            status=EpisodeStatus.INVALID_PLUGIN,
            outcome=None,
            reward=None,
        )

    # -- terminal reconstruction (resume of a finished episode) ----------
    def _reconstruct_terminal(self, status: EpisodeStatus) -> EpisodeResult:
        # Reconstruct the same public result returned by the original close.
        # An EVALUATION_COMPLETED event can exist before a later budget or
        # completeness failure, but those no-learning closes intentionally
        # suppress both outcome and reward.  Never turn that audit evidence
        # into a reward merely because the Episode is being resumed.
        if status in {
            EpisodeStatus.COMPLETE,
            EpisodeStatus.EFFECTIVE_FAILURE,
            EpisodeStatus.RED_LINE_VIOLATION,
        }:
            outcome = self._reconstruct_outcome()
            reward = self._deps.reward_mapper.reward(outcome) if outcome is not None else None
        elif status is EpisodeStatus.INFRA_ERROR:
            outcome = self._reconstruct_outcome()
            reward = None
        else:
            outcome = None
            reward = None
        self._ensure_checkpoint()
        return EpisodeResult(
            episode_id=self._episode_id, status=status, outcome=outcome, reward=reward
        )

    def _reconstruct_outcome(self) -> OutcomeObservation | None:
        for envelope in self._store.iter_episode_events(self._episode_id):
            if envelope.event_type is EventType.EVALUATION_COMPLETED:
                # Stored via model_dump(mode="json"): enums are strings, so
                # parse through JSON mode (matching the projection fold).
                return OutcomeObservation.model_validate_json(
                    canonical_json(envelope.event.payload["outcome"])
                )
        return None


class _InvalidPlugin(EngineError):
    """The memory profile / plugin configuration is invalid (INVALID_PLUGIN)."""
