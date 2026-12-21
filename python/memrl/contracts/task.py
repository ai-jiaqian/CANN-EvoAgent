"""Task plugin contracts (architecture section 6).

A task plugin owns data snapshots, workspace preparation, neutral tool
definitions, verifier raw results, infrastructure-error classification,
leakage admission and task metric aggregation. It never owns epochs, arms,
memory retrieval, checkpoints or A/B/C logic.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Sequence
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator

from memrl.contracts.runtime import AgentInput, AgentResult, ToolBinding
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.episode import EpisodeSpec
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.domain.plugin import PluginManifest
from memrl.domain.task import JsonValue, TaskInstance, TaskSnapshot

#: Aggregated task metrics keyed by metric name.
MetricSet = dict[str, float]

#: A sha256 hex digest (CAS address).
ArtifactHash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class EpisodeResources(StrictModel):
    """Resources prepared for one episode (workspace, static knowledge)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    workspace_ref: str = Field(min_length=1)
    static_knowledge_refs: list[str] = Field(default_factory=list)
    extra: dict[str, str] = Field(default_factory=dict)


class ToolExecutionResult(StrictModel):
    """Result of one engine-dispatched tool execution.

    ``output_text`` is the exact (possibly truncated) text returned to the
    agent. ``raw_output`` is the untruncated output the engine persists as a
    raw artifact; when None it defaults to ``output_text``. The engine — not
    the runtime — owns admission, budgeting, raw persistence and logging.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    output_text: str
    raw_output: str | None = None
    is_error: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    def raw_text(self) -> str:
        """Untruncated text the engine must persist raw."""
        return self.raw_output if self.raw_output is not None else self.output_text


def _validate_base64(value: str) -> str:
    """Require valid standard base64 (fail-closed on corrupt evidence)."""
    try:
        base64.b64decode(value.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError("raw artifact body must be valid base64-encoded bytes") from exc
    return value


class TaskRawArtifact(StrictModel):
    """One exact raw byte artifact produced by the task verifier.

    ``body_base64`` is the exact untruncated bytes (compile log, evaluator
    stdout/stderr, per-case record) base64-encoded so arbitrary bytes survive
    JSON. ``case_id`` binds the artifact to one declared case; ``None`` means
    an episode-level artifact (e.g. a build log). The engine — not the task
    plugin — persists these to the CAS and records only hashes in canonical
    events. At least one raw artifact is mandatory per evaluation.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    body_base64: str
    mime: str = "text/plain"
    artifact_schema: str = Field(min_length=1)
    producer: str = Field(min_length=1)
    case_id: str | None = None

    _body_valid = field_validator("body_base64")(_validate_base64)

    def body_bytes(self) -> bytes:
        """Decoded exact raw bytes."""
        return base64.b64decode(self.body_base64.encode("ascii"), validate=True)


class OutcomeDraft(StrictModel):
    """Parsed outcome facts produced by the task verifier, before CAS binding.

    Carries no fabricated artifact hashes and no outcome identity: the
    per-case ``raw_artifact_hash`` fields must be ``None`` here and are filled
    in by the engine's finalizer once the raw artifacts are persisted.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    task_status: TaskStatus
    failure_class: FailureClass
    per_case_results: list[CaseResult] = Field(default_factory=list)
    task_metrics: dict[str, float] = Field(default_factory=dict)
    failure_evidence: str | None = None


class TaskEvaluation(StrictModel):
    """The task verifier's complete return: parsed draft + raw evidence.

    ``raw_artifacts`` must be non-empty — a parsed-only task result can never
    satisfy the raw-evidence completeness gate.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    draft: OutcomeDraft
    raw_artifacts: list[TaskRawArtifact] = Field(min_length=1)
    # Operational facts produced by the trusted Task harness. They are kept
    # separate from task_metrics so scheduling/queue time can be audited
    # without being misreported as operator performance.
    metadata: dict[str, Any] = Field(default_factory=dict)


class FinalizedRawArtifact(StrictModel):
    """A raw artifact after CAS persistence: its case binding and content hash."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    case_id: str | None = None
    sha256: ArtifactHash


def finalize_outcome(
    draft: OutcomeDraft, raws: Sequence[FinalizedRawArtifact]
) -> OutcomeObservation:
    """Bind persisted raw hashes into an immutable content-addressed outcome.

    Rules (all fail-closed):

    - at least one raw artifact must be present;
    - at most one raw record per declared case (duplicate ``case_id`` raises);
    - a case-bound raw must reference a declared case (unknown ``case_id``
      raises); episode-level raws (``case_id=None``) are always allowed;
    - the draft's per-case ``raw_artifact_hash`` must be unset (the finalizer
      is the only writer of that field);
    - ``outcome_ref`` is the content hash of every finalized field except the
      ref itself, so identical outcomes dedupe deterministically.
    """
    if not raws:
        raise ValueError("finalize_outcome requires at least one raw artifact")

    declared_case_ids = [case.case_id for case in draft.per_case_results]
    declared_set = set(declared_case_ids)
    case_hash: dict[str, str] = {}
    all_hashes: list[str] = []
    for raw in raws:
        all_hashes.append(raw.sha256)
        if raw.case_id is None:
            continue
        if raw.case_id not in declared_set:
            raise ValueError(f"raw artifact references undeclared case: {raw.case_id!r}")
        if raw.case_id in case_hash:
            raise ValueError(f"multiple raw artifacts for case: {raw.case_id!r}")
        case_hash[raw.case_id] = raw.sha256

    finalized_cases: list[CaseResult] = []
    for case in draft.per_case_results:
        if case.raw_artifact_hash is not None:
            raise ValueError(
                f"draft case {case.case_id!r} already carries a raw_artifact_hash; "
                "only the finalizer may set it"
            )
        finalized_cases.append(
            case.model_copy(update={"raw_artifact_hash": case_hash.get(case.case_id)})
        )

    identity_payload = {
        "episode_id": draft.episode_id,
        "task_status": draft.task_status.value,
        "failure_class": draft.failure_class.value,
        "per_case_results": [c.model_dump(mode="json") for c in finalized_cases],
        "task_metrics": draft.task_metrics,
        "raw_artifact_hashes": all_hashes,
        "failure_evidence": draft.failure_evidence,
    }
    outcome_ref = OutcomeRef(
        hashlib.sha256(canonical_json(identity_payload).encode("utf-8")).hexdigest()
    )
    return OutcomeObservation(
        outcome_ref=outcome_ref,
        episode_id=draft.episode_id,
        task_status=draft.task_status,
        failure_class=draft.failure_class,
        per_case_results=finalized_cases,
        task_metrics=draft.task_metrics,
        raw_artifact_hashes=all_hashes,
        failure_evidence=draft.failure_evidence,
    )


class RawFailure(StrictModel):
    """Raw failure evidence handed to the plugin for classification."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    stage: str = Field(min_length=1)
    message: str
    artifact_hashes: list[str] = Field(default_factory=list)
    retryable: bool | None = None


class LeakagePolicy(StrictModel):
    """Which paths/resources the agent is forbidden from reading."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    forbidden_path_patterns: list[str] = Field(default_factory=list)
    allow_static_knowledge: bool = True


@runtime_checkable
class RetrievalQueryProvider(Protocol):
    """Optional Task-owned semantic query used only for Memory retrieval.

    The Agent execution input remains owned by ``initial_agent_input``.  A
    Task implements this narrower contract when its full execution prompt is
    not the stable semantic identity that Memory should embed and retrieve.
    """

    def retrieval_query_text(self) -> str:
        """Return a deterministic, non-empty query from frozen Task data."""
        ...


@runtime_checkable
class PreAgentTerminationProvider(Protocol):
    """Optional Task-owned terminal decision evaluated before Provider I/O.

    A resumable Task may already have enough durable evidence to end its search
    (for example, a persisted no-improvement streak that exceeds a newly
    attested continuation threshold).  Returning an ``AgentResult`` lets the
    Engine evaluate the existing workspace without paying for another model
    turn.  ``None`` preserves the normal Runtime path.
    """

    def pre_agent_termination(self) -> AgentResult | None:
        """Return a deterministic zero-turn result when Agent execution is unnecessary."""
        ...


@runtime_checkable
class EpisodeEnvironment(Protocol):
    """Per-episode environment created by a task plugin."""

    def prepare(self) -> EpisodeResources:
        """Prepare/reset the workspace. Must be idempotent."""
        ...

    def initial_agent_input(self) -> AgentInput:
        """Initial neutral agent input for this episode."""
        ...

    def tool_bindings(self) -> Sequence[ToolBinding]:
        """Neutral tool definitions and executors for this episode."""
        ...

    def execute_tool(
        self, executor: str, arguments: dict[str, Any], *, operation_id: str
    ) -> ToolExecutionResult:
        """Execute one bound tool by its declared executor name.

        Called only through the engine's Tool Gateway after admission and
        budget reservation; unknown executors and execution failures raise.

        ``operation_id`` is a stable idempotency key derived from the
        runtime's tool ``call_id``. Implementations must be idempotent with
        respect to it: a crash after the canonical TOOL_CALL event but before
        TOOL_RESULT_RAW causes the gateway to re-execute the same call on
        resume (at-least-once delivery), and the environment must either
        return the same result or be side-effect free for duplicate
        ``operation_id`` invocations.
        """
        ...

    def evaluate(self, result: AgentResult, *, operation_id: str) -> TaskEvaluation:
        """Run the verifier and return the draft plus mandatory raw evidence.

        ``operation_id`` is a stable idempotency key derived from the episode.
        Implementations must be idempotent with respect to it: a crash after
        evaluation but before the engine persists the results causes the engine
        to re-invoke with the same ``operation_id``, and the environment must
        return the same evaluation (or be side-effect free) for duplicates.
        """
        ...

    def classify_infrastructure_error(self, failure: RawFailure) -> FailureClass:
        """Classify a raw failure; infrastructure errors never produce reward."""
        ...

    def leakage_policy(self) -> LeakagePolicy:
        """Leakage admission rules for this episode."""
        ...

    def close(self) -> None:
        """Release resources. Must be safe to call repeatedly."""
        ...


@runtime_checkable
class TaskSuitePlugin(Protocol):
    """A task suite plugin, e.g. ``TaskSuitePlugin(id="cann_bench")``."""

    @property
    def manifest(self) -> PluginManifest: ...

    def snapshot(self, config: JsonValue) -> TaskSnapshot:
        """Bind a content-addressed snapshot of the suite's data."""
        ...

    def list_instances(self, snapshot: TaskSnapshot) -> Sequence[TaskInstance]:
        """List immutable instances in deterministic order."""
        ...

    def create_environment(
        self, instance: TaskInstance, episode: EpisodeSpec
    ) -> EpisodeEnvironment:
        """Create a fresh per-episode environment."""
        ...

    def aggregate(self, outcomes: Sequence[OutcomeObservation]) -> MetricSet:
        """Aggregate per-episode outcomes into task metrics."""
        ...
