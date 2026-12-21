"""Deterministic synthetic task suite for Engine/Memory pipeline tests.

The suite is fully deterministic: content-addressed snapshots, stable
instance order, idempotent per-episode environments, config-driven
outcomes, and idempotent tool execution keyed by the Engine-supplied
``operation_id``. It exists so M3 runner tests can prove orchestration,
causal-arm, memory-visibility and crash/resume semantics without any
model, network or hardware dependency. It is a fixture, not a benchmark —
its outcomes say nothing about real task performance.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from memrl.contracts.runtime import AgentInput, AgentMessage, AgentResult, ToolBinding, ToolSpec
from memrl.contracts.task import (
    EpisodeEnvironment,
    EpisodeResources,
    LeakagePolicy,
    MetricSet,
    OutcomeDraft,
    RawFailure,
    TaskEvaluation,
    TaskRawArtifact,
    ToolExecutionResult,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel, canonical_json
from memrl.domain.episode import EpisodeSpec
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    TaskStatus,
)
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.domain.task import InstanceId, SuiteId, TaskInstance, TaskSnapshot, TaskSuiteRef
from memrl.experiment.scheduler import stable_id

SUITE_ID = "synthetic"
PLUGIN_VERSION = "0.1.0"
INTERFACE_VERSION = "1"
TOOL_NAME = "lookup_hint"
TOOL_EXECUTOR = "synthetic.lookup_hint"


class SyntheticTaskError(Exception):
    """Synthetic task contract violation (fail-closed)."""


class SyntheticInstanceConfig(StrictModel):
    """One deterministic synthetic instance."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    instance_id: str = Field(min_length=1)
    query_text: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    mode: Literal["success", "effective_failure", "infra_error", "red_line_violation"] = "success"
    tool_response: str | None = None


class SyntheticTaskConfig(StrictModel):
    """Whole-suite configuration (snapshot input)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    instances: list[SyntheticInstanceConfig] = Field(min_length=1)

    def instance_map(self) -> dict[str, SyntheticInstanceConfig]:
        mapping: dict[str, SyntheticInstanceConfig] = {}
        for instance in self.instances:
            if instance.instance_id in mapping:
                raise SyntheticTaskError(f"duplicate instance id: {instance.instance_id!r}")
            mapping[instance.instance_id] = instance
        return mapping


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _suite_ref() -> TaskSuiteRef:
    return TaskSuiteRef(
        suite_id=SuiteId(SUITE_ID),
        plugin_version=PLUGIN_VERSION,
        interface_version=INTERFACE_VERSION,
    )


class SyntheticEnvironment:
    """Per-episode deterministic environment (``EpisodeEnvironment``)."""

    def __init__(self, instance: SyntheticInstanceConfig, episode: EpisodeSpec) -> None:
        self._instance = instance
        self._episode = episode
        self._prepared = False
        self._closed = False
        self._tool_cache: dict[str, tuple[str, ToolExecutionResult]] = {}
        self._eval_cache: dict[str, tuple[str, TaskEvaluation]] = {}

    @property
    def episode_key(self) -> str:
        """Canonical scheduler episode ID deterministically derived from the spec."""
        return stable_id(
            "episode",
            self._episode.run_id,
            self._episode.epoch_index,
            self._instance.instance_id,
            self._episode.episode_index,
        )

    def prepare(self) -> EpisodeResources:
        """Idempotent: repeated calls return the same deterministic refs."""
        self._prepared = True
        workspace = _hash_text(
            canonical_json(
                ["synthetic-workspace", self._instance.instance_id, self._episode.episode_index]
            )
        )
        return EpisodeResources(
            workspace_ref=f"synthetic://workspace/{workspace[:16]}",
            static_knowledge_refs=[],
            extra={"instance_id": self._instance.instance_id},
        )

    @property
    def prepared(self) -> bool:
        return self._prepared

    def initial_agent_input(self) -> AgentInput:
        return AgentInput(
            messages=[AgentMessage(role="user", content=self._instance.query_text)],
            resource_refs=[],
        )

    def tool_bindings(self) -> Sequence[ToolBinding]:
        if self._instance.tool_response is None:
            return []
        return [
            ToolBinding(
                spec=ToolSpec(
                    name=TOOL_NAME,
                    description="Return a deterministic hint for the task query.",
                    input_schema={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
                executor=TOOL_EXECUTOR,
            )
        ]

    def execute_tool(
        self, executor: str, arguments: dict[str, JsonValue], *, operation_id: str
    ) -> ToolExecutionResult:
        """Idempotent execution keyed by ``operation_id``.

        The same operation id with canonically identical arguments returns
        the cached result without re-execution; the same id with different
        arguments is a replay conflict and raises (fail-closed).
        """
        if executor != TOOL_EXECUTOR or self._instance.tool_response is None:
            raise SyntheticTaskError(f"unknown tool executor: {executor!r}")
        args_key = canonical_json(arguments)
        cached = self._tool_cache.get(operation_id)
        if cached is not None:
            cached_args, cached_result = cached
            if cached_args != args_key:
                raise SyntheticTaskError(
                    f"tool operation {operation_id!r} replayed with different arguments"
                )
            return cached_result
        result = ToolExecutionResult(
            output_text=self._instance.tool_response,
            metadata={"instance_id": self._instance.instance_id},
        )
        self._tool_cache[operation_id] = (args_key, result)
        return result

    @property
    def tool_call_count(self) -> int:
        """Number of distinct tool operations executed (audit for tests)."""
        return len(self._tool_cache)

    def case_evidence_text(self, result: AgentResult) -> str:
        """Deterministic raw case evidence the runner persists to the CAS."""
        final_sha = _hash_text(result.final_text)
        return canonical_json(
            {
                "case_id": "case-1",
                "episode_id": result.episode_id,
                "instance_id": self._instance.instance_id,
                "mode": self._instance.mode,
                "final_text_sha256": final_sha,
            }
        )

    def evaluate(self, result: AgentResult, *, operation_id: str) -> TaskEvaluation:
        """Deterministic evaluation returning a draft plus raw artifacts.

        Idempotent by ``operation_id``: the same operation id with an identical
        ``result`` returns the cached evaluation; the same id with a different
        result is a replay conflict and raises (fail-closed).
        """
        if result.episode_id != self.episode_key:
            raise SyntheticTaskError(
                f"result episode mismatch: expected {self.episode_key!r}, got {result.episode_id!r}"
            )
        result_key = _hash_text(
            canonical_json(
                [result.episode_id, result.final_text, result.num_turns, result.finish_reason]
            )
        )
        cached = self._eval_cache.get(operation_id)
        if cached is not None:
            cached_key, cached_eval = cached
            if cached_key != result_key:
                raise SyntheticTaskError(
                    f"evaluate operation {operation_id!r} replayed with a different result"
                )
            return cached_eval

        if self._instance.mode == "infra_error":
            task_status = TaskStatus.FAIL
            failure_class = FailureClass.INFRASTRUCTURE_ERROR
            evidence = "simulated infrastructure failure"
        elif self._instance.mode == "red_line_violation":
            task_status = TaskStatus.FAIL
            failure_class = FailureClass.RED_LINE_VIOLATION
            evidence = "simulated red-line violation"
        elif self._instance.mode == "effective_failure":
            task_status = TaskStatus.FAIL
            failure_class = FailureClass.EFFECTIVE_FAILURE
            evidence = "simulated effective failure"
        elif self._instance.expected_answer in result.final_text:
            task_status = TaskStatus.PASS
            failure_class = FailureClass.SUCCESS
            evidence = None
        else:
            task_status = TaskStatus.FAIL
            failure_class = FailureClass.EFFECTIVE_FAILURE
            evidence = f"expected answer {self._instance.expected_answer!r} not found in final text"

        draft = OutcomeDraft(
            episode_id=result.episode_id,
            task_status=task_status,
            failure_class=failure_class,
            per_case_results=[
                CaseResult(
                    case_id="case-1",
                    status=task_status,
                    metrics={"accuracy": 1.0 if task_status is TaskStatus.PASS else 0.0},
                )
            ],
            task_metrics={"accuracy": 1.0 if task_status is TaskStatus.PASS else 0.0},
            failure_evidence=evidence,
        )
        case_raw = TaskRawArtifact(
            body_base64=base64.b64encode(self.case_evidence_text(result).encode("utf-8")).decode(
                "ascii"
            ),
            mime="application/json",
            artifact_schema="synthetic_case_result/v1",
            producer="synthetic.evaluator",
            case_id="case-1",
        )
        summary_raw = TaskRawArtifact(
            body_base64=base64.b64encode(
                canonical_json(
                    {
                        "episode_id": result.episode_id,
                        "instance_id": self._instance.instance_id,
                        "task_status": task_status.value,
                        "failure_class": failure_class.value,
                    }
                ).encode("utf-8")
            ).decode("ascii"),
            mime="application/json",
            artifact_schema="synthetic_evaluation_summary/v1",
            producer="synthetic.evaluator",
            case_id=None,
        )
        evaluation = TaskEvaluation(draft=draft, raw_artifacts=[case_raw, summary_raw])
        self._eval_cache[operation_id] = (result_key, evaluation)
        return evaluation

    def classify_infrastructure_error(self, failure: RawFailure) -> FailureClass:
        """Config-driven classification for raw failures."""
        if self._instance.mode == "infra_error" or failure.stage.startswith("infra"):
            return FailureClass.INFRASTRUCTURE_ERROR
        return FailureClass.EFFECTIVE_FAILURE

    def leakage_policy(self) -> LeakagePolicy:
        return LeakagePolicy(
            forbidden_path_patterns=["**/golden.py", "**/reports/**", "**/.git/**"],
            allow_static_knowledge=False,
        )

    def close(self) -> None:
        """Repeatable: closing twice is a no-op."""
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed


class SyntheticTaskSuite:
    """Deterministic ``TaskSuitePlugin`` fixture."""

    component_id = "synthetic_task_suite_v1"

    def __init__(self, config: SyntheticTaskConfig) -> None:
        self._config = config
        # Fail fast on duplicate instance ids at construction.
        self._config.instance_map()

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=SUITE_ID,
            version=PLUGIN_VERSION,
            interface_version=INTERFACE_VERSION,
            source=PluginSource(distribution="memrl.testing", source_hash="in-tree"),
            config_schema="synthetic_task_config/v1",
            capabilities=["deterministic", "replayable", "tools"],
            deterministic=True,
            replayable=True,
            required_artifact_schemas=[],
        )

    def snapshot(self, config: JsonValue) -> TaskSnapshot:
        """Content-addressed snapshot; the config argument must match."""
        canonical = canonical_json(self._config)
        if config is not None and canonical_json(config) != canonical:
            raise SyntheticTaskError("snapshot config does not match suite configuration")
        return TaskSnapshot(
            suite=_suite_ref(),
            snapshot_hash=_hash_text(canonical),
            config=self._config.model_dump(mode="json"),
        )

    def list_instances(self, snapshot: TaskSnapshot) -> Sequence[TaskInstance]:
        if snapshot.suite != _suite_ref():
            raise SyntheticTaskError(f"snapshot suite mismatch: {snapshot.suite.suite_id!r}")
        return [
            TaskInstance(
                suite=_suite_ref(),
                instance_id=InstanceId(instance.instance_id),
                ordinal=index,
                config=instance.model_dump(mode="json"),
            )
            for index, instance in enumerate(self._config.instances)
        ]

    def create_environment(
        self, instance: TaskInstance, episode: EpisodeSpec
    ) -> EpisodeEnvironment:
        mapping = self._config.instance_map()
        instance_config = mapping.get(str(instance.instance_id))
        if instance_config is None:
            raise SyntheticTaskError(f"unknown instance: {instance.instance_id!r}")
        return SyntheticEnvironment(instance_config, episode)

    def aggregate(self, outcomes: Sequence[OutcomeObservation]) -> MetricSet:
        total = float(len(outcomes))
        if total == 0.0:
            return {"episodes": 0.0, "success_rate": 0.0}
        successes = sum(1 for o in outcomes if o.failure_class is FailureClass.SUCCESS)
        infra = sum(1 for o in outcomes if o.failure_class is FailureClass.INFRASTRUCTURE_ERROR)
        effective = sum(1 for o in outcomes if o.failure_class is FailureClass.EFFECTIVE_FAILURE)
        red_line = sum(1 for o in outcomes if o.failure_class is FailureClass.RED_LINE_VIOLATION)
        return {
            "episodes": total,
            "successes": float(successes),
            "effective_failures": float(effective),
            "infrastructure_errors": float(infra),
            "red_line_violations": float(red_line),
            "success_rate": successes / total,
        }
