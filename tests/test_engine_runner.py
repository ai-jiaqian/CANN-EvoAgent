"""EpisodeRunner: full-lifecycle tests over a real SQLite store + CAS.

Covers the paths unit doubles cannot: terminal classification for
success/effective/infra/budget/invalid-log, online memory formation +
injection, Monte Carlo utility updates, checkpoint export/checksum, and
crash-after-each-phase resume equivalence with a real deterministic runtime.

These prove Engine mechanics only — the synthetic task and mock runtime are
deterministic fixtures, never benchmark evidence.
"""

from __future__ import annotations

import base64
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import WALL_TIME, fake_hash
from memrl.contracts.memory import (
    MemoryCommand,
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    MemoryView,
)
from memrl.contracts.runtime import (
    AgentResult,
    AgentRunRequest,
    AgentRuntime,
    Budget,
    RuntimeEvent,
    RuntimeEventKind,
    SessionPolicy,
    ToolGateway,
)
from memrl.domain.episode import EpisodeSpec, EpisodeStatus, Run, RunId
from memrl.domain.events import EventType
from memrl.domain.memory import MemoryKind
from memrl.domain.task import InstanceId
from memrl.engine.budget import BudgetKind, BudgetLedger
from memrl.engine.errors import EpisodePaused
from memrl.engine.reward import TerminalRewardMapper
from memrl.engine.runner import EpisodeDeps, EpisodeRunner, build_memory_view
from memrl.engine.state import EpisodePhase
from memrl.experiment.scheduler import stable_id
from memrl.memory.index import ExactIndexConfig
from memrl.memory.openai_embeddings import OpenAiEmbeddingProviderError
from memrl.memory.profiles import (
    MemoryProfile,
    memrl_value_profile,
    no_memory_profile,
    similarity_memory_profile,
)
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import replay_export, verify_export_checksums
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import (
    MockAgentRuntime,
    MockRuntimeConfig,
    MockRuntimeErrorSpec,
    MockToolCall,
)
from memrl.testing.synthetic import (
    SyntheticInstanceConfig,
    SyntheticTaskConfig,
    SyntheticTaskSuite,
)

RUN_ID = "run-1"
SEED = 42


def test_wall_budget_excludes_this_segment_evaluator_queue_wait() -> None:
    recorded: list[tuple[BudgetKind, float, str]] = []

    class Recorder:
        def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
            recorded.append((kind, amount, operation_key))

    ledger = BudgetLedger(Budget(max_agent_turns=1, max_wall_time_seconds=80), recorder=Recorder())
    ledger.consume(BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS, 30, operation_key="queue:final")
    runner = object.__new__(EpisodeRunner)
    runner._ledger = ledger
    runner._queue_wait_at_segment_start = 0.0
    runner._deps = SimpleNamespace(monotonic=lambda: 100.0)
    runner._consume_wall_time(0.0)
    assert ledger.usage(BudgetKind.WALL_TIME_SECONDS) == 70.0
    assert recorded[-1] == (BudgetKind.WALL_TIME_SECONDS, 70.0, "wall-time")


def test_query_text_prefers_task_retrieval_descriptor_and_preserves_legacy_fallback() -> None:
    descriptor = (
        "CANN Bench operator: sigmoid\n"
        "Signature: sigmoid(Tensor x) -> Tensor y\n"
        "Semantics: y = 1 / (1 + exp(-x))"
    )
    runner = object.__new__(EpisodeRunner)
    runner._environment = SimpleNamespace(  # type: ignore[attr-defined]
        retrieval_query_text=lambda: descriptor,
        initial_agent_input=lambda: SimpleNamespace(
            messages=[SimpleNamespace(role="user", content="full execution prompt")]
        ),
    )
    assert runner._query_text() == descriptor

    runner._environment = SimpleNamespace(  # type: ignore[attr-defined]
        initial_agent_input=lambda: SimpleNamespace(
            messages=[
                SimpleNamespace(role="system", content="ignored"),
                SimpleNamespace(role="user", content="legacy query"),
            ]
        )
    )
    assert runner._query_text() == "legacy query"


def test_episode_context_carries_canonical_instance_id(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    seen_metadata: list[dict[str, object]] = []

    class CapturingFormer:
        def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
            del trajectory, outcome
            seen_metadata.append(dict(context.metadata))
            return []

    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=CapturingFormer())

    result = harness.runner("inst-a", 0).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert seen_metadata == [{"instance_id": "inst-a"}]


def _suite() -> SyntheticTaskSuite:
    return SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="inst-a",
                    query_text="compute alpha",
                    expected_answer="alpha",
                    tool_response="hint: alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="inst-b",
                    query_text="compute beta",
                    expected_answer="beta",
                    mode="effective_failure",
                ),
                SyntheticInstanceConfig(
                    instance_id="inst-c",
                    query_text="compute gamma",
                    expected_answer="gamma",
                    mode="infra_error",
                ),
                SyntheticInstanceConfig(
                    instance_id="inst-rl",
                    query_text="compute delta",
                    expected_answer="delta",
                    mode="red_line_violation",
                ),
            ]
        )
    )


def _episode_id(instance_id: str, episode_index: int, run_id: str = RUN_ID) -> str:
    return stable_id("episode", run_id, 0, instance_id, episode_index)


class _Harness:
    """Assemble a runner against a shared store/CAS for one run namespace."""

    def __init__(
        self,
        store: SQLiteEventStore,
        artifacts: FilesystemArtifactStore,
        *,
        profile_kind: str,
        checkpoint_dir: Path | None,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.checkpoint_dir = checkpoint_dir
        self.embedder = HashEmbedder(dimension=16)
        self.index_config = ExactIndexConfig(
            namespace=RUN_ID,
            index_version="exact_v1",
            model_id=self.embedder.model_id,
            model_version=self.embedder.model_version,
            dimension=self.embedder.dimension,
            dtype=self.embedder.dtype,
        )
        if profile_kind == "A":
            self.profile: MemoryProfile = no_memory_profile()
        elif profile_kind == "B":
            self.profile = similarity_memory_profile(
                embedder=self.embedder,
                vector_source=store,
                index_config=self.index_config,
                text_source=artifacts,
            )
        elif profile_kind == "C":
            self.profile = memrl_value_profile(
                embedder=self.embedder,
                vector_source=store,
                index_config=self.index_config,
                text_source=artifacts,
            )
        else:  # pragma: no cover - guard
            raise ValueError(profile_kind)

    def runner(
        self,
        instance_id: str,
        episode_index: int,
        *,
        mock_config: MockRuntimeConfig | None = None,
        budget: Budget | None = None,
        learning_budget: Budget | None = None,
        reflection_runtime: AgentRuntime | None = None,
        runtime_resource_refs: tuple[str, ...] = (),
        runtime: AgentRuntime | None = None,
        extra: dict[str, object] | None = None,
        crash_hook=None,
    ) -> EpisodeRunner:
        suite = _suite()
        snapshot = suite.snapshot(None)
        instance = next(i for i in suite.list_instances(snapshot) if i.instance_id == instance_id)
        episode_id = _episode_id(instance_id, episode_index)
        spec = EpisodeSpec(
            run_id=RunId(RUN_ID),
            suite_id=snapshot.suite.suite_id,
            instance_id=InstanceId(instance_id),
            epoch_index=0,
            episode_index=episode_index,
            seed=SEED,
        )
        environment = suite.create_environment(instance, spec)
        run = Run(
            run_id=RunId(RUN_ID),
            experiment_id="exp-1",
            arm_id="A",
            replicate_index=0,
            config_resolved_hash=fake_hash(f"config:{RUN_ID}"),
        )
        deps = EpisodeDeps(
            store=self.store,
            artifacts=self.artifacts,
            profile=self.profile,
            embedder=self.embedder,
            index_config=self.index_config,
            injection_budget=None,
            reward_mapper=TerminalRewardMapper(),
            checkpoint_dir=self.checkpoint_dir,
            reflection_runtime=reflection_runtime,
            wall_time=lambda: WALL_TIME,
            crash_hook=crash_hook if crash_hook is not None else (lambda phase: None),
            extra={} if extra is None else dict(extra),
        )
        return EpisodeRunner(
            deps,
            run=run,
            suite_ref=snapshot.suite,
            instance_id=instance_id,
            epoch_index=0,
            episode_index=episode_index,
            episode_id=episode_id,
            decision_point_id=stable_id("decision-point", episode_id, "episode_start", 0),
            seed=SEED,
            environment=environment,
            runtime=runtime or MockAgentRuntime(mock_config or _success_mock()),
            budget=budget or Budget(max_agent_turns=8),
            learning_budget=learning_budget,
            session_policy=SessionPolicy(),
            runtime_resource_refs=runtime_resource_refs,
        )


def _success_mock() -> MockRuntimeConfig:
    return MockRuntimeConfig(
        final_text="the answer is alpha",
        tool_calls=[MockToolCall(tool_name="lookup_hint", arguments={"query": "compute alpha"})],
    )


def _plain_mock(final_text: str = "the answer is alpha") -> MockRuntimeConfig:
    """Mock without tool calls (for instances that bind no tools)."""
    return MockRuntimeConfig(final_text=final_text)


class _RequestOnlyPausedRuntime(MockAgentRuntime):
    """Model the exact process boundary that left the formal GELU request open."""

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway):  # type: ignore[no-untyped-def]
        del tool_gateway
        turn = request.resume_turn_offset + 1
        yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": turn})
        yield RuntimeEvent(
            kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
            payload={
                "request_id": f"{request.episode_id}:provider:{turn}:attempt:1",
                "attempt": 1,
                "body_base64": base64.b64encode(b"request-only").decode("ascii"),
            },
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            payload={
                "request_id": f"{request.episode_id}:provider:{turn}:attempt:1",
                "attempt": 1,
                "body_base64": base64.b64encode(b"partial-response").decode("ascii"),
                "status": 200,
                "final": False,
            },
        )
        raise EpisodePaused("operator stopped process after request capture")


class _CompletedTurnPausedRuntime(MockAgentRuntime):
    """Leave one complete Provider turn but no AGENT_FINISHED boundary."""

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway):  # type: ignore[no-untyped-def]
        del tool_gateway
        turn = request.resume_turn_offset + 1
        request_id = f"{request.episode_id}:provider:{turn}:attempt:1"
        yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": turn})
        yield RuntimeEvent(
            kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
            payload={
                "request_id": request_id,
                "attempt": 1,
                "body_base64": base64.b64encode(b"request").decode("ascii"),
            },
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            payload={
                "request_id": request_id,
                "attempt": 1,
                "body_base64": base64.b64encode(b"response").decode("ascii"),
                "status": 200,
                "final": True,
            },
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.USAGE,
            payload={"request_id": request_id, "input_tokens": 1, "output_tokens": 1},
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "assistant",
                    "content": "durable partial analysis",
                    "tool_call_id": None,
                }
            },
        )
        raise EpisodePaused("operator stopped after a complete Provider turn")


class _CompactionContinuationRuntime(MockAgentRuntime):
    """Emit one compaction in the cumulative namespace, optionally then pause."""

    def __init__(self, *, pause: bool) -> None:
        self._pause = pause
        super().__init__()

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway):  # type: ignore[no-untyped-def]
        turn = request.resume_turn_offset + 1
        compaction = request.resume_compaction_offset + 1
        runtime = MockAgentRuntime(
            MockRuntimeConfig(turns=1, compact_after_turn=turn, final_text="the answer is alpha")
        )
        for event in runtime.run(request, tool_gateway):
            payload = dict(event.payload)
            if event.kind in {
                RuntimeEventKind.COMPACTION_START,
                RuntimeEventKind.COMPACTION_END,
            }:
                payload["compaction_index"] = compaction
            elif payload.get("call_kind") == "compaction":
                old_request_id = str(payload["request_id"])
                payload["request_id"] = old_request_id.rsplit(":", 1)[0] + f":{compaction}"
                payload["call_index"] = compaction
            if self._pause and event.kind is RuntimeEventKind.FINISHED:
                raise EpisodePaused("operator stopped after durable compaction")
            yield RuntimeEvent(kind=event.kind, payload=payload)


class _PreterminatedEnvironment:
    def __init__(self, delegate, episode_id: str) -> None:  # type: ignore[no-untyped-def]
        self._delegate = delegate
        self._episode_id = episode_id

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        return getattr(self._delegate, name)

    def pre_agent_termination(self):  # type: ignore[no-untyped-def]
        return AgentResult(
            episode_id=self._episode_id,
            final_text="the answer is alpha",
            num_turns=0,
            finish_reason="correctness_no_improvement",
        )


class _NeverCalledRuntime(MockAgentRuntime):
    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway):  # type: ignore[no-untyped-def]
        del request, tool_gateway
        raise AssertionError("pre-Agent termination must skip Runtime execution")
        yield  # pragma: no cover


def test_continuation_preterminates_before_provider_and_keeps_evidence_complete(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    harness = _Harness(store, artifacts, profile_kind="A", checkpoint_dir=tmp_path / "ckpt")
    with pytest.raises(EpisodePaused):
        harness.runner("inst-a", 0, runtime=_CompletedTurnPausedRuntime()).run()

    runner = harness.runner(
        "inst-a",
        0,
        runtime=_NeverCalledRuntime(),
        extra={"run_continuation_id": "threshold-three"},
    )
    runner._environment = _PreterminatedEnvironment(  # type: ignore[assignment]
        runner._environment, _episode_id("inst-a", 0)
    )
    result = runner.run()

    assert result.status is EpisodeStatus.COMPLETE
    events = list(store.iter_episode_events(_episode_id("inst-a", 0)))
    assert sum(event.event_type is EventType.AGENT_PRETERMINATED for event in events) == 1
    assert sum(event.event_type is EventType.AGENT_FINISHED for event in events) == 1
    assert sum(event.event_type is EventType.AGENT_REQUEST_RAW for event in events) == 3
    finished = next(event for event in events if event.event_type is EventType.AGENT_FINISHED)
    trajectory = json.loads(artifacts.get(finished.event.payload["trajectory_artifact_sha256"]))
    assert trajectory == [
        {
            "kind": "message",
            "payload": {
                "message": {
                    "content": "durable partial analysis",
                    "role": "assistant",
                    "tool_call_id": None,
                }
            },
            "schema_version": 1,
        }
    ]
    completeness = [
        event.event.payload
        for event in events
        if event.event_type is EventType.LOG_COMPLETENESS_VALIDATED
    ]
    assert completeness[-1] == {"ok": True, "issues": []}
    assert validate_store(store).ok


def test_code_continuation_audits_request_only_boundary_and_uses_fresh_session(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    harness = _Harness(store, artifacts, profile_kind="A", checkpoint_dir=tmp_path / "ckpt")
    with pytest.raises(EpisodePaused):
        harness.runner("inst-a", 0, runtime=_RequestOnlyPausedRuntime()).run()

    result = harness.runner(
        "inst-a",
        0,
        extra={"run_continuation_id": "upgrade-a"},
    ).run()

    assert result.status is EpisodeStatus.COMPLETE
    events = list(store.iter_episode_events(_episode_id("inst-a", 0)))
    abandoned = [
        envelope.event.payload
        for envelope in events
        if envelope.event_type is EventType.AGENT_PROVIDER_REQUEST_ABANDONED
    ]
    assert abandoned == [
        {
            "request_id": f"{_episode_id('inst-a', 0)}:provider:1:attempt:1",
            "attempt": 1,
            "artifact_sha256": abandoned[0]["artifact_sha256"],
            "reason": "operator_pause_process_boundary",
            "continuation_id": "upgrade-a",
            "blocking": False,
        }
    ]
    resumed_request = next(
        json.loads(artifacts.get(envelope.event.payload["artifact_sha256"]))
        for envelope in events
        if envelope.event_type is EventType.AGENT_REQUEST_RAW
        and envelope.event.payload.get("purpose") == "resume_request"
    )
    assert resumed_request["resume_turn_offset"] == 1
    assert resumed_request["resume_compaction_offset"] == 0
    assert resumed_request["session_resume_mode"] == "continuation"


def test_code_continuation_resumes_cumulative_compaction_namespace(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    harness = _Harness(store, artifacts, profile_kind="A", checkpoint_dir=tmp_path / "ckpt")
    with pytest.raises(EpisodePaused):
        harness.runner("inst-a", 0, runtime=_CompactionContinuationRuntime(pause=True)).run()

    result = harness.runner(
        "inst-a",
        0,
        runtime=_CompactionContinuationRuntime(pause=False),
        extra={"run_continuation_id": "upgrade-compaction"},
    ).run()

    assert result.status is EpisodeStatus.COMPLETE
    events = list(store.iter_episode_events(_episode_id("inst-a", 0)))
    starts = [
        envelope.event.payload["compaction_index"]
        for envelope in events
        if envelope.event_type is EventType.RUNTIME_COMPACTION_STARTED
    ]
    assert starts == [1, 2]
    resumed_envelope = next(
        envelope
        for envelope in events
        if envelope.event_type is EventType.AGENT_REQUEST_RAW
        and envelope.event.payload.get("purpose") == "resume_request"
    )
    resumed_request = json.loads(artifacts.get(resumed_envelope.event.payload["artifact_sha256"]))
    assert resumed_request["resume_turn_offset"] == 1
    assert resumed_request["resume_compaction_offset"] == 1
    assert str(resumed_envelope.event.operation_id).endswith(":resume-request:1:compaction:1")


class _ReflectiveTestFormer:
    """Small protocol-complete Former for reflection budget tests."""

    def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
        raise AssertionError("Engine must use form_reflected for a ReflectiveFormer")

    def reflection_prompt(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
        del trajectory, outcome, context
        return MemoryReflectionPrompt(system_prompt="reflect safely", user_prompt="summarize")

    def form_reflected(
        self,
        trajectory,
        outcome,
        context,
        reflection: MemoryReflectionResult,
    ):  # type: ignore[no-untyped-def]
        del trajectory, outcome
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=reflection.final_text,
                searchable_text=context.query_text,
                renderable_text=reflection.final_text,
            )
        ]


def _terminal_reasons(store: SQLiteEventStore, episode_id: str) -> list[dict[str, object]]:
    return [
        dict(envelope.event.payload)
        for envelope in store.iter_episode_events(episode_id)
        if envelope.event_type is EventType.EPISODE_TERMINAL_REASON
    ]


def test_forming_failure_preserves_verified_success_and_skips_new_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    class BadFormer:
        def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
            del trajectory, outcome
            return [
                MemoryDraft(
                    kind=MemoryKind.EPISODE.value,
                    namespace=context.namespace,
                    payload_text="rich experience remains here",
                    searchable_text=context.query_text + "\nfailure_class:success",
                    renderable_text="rich experience remains here",
                )
            ]

    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=BadFormer())

    result = harness.runner("inst-a", 0).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert result.outcome is not None
    assert store.read_projection_snapshot().memory_entries == {}
    assert store.list_utilities() == []
    assert _terminal_reasons(store, _episode_id("inst-a", 0)) == []
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 0))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "former"
    assert skipped[0]["fallback"] == "zero_drafts"
    assert skipped[0]["credit_q_preserved"] is True


def test_organizer_forming_failure_preserves_verified_success_and_skips_new_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    class BadOrganizer:
        def plan(self, drafts, memory_view, context):  # type: ignore[no-untyped-def]
            del memory_view, context
            rewritten = drafts[0].model_copy(
                update={"searchable_text": drafts[0].searchable_text + "\nstatus:pass"}
            )
            return [MemoryCommand(command="add_entry", draft=rewritten)]

    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, organizer=BadOrganizer())

    result = harness.runner("inst-a", 0).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert store.read_projection_snapshot().memory_entries == {}
    assert _terminal_reasons(store, _episode_id("inst-a", 0)) == []
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 0))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "organizer"


def test_batch_forming_failure_prepares_effective_failure_with_zero_drafts(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    class BadFormer:
        def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
            del trajectory, outcome
            return [
                MemoryDraft(
                    kind=MemoryKind.EPISODE.value,
                    namespace=context.namespace,
                    payload_text="invalid projection",
                    searchable_text=context.query_text + "\ninvalid",
                    renderable_text="invalid projection",
                )
            ]

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=BadFormer())
    runner = harness.runner("inst-b", 0, mock_config=_plain_mock("beta"))

    prepared = runner.prepare_learning(MemoryView())

    assert prepared.terminal_result is None
    assert prepared.outcome is not None
    assert prepared.reward == -1.0
    assert prepared.drafts == []
    result = runner.commit_prepared(prepared)
    assert result.status is EpisodeStatus.EFFECTIVE_FAILURE
    assert result.reward == -1.0
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []
    assert _terminal_reasons(store, _episode_id("inst-b", 0)) == []


def test_batch_commit_organizer_failure_preserves_success_and_skips_new_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    class BadOrganizer:
        def plan(self, drafts, memory_view, context):  # type: ignore[no-untyped-def]
            del memory_view, context
            rewritten = drafts[0].model_copy(
                update={"searchable_text": drafts[0].searchable_text + "\ninvalid"}
            )
            return [MemoryCommand(command="add_entry", draft=rewritten)]

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, organizer=BadOrganizer())
    runner = harness.runner("inst-a", 0)
    prepared = runner.prepare_learning(MemoryView())

    assert prepared.terminal_result is None
    result = runner.commit_prepared(prepared)

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []
    assert _terminal_reasons(store, _episode_id("inst-a", 0)) == []
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 0))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "organizer"


@pytest.mark.parametrize(
    "component_id",
    ["bfcl_procedural_adjustment_v1", "cann_evidence_capsule_v1"],
)
def test_forming_rejection_preserves_existing_memory_q_update(
    component_id: str,
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    class BadFormer:
        def __init__(self) -> None:
            self.component_id = component_id

        def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
            del trajectory, outcome
            return [
                MemoryDraft(
                    kind=MemoryKind.EPISODE.value,
                    namespace=context.namespace,
                    payload_text="invalid projection",
                    searchable_text=context.query_text + "\ninvalid",
                    renderable_text="invalid projection",
                )
            ]

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=BadFormer())

    result = harness.runner("inst-a", 1).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    assert _terminal_reasons(store, _episode_id("inst-a", 1)) == []
    skipped = [
        envelope.event
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type.value == "memory_formation_skipped"
    ]
    assert len(skipped) == 1
    assert skipped[0].payload["component_id"] == component_id
    assert skipped[0].payload["stage"] == "former"


def test_batch_forming_rejection_prepares_and_commits_existing_memory_q(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    class BadFormer:
        component_id = "bfcl_procedural_adjustment_v1"

        def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
            del trajectory, outcome
            return [
                MemoryDraft(
                    kind=MemoryKind.EPISODE.value,
                    namespace=context.namespace,
                    payload_text="invalid projection",
                    searchable_text=context.query_text + "\ninvalid",
                    renderable_text="invalid projection",
                )
            ]

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=BadFormer())
    runner = harness.runner("inst-a", 1)

    prepared = runner.prepare_learning(build_memory_view(store, RUN_ID))

    assert prepared.terminal_result is None
    assert prepared.drafts == []
    assert len(prepared.credits) == 1
    result = runner.commit_prepared(prepared)
    assert result.status is EpisodeStatus.COMPLETE
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1


def test_materialization_embedding_failure_preserves_task_q_and_resume(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    class FailingEmbedder(HashEmbedder):
        def embed(self, text: str) -> list[float]:
            del text
            raise OpenAiEmbeddingProviderError("injected embedding HTTP 403")

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.embedder = FailingEmbedder(dimension=16)
    runner = harness.runner("inst-a", 1)

    result = runner.run()

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "materialization"
    assert skipped[0]["exception_type"] == "OpenAiEmbeddingProviderError"
    assert skipped[0]["fallback"] == "zero_drafts"
    assert skipped[0]["task_outcome_preserved"] is True
    assert skipped[0]["credit_q_preserved"] is True

    resumed = harness.runner("inst-a", 1).run()
    assert resumed.status is EpisodeStatus.COMPLETE
    estimate_after_resume = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate_after_resume == estimate
    assert (
        len(
            [
                envelope
                for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
                if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
            ]
        )
        == 1
    )


def test_batch_materialization_embedding_failure_commits_existing_memory_q(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    class FailingEmbedder(HashEmbedder):
        def embed(self, text: str) -> list[float]:
            del text
            raise OpenAiEmbeddingProviderError("injected embedding timeout")

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.embedder = FailingEmbedder(dimension=16)
    runner = harness.runner("inst-a", 1)
    prepared = runner.prepare_learning(build_memory_view(store, RUN_ID))

    result = runner.commit_prepared(prepared)

    assert result.status is EpisodeStatus.COMPLETE
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "materialization"


def test_batch_organizer_rejection_commits_existing_memory_q_without_new_memory(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    class BadOrganizer:
        component_id = "append_only_v1"

        def plan(self, drafts, memory_view, context):  # type: ignore[no-untyped-def]
            del memory_view, context
            rewritten = drafts[0].model_copy(
                update={"searchable_text": drafts[0].searchable_text + "\ninvalid"}
            )
            return [MemoryCommand(command="add_entry", draft=rewritten)]

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, organizer=BadOrganizer())
    runner = harness.runner("inst-a", 1)
    prepared = runner.prepare_learning(build_memory_view(store, RUN_ID))

    result = runner.commit_prepared(prepared)

    assert result.status is EpisodeStatus.COMPLETE
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    assert _terminal_reasons(store, _episode_id("inst-a", 1)) == []
    skipped = [
        envelope.event
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type.value == "memory_formation_skipped"
    ]
    assert len(skipped) == 1
    assert skipped[0].payload["stage"] == "organizer"


@pytest.fixture
def store(tmp_path: Path) -> SQLiteEventStore:
    s = SQLiteEventStore(tmp_path / "events.sqlite")
    yield s  # type: ignore[misc]
    s.close()


@pytest.fixture
def artifacts(tmp_path: Path) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(tmp_path / "artifacts")


# ----------------------------------------------------------------------
# Terminal classification
# ----------------------------------------------------------------------
def test_success_episode_completes_and_commits_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    result = harness.runner("inst-a", 0).run()
    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert result.outcome is not None
    assert result.outcome.failure_class.value == "success"

    episode = store.get_episode(_episode_id("inst-a", 0))
    assert episode is not None and episode.status is EpisodeStatus.COMPLETE
    # Append-only organizer committed one capsule memory.
    memories = store.list_memory_entries(RUN_ID)
    assert len(memories) == 1
    report = validate_store(store)
    assert report.ok, report.issues


def test_effective_failure_commits_memory_and_negative_reward(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    result = harness.runner("inst-b", 0, mock_config=_plain_mock("beta")).run()
    assert result.status is EpisodeStatus.EFFECTIVE_FAILURE
    assert result.reward == -1.0
    # Valid failure is a learning signal: memory is still appended.
    assert len(store.list_memory_entries(RUN_ID)) == 1


def test_infra_outcome_closes_without_memory_or_utility(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    result = harness.runner("inst-c", 0, mock_config=_plain_mock("gamma")).run()
    assert result.status is EpisodeStatus.INFRA_ERROR
    assert result.reward is None
    # No learning artifacts committed.
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []
    episode = store.get_episode(_episode_id("inst-c", 0))
    assert episode is not None and episode.status is EpisodeStatus.INFRA_ERROR


def test_red_line_violation_earns_penalty_and_forms_no_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    result = harness.runner("inst-rl", 0, mock_config=_plain_mock("delta")).run()
    assert result.status is EpisodeStatus.RED_LINE_VIOLATION
    assert result.reward == -1.0
    assert result.outcome is not None
    assert result.outcome.failure_class.value == "red_line_violation"
    # Unlike infra, this close is a learning signal (credits/utility flow
    # through the same commit transaction), but no memory may be formed from
    # the violating trajectory.
    assert store.list_memory_entries(RUN_ID) == []
    episode = store.get_episode(_episode_id("inst-rl", 0))
    assert episode is not None and episode.status is EpisodeStatus.RED_LINE_VIOLATION
    report = validate_store(store)
    assert report.ok, report.issues


def test_budget_exhaustion_closes_without_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    mock = MockRuntimeConfig(final_text="the answer is alpha", turns=2)
    budget = Budget(max_agent_turns=1)
    result = harness.runner("inst-a", 0, mock_config=mock, budget=budget).run()
    assert result.status is EpisodeStatus.BUDGET_EXHAUSTED
    assert result.reward is None
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []
    reasons = _terminal_reasons(store, _episode_id("inst-a", 0))
    assert len(reasons) == 1
    assert reasons[0]["exception_type"] == "BudgetExhaustedError"
    assert reasons[0]["message"] == "budget exhausted for agent_turn: current 1.0 + 1 > limit 1.0"
    assert reasons[0]["phase"] == EpisodePhase.RUN_AGENT.value
    assert reasons[0]["status"] == EpisodeStatus.BUDGET_EXHAUSTED.value
    assert reasons[0]["task_outcome_preserved"] is False
    # Default (non-CANN) Former has no form_budget_terminal: the close keeps
    # legacy no-memory semantics with an explicit budget_memory skip record.
    assert reasons[0]["learning_committed"] is False
    assert reasons[0]["budget_memory"] == {"status": "skipped", "committed": False}


def test_budget_exhaustion_commits_budget_terminal_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    from memrl.memory.formers import CANNEvidenceCapsuleFormer

    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=CANNEvidenceCapsuleFormer())
    mock = MockRuntimeConfig(final_text="the answer is alpha", turns=2)
    budget = Budget(max_agent_turns=1)
    episode_id = _episode_id("inst-a", 0)

    result = harness.runner("inst-a", 0, mock_config=mock, budget=budget).run()

    assert result.status is EpisodeStatus.BUDGET_EXHAUSTED
    assert result.reward is None
    entries = store.list_memory_entries(RUN_ID)
    assert len(entries) == 1
    payload = json.loads(artifacts.get(entries[0].payload_ref))
    assert payload["failure_class"] == "budget_exhausted"
    assert payload["terminal"]["kind"] == "budget_exhausted"
    assert payload["terminal"]["confidence"] == "budget_terminal/unverified"
    assert "budget exhausted before any passing self-check" in payload["terminal"]["cause"]
    # Reward/Q ledger untouched: no credit event, no utility projection.
    assert store.list_utilities() == []
    credited = [
        envelope
        for envelope in store.iter_episode_events(episode_id)
        if envelope.event_type is EventType.CREDITS_ASSIGNED
    ]
    assert credited == []
    reasons = _terminal_reasons(store, episode_id)
    assert reasons[0]["learning_committed"] is True
    assert reasons[0]["budget_memory"]["status"] == "ok"
    assert reasons[0]["budget_memory"]["committed"] is True
    assert reasons[0]["budget_memory"]["confidence"] == "budget_terminal/unverified"
    drafted = [
        envelope
        for envelope in store.iter_episode_events(episode_id)
        if envelope.event_type is EventType.MEMORY_DRAFTED
    ]
    assert len(drafted) == 1


def test_batch_budget_exhaustion_commits_budget_terminal_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    from memrl.memory.formers import CANNEvidenceCapsuleFormer

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=CANNEvidenceCapsuleFormer())
    mock = MockRuntimeConfig(final_text="the answer is alpha", turns=2)
    runner = harness.runner("inst-a", 0, mock_config=mock, budget=Budget(max_agent_turns=1))

    prepared = runner.prepare_learning(MemoryView())

    assert prepared.terminal_result is not None
    assert prepared.terminal_result.status is EpisodeStatus.BUDGET_EXHAUSTED
    assert store.list_memory_entries(RUN_ID)  # budget capsule committed during prepare


def test_budget_exhaustion_reflection_enriches_budget_capsule(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    from memrl.memory.formers import CANNEvidenceCapsuleFormer

    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=CANNEvidenceCapsuleFormer())
    reflection_runtime = MockAgentRuntime(
        MockRuntimeConfig(final_text="grounded budget reflection", turns=1)
    )
    mock = MockRuntimeConfig(final_text="the answer is alpha", turns=2)

    result = harness.runner(
        "inst-a",
        0,
        mock_config=mock,
        budget=Budget(max_agent_turns=1),
        learning_budget=Budget(max_agent_turns=2),
        reflection_runtime=reflection_runtime,
    ).run()

    assert result.status is EpisodeStatus.BUDGET_EXHAUSTED
    entries = store.list_memory_entries(RUN_ID)
    assert len(entries) == 1
    payload = json.loads(artifacts.get(entries[0].payload_ref))
    assert payload["failure_class"] == "budget_exhausted"
    assert payload["reflection"]["status"] == "complete"
    assert payload["reflection"]["source"] == "llm_reflection"
    assert payload["reflection"]["outcome_assessment"] == "budget_exhausted_unverified"
    reasons = _terminal_reasons(store, _episode_id("inst-a", 0))
    assert reasons[0]["budget_memory"]["reflection"] == "complete"
    assert reasons[0]["budget_memory"]["committed"] is True


def test_budget_exhaustion_reflection_failure_degrades_to_deterministic(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    from memrl.memory.formers import CANNEvidenceCapsuleFormer

    class FailingReflectionRuntime(MockAgentRuntime):
        def run(self, request, tool_gateway):  # type: ignore[no-untyped-def]
            raise RuntimeError("reflection transport down")

    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=CANNEvidenceCapsuleFormer())
    mock = MockRuntimeConfig(final_text="the answer is alpha", turns=2)

    result = harness.runner(
        "inst-a",
        0,
        mock_config=mock,
        budget=Budget(max_agent_turns=1),
        reflection_runtime=FailingReflectionRuntime(MockRuntimeConfig(final_text="x", turns=1)),
    ).run()

    assert result.status is EpisodeStatus.BUDGET_EXHAUSTED
    entries = store.list_memory_entries(RUN_ID)
    assert len(entries) == 1
    payload = json.loads(artifacts.get(entries[0].payload_ref))
    assert payload["reflection"]["status"] == "not_run"
    reasons = _terminal_reasons(store, _episode_id("inst-a", 0))
    assert reasons[0]["budget_memory"]["reflection"] == "not_run"
    assert reasons[0]["budget_memory"]["committed"] is True


def test_reflection_uses_an_independent_learning_turn_budget(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    harness.profile = dataclasses.replace(harness.profile, former=_ReflectiveTestFormer())
    reflection_runtime = MockAgentRuntime(
        MockRuntimeConfig(final_text="grounded reflection", turns=1)
    )

    result = harness.runner(
        "inst-a",
        0,
        mock_config=MockRuntimeConfig(final_text="the answer is alpha", turns=1),
        budget=Budget(max_agent_turns=1),
        learning_budget=Budget(max_agent_turns=1),
        reflection_runtime=reflection_runtime,
    ).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert len(store.list_memory_entries(RUN_ID)) == 1
    records = [
        row
        for row in store.list_budget_events(RUN_ID)
        if row.episode_id == _episode_id("inst-a", 0) and row.kind == BudgetKind.AGENT_TURN.value
    ]
    assert [(row.operation_key, row.amount) for row in records] == [
        ("turn:1", 1.0),
        ("reflection:turn:1", 1.0),
    ]


def test_reflection_budget_exhaustion_skips_new_memory_but_preserves_credit_q(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=_ReflectiveTestFormer())
    reflection_runtime = MockAgentRuntime(
        MockRuntimeConfig(final_text="grounded reflection", turns=2)
    )

    result = harness.runner(
        "inst-a",
        1,
        mock_config=MockRuntimeConfig(final_text="the answer is alpha", turns=1),
        budget=Budget(max_agent_turns=1),
        learning_budget=Budget(max_agent_turns=1),
        reflection_runtime=reflection_runtime,
    ).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert result.reward == 1.0
    assert result.outcome is not None
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    assert _terminal_reasons(store, _episode_id("inst-a", 1)) == []
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "reflection_budget"
    assert skipped[0]["credit_q_preserved"] is True

    # Terminal resume is a strict no-op and cannot apply Credit/Q twice.
    seq_before = store.latest_seq()
    resumed = harness.runner(
        "inst-a",
        1,
        budget=Budget(max_agent_turns=1),
        learning_budget=Budget(max_agent_turns=1),
        reflection_runtime=reflection_runtime,
    ).run()
    assert resumed.status is EpisodeStatus.COMPLETE
    assert resumed.reward == 1.0
    assert store.latest_seq() == seq_before
    resumed_estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert resumed_estimate == estimate


def test_reflection_runtime_failure_skips_new_memory_but_preserves_credit_q(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=_ReflectiveTestFormer())
    reflection_runtime = MockAgentRuntime(
        MockRuntimeConfig(
            fail_with_error=MockRuntimeErrorSpec(
                stage="provider",
                message="temporary reflection transport failure",
            )
        )
    )

    result = harness.runner(
        "inst-a",
        1,
        reflection_runtime=reflection_runtime,
    ).run()

    assert result.status is EpisodeStatus.COMPLETE
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "reflection_runtime"
    assert skipped[0]["failure_stage"] == "provider"
    assert _terminal_reasons(store, _episode_id("inst-a", 1)) == []


def test_batch_reflection_budget_exhaustion_prepares_and_commits_credit_q(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=_ReflectiveTestFormer())
    reflection_runtime = MockAgentRuntime(
        MockRuntimeConfig(final_text="grounded reflection", turns=2)
    )
    runner = harness.runner(
        "inst-a",
        1,
        learning_budget=Budget(max_agent_turns=1),
        reflection_runtime=reflection_runtime,
    )

    prepared = runner.prepare_learning(build_memory_view(store, RUN_ID))

    assert prepared.terminal_result is None
    assert prepared.drafts == []
    assert len(prepared.credits) == 1
    result = runner.commit_prepared(prepared)
    assert result.status is EpisodeStatus.COMPLETE
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1


def test_reflection_wall_budget_exhaustion_discards_draft_but_preserves_credit_q(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=_ReflectiveTestFormer())
    runner = harness.runner(
        "inst-a",
        1,
        learning_budget=Budget(max_wall_time_seconds=1),
        reflection_runtime=MockAgentRuntime(
            MockRuntimeConfig(final_text="grounded reflection", turns=1)
        ),
    )
    readings = iter((10.0, 12.0))
    runner._deps = dataclasses.replace(runner._deps, monotonic=lambda: next(readings))

    result = runner.run()

    assert result.status is EpisodeStatus.COMPLETE
    assert len(store.list_memory_entries(RUN_ID)) == 1
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    skipped = [
        envelope.event.payload
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert skipped[0]["stage"] == "reflection_budget"
    assert "wall_time_seconds" in skipped[0]["message"]


def test_missing_raw_transport_closes_invalid_log(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    mock = MockRuntimeConfig(final_text="the answer is alpha", emit_raw_transport=False)
    result = harness.runner("inst-a", 0, mock_config=mock).run()
    assert result.status is EpisodeStatus.INVALID_LOG
    assert result.reward is None
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []
    # The failed completeness report is recorded for audit.
    reports = [
        e
        for e in store.iter_episode_events(_episode_id("inst-a", 0))
        if e.event_type is EventType.LOG_COMPLETENESS_VALIDATED
    ]
    assert len(reports) == 1
    assert reports[0].event.payload["ok"] is False
    assert reports[0].event.payload["issues"]
    reasons = _terminal_reasons(store, _episode_id("inst-a", 0))
    assert len(reasons) == 1
    assert reasons[0]["exception_type"] == "LogCompletenessError"
    assert reasons[0]["phase"] == EpisodePhase.VALIDATE_LOG_COMPLETENESS.value
    assert reasons[0]["task_outcome_preserved"] is False

    # Terminal reconstruction must preserve the original no-learning result,
    # even though raw evaluation evidence exists before completeness fails.
    seq_before = store.latest_seq()
    resumed = harness.runner("inst-a", 0, mock_config=mock).run()
    assert resumed.status is EpisodeStatus.INVALID_LOG
    assert resumed.outcome is None
    assert resumed.reward is None
    assert store.latest_seq() == seq_before


def test_runtime_error_event_closes_infra_without_learning(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    from memrl.testing.runtimes import MockRuntimeErrorSpec

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    mock = MockRuntimeConfig(
        final_text="the answer is alpha",
        fail_with_error=MockRuntimeErrorSpec(stage="infra.provider", message="gateway 5xx"),
    )
    result = harness.runner("inst-a", 0, mock_config=mock).run()
    assert result.status is EpisodeStatus.INFRA_ERROR
    assert result.reward is None
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []


def test_arm_a_no_memory_profile_commits_nothing(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="A", checkpoint_dir=tmp_path / "ckpt")
    result = harness.runner("inst-a", 0).run()
    assert result.status is EpisodeStatus.COMPLETE
    assert store.list_memory_entries(RUN_ID) == []
    assert store.list_utilities() == []


# ----------------------------------------------------------------------
# Online memory: formation then injection into a later fresh episode
# ----------------------------------------------------------------------
def test_memory_formed_in_episode1_is_injected_in_episode2(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    first = harness.runner("inst-a", 0).run()
    assert first.status is EpisodeStatus.COMPLETE
    assert len(store.list_memory_entries(RUN_ID)) == 1

    # A fresh episode on the same task recalls + injects the prior memory.
    second = harness.runner("inst-a", 1).run()
    assert second.status is EpisodeStatus.COMPLETE
    rendered = [
        e
        for e in store.iter_episode_events(_episode_id("inst-a", 1))
        if e.event_type is EventType.MEMORY_CONTEXT_RENDERED
    ]
    assert len(rendered) == 1
    injected_ids = rendered[0].event.payload["record"]["memory_ids"]
    assert len(injected_ids) == 1  # episode-1 memory actually entered the prompt
    assert rendered[0].event.payload["record"]["token_count"] > 0


def test_resume_reuses_persisted_recall_without_reembedding(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    """A real Embedder may drift; resume must replay the canonical recall result."""

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=None)
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE

    original_recall = harness.profile.retriever.recall
    calls = 0

    class DriftingEmbedder(HashEmbedder):
        def embed(self, text: str) -> list[float]:
            nonlocal calls
            calls += 1
            vector = super().embed(text)
            return vector if calls == 1 else list(reversed(vector))

    original_recall._embedder = DriftingEmbedder(dimension=16)  # type: ignore[attr-defined]
    crashed = harness.runner(
        "inst-a",
        1,
        crash_hook=_crash_after(EpisodePhase.RECALL),
    )
    with pytest.raises(_InjectedCrash):
        crashed.run()
    assert calls == 1

    # The second invocation must not call the drifting external recall again.
    result = harness.runner("inst-a", 1).run()
    assert result.status is EpisodeStatus.COMPLETE
    assert calls == 1


# ----------------------------------------------------------------------
# Utility (Monte Carlo, arm C) — hand-computed Equation 8
# ----------------------------------------------------------------------
def test_value_profile_updates_utility_only_for_injected_memory(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    # Episode 1: forms M1 but injects nothing (empty store) -> no utility.
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    assert store.list_utilities() == []
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)

    # Episode 2: injects M1, success -> Q(M1) = .5 + .1*(1-.5) = .55, visits 1.
    assert harness.runner("inst-a", 1).run().status is EpisodeStatus.COMPLETE
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1

    # Episode 3: injects M1 (+ M2) -> Q(M1) = .55 + .1*(1-.55) = .595, visits 2.
    assert harness.runner("inst-a", 2).run().status is EpisodeStatus.COMPLETE
    estimate2 = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate2 is not None
    assert estimate2.value == pytest.approx(0.595)
    assert estimate2.visits == 2


def test_similarity_profile_never_updates_utility(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    for index in range(3):
        assert harness.runner("inst-a", index).run().status is EpisodeStatus.COMPLETE
    assert store.list_utilities() == []


# ----------------------------------------------------------------------
# Checkpoint export + checksum + replay
# ----------------------------------------------------------------------
def test_checkpoint_exported_and_verifies(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    checkpoint_dir = tmp_path / "ckpt"
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=checkpoint_dir)
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE

    checkpoint_id = stable_id("checkpoint", RUN_ID, _episode_id("inst-a", 0))
    checkpoint = store.get_checkpoint(checkpoint_id)
    assert checkpoint is not None
    export_dir = Path(checkpoint.export_path)
    assert export_dir.is_dir()
    assert verify_export_checksums(export_dir) is True
    # The checkpoint event cannot be part of its own export.  Pin exact
    # sequence/count boundaries, then compare exported replay with the live
    # projection minus that one post-export checkpoint projection.
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    exported_events = [
        json.loads(line)
        for line in (export_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(exported_events) == manifest["event_count"]
    assert exported_events[-1]["seq"] == manifest["up_to_seq"]
    assert all(
        event["event"]["event_type"] != EventType.CHECKPOINT_WRITTEN.value
        for event in exported_events
    )
    replayed = replay_export(export_dir)
    live_without_checkpoint = dataclasses.replace(store.read_projection_snapshot(), checkpoints={})
    assert replayed == live_without_checkpoint


def test_terminal_resume_repairs_missing_checkpoint(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    checkpoint_dir = tmp_path / "ckpt"
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=checkpoint_dir)
    runner = harness.runner("inst-a", 0, crash_hook=_crash_after(EpisodePhase.COMMIT_EPISODE))
    with pytest.raises(_InjectedCrash):
        runner.run()

    checkpoint_id = stable_id("checkpoint", RUN_ID, _episode_id("inst-a", 0))
    assert store.get_checkpoint(checkpoint_id) is None
    episode = store.get_episode(_episode_id("inst-a", 0))
    assert episode is not None and episode.status is EpisodeStatus.COMPLETE

    resumed = harness.runner("inst-a", 0).run()
    assert resumed.status is EpisodeStatus.COMPLETE
    checkpoint = store.get_checkpoint(checkpoint_id)
    assert checkpoint is not None
    assert verify_export_checksums(checkpoint.export_path) is True


# ----------------------------------------------------------------------
# Crash-after-each-phase resume equivalence + double-resume no-op
# ----------------------------------------------------------------------
def _normalized_projection(snapshot):
    """Canonical form for cross-store equivalence.

    Two logically identical runs never share random ids. The only random audit
    metadata that leaks into a projection is ``MemoryStatusProjection.event_id``
    (stamped from the committing event's random id); normalize it. Every other
    field is a deterministic function of the canonical operations. Live-vs-replay
    within a single store stays exact (asserted via ``validate_store`` / direct
    ``replay_store`` equality) and is unaffected by this comparison-only helper.
    """
    normalized_statuses = {
        key: status.model_copy(update={"event_id": "<audit-event-id>"})
        for key, status in snapshot.statuses.items()
    }
    return dataclasses.replace(snapshot, statuses=normalized_statuses)


class _InjectedCrash(Exception):
    def __init__(self, phase: EpisodePhase) -> None:
        self.phase = phase
        super().__init__(f"injected crash after {phase.value}")


def _crash_after(target: EpisodePhase):
    def hook(phase: EpisodePhase) -> None:
        if phase is target:
            raise _InjectedCrash(phase)

    return hook


def _run_clean(store, artifacts, tmp_path) -> None:
    # Checkpoints are disabled for the cross-store equivalence comparison:
    # the checkpoint manifest_hash covers the exported event stream, which
    # embeds random per-event ids, so two logically identical runs cannot
    # produce byte-identical checkpoint payloads. Checkpoint correctness is
    # covered separately by test_checkpoint_exported_and_verifies.
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=None)
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE


@pytest.mark.parametrize("crash_phase", list(EpisodePhase))
def test_crash_after_each_phase_resume_matches_clean(
    store, artifacts, tmp_path, crash_phase: EpisodePhase
) -> None:
    # Clean reference run in its own store (no checkpoints; see _run_clean).
    clean_store = SQLiteEventStore(tmp_path / f"clean-{crash_phase.value}.sqlite")
    clean_artifacts = FilesystemArtifactStore(tmp_path / f"clean-art-{crash_phase.value}")
    try:
        _run_clean(clean_store, clean_artifacts, tmp_path)
        clean_projection = clean_store.read_projection_snapshot()
        clean_report = validate_store(clean_store)
        assert clean_report.ok, clean_report.issues
    finally:
        clean_store.close()

    # Crash after the target phase, then resume to completion in a fresh store.
    crash_store = store
    harness = _Harness(crash_store, artifacts, profile_kind="C", checkpoint_dir=None)
    try:
        harness.runner("inst-a", 0, crash_hook=_crash_after(crash_phase)).run()
        crashed = False
    except _InjectedCrash:
        crashed = True
    if crash_phase is not EpisodePhase.COMPLETE:
        assert crashed, f"expected a crash after {crash_phase.value}"
    # Resume with no crash hook; the deterministic runtime/task replay to the
    # same terminal state.
    result = harness.runner("inst-a", 0).run()
    assert result.status is EpisodeStatus.COMPLETE

    crash_projection = crash_store.read_projection_snapshot()
    crash_report = validate_store(crash_store)
    assert crash_report.ok, crash_report.issues
    # Live-vs-replay within this store is exact (no normalization).
    assert replay_store(crash_store) == crash_projection
    # Cross-store equivalence is semantic modulo random audit event ids.
    assert _normalized_projection(crash_projection) == _normalized_projection(clean_projection), (
        f"resume after crash at {crash_phase.value} diverged from clean run"
    )


def test_resume_after_formation_skip_commits_q_once_and_deduplicates_audit(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    tmp_path: Path,
) -> None:
    class BadFormer:
        component_id = "cann_evidence_capsule_v1"

        def form(self, trajectory, outcome, context):  # type: ignore[no-untyped-def]
            del trajectory, outcome
            return [
                MemoryDraft(
                    kind=MemoryKind.EPISODE.value,
                    namespace=context.namespace,
                    payload_text="invalid projection",
                    searchable_text=context.query_text + "\ninvalid",
                    renderable_text="invalid projection",
                )
            ]

    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    harness.profile = dataclasses.replace(harness.profile, former=BadFormer())

    with pytest.raises(_InjectedCrash):
        harness.runner(
            "inst-a",
            1,
            crash_hook=_crash_after(EpisodePhase.FORM_MEMORY),
        ).run()

    result = harness.runner("inst-a", 1).run()
    assert result.status is EpisodeStatus.COMPLETE
    estimate = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert estimate is not None
    assert estimate.value == pytest.approx(0.55)
    assert estimate.visits == 1
    skipped = [
        envelope
        for envelope in store.iter_episode_events(_episode_id("inst-a", 1))
        if envelope.event_type is EventType.MEMORY_FORMATION_SKIPPED
    ]
    assert len(skipped) == 1
    assert validate_store(store).ok


def test_double_resume_is_noop(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="C", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    assert harness.runner("inst-a", 1).run().status is EpisodeStatus.COMPLETE
    memory_id = str(store.list_memory_entries(RUN_ID)[0].memory_id)
    visits_before = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    seq_before = store.latest_seq()
    memories_before = len(store.list_memory_entries(RUN_ID))

    # Re-running a terminal episode returns the stored result, no new events.
    again = harness.runner("inst-a", 1).run()
    assert again.status is EpisodeStatus.COMPLETE
    assert store.latest_seq() == seq_before
    assert len(store.list_memory_entries(RUN_ID)) == memories_before
    visits_after = store.get_utility(memory_id, "monte_carlo", "v1", "global")
    assert visits_after is not None and visits_before is not None
    assert visits_after.visits == visits_before.visits


# ----------------------------------------------------------------------
# Exact evidence: raw artifacts are real and decode correctly
# ----------------------------------------------------------------------
def test_raw_evidence_is_persisted_and_decodable(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="B", checkpoint_dir=tmp_path / "ckpt")
    assert harness.runner("inst-a", 0).run().status is EpisodeStatus.COMPLETE
    episode_id = _episode_id("inst-a", 0)
    events = list(store.iter_episode_events(episode_id))
    by_type: dict[EventType, list] = {}
    for envelope in events:
        by_type.setdefault(envelope.event_type, []).append(envelope.event.payload)

    # Assembled neutral request persisted; carries the memory context.
    assembled = next(
        p for p in by_type[EventType.AGENT_REQUEST_RAW] if p["purpose"] == "assembled_request"
    )
    request = json.loads(artifacts.get(assembled["artifact_sha256"]))
    assert request["episode_id"] == episode_id
    assert request["workspace_path"].startswith("synthetic://workspace/")
    assert "memory_context" in request

    # Provider raw request + terminal response present and decodable.
    raw_request = next(
        p for p in by_type[EventType.AGENT_REQUEST_RAW] if p["purpose"] == "provider_raw_request"
    )
    assert artifacts.get(raw_request["artifact_sha256"])
    terminal = next(p for p in by_type[EventType.AGENT_RESPONSE_RAW] if p["final"])
    assert json.loads(artifacts.get(terminal["artifact_sha256"]))["finish_reason"] == "stop"

    # Exactly one finished result; its artifact parses to the agent result.
    assert len(by_type[EventType.AGENT_FINISHED]) == 1
    result_artifact = json.loads(
        artifacts.get(by_type[EventType.AGENT_FINISHED][0]["artifact_sha256"])
    )
    assert result_artifact["final_text"] == "the answer is alpha"
    trajectory_artifact = json.loads(
        artifacts.get(by_type[EventType.AGENT_FINISHED][0]["trajectory_artifact_sha256"])
    )
    assert trajectory_artifact[-1]["kind"] == RuntimeEventKind.FINISHED.value

    # Tool call/result pair; the raw output artifact holds the untruncated text.
    assert len(by_type[EventType.TOOL_CALL]) == 1
    assert len(by_type[EventType.TOOL_RESULT_RAW]) == 1
    tool_raw = artifacts.get(by_type[EventType.TOOL_RESULT_RAW][0]["artifact_sha256"])
    assert tool_raw == b"hint: alpha"

    # Task raw artifacts: one case-bound + one episode-level, plus the outcome.
    task_raws = by_type[EventType.TASK_RAW_ARTIFACT]
    assert len(task_raws) == 2
    assert any(p["case_id"] == "case-1" for p in task_raws)
    assert any(p["case_id"] is None for p in task_raws)
    outcome_payload = by_type[EventType.EVALUATION_COMPLETED][0]
    outcome = json.loads(artifacts.get(outcome_payload["artifact_sha256"]))
    assert outcome["failure_class"] == "success"

    # Every referenced artifact is registered in the store's artifact table.
    for envelope in events:
        sha = envelope.event.payload.get("artifact_sha256")
        if sha:
            assert store.get_artifact_ref(sha) is not None


def test_compaction_summary_is_persisted_without_consuming_an_agent_turn(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="A", checkpoint_dir=tmp_path / "ckpt")
    result = harness.runner(
        "inst-a",
        0,
        mock_config=MockRuntimeConfig(
            final_text="the answer is alpha",
            compact_after_turn=1,
        ),
    ).run()
    assert result.status is EpisodeStatus.COMPLETE
    events = list(store.iter_episode_events(_episode_id("inst-a", 0)))
    starts = [e for e in events if e.event_type is EventType.RUNTIME_COMPACTION_STARTED]
    completed = [e for e in events if e.event_type is EventType.RUNTIME_COMPACTION_COMPLETED]
    assert len(starts) == len(completed) == 1
    payload = completed[0].event.payload
    assert payload["reason"] == "threshold"
    assert payload["tokens_before"] == 220000
    assert json.loads(artifacts.get(payload["artifact_sha256"]))["summary"] == (
        "summary after turn 1: the answer is alpha"
    )
    raw_compaction = [
        e.event.payload
        for e in events
        if e.event_type is EventType.AGENT_REQUEST_RAW
        and e.event.payload.get("call_kind") == "compaction"
    ]
    assert len(raw_compaction) == 1
    budget_events = [e.event.payload for e in events if e.event_type is EventType.BUDGET_CONSUMED]
    assert sum(e["amount"] for e in budget_events if e["kind"] == "agent_turn") == 1
    assert sum(e["amount"] for e in budget_events if e["kind"] == "input_tokens") == 14


def test_runtime_resource_identity_is_deduplicated_in_persisted_request(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore, tmp_path: Path
) -> None:
    harness = _Harness(store, artifacts, profile_kind="A", checkpoint_dir=tmp_path / "ckpt")
    resource_ref = "cannbot-skill://ops-direct-invoke-a2/v1/commit"
    result = harness.runner(
        "inst-a",
        0,
        runtime_resource_refs=(resource_ref, resource_ref),
    ).run()
    assert result.status is EpisodeStatus.COMPLETE
    events = list(store.iter_episode_events(_episode_id("inst-a", 0)))
    assembled = next(
        envelope.event.payload
        for envelope in events
        if envelope.event_type is EventType.AGENT_REQUEST_RAW
        and envelope.event.payload["purpose"] == "assembled_request"
    )
    request = json.loads(artifacts.get(assembled["artifact_sha256"]))
    assert request["resource_refs"] == [resource_ref]


def test_embedding_projection_requires_exact_descriptor_equality() -> None:
    from conftest import make_context
    from memrl.engine.runner import EpisodeRunner
    from memrl.memory.errors import FormingError

    context = make_context(query_text="CANN Bench operator: sigmoid")
    base = {
        "kind": MemoryKind.EPISODE.value,
        "namespace": context.namespace,
        "payload_text": "x",
        "renderable_text": "x",
    }
    # Exact descriptor equality is the only accepted form.
    EpisodeRunner._validate_embedding_projection(
        [MemoryDraft(searchable_text=context.query_text, **base)], context
    )
    # The retired v2 sentinel-marked lesson digest is now rejected like any
    # other supplement (2026-09-03: retrieval identity is pure operator info).
    with pytest.raises(FormingError, match="must equal the canonical"):
        EpisodeRunner._validate_embedding_projection(
            [
                MemoryDraft(
                    searchable_text=context.query_text
                    + "\n[transferable-lessons/v1]\n[L1|verified] Reciprocal ~2^-8.45",
                    **base,
                )
            ],
            context,
        )
    # Arbitrary drift stays rejected.
    with pytest.raises(FormingError, match="must equal the canonical"):
        EpisodeRunner._validate_embedding_projection(
            [
                MemoryDraft(
                    searchable_text=context.query_text + "\nfailure_class:success",
                    **base,
                )
            ],
            context,
        )
    # Missing descriptor anchor stays rejected.
    with pytest.raises(FormingError, match="must equal the canonical"):
        EpisodeRunner._validate_embedding_projection(
            [
                MemoryDraft(
                    searchable_text="[L1|verified] no descriptor anchor",
                    **base,
                )
            ],
            context,
        )
