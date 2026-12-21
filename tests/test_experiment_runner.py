"""Real SQLite/CAS multi-Epoch A/B/C ExperimentRunner smoke.

Synthetic outcomes prove orchestration mechanics only.  They are not CANN or
Memory-benefit evidence.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from conftest import WALL_TIME
from memrl.contracts.runtime import RuntimeEventKind
from memrl.contracts.task import EpisodeResources
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType, OperationId
from memrl.engine.errors import EpisodePaused
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.errors import ExperimentError
from memrl.experiment.runner import (
    CheckpointPolicy,
    ExperimentDeps,
    ExperimentResult,
    ExperimentRunner,
    RunContinuation,
    abc_profile_factory,
)
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_B_ID, PROFILE_C_ID
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.errors import StoreError
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig, MockToolCall
from memrl.testing.synthetic import (
    TOOL_NAME,
    SyntheticEnvironment,
    SyntheticInstanceConfig,
    SyntheticTaskConfig,
    SyntheticTaskSuite,
)


class _Interrupted(Exception):
    pass


class _PausedRuntime(MockAgentRuntime):
    """Simulates the Pi adapter reaching its persisted safe-point pause."""

    def run(self, request, tool_gateway):
        raise EpisodePaused("operator requested safe-point pause")
        yield  # pragma: no cover - keeps this override a generator contract


class _PausedAfterCompletedTurnRuntime(MockAgentRuntime):
    """Pause after a complete turn but before the terminal FINISHED event."""

    def run(self, request, tool_gateway):
        for event in super().run(request, tool_gateway):
            if event.kind is RuntimeEventKind.FINISHED:
                raise EpisodePaused("operator requested safe-point pause")
            yield event


def _suite_config() -> SyntheticTaskConfig:
    # Equal query text makes cross-instance recall deterministic. inst-b is an
    # effective failure so C observes both reward signs across the online run.
    return SyntheticTaskConfig(
        instances=[
            SyntheticInstanceConfig(
                instance_id="inst-a",
                query_text="compute shared",
                expected_answer="alpha",
                tool_response="hint: alpha",
            ),
            SyntheticInstanceConfig(
                instance_id="inst-b",
                query_text="compute shared",
                expected_answer="beta",
                mode="effective_failure",
            ),
        ]
    )


def _suite() -> SyntheticTaskSuite:
    return SyntheticTaskSuite(_suite_config())


class _OperationalSnapshotSuite(SyntheticTaskSuite):
    """Fixture whose immutable data hash excludes one operational path."""

    def __init__(self, config: SyntheticTaskConfig, operational_root: str) -> None:
        super().__init__(config)
        self._operational_root = operational_root

    def snapshot(self, config):
        snapshot = super().snapshot(config)
        return snapshot.model_copy(update={"config": {"operational_root": self._operational_root}})


def _operational_suite(operational_root: str) -> SyntheticTaskSuite:
    return _OperationalSnapshotSuite(_suite_config(), operational_root)


class _VolatilePrepareEnvironment(SyntheticEnvironment):
    """Models a resumable workspace whose current tree digest changes."""

    def __init__(self, *args, counter: list[int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._counter = counter

    def prepare(self) -> EpisodeResources:
        resources = super().prepare()
        self._counter[0] += 1
        return resources.model_copy(
            update={"extra": {**resources.extra, "workspace_manifest": str(self._counter[0])}}
        )


class _VolatilePrepareSuite(SyntheticTaskSuite):
    def __init__(self, config: SyntheticTaskConfig, counter: list[int]) -> None:
        super().__init__(config)
        self._counter = counter

    def create_environment(self, instance, episode):
        instance_config = self._config.instance_map()[str(instance.instance_id)]
        return _VolatilePrepareEnvironment(instance_config, episode, counter=self._counter)


def _resolved(suite: SyntheticTaskSuite, *, tool_schema: str = "synthetic-tools-v1"):
    snapshot = suite.snapshot(None)
    base = {
        "model": {"provider": "fixture", "id": "mock-model"},
        "runtime": {
            "plugin_id": "mock-runtime",
            "version": "0.1.0",
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
        },
        "task": {
            "suite_id": "synthetic",
            "snapshot_hash": snapshot.snapshot_hash,
        },
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": tool_schema},
        "prompt": {"template_hash": "synthetic-prompt-v1"},
        "budget": {"max_agent_turns": 8, "max_tool_calls": 4},
        "memory": {"profile_id": PROFILE_A_ID},
    }
    return resolve_experiment(
        ExperimentPlan(
            experiment_id="synthetic-abc-smoke",
            seed=17,
            epochs=2,
            replicates=1,
            instance_ids=["inst-a", "inst-b"],
            base_config=base,
            arms=[
                ArmSpec(arm_id="A"),
                ArmSpec(arm_id="B", overlay={"memory": {"profile_id": PROFILE_B_ID}}),
                ArmSpec(arm_id="C", overlay={"memory": {"profile_id": PROFILE_C_ID}}),
            ],
            allowed_arm_differences=["memory.profile_id"],
        )
    )


def _runner(
    root: Path,
    created_runtimes: list[MockAgentRuntime] | None = None,
    pause_first_runtime: list[bool] | None = None,
    pause_after_completed_turn: list[bool] | None = None,
    checkpoint_policy: CheckpointPolicy = "epoch",
    snapshot_operational_root: str | None = None,
    tool_schema: str = "synthetic-tools-v1",
    run_continuation: RunContinuation | None = None,
    volatile_prepare_counter: list[int] | None = None,
) -> ExperimentRunner:
    if volatile_prepare_counter is not None:
        suite = _VolatilePrepareSuite(_suite_config(), volatile_prepare_counter)
    elif snapshot_operational_root is None:
        suite = _suite()
    else:
        suite = _operational_suite(snapshot_operational_root)

    def runtime_factory(scheduled, instance):
        if scheduled.instance_id == "inst-a":
            config = MockRuntimeConfig(
                final_text="the answer is alpha",
                tool_calls=[
                    MockToolCall(tool_name=TOOL_NAME, arguments={"query": "compute shared"})
                ],
            )
        else:
            config = MockRuntimeConfig(final_text="the answer is beta")
        if pause_first_runtime is not None and pause_first_runtime[0]:
            pause_first_runtime[0] = False
            runtime = _PausedRuntime(config)
        elif pause_after_completed_turn is not None and pause_after_completed_turn[0]:
            pause_after_completed_turn[0] = False
            runtime = _PausedAfterCompletedTurnRuntime(config)
        else:
            runtime = MockAgentRuntime(config)
        if created_runtimes is not None:
            created_runtimes.append(runtime)
        return runtime

    return ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
            wall_time=lambda: WALL_TIME,
            checkpoint_policy=checkpoint_policy,
            run_continuation=run_continuation,
        ),
        resolved=_resolved(suite, tool_schema=tool_schema),
        suite=suite,
    )


def _summary(result: ExperimentResult, arm_id: str):
    return next(run for run in result.runs if run.arm_id == arm_id)


def _open(summary):
    return SQLiteEventStore(summary.store_path)


def _normalize_projection(snapshot):
    statuses = {
        key: value.model_copy(update={"event_id": "<audit-event-id>"})
        for key, value in snapshot.statuses.items()
    }
    checkpoints = {
        key: value.model_copy(
            update={"manifest_hash": "0" * 64, "export_path": "<checkpoint-path>"}
        )
        for key, value in snapshot.checkpoints.items()
    }
    return dataclasses.replace(snapshot, statuses=statuses, checkpoints=checkpoints)


def test_multi_epoch_abc_online_smoke(tmp_path: Path) -> None:
    runtimes: list[MockAgentRuntime] = []
    result = _runner(tmp_path / "experiment", runtimes).run()
    assert len(result.scheduled_episode_ids) == 3 * 2 * 2
    assert len(runtimes) == 12
    assert len({id(runtime) for runtime in runtimes}) == 12  # fresh runtime per Episode

    for summary in result.runs:
        assert len(summary.episode_results) == 4
        assert [episode.status for episode in summary.episode_results] == [
            EpisodeStatus.COMPLETE,
            EpisodeStatus.EFFECTIVE_FAILURE,
            EpisodeStatus.COMPLETE,
            EpisodeStatus.EFFECTIVE_FAILURE,
        ]
        assert summary.aggregate_metrics == {
            "episodes": 4.0,
            "successes": 2.0,
            "effective_failures": 2.0,
            "infrastructure_errors": 0.0,
            "red_line_violations": 0.0,
            "success_rate": 0.5,
        }

    stores = {}
    try:
        for arm in ("A", "B", "C"):
            stores[arm] = _open(_summary(result, arm))
        assert len({Path(_summary(result, arm).store_path) for arm in stores}) == 3
        assert len({Path(_summary(result, arm).artifact_path) for arm in stores}) == 3
        assert len({Path(_summary(result, arm).checkpoint_path) for arm in stores}) == 3

        assert stores["A"].list_memory_entries(_summary(result, "A").run_id) == []
        assert stores["A"].list_utilities() == []
        assert len(stores["B"].list_memory_entries(_summary(result, "B").run_id)) == 4
        assert stores["B"].list_utilities() == []
        assert len(stores["C"].list_memory_entries(_summary(result, "C").run_id)) == 4
        # Optimistic Q_init=.5 changes deterministic value selection: three
        # prior memories are injected and therefore receive Utility estimates.
        assert len(stores["C"].list_utilities()) == 3

        injected_by_arm: dict[str, dict[str, set[str]]] = {}
        for arm in ("B", "C"):
            events = list(stores[arm].iter_events())
            committed_at: dict[str, int] = {}
            injected_by_episode: dict[str, set[str]] = {}
            for envelope in events:
                if envelope.event_type is EventType.MEMORIES_COMMITTED:
                    for entry in envelope.event.payload["entries"]:
                        committed_at[entry["memory_id"]] = envelope.seq
                elif envelope.event_type is EventType.MEMORY_CONTEXT_RENDERED:
                    assert envelope.event.episode_id is not None
                    memory_ids = set(envelope.event.payload["record"]["memory_ids"])
                    injected_by_episode[envelope.event.episode_id] = memory_ids
                    for memory_id in memory_ids:
                        assert memory_id in committed_at
                        assert committed_at[memory_id] < envelope.seq
            first_episode = min(
                (episode for episode in stores[arm].read_projection_snapshot().episodes.values()),
                key=lambda episode: episode.spec.episode_index,
            )
            assert injected_by_episode[str(first_episode.episode_id)] == set()
            assert any(injected_by_episode.values())
            assert set(committed_at) == {
                str(entry.memory_id)
                for entry in stores[arm].list_memory_entries(_summary(result, arm).run_id)
            }
            injected_by_arm[arm] = injected_by_episode

        # Every C credit set is exactly the actually injected Memory set, and
        # every utility transition equals hand-computed Equation 8 with alpha=.1.
        expected: dict[str, tuple[float, int]] = {}
        reward_by_episode: dict[str, float] = {}
        for envelope in stores["C"].iter_events():
            if envelope.event_type is EventType.CREDITS_ASSIGNED:
                assert envelope.event.episode_id is not None
                credited = {credit["memory_id"] for credit in envelope.event.payload["credits"]}
                assert credited == injected_by_arm["C"][envelope.event.episode_id]
                reward = envelope.event.payload["reward"]
                assert isinstance(reward, (int, float))
                assert envelope.event.episode_id is not None
                reward_by_episode[envelope.event.episode_id] = float(reward)
            elif envelope.event_type is EventType.UTILITIES_UPDATED:
                assert envelope.event.episode_id is not None
                reward = reward_by_episode[envelope.event.episode_id]
                for estimate in envelope.event.payload["estimates"]:
                    memory_id = estimate["memory_id"]
                    old_q, old_visits = expected.get(memory_id, (0.5, 0))
                    new_q = old_q + 0.1 * (reward - old_q)
                    expected[memory_id] = (new_q, old_visits + 1)
                    assert estimate["value"] == pytest.approx(new_q)
                    assert estimate["visits"] == old_visits + 1
        assert expected
        for memory_id, (value, visits) in expected.items():
            persisted = stores["C"].get_utility(memory_id, "monte_carlo", "v1", "global")
            assert persisted is not None
            assert persisted.value == pytest.approx(value)
            assert persisted.visits == visits
    finally:
        for store in stores.values():
            store.close()


def test_episode_checkpoint_policy_preserves_legacy_per_episode_exports(
    tmp_path: Path,
) -> None:
    result = _runner(tmp_path / "episode-checkpoints", checkpoint_policy="episode").run()
    for summary in result.runs:
        store = _open(summary)
        try:
            assert len(store.read_projection_snapshot().checkpoints) == 4
        finally:
            store.close()


def test_checkpoint_policy_change_is_rejected_on_resume(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint-policy-drift"
    _runner(root, checkpoint_policy="epoch").run()

    with pytest.raises(ExperimentError, match="checkpoint policy changed on resume"):
        _runner(root, checkpoint_policy="episode").run()


def _continuation() -> RunContinuation:
    return RunContinuation(
        continuation_id="progress-v1",
        reason="terminate a correctness search after deterministic stagnation",
        parent_evidence_manifest_sha256="1" * 64,
        parent_workspace_manifest_sha256="2" * 64,
        parent_provenance_sha256="3" * 64,
        allowed_provenance_changes=["tool_specs_sha256"],
        previous_values={"tool_specs_sha256": "4" * 64},
        current_values={"tool_specs_sha256": "5" * 64},
        parent_provenance_path="provenance.json",
        effective_provenance_sha256="6" * 64,
        effective_provenance={"tool_specs_sha256": "5" * 64},
    )


def test_code_upgrade_continuation_preserves_parent_run_and_is_idempotent(
    tmp_path: Path,
) -> None:
    root = tmp_path / "code-upgrade"
    initial = _runner(root).run()
    parent_hashes = {}
    for summary in initial.runs:
        store = _open(summary)
        try:
            parent_hashes[summary.run_id] = store.read_projection_snapshot().runs[summary.run_id]
        finally:
            store.close()
    continuation = _continuation()

    upgraded = _runner(
        root,
        tool_schema="synthetic-tools-v2",
        run_continuation=continuation,
    ).run()
    # Model a process restart after CONFIG_CONTINUED was committed but before
    # every Episode reached terminal state. Rebinding must reuse the original
    # event rather than regenerate wall time/event identity.
    continuation_events = {}
    for summary in upgraded.runs:
        store = _open(summary)
        try:
            operation_id = OperationId(
                f"run:{summary.run_id}:continuation:{continuation.continuation_id}"
            )
            before = store.get_operation(operation_id)
            assert before is not None
            continuation_events[summary.run_id] = before
        finally:
            store.close()
    rerun = _runner(
        root,
        tool_schema="synthetic-tools-v2",
        run_continuation=continuation,
    ).run()
    assert upgraded == rerun

    current_arms = {
        arm.arm_id: arm for arm in _resolved(_suite(), tool_schema="synthetic-tools-v2").arms
    }
    for summary in upgraded.runs:
        store = _open(summary)
        try:
            events = list(store.iter_events())
            assert sum(event.event_type is EventType.RUN_STARTED for event in events) == 1
            assert sum(event.event_type is EventType.CONFIG_RESOLVED for event in events) == 1
            continued = [
                event for event in events if event.event_type is EventType.CONFIG_CONTINUED
            ]
            assert len(continued) == 1
            assert continued[0] == continuation_events[summary.run_id]
            payload = continued[0].event.payload
            assert payload["continuation_id"] == continuation.continuation_id
            assert (
                payload["parent_resolved_hash"]
                == parent_hashes[summary.run_id].config_resolved_hash
            )
            assert payload["resolved_hash"] == current_arms[summary.arm_id].resolved_hash
            assert payload["effective_provenance_sha256"] == (
                continuation.effective_provenance_sha256
            )
            assert (
                store.read_projection_snapshot().runs[summary.run_id]
                == parent_hashes[summary.run_id]
            )
            assert validate_store(store).ok
            assert replay_store(store) == store.read_projection_snapshot()
        finally:
            store.close()


def test_changed_run_config_without_continuation_remains_rejected(tmp_path: Path) -> None:
    root = tmp_path / "unattested-upgrade"
    _runner(root).run()
    with pytest.raises(StoreError, match=r"different content|conflicting run redefinition"):
        _runner(root, tool_schema="synthetic-tools-v2").run()


def test_run_bindings_raw_evidence_checkpoints_and_replay(tmp_path: Path) -> None:
    result = _runner(tmp_path / "experiment").run()
    for summary in result.runs:
        store = _open(summary)
        artifacts = FilesystemArtifactStore(summary.artifact_path)
        try:
            report = validate_store(store)
            assert report.ok, report.issues
            assert replay_store(store) == store.read_projection_snapshot()
            events = list(store.iter_events())
            config = next(e for e in events if e.event_type is EventType.CONFIG_RESOLVED)
            snapshot = next(e for e in events if e.event_type is EventType.SNAPSHOT_BOUND)
            assert artifacts.get(config.event.payload["artifact_sha256"])
            experiment = artifacts.get(config.event.payload["experiment_artifact_sha256"])
            assert b'"experiment_id":"synthetic-abc-smoke"' in experiment
            assert b'"schedule_mode":"interleaved"' in experiment
            assert artifacts.get(snapshot.event.payload["artifact_sha256"])
            checkpoints = store.read_projection_snapshot().checkpoints
            assert len(checkpoints) == 2
            assert {Path(item.export_path).name for item in checkpoints.values()} == {
                "epoch-000000",
                "epoch-000001",
            }

            for episode in summary.episode_results:
                episode_events = list(store.iter_episode_events(episode.episode_id))
                types = {event.event_type for event in episode_events}
                assert EventType.AGENT_REQUEST_RAW in types
                assert EventType.AGENT_RESPONSE_RAW in types
                assert EventType.AGENT_FINISHED in types
                assert EventType.TASK_RAW_ARTIFACT in types
                assert EventType.EVALUATION_COMPLETED in types
                assert EventType.LOG_COMPLETENESS_VALIDATED in types
                episode_projection = store.get_episode(episode.episode_id)
                assert episode_projection is not None
                if str(episode_projection.spec.instance_id) == "inst-a":
                    assert EventType.TOOL_CALL in types
                    assert EventType.TOOL_RESULT_RAW in types
                    tool_result = next(
                        event
                        for event in episode_events
                        if event.event_type is EventType.TOOL_RESULT_RAW
                    )
                    assert (
                        artifacts.get(tool_result.event.payload["artifact_sha256"])
                        == b"hint: alpha"
                    )
                completeness = next(
                    event
                    for event in episode_events
                    if event.event_type is EventType.LOG_COMPLETENESS_VALIDATED
                )
                assert completeness.event.payload["ok"] is True
        finally:
            store.close()


def test_interrupted_experiment_resume_matches_clean_and_double_resume_is_noop(
    tmp_path: Path,
) -> None:
    clean = _runner(tmp_path / "clean").run()
    resumed_runner = _runner(tmp_path / "resumed")
    seen = 0

    def interrupt(_scheduled, _result) -> None:
        nonlocal seen
        seen += 1
        if seen == 5:
            raise _Interrupted

    with pytest.raises(_Interrupted):
        resumed_runner.run(after_episode=interrupt)
    resumed = resumed_runner.run()

    for arm in ("A", "B", "C"):
        clean_store = _open(_summary(clean, arm))
        resumed_store = _open(_summary(resumed, arm))
        try:
            assert _normalize_projection(
                clean_store.read_projection_snapshot()
            ) == _normalize_projection(resumed_store.read_projection_snapshot())
            assert replay_store(resumed_store) == resumed_store.read_projection_snapshot()
        finally:
            clean_store.close()
            resumed_store.close()

    before = {}
    for summary in resumed.runs:
        store = _open(summary)
        try:
            before[summary.run_id] = (
                store.latest_seq(),
                len(store.list_memory_entries(summary.run_id)),
                len(store.list_utilities()),
                len(store.list_undrained_outbox()),
            )
        finally:
            store.close()
    again = resumed_runner.run()
    assert again == resumed
    for summary in again.runs:
        store = _open(summary)
        try:
            assert (
                store.latest_seq(),
                len(store.list_memory_entries(summary.run_id)),
                len(store.list_utilities()),
                len(store.list_undrained_outbox()),
            ) == before[summary.run_id]
        finally:
            store.close()


def test_safe_point_pause_leaves_episode_open_then_resume_matches_clean(
    tmp_path: Path,
) -> None:
    clean = _runner(tmp_path / "clean").run()
    root = tmp_path / "paused"
    paused_runner = _runner(root, pause_first_runtime=[True])

    with pytest.raises(EpisodePaused):
        paused_runner.run()

    # The core pause is deliberately not a terminal infra/cancel outcome.
    statuses: list[EpisodeStatus] = []
    for scheduled in paused_runner.schedule:
        probe = SQLiteEventStore(root / "runs" / scheduled.run_id / "events.sqlite")
        try:
            episode = probe.get_episode(scheduled.episode_id)
            if episode is not None:
                statuses.append(episode.status)
        finally:
            probe.close()
    assert statuses == [EpisodeStatus.OPEN]

    resumed = _runner(root).run()
    for arm in ("A", "B", "C"):
        clean_store = _open(_summary(clean, arm))
        resumed_store = _open(_summary(resumed, arm))
        try:
            assert _normalize_projection(
                clean_store.read_projection_snapshot()
            ) == _normalize_projection(resumed_store.read_projection_snapshot())
        finally:
            clean_store.close()
            resumed_store.close()


def test_clone_resume_reuses_snapshot_binding_when_only_operational_config_moved(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    clone = tmp_path / "clone"
    paused_runner = _runner(
        source,
        pause_first_runtime=[True],
        snapshot_operational_root="source-workspace",
    )
    with pytest.raises(EpisodePaused):
        paused_runner.run()

    shutil.copytree(source, clone)
    resumed = _runner(clone, snapshot_operational_root="clone-workspace").run()
    assert all(
        episode.status in {EpisodeStatus.COMPLETE, EpisodeStatus.EFFECTIVE_FAILURE}
        for run in resumed.runs
        for episode in run.episode_results
    )
    for run in resumed.runs:
        store = _open(run)
        artifacts = FilesystemArtifactStore(run.artifact_path)
        try:
            bindings = [
                event
                for event in store.iter_events()
                if event.event_type is EventType.SNAPSHOT_BOUND
            ]
            assert len(bindings) == 1
            bound = artifacts.get(bindings[0].event.payload["artifact_sha256"])
            assert b"source-workspace" in bound
            assert b"clone-workspace" not in bound
        finally:
            store.close()


def test_resume_continues_agent_message_operation_ids(tmp_path: Path) -> None:
    root = tmp_path / "paused-after-turn"
    prepare_counter = [0]
    paused_runner = _runner(
        root,
        pause_after_completed_turn=[True],
        volatile_prepare_counter=prepare_counter,
    )

    with pytest.raises(EpisodePaused):
        paused_runner.run()

    first = paused_runner.schedule[0]
    store = SQLiteEventStore(root / "runs" / first.run_id / "events.sqlite")
    try:
        before = [
            str(envelope.event.operation_id)
            for envelope in store.iter_episode_events(first.episode_id)
            if envelope.event.event_type is EventType.AGENT_MESSAGE
        ]
        assert before == [f"episode:{first.episode_id}:run_agent:message:1"]
    finally:
        store.close()

    resumed = _runner(root, volatile_prepare_counter=prepare_counter).run()
    assert all(
        episode.status in (EpisodeStatus.COMPLETE, EpisodeStatus.EFFECTIVE_FAILURE)
        for run in resumed.runs
        for episode in run.episode_results
    )

    store = SQLiteEventStore(root / "runs" / first.run_id / "events.sqlite")
    try:
        after = [
            str(envelope.event.operation_id)
            for envelope in store.iter_episode_events(first.episode_id)
            if envelope.event.event_type is EventType.AGENT_MESSAGE
        ]
        assert after == [
            f"episode:{first.episode_id}:run_agent:message:1",
            f"episode:{first.episode_id}:run_agent:message:2",
        ]
        assert (
            sum(
                envelope.event_type is EventType.WORKSPACE_RESET
                for envelope in store.iter_episode_events(first.episode_id)
            )
            == 1
        )
    finally:
        store.close()


def test_environment_closes_when_runtime_setup_fails(tmp_path: Path) -> None:
    class TrackingSuite(SyntheticTaskSuite):
        def __init__(self, config: SyntheticTaskConfig) -> None:
            super().__init__(config)
            self.created = []

        def create_environment(self, instance, episode):
            environment = super().create_environment(instance, episode)
            self.created.append(environment)
            return environment

    suite = TrackingSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="inst-a",
                    query_text="compute shared",
                    expected_answer="alpha",
                    tool_response="hint: alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="inst-b",
                    query_text="compute shared",
                    expected_answer="beta",
                    mode="effective_failure",
                ),
            ]
        )
    )

    def fail_runtime_factory(_scheduled, _instance):
        raise ExperimentError("injected runtime setup failure")

    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "experiment",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=fail_runtime_factory,
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved(suite),
        suite=suite,
    )
    with pytest.raises(ExperimentError, match="runtime setup failure"):
        runner.run()
    assert len(suite.created) == 1
    assert suite.created[0].closed is True
