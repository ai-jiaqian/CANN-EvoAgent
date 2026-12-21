"""Fault-injected recovery using the real Engine, SQLite, CAS and memory pipeline."""

from pathlib import Path
from typing import Any

import pytest

from memrl.domain.episode import EpisodeStatus
from memrl.engine.errors import EpisodePaused
from memrl.experiment.concurrency import RunConcurrencyConfig
from memrl.experiment.retry import EpisodeRetryPolicy, assert_no_learning
from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory
from memrl.storage.replay import validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig, MockRuntimeErrorSpec
from test_experiment_concurrency import _profile_c_suite


def make_runner(
    root: Path,
    calls: list[int],
    *,
    fail: set[int],
    count: int = 2,
    epochs: int = 1,
    scheduling: str = "rolling",
    stage: str = "provider_transport",
    message: str = "gateway 503",
    retry: bool = True,
    pause: Any = lambda: False,
    recover_cancelled_episode_ids: tuple[str, ...] = (),
) -> ExperimentRunner:
    suite, resolved = _profile_c_suite(count, "infra-retry-integration", epochs=epochs)

    class Runtime(MockAgentRuntime):
        def __init__(self, index: int):
            self.index = index
            super().__init__(
                MockRuntimeConfig(
                    final_text="alpha",
                    fail_with_error=MockRuntimeErrorSpec(stage=stage, message=message)
                    if index in fail
                    else None,
                )
            )

        def run(self, request, gateway):
            calls.append(self.index)
            yield from super().run(request, gateway)

    return ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: Runtime(scheduled.episode_index),
            concurrency=RunConcurrencyConfig(episode_batch_size=2, episode_scheduling=scheduling),
            checkpoint_policy="epoch",
            should_pause=pause,
            episode_retry=(
                EpisodeRetryPolicy(
                    backoff_seconds=(0.0, 0.0),
                    recover_cancelled_episode_ids=tuple(sorted(recover_cancelled_episode_ids)),
                )
                if retry
                else None
            ),
        ),
        resolved=resolved,
        suite=suite,
    )


@pytest.mark.parametrize("scheduling", ["rolling", "synchronous"])
def test_transient_retries_once_with_unique_learning_and_noop_resume(tmp_path, scheduling):
    calls = []
    runner = make_runner(tmp_path, calls, fail={0}, scheduling=scheduling)
    result = runner.run()
    assert sorted(calls) == [0, 1, 2]
    assert len(result.runs[0].episode_results) == 3
    logical = result.runs[0].logical_task_results
    assert [len(row.attempt_ids) for row in logical] == [2, 1]
    assert all(row.resolution == "resolved" for row in logical)
    assert len(runner.schedule) == 2
    assert len(runner.attempt_schedule) == 3
    store = SQLiteEventStore(result.runs[0].store_path)
    try:
        assert_no_learning(store, runner.schedule[0].episode_id)
        assert len(store.read_projection_snapshot().memory_entries) == 2
        assert len(store.read_projection_snapshot().checkpoints) == 1
        assert validate_store(store).ok
        seq = store.latest_seq()
    finally:
        store.close()
    result2 = make_runner(tmp_path, calls, fail=set(), scheduling=scheduling).run()
    assert sorted(calls) == [0, 1, 2]
    store = SQLiteEventStore(result2.runs[0].store_path)
    try:
        assert store.latest_seq() == seq
    finally:
        store.close()


@pytest.mark.parametrize("first_failure", [False, True])
def test_perfect_epoch_stop_preserves_retry_lineage_and_noop_resume(tmp_path, first_failure):
    from dataclasses import replace

    calls = []
    runner = make_runner(tmp_path, calls, fail={0} if first_failure else set(), epochs=3)
    runner._deps = replace(runner._deps, stop_after_perfect_epoch=True)
    result = runner.run()
    assert result.runs[0].stopped_after_perfect_epoch == 0
    assert len(result.scheduled_episode_ids) == 2
    assert len(result.runs[0].logical_task_results) == 2
    assert len(result.runs[0].episode_results) == (3 if first_failure else 2)
    assert len(calls) == (3 if first_failure else 2)
    resumed = make_runner(tmp_path, calls, fail=set(), epochs=3)
    resumed._deps = replace(resumed._deps, stop_after_perfect_epoch=True)
    second = resumed.run()
    assert second.runs[0].stopped_after_perfect_epoch == 0
    assert len(calls) == (3 if first_failure else 2)


def test_perfect_epoch_stop_requires_one_whole_epoch_not_cross_epoch_union(tmp_path):
    from dataclasses import replace

    calls = []
    runner = make_runner(tmp_path, calls, fail=set(), epochs=3)
    original = runner._deps.runtime_factory

    def runtime(scheduled, instance):
        if scheduled.episode_index in (0, 3):
            return MockAgentRuntime(MockRuntimeConfig(final_text="wrong answer"))
        return original(scheduled, instance)

    runner._deps = replace(runner._deps, runtime_factory=runtime, stop_after_perfect_epoch=True)
    result = runner.run()
    assert result.runs[0].stopped_after_perfect_epoch == 2
    assert len(result.scheduled_episode_ids) == 6


def test_perfect_epoch_stop_is_independent_per_arm(tmp_path):
    from dataclasses import replace

    from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment

    base = make_runner(tmp_path, [], fail=set(), epochs=2)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="independent-stops",
            seed=17,
            epochs=2,
            replicates=1,
            instance_ids=["inst-0", "inst-1"],
            base_config=base._resolved.arms[0].resolved_config,
            arms=[ArmSpec(arm_id="left"), ArmSpec(arm_id="right")],
        )
    )
    calls = []

    def runtime(scheduled, instance):
        calls.append((scheduled.arm_id, scheduled.epoch_index))
        wrong = scheduled.arm_id == "right" and scheduled.epoch_index == 0
        return MockAgentRuntime(MockRuntimeConfig(final_text="wrong" if wrong else "alpha"))

    runner = ExperimentRunner(
        replace(base._deps, runtime_factory=runtime, stop_after_perfect_epoch=True),
        resolved=resolved,
        suite=base._suite,
    )
    result = runner.run()
    assert {s.arm_id: s.stopped_after_perfect_epoch for s in result.runs} == {"left": 0, "right": 1}
    assert calls.count(("left", 0)) == 2 and ("left", 1) not in calls
    assert calls.count(("right", 1)) == 2


def test_two_retries_then_pause_and_resume_current_epoch(tmp_path):
    calls = []
    runner = make_runner(tmp_path, calls, fail={0, 2, 4})
    with pytest.raises(EpisodePaused, match="exhausted"):
        runner.run()
    assert sorted(calls) == [0, 1, 2, 4]
    store = SQLiteEventStore(tmp_path / "runs" / runner.schedule[0].run_id / "events.sqlite")
    try:
        assert len(store.read_projection_snapshot().checkpoints) == 0
    finally:
        store.close()
    resumed = make_runner(tmp_path, calls, fail=set()).run()
    assert calls[-1] == 6
    assert resumed.runs[0].logical_task_results[0].resolution == "resolved"


def test_resume_only_current_epoch_not_historical_infra(tmp_path):
    calls = []
    first = make_runner(
        tmp_path, calls, fail={0, 3}, count=3, epochs=2, retry=False, stage="infra.provider"
    )

    def stop(scheduled, result):
        if scheduled.episode_index == 3:
            raise EpisodePaused("test pause")

    with pytest.raises(EpisodePaused):
        first.run(after_episode=stop)
    before = list(calls)
    result = make_runner(tmp_path, calls, fail=set(), count=3, epochs=2).run()
    assert 6 not in calls
    assert 9 in calls
    assert calls.count(0) == before.count(0) == 1
    assert result.runs[0].episode_results[0].status is EpisodeStatus.INFRA_ERROR


@pytest.mark.parametrize(
    "stage,message",
    [
        ("provider_schema", "HTTP 400"),
        ("raw_capture", "fetch failed"),
        ("provider_transport", "HTTP 401"),
        ("provider_transport", "unknown implementation exception"),
    ],
)
def test_persistent_failure_pauses_without_automatic_sampling(tmp_path, stage, message):
    calls = []
    with pytest.raises(EpisodePaused, match="infrastructure"):
        make_runner(tmp_path, calls, fail={0}, stage=stage, message=message).run()
    assert 2 not in calls


def test_pause_during_cooldown_keeps_pending_child(tmp_path):
    calls = []
    runner = make_runner(tmp_path, calls, fail={0})

    # Pause after the original failing attempt; decision is recovered on resume.
    def stop(scheduled, result):
        if result.status is EpisodeStatus.INFRA_ERROR:
            raise EpisodePaused("hook boundary")

    with pytest.raises(EpisodePaused):
        runner.run(after_episode=stop)
    make_runner(tmp_path, calls, fail=set()).run()
    assert calls.count(0) == 1
    assert calls.count(2) == 1


def test_effective_failure_is_not_retried(tmp_path):
    from dataclasses import replace

    calls = []
    runner = make_runner(tmp_path, calls, fail={0})
    original = runner._deps.runtime_factory

    def runtime(scheduled, instance):
        if scheduled.episode_index >= 2:
            return MockAgentRuntime(MockRuntimeConfig(final_text="wrong answer"))
        return original(scheduled, instance)

    runner._deps = replace(runner._deps, runtime_factory=runtime)
    result = runner.run()
    assert len(result.runs[0].episode_results) == 3
    selected = result.runs[0].logical_task_results[0].selected_episode_id
    assert (
        next(e for e in result.runs[0].episode_results if e.episode_id == selected).status
        is EpisodeStatus.EFFECTIVE_FAILURE
    )


def test_cooldown_is_durable_and_pause_interruptible(tmp_path):
    from dataclasses import replace
    from datetime import datetime, timedelta, timezone

    from memrl.experiment.retry import RetryTracker

    calls = []
    now = [datetime(2026, 9, 19, tzinfo=timezone.utc)]
    paused = [False]

    def sleep(seconds):
        now[0] += timedelta(seconds=seconds)
        paused[0] = True

    runner = make_runner(tmp_path, calls, fail={0}, count=1, pause=lambda: paused[0])
    policy = EpisodeRetryPolicy()
    runner._deps = replace(
        runner._deps, episode_retry=policy, wall_time=lambda: now[0], retry_sleep=sleep
    )
    with pytest.raises(EpisodePaused):
        runner.run()
    assert calls == [0]
    store = SQLiteEventStore(tmp_path / "runs" / runner.schedule[0].run_id / "events.sqlite")
    try:
        tracker = RetryTracker(store, runner.schedule, policy, lambda: now[0])
        bound = next(iter(tracker.decisions.values()))
        assert bound.not_before == datetime(2026, 9, 19, tzinfo=timezone.utc) + timedelta(
            seconds=60
        )
        pending_id = bound.child.episode_id
    finally:
        store.close()
    now[0] += timedelta(seconds=60)
    resumed = make_runner(tmp_path, calls, fail=set(), count=1)
    resumed._deps = replace(resumed._deps, episode_retry=policy, wall_time=lambda: now[0])
    result = resumed.run()
    assert calls == [0, 1]
    assert result.runs[0].logical_task_results[0].selected_episode_id == pending_id


@pytest.mark.parametrize("scheduling", ["rolling", "synchronous"])
def test_crash_after_child_prepared_does_not_rerun_agent(tmp_path, monkeypatch, scheduling):
    calls = []
    runner = make_runner(tmp_path, calls, fail={0}, scheduling=scheduling)
    original = runner._commit_batched_episode

    def interrupted(context, scheduled, instance, pending):
        if scheduled.episode_index == 2:
            raise EpisodePaused("injected after prepared")
        return original(context, scheduled, instance, pending)

    monkeypatch.setattr(runner, "_commit_batched_episode", interrupted)
    with pytest.raises(EpisodePaused, match="prepared"):
        runner.run()
    assert calls.count(2) == 1
    result = make_runner(tmp_path, calls, fail=set(), scheduling=scheduling).run()
    assert calls.count(2) == 1
    assert calls.count(1) == 1
    assert all(row.resolution == "resolved" for row in result.runs[0].logical_task_results)


def test_continuation_retries_current_infra_and_preserves_parent_run(tmp_path):
    from copy import deepcopy
    from dataclasses import replace

    from memrl.experiment.config import config_hash
    from test_experiment_runner import _continuation

    calls = []
    initial = make_runner(tmp_path, calls, fail={0, 2, 4})
    with pytest.raises(EpisodePaused):
        initial.run()
    store_path = tmp_path / "runs" / initial.schedule[0].run_id / "events.sqlite"
    store = SQLiteEventStore(store_path)
    parent = store.read_projection_snapshot().runs.copy()
    store.close()
    resumed = make_runner(tmp_path, calls, fail=set())
    arm = resumed._resolved.arms[0]
    config = deepcopy(arm.resolved_config)
    config["tools"]["schema_hash"] = "synthetic-tools-v2"
    resolved = resumed._resolved.model_copy(
        update={
            "arms": [
                arm.model_copy(
                    update={"resolved_config": config, "resolved_hash": config_hash(config)}
                )
            ]
        }
    )
    updated = ExperimentRunner(
        replace(resumed._deps, run_continuation=_continuation()),
        resolved=resolved,
        suite=resumed._suite,
    )
    result = updated.run()
    assert calls[-1] == 6
    assert result.runs[0].logical_task_results[0].resolution == "resolved"
    store = SQLiteEventStore(store_path)
    try:
        assert store.read_projection_snapshot().runs == parent
    finally:
        store.close()


@pytest.mark.parametrize("with_pool", [False, True])
def test_serial_and_replica_lane_resume_retry(tmp_path, with_pool):
    from dataclasses import replace

    from memrl.experiment.concurrency import RuntimeReplica, RuntimeReplicaPool

    calls = []
    runner = make_runner(tmp_path, calls, fail={0})
    original_factory = runner._deps.runtime_factory
    injected = {}

    def factory(scheduled, instance):
        runtime = original_factory(scheduled, instance)
        run = runtime.run

        def observe(request, gateway):
            injected[scheduled.episode_index] = (
                len(request.memory_context.memory_ids) if request.memory_context else 0
            )
            yield from run(request, gateway)

        runtime.run = observe
        return runtime

    pool = (
        RuntimeReplicaPool([RuntimeReplica(replica_id="test", runtime_factory=factory)])
        if with_pool
        else None
    )
    runner._deps = replace(
        runner._deps,
        concurrency=RunConcurrencyConfig(episode_batch_size=1),
        runtime_replica_pool=pool,
        runtime_factory=factory,
    )
    result = runner.run()
    assert len(result.runs[0].episode_results) == 3
    assert calls == [0, 1, 2]
    assert injected == {0: 0, 1: 0, 2: 1}
    if pool is not None:
        assert pool.active_runs == {}


def test_recall_embedding_exhaustion_closes_infra_then_recovers(tmp_path):
    from dataclasses import replace

    from memrl.memory.openai_embeddings import EmbeddingTransportExhausted

    calls = []
    attempts = [0]

    class Embedder(HashEmbedder):
        def embed(self, text):
            attempts[0] += 1
            if attempts[0] == 1:
                raise EmbeddingTransportExhausted("embedding_transport: connection reset")
            return super().embed(text)

    runner = make_runner(tmp_path, calls, fail=set(), count=1)
    runner._deps = replace(runner._deps, embedder_factory=lambda run: Embedder(dimension=16))
    result = runner.run()
    assert result.runs[0].episode_results[0].status is EpisodeStatus.INFRA_ERROR
    assert result.runs[0].logical_task_results[0].resolution == "resolved"
    assert calls == [1]


def test_no_runtime_calls_after_all_legacy_epochs_are_complete(tmp_path):
    calls = []
    make_runner(tmp_path, calls, fail={0}, retry=False, stage="infra.provider").run()
    original = list(calls)
    make_runner(tmp_path, calls, fail=set()).run()
    assert calls == original


def test_fault_after_retry_decision_does_not_allocate_another_child(tmp_path, monkeypatch):
    from memrl.experiment.retry import RetryTracker

    calls = []
    original = RetryTracker._append
    interrupted = [False]

    def append_then_crash(self, decision):
        original(self, decision)
        if decision.action == "schedule" and not interrupted[0]:
            interrupted[0] = True
            raise EpisodePaused("after durable retry decision")

    with monkeypatch.context() as m:
        m.setattr(RetryTracker, "_append", append_then_crash)
        with pytest.raises(EpisodePaused):
            make_runner(tmp_path, calls, fail={0}).run()
    result = make_runner(tmp_path, calls, fail=set()).run()
    assert calls.count(0) == 1
    assert calls.count(2) == 1
    assert len(result.runs[0].logical_task_results[0].attempt_ids) == 2


def test_legacy_terminal_epoch_without_epoch_export_is_still_current(tmp_path, monkeypatch):
    calls = []
    legacy = make_runner(tmp_path, calls, fail={0}, retry=False, stage="infra.provider")
    monkeypatch.setattr(legacy, "_checkpoint_epoch_if_complete", lambda *args: None)
    with pytest.raises(Exception, match="checkpoint count mismatch"):
        legacy.run()
    before = list(calls)
    result = make_runner(tmp_path, calls, fail=set()).run()
    assert calls[len(before) :] == [2]
    assert all(row.resolution == "resolved" for row in result.runs[0].logical_task_results)
    store = SQLiteEventStore(result.runs[0].store_path)
    try:
        assert len(store.read_projection_snapshot().checkpoints) == 1
    finally:
        store.close()


@pytest.mark.parametrize(
    "terminal",
    [
        EpisodeStatus.INVALID_LOG,
        EpisodeStatus.INVALID_PLUGIN,
        EpisodeStatus.CANCELLED,
    ],
)
def test_blocking_terminal_stays_blocked_on_second_resume(tmp_path, terminal):
    from dataclasses import replace
    from datetime import datetime, timezone

    from memrl.domain.base import new_id
    from memrl.experiment.retry import RetryTracker

    calls = []
    first = make_runner(tmp_path, calls, fail=set())
    factory = first._deps.runtime_factory

    def runtime_factory(scheduled, instance):
        runtime = factory(scheduled, instance)
        if scheduled.episode_index == 0:

            def pause(request, gateway):
                raise EpisodePaused("test interruption before terminal classification")
                yield

            runtime.run = pause
        return runtime

    first._deps = replace(first._deps, runtime_factory=runtime_factory)
    with pytest.raises(EpisodePaused):
        first.run()
    path = tmp_path / "runs" / first.schedule[0].run_id / "events.sqlite"
    store = SQLiteEventStore(path)
    try:
        with store.transaction("test_terminal") as txn:
            txn.complete_episode(
                first.schedule[0].episode_id,
                terminal,
                run_id=first.schedule[0].run_id,
                operation_id=new_id(),
                wall_time=datetime.now(timezone.utc),
            )
    finally:
        store.close()
    before = list(calls)
    for _ in range(2):
        with pytest.raises(EpisodePaused, match=terminal.value):
            make_runner(tmp_path, calls, fail=set()).run()
    assert calls == before
    store = SQLiteEventStore(path)
    try:
        tracker = RetryTracker(
            store, first.schedule, first._deps.episode_retry, lambda: datetime.now(timezone.utc)
        )
        row = tracker.logical_results()[0]
        assert row.resolution == "blocked"
        assert row.selected_episode_id is None
        assert not store.read_projection_snapshot().checkpoints
    finally:
        store.close()


def test_synchronous_retry_keeps_original_view_and_logical_commit_order(tmp_path, monkeypatch):
    from memrl.domain.events import EventType

    calls = []
    runner = make_runner(tmp_path, calls, fail={0}, scheduling="synchronous", count=4)
    views = {}
    prepare = runner._prepare_batched_episode

    def observe(context, scheduled, instance, view, lease):
        views[scheduled.episode_index] = view
        return prepare(context, scheduled, instance, view, lease)

    monkeypatch.setattr(runner, "_prepare_batched_episode", observe)
    result = runner.run()
    assert views[0] == views[1] == views[4]
    assert len(views[0].entries) == 0
    assert len(views[2].entries) == len(views[3].entries) == 2
    store = SQLiteEventStore(result.runs[0].store_path)
    try:
        index = {
            str(e.episode_id): e.spec.episode_index
            for e in store.read_projection_snapshot().episodes.values()
        }
        commits = [
            index[e.event.episode_id]
            for e in store.iter_events()
            if e.event_type is EventType.MEMORIES_COMMITTED
        ]
        assert commits == [4, 1, 2, 3]
        assert validate_store(store).ok
    finally:
        store.close()


@pytest.mark.parametrize("boundary", ["prepared", "committed"])
def test_synchronous_batch_view_and_commit_order_survive_restart(tmp_path, monkeypatch, boundary):
    from memrl.domain.events import EventType

    calls = []
    first = make_runner(tmp_path, calls, fail={0}, scheduling="synchronous", count=4)
    commit = first._commit_batched_episode

    def interrupt(context, scheduled, instance, prepared):
        if scheduled.episode_index == 4:
            if boundary == "committed":
                commit(context, scheduled, instance, prepared)
            raise EpisodePaused(f"after child {boundary}")
        return commit(context, scheduled, instance, prepared)

    monkeypatch.setattr(first, "_commit_batched_episode", interrupt)
    with pytest.raises(EpisodePaused, match=boundary):
        first.run()
    assert sorted(calls) == [0, 1, 4]
    store_path = tmp_path / "runs" / first.schedule[0].run_id / "events.sqlite"
    store = SQLiteEventStore(store_path)
    try:
        assert len(store.read_projection_snapshot().memory_entries) == (
            1 if boundary == "committed" else 0
        )
        view_event = next(
            e for e in store.iter_events() if e.event_type is EventType.EPISODE_BATCH_VIEW_BOUND
        )
        assert not store.read_projection_snapshot().checkpoints
    finally:
        store.close()
    second = make_runner(tmp_path, calls, fail=set(), scheduling="synchronous", count=4)
    prepare = second._prepare_batched_episode
    views = {}

    def observe(context, scheduled, instance, view, lease):
        views[scheduled.episode_index] = view
        return prepare(context, scheduled, instance, view, lease)

    monkeypatch.setattr(second, "_prepare_batched_episode", observe)
    result = second.run()
    assert sorted(calls) == [0, 1, 2, 3, 4]
    assert len(views[1].entries) == 0
    assert len(views[2].entries) == len(views[3].entries) == 2
    store = SQLiteEventStore(result.runs[0].store_path)
    try:
        assert store.get_operation(view_event.event.operation_id) == view_event
        index = {
            str(e.episode_id): e.spec.episode_index
            for e in store.read_projection_snapshot().episodes.values()
        }
        assert [
            index[e.event.episode_id]
            for e in store.iter_events()
            if e.event_type is EventType.MEMORIES_COMMITTED
        ] == [4, 1, 2, 3]
        assert len(store.read_projection_snapshot().memory_entries) == 4
        assert validate_store(store).ok
    finally:
        store.close()


def test_synchronous_exhaustion_holds_sibling_learning_until_recovery(tmp_path):
    calls = []
    first = make_runner(tmp_path, calls, fail={0, 4, 8}, count=4, scheduling="synchronous")
    with pytest.raises(EpisodePaused, match="exhausted"):
        first.run()
    assert sorted(calls) == [0, 1, 4, 8]
    path = tmp_path / "runs" / first.schedule[0].run_id / "events.sqlite"
    store = SQLiteEventStore(path)
    try:
        assert not store.read_projection_snapshot().memory_entries
        assert not store.read_projection_snapshot().checkpoints
    finally:
        store.close()
    result = make_runner(tmp_path, calls, fail=set(), count=4, scheduling="synchronous").run()
    assert calls.count(1) == 1
    assert sorted(calls) == [0, 1, 2, 3, 4, 8, 12]
    assert all(row.resolution == "resolved" for row in result.runs[0].logical_task_results)


def test_completed_legacy_episode_checkpoint_run_is_not_reopened(tmp_path):
    from dataclasses import replace

    calls = []
    first = make_runner(tmp_path, calls, fail={0}, retry=False, stage="infra.provider")
    first._deps = replace(first._deps, checkpoint_policy="episode")
    first.run()
    before = list(calls)
    second = make_runner(tmp_path, calls, fail=set())
    second._deps = replace(second._deps, checkpoint_policy="episode")
    second.run()
    second.run()
    assert calls == before


def test_legacy_synchronous_current_epoch_rebuilds_original_view(tmp_path, monkeypatch):
    calls = []
    first = make_runner(
        tmp_path,
        calls,
        fail={2},
        retry=False,
        stage="infra.provider",
        scheduling="synchronous",
        count=4,
    )
    original_views = {}
    original_prepare = first._prepare_batched_episode

    def observe_original(context, scheduled, instance, view, lease):
        original_views[scheduled.episode_index] = view
        return original_prepare(context, scheduled, instance, view, lease)

    monkeypatch.setattr(first, "_prepare_batched_episode", observe_original)
    monkeypatch.setattr(first, "_checkpoint_epoch_if_complete", lambda *args: None)
    with pytest.raises(Exception, match="checkpoint count mismatch"):
        first.run()
    second = make_runner(tmp_path, calls, fail=set(), scheduling="synchronous", count=4)
    views = {}
    prepare = second._prepare_batched_episode

    def observe(context, scheduled, instance, view, lease):
        views[scheduled.episode_index] = view
        return prepare(context, scheduled, instance, view, lease)

    monkeypatch.setattr(second, "_prepare_batched_episode", observe)
    result = second.run()
    assert views[6] == original_views[2]
    assert len(views[6].entries) == 2
    assert calls.count(1) == 1
    assert all(row.resolution == "resolved" for row in result.runs[0].logical_task_results)


@pytest.mark.parametrize("schedule_mode", ["interleaved", "arm_major"])
def test_serial_retry_preserves_declared_original_arm_replicate_schedule(tmp_path, schedule_mode):
    from dataclasses import replace

    from memrl.experiment.config import ScheduleMode

    calls = []
    base = make_runner(tmp_path, [], fail=set(), epochs=2)
    arm = base._resolved.arms[0]
    resolved = base._resolved.model_copy(
        update={
            "arms": [arm.model_copy(update={"arm_id": a}) for a in ["A", "B", "C"]],
            "replicates": 2,
            "schedule_mode": ScheduleMode(schedule_mode),
        }
    )

    class Runtime(MockAgentRuntime):
        def __init__(self, scheduled):
            self.scheduled = scheduled
            super().__init__(
                MockRuntimeConfig(
                    final_text="alpha",
                    fail_with_error=MockRuntimeErrorSpec(
                        stage="provider_transport", message="gateway 503"
                    )
                    if scheduled.episode_index == 0
                    else None,
                )
            )

        def run(self, request, gateway):
            calls.append((self.scheduled.run_id, self.scheduled.episode_index))
            yield from super().run(request, gateway)

    runner = ExperimentRunner(
        replace(
            base._deps,
            concurrency=RunConcurrencyConfig(episode_batch_size=1),
            runtime_factory=lambda scheduled, instance: Runtime(scheduled),
        ),
        resolved=resolved,
        suite=base._suite,
    )
    closed = []
    result = runner.run(after_episode=lambda scheduled, result: closed.append(result.episode_id))
    assert len(closed) == len(set(closed)) == len(calls)
    assert [call for call in calls if call[1] < 4] == [
        (s.run_id, s.episode_index) for s in runner.schedule
    ]
    for run in result.runs:
        assert [index for run_id, index in calls if run_id == run.run_id] == [0, 1, 4, 2, 3]
        assert all(row.resolution == "resolved" for row in run.logical_task_results)


@pytest.mark.parametrize("invalid", [False, True])
def test_retry_enabled_episode_checkpoints_do_not_close_unresolved_epoch(tmp_path, invalid):
    from dataclasses import replace

    calls = []
    first = make_runner(
        tmp_path,
        calls,
        count=1,
        fail={0, 1, 2},
        stage="provider_schema" if invalid else "provider_transport",
    )
    first._deps = replace(first._deps, checkpoint_policy="episode")
    with pytest.raises(EpisodePaused):
        first.run()
    second = make_runner(tmp_path, calls, count=1, fail=set())
    second._deps = replace(second._deps, checkpoint_policy="episode")
    if invalid:
        with pytest.raises(EpisodePaused, match="invalid_log"):
            second.run()
        assert calls == [0]
    else:
        result = second.run()
        assert calls == [0, 1, 2, 3]
        assert result.runs[0].logical_task_results[0].resolution == "resolved"


def test_exact_attested_current_cancelled_episode_resumes_once(tmp_path):
    from dataclasses import replace
    from datetime import datetime, timezone

    from memrl.domain.base import new_id
    from memrl.domain.events import EventType

    calls = []
    first = make_runner(tmp_path, calls, fail=set(), count=1, retry=False)
    factory = first._deps.runtime_factory

    def runtime_factory(scheduled, instance):
        runtime = factory(scheduled, instance)

        def interrupt(request, gateway):
            del request, gateway
            calls.append(scheduled.episode_index)
            raise EpisodePaused("owner stop before cancellation")
            yield

        runtime.run = interrupt
        return runtime

    first._deps = replace(first._deps, runtime_factory=runtime_factory)
    with pytest.raises(EpisodePaused):
        first.run()
    source_id = first.schedule[0].episode_id
    path = tmp_path / "runs" / first.schedule[0].run_id / "events.sqlite"
    store = SQLiteEventStore(path)
    try:
        with store.transaction("owner_cancel") as txn:
            txn.complete_episode(
                source_id,
                EpisodeStatus.CANCELLED,
                run_id=first.schedule[0].run_id,
                operation_id=new_id(),
                wall_time=datetime.now(timezone.utc),
            )
    finally:
        store.close()

    resumed = make_runner(
        tmp_path,
        calls,
        fail=set(),
        count=1,
        recover_cancelled_episode_ids=(source_id,),
    )
    result = resumed.run()
    assert calls == [0, 1]
    logical = result.runs[0].logical_task_results[0]
    assert logical.resolution == "resolved"
    assert logical.attempt_ids[0] == source_id
    assert logical.selected_episode_id == logical.attempt_ids[1]
    store = SQLiteEventStore(path)
    try:
        decision = next(
            envelope
            for envelope in store.iter_events()
            if envelope.event_type is EventType.EPISODE_RETRY_DECIDED
        )
        assert decision.event.payload["trigger"] == "resume"
        assert decision.event.payload["reason"] == "resume_current_epoch_cancelled"
        assert_no_learning(store, source_id)
    finally:
        store.close()

    resumed.run()
    assert calls == [0, 1]


def test_cancelled_recovery_rejects_an_unbound_episode_id(tmp_path):
    calls = []
    missing = "f" * 64
    with pytest.raises(ValueError, match="absent from the run"):
        make_runner(
            tmp_path,
            calls,
            fail=set(),
            count=1,
            recover_cancelled_episode_ids=(missing,),
        ).run()
    assert calls == []


def test_cancelled_recovery_policy_requires_canonical_ids():
    with pytest.raises(ValueError, match="unique lowercase sha256"):
        EpisodeRetryPolicy(recover_cancelled_episode_ids=("not-an-id",))
    with pytest.raises(ValueError, match="sorted"):
        EpisodeRetryPolicy(recover_cancelled_episode_ids=("b" * 64, "a" * 64))
