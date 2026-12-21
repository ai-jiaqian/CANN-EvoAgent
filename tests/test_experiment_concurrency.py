"""Generic independent-Run concurrency and runtime-replica integration."""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import memrl.experiment.runner as experiment_runner_module
from conftest import WALL_TIME
from memrl.contracts.runtime import RuntimeEvent
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType
from memrl.experiment.concurrency import (
    RunConcurrencyConfig,
    RunResourcePool,
    RunResourceRequest,
    RuntimeReplica,
    RuntimeReplicaPool,
)
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.errors import ExperimentError
from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_C_ID
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig
from memrl.testing.synthetic import SyntheticInstanceConfig, SyntheticTaskConfig, SyntheticTaskSuite


class _Interrupted(Exception):
    pass


class _AbortRolling(BaseException):
    """Leaves an in-flight rolling Episode OPEN instead of a terminal prepare."""


class _ConcurrencyTracker:
    def __init__(self, expected_first_wave: int) -> None:
        self._lock = threading.Lock()
        self._first_wave = threading.Barrier(expected_first_wave)
        self.active = 0
        self.max_active = 0
        self.active_by_run: Counter[str] = Counter()
        self.max_active_by_run: Counter[str] = Counter()

    def enter(self, run_id: str, episode_index: int) -> None:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.active_by_run[run_id] += 1
            self.max_active_by_run[run_id] = max(
                self.max_active_by_run[run_id], self.active_by_run[run_id]
            )
        if episode_index == 0:
            self._first_wave.wait(timeout=5)

    def exit(self, run_id: str) -> None:
        with self._lock:
            self.active -= 1
            self.active_by_run[run_id] -= 1


class _TrackedRuntime(MockAgentRuntime):
    def __init__(
        self,
        *,
        run_id: str,
        episode_index: int,
        tracker: _ConcurrencyTracker,
    ) -> None:
        super().__init__(MockRuntimeConfig(final_text="alpha"))
        self._run_id = run_id
        self._episode_index = episode_index
        self._tracker = tracker

    def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
        self._tracker.enter(self._run_id, self._episode_index)
        try:
            # Leave a small overlap window after the first-wave barrier.
            time.sleep(0.01)
            yield from super().run(request, tool_gateway)
        finally:
            self._tracker.exit(self._run_id)


def _suite() -> SyntheticTaskSuite:
    return SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="inst-a",
                    query_text="compute alpha",
                    expected_answer="alpha",
                )
            ]
        )
    )


def _resolved(suite: SyntheticTaskSuite, *, replicates: int, epochs: int = 2):
    snapshot = suite.snapshot(None)
    return resolve_experiment(
        ExperimentPlan(
            experiment_id="generic-concurrency-test",
            seed=17,
            epochs=epochs,
            replicates=replicates,
            instance_ids=["inst-a"],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {"profile_id": PROFILE_A_ID},
            },
            arms=[ArmSpec(arm_id="A")],
        )
    )


def test_runtime_replica_pool_balances_capacity_and_reuses_released_slot() -> None:
    replicas = [
        RuntimeReplica(
            replica_id=f"replica-{index}",
            runtime_factory=lambda scheduled, instance: MockAgentRuntime(
                MockRuntimeConfig(final_text="alpha")
            ),
            max_active_tasks=2,
        )
        for index in range(4)
    ]
    pool = RuntimeReplicaPool(replicas)

    leases = [pool.try_acquire(f"run-{index}", assignment_index=index) for index in range(8)]
    assert all(lease is not None for lease in leases)
    assert [lease.replica.replica_id for lease in leases if lease is not None] == [
        "replica-0",
        "replica-1",
        "replica-2",
        "replica-3",
        "replica-0",
        "replica-1",
        "replica-2",
        "replica-3",
    ]
    assert pool.try_acquire("run-8") is None

    assert leases[0] is not None
    leases[0].release()
    replacement = pool.try_acquire("run-8", assignment_index=8)
    assert replacement is not None
    assert replacement.replica.replica_id == "replica-0"
    replacement.release()
    for lease in leases[1:]:
        assert lease is not None
        lease.release()
    assert pool.active_runs == {}


def test_named_run_resource_pool_acquires_all_requirements_atomically() -> None:
    pool = RunResourcePool({"sandbox": 2, "evaluator": 1})
    first = pool.try_acquire(
        "run-a",
        [
            RunResourceRequest(resource_id="sandbox"),
            RunResourceRequest(resource_id="evaluator"),
        ],
    )
    assert first is not None
    assert pool.try_acquire("run-b", [RunResourceRequest(resource_id="evaluator")]) is None
    second = pool.try_acquire("run-b", [RunResourceRequest(resource_id="sandbox")])
    assert second is not None
    assert pool.try_acquire("run-c", [RunResourceRequest(resource_id="sandbox")]) is None

    first.release()
    second.release()
    assert pool.active_runs == {}


def test_runner_parallelizes_independent_runs_but_keeps_each_run_serial(
    tmp_path: Path,
) -> None:
    suite = _suite()
    tracker = _ConcurrencyTracker(expected_first_wave=4)
    resource_pool = RunResourcePool({"synthetic-environment": 4})

    def runtime_factory(scheduled, instance):  # type: ignore[no-untyped-def]
        del instance
        return _TrackedRuntime(
            run_id=scheduled.run_id,
            episode_index=scheduled.episode_index,
            tracker=tracker,
        )

    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "parallel",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
            concurrency=RunConcurrencyConfig(max_active_runs=4),
            run_resource_pool=resource_pool,
            run_resource_requirements=lambda scheduled: [
                RunResourceRequest(resource_id="synthetic-environment")
            ],
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved(suite, replicates=4),
        suite=suite,
    )
    result = runner.run()

    assert tracker.max_active == 4
    assert tracker.max_active_by_run == Counter({run.run_id: 1 for run in result.runs})
    assert len(result.runs) == 4
    assert resource_pool.active_runs == {}
    assert all(
        run.resource_requirements == [RunResourceRequest(resource_id="synthetic-environment")]
        for run in result.runs
    )
    expected_by_run = {
        run.run_id: [
            scheduled.episode_id
            for scheduled in sorted(
                (item for item in runner.schedule if item.run_id == run.run_id),
                key=lambda item: item.episode_index,
            )
        ]
        for run in result.runs
    }
    assert all(
        [episode.episode_id for episode in run.episode_results] == expected_by_run[run.run_id]
        for run in result.runs
    )


def test_shared_bank_batch_reads_one_snapshot_and_commits_in_schedule_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_writer_locks: dict[str, list[object | None]] = defaultdict(list)
    real_store = experiment_runner_module.SQLiteEventStore

    def recording_store(path, *args, writer_lock=None, **kwargs):  # type: ignore[no-untyped-def]
        observed_writer_locks[str(path)].append(writer_lock)
        if writer_lock is None:
            return real_store(path, *args, **kwargs)
        return real_store(path, *args, writer_lock=writer_lock, **kwargs)

    monkeypatch.setattr(experiment_runner_module, "SQLiteEventStore", recording_store)
    suite = SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="seed-a",
                    query_text="compute shared",
                    expected_answer="alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="seed-b",
                    query_text="compute shared",
                    expected_answer="alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="credit-success",
                    query_text="compute shared",
                    expected_answer="alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="credit-failure",
                    query_text="compute shared",
                    expected_answer="alpha",
                    mode="effective_failure",
                ),
            ]
        )
    )
    snapshot = suite.snapshot(None)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="shared-bank-batch-order-test",
            seed=17,
            epochs=1,
            replicates=1,
            instance_ids=["seed-a", "seed-b", "credit-success", "credit-failure"],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {"profile_id": PROFILE_C_ID},
            },
            arms=[ArmSpec(arm_id="C")],
        )
    )

    def execute(root: Path, delays: dict[int, float]):  # type: ignore[no-untyped-def]
        injected: dict[int, tuple[str, ...]] = {}
        finished: list[int] = []
        constructed: list[int] = []
        lock = threading.Lock()

        class DelayedRuntime(MockAgentRuntime):
            def __init__(self, episode_index: int) -> None:
                super().__init__(MockRuntimeConfig(final_text="alpha"))
                self._episode_index = episode_index

            def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
                memory_ids = (
                    ()
                    if request.memory_context is None
                    else tuple(request.memory_context.memory_ids)
                )
                with lock:
                    injected[self._episode_index] = memory_ids
                time.sleep(delays[self._episode_index])
                yield from super().run(request, tool_gateway)
                with lock:
                    finished.append(self._episode_index)

        def runtime_factory(scheduled, instance):  # type: ignore[no-untyped-def]
            with lock:
                constructed.append(scheduled.episode_index)
            return DelayedRuntime(scheduled.episode_index)

        result = ExperimentRunner(
            ExperimentDeps(
                root=root,
                embedder_factory=lambda run: HashEmbedder(dimension=16),
                profile_factory=abc_profile_factory,
                runtime_factory=runtime_factory,
                concurrency=RunConcurrencyConfig(
                    max_active_runs=1,
                    episode_batch_size=2,
                ),
                wall_time=lambda: WALL_TIME,
            ),
            resolved=resolved,
            suite=suite,
        ).run()
        summary = result.runs[0]
        store = SQLiteEventStore(summary.store_path)
        try:
            memories = store.list_memory_entries(summary.run_id)
            utilities = store.list_utilities()
            committed_episode_ids = [
                envelope.event.episode_id
                for envelope in store.iter_events()
                if envelope.event_type is EventType.MEMORIES_COMMITTED
            ]
        finally:
            store.close()
        return result, injected, finished, memories, utilities, committed_episode_ids, constructed

    first = execute(
        tmp_path / "slow-scheduled-first",
        {0: 0.05, 1: 0.0, 2: 0.05, 3: 0.0},
    )
    second = execute(
        tmp_path / "slow-scheduled-second",
        {0: 0.0, 1: 0.05, 2: 0.0, 3: 0.05},
    )

    (
        first_result,
        first_injected,
        first_finished,
        first_memories,
        first_utilities,
        first_commits,
        first_constructed,
    ) = first
    (
        second_result,
        second_injected,
        second_finished,
        second_memories,
        second_utilities,
        second_commits,
        second_constructed,
    ) = second
    assert first_finished == [1, 0, 3, 2]
    assert second_finished == [0, 1, 2, 3]
    assert first_injected[0] == first_injected[1] == ()
    assert len(first_injected[2]) == 2
    assert first_injected[2] == first_injected[3]
    assert second_injected == first_injected
    # Commit-only runners must not construct a second, unused Agent Runtime.
    assert sorted(first_constructed) == sorted(second_constructed) == [0, 1, 2, 3]

    scheduled_ids = [episode.episode_id for episode in first_result.runs[0].episode_results]
    assert first_commits == scheduled_ids
    assert second_commits == scheduled_ids
    assert [str(memory.memory_id) for memory in first_memories] == [
        str(memory.memory_id) for memory in second_memories
    ]
    assert len(first_memories) == 4
    for utilities in (first_utilities, second_utilities):
        assert [item.value for item in utilities] == pytest.approx([0.395, 0.395])
        assert [item.visits for item in utilities] == [2, 2]
    assert observed_writer_locks
    for locks in observed_writer_locks.values():
        assert locks[0] is not None
        assert all(writer_lock is locks[0] for writer_lock in locks)
    assert [episode.status for episode in second_result.runs[0].episode_results] == [
        EpisodeStatus.COMPLETE,
        EpisodeStatus.COMPLETE,
        EpisodeStatus.COMPLETE,
        EpisodeStatus.EFFECTIVE_FAILURE,
    ]


def _committed_episode_ids(result: Any) -> list[str]:
    store = SQLiteEventStore(result.runs[0].store_path)
    try:
        return [
            envelope.event.episode_id
            for envelope in store.iter_events()
            if envelope.event_type is EventType.MEMORIES_COMMITTED
        ]
    finally:
        store.close()


def _committed_episode_indices(result: Any) -> list[int]:
    order = {episode_id: index for index, episode_id in enumerate(result.scheduled_episode_ids)}
    return [order[episode_id] for episode_id in _committed_episode_ids(result)]


def _profile_c_suite(count: int, experiment_id: str, *, epochs: int = 1) -> tuple[Any, Any]:
    suite = SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id=f"inst-{index}",
                    query_text="compute shared",
                    expected_answer="alpha",
                )
                for index in range(count)
            ]
        )
    )
    snapshot = suite.snapshot(None)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=experiment_id,
            seed=17,
            epochs=epochs,
            replicates=1,
            instance_ids=[f"inst-{index}" for index in range(count)],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {"profile_id": PROFILE_C_ID},
            },
            arms=[ArmSpec(arm_id="C")],
        )
    )
    return suite, resolved


def test_rolling_admits_next_remaining_episode_after_a_finish(
    tmp_path: Path,
) -> None:
    suite, resolved = _profile_c_suite(4, "rolling-next-remaining-test")
    two_started = threading.Event()
    observed: list[str] = []
    injected: dict[int, tuple[str, ...]] = {}
    lock = threading.Lock()

    class DelayedZero(MockAgentRuntime):
        def __init__(self, episode_index: int) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._episode_index = episode_index

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            with lock:
                observed.append(f"start:{self._episode_index}")
                injected[self._episode_index] = (
                    ()
                    if request.memory_context is None
                    else tuple(request.memory_context.memory_ids)
                )
                if self._episode_index == 2:
                    two_started.set()
            if self._episode_index == 0:
                assert two_started.wait(timeout=5)
            yield from super().run(request, tool_gateway)
            with lock:
                observed.append(f"finish:{self._episode_index}")

    result = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "rolling-commit-refill",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: DelayedZero(scheduled.episode_index),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            wall_time=lambda: WALL_TIME,
        ),
        resolved=resolved,
        suite=suite,
    ).run()

    assert observed.index("start:2") > observed.index("finish:1")
    assert observed.index("start:2") < observed.index("finish:0")
    assert observed.index("start:3") > observed.index("finish:0")
    assert injected[0] == injected[1] == ()
    assert len(injected[2]) == 1
    assert len(injected[3]) >= 2
    assert [episode.status for episode in result.runs[0].episode_results] == [
        EpisodeStatus.COMPLETE
    ] * 4
    commits = _committed_episode_indices(result)
    assert commits.index(1) < commits.index(0)


def test_rolling_refills_committed_prefix_while_a_later_slot_is_still_running(
    tmp_path: Path,
) -> None:
    suite, resolved = _profile_c_suite(4, "rolling-prefix-unlock-test")
    two_started = threading.Event()
    observed: list[str] = []
    injected: dict[int, tuple[str, ...]] = {}
    lock = threading.Lock()

    class DelayedOne(MockAgentRuntime):
        def __init__(self, episode_index: int) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._episode_index = episode_index

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            with lock:
                observed.append(f"start:{self._episode_index}")
                injected[self._episode_index] = (
                    ()
                    if request.memory_context is None
                    else tuple(request.memory_context.memory_ids)
                )
            if self._episode_index == 1:
                assert two_started.wait(timeout=5)
            elif self._episode_index == 2:
                two_started.set()
            yield from super().run(request, tool_gateway)
            with lock:
                observed.append(f"finish:{self._episode_index}")

    result = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "rolling-prefix-unlock",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: DelayedOne(scheduled.episode_index),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            wall_time=lambda: WALL_TIME,
        ),
        resolved=resolved,
        suite=suite,
    ).run()

    assert observed.index("start:2") < observed.index("finish:1")
    assert observed.index("start:3") > observed.index("finish:1")
    assert injected[0] == injected[1] == ()
    assert len(injected[2]) == 1
    assert len(injected[3]) >= 2
    assert [episode.status for episode in result.runs[0].episode_results] == [
        EpisodeStatus.COMPLETE
    ] * 4
    assert len(_committed_episode_ids(result)) == 4


def test_rolling_prefers_idle_replica_when_refilling_a_committed_prefix(
    tmp_path: Path,
) -> None:
    suite, resolved = _profile_c_suite(4, "rolling-idle-replica-test")
    two_started = threading.Event()
    routed: dict[int, str] = {}
    lock = threading.Lock()

    def replica(replica_id: str) -> RuntimeReplica:
        class RoutedRuntime(MockAgentRuntime):
            def __init__(self, episode_index: int) -> None:
                super().__init__(MockRuntimeConfig(final_text="alpha"))
                self._episode_index = episode_index

            def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
                with lock:
                    routed[self._episode_index] = replica_id
                if self._episode_index == 1:
                    assert two_started.wait(timeout=5)
                elif self._episode_index == 2:
                    two_started.set()
                yield from super().run(request, tool_gateway)

        return RuntimeReplica(
            replica_id=replica_id,
            runtime_factory=lambda scheduled, instance: RoutedRuntime(scheduled.episode_index),
            max_active_tasks=1,
        )

    pool = RuntimeReplicaPool([replica(f"replica-{index}") for index in range(3)])
    result = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "idle-replica",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: MockAgentRuntime(
                MockRuntimeConfig(final_text="unused")
            ),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            runtime_replica_pool=pool,
            wall_time=lambda: WALL_TIME,
        ),
        resolved=resolved,
        suite=suite,
    ).run()

    assert two_started.is_set()
    assert routed[2] != routed[1]
    assert [episode.status for episode in result.runs[0].episode_results] == [
        EpisodeStatus.COMPLETE
    ] * 4
    assert pool.active_runs == {}


def test_rolling_resume_after_non_prefix_prepare_does_not_double_commit(
    tmp_path: Path,
) -> None:
    suite, resolved = _profile_c_suite(2, "rolling-non-prefix-resume-test")
    root = tmp_path / "rolling-resume"
    episode1_prepared = threading.Event()
    first_runs = [0]
    resume_runs = [0]

    class FirstRunner(ExperimentRunner):
        def _prepare_batched_episode(self, *args: Any, **kwargs: Any) -> Any:
            pending = super()._prepare_batched_episode(*args, **kwargs)
            scheduled = args[1]
            if scheduled.episode_index == 1:
                episode1_prepared.set()
            return pending

    class AbortingRuntime(MockAgentRuntime):
        def __init__(self, episode_index: int, counter: list[int], *, abort: bool) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._episode_index = episode_index
            self._counter = counter
            self._abort = abort

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            self._counter[0] += 1
            if self._abort and self._episode_index == 0:
                assert episode1_prepared.wait(timeout=5)
                raise _AbortRolling()
            yield from super().run(request, tool_gateway)

    first = FirstRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: AbortingRuntime(
                scheduled.episode_index, first_runs, abort=True
            ),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            wall_time=lambda: WALL_TIME,
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    )
    with pytest.raises(_AbortRolling):
        first.run()
    assert first_runs == [2]

    run_id = first.schedule[0].run_id
    store = SQLiteEventStore(root / "runs" / run_id / "events.sqlite")
    try:
        episodes = sorted(
            store.read_projection_snapshot().episodes.values(),
            key=lambda item: item.spec.episode_index,
        )
        assert [episode.status for episode in episodes] == [
            EpisodeStatus.OPEN,
            EpisodeStatus.COMPLETE,
        ]
        prepared_ids = {
            envelope.event.episode_id
            for envelope in store.iter_events()
            if envelope.event_type is EventType.EPISODE_LEARNING_PREPARED
        }
        committed_ids = {
            envelope.event.episode_id
            for envelope in store.iter_events()
            if envelope.event_type is EventType.MEMORIES_COMMITTED
        }
        assert prepared_ids == {str(episodes[1].episode_id)}
        assert committed_ids == {str(episodes[1].episode_id)}
        assert len(store.list_memory_entries(run_id)) == 1
    finally:
        store.close()

    resumed = ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: AbortingRuntime(
                scheduled.episode_index, resume_runs, abort=False
            ),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            wall_time=lambda: WALL_TIME,
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    ).run()
    assert resume_runs == [1]
    assert [episode.status for episode in resumed.runs[0].episode_results] == [
        EpisodeStatus.COMPLETE,
        EpisodeStatus.COMPLETE,
    ]
    resumed_store = SQLiteEventStore(resumed.runs[0].store_path)
    try:
        assert len(resumed_store.list_memory_entries(resumed.runs[0].run_id)) == 2
        complete_seq = resumed_store.latest_seq()
    finally:
        resumed_store.close()

    assert (
        resumed
        == ExperimentRunner(
            ExperimentDeps(
                root=root,
                embedder_factory=lambda run: HashEmbedder(dimension=16),
                profile_factory=abc_profile_factory,
                runtime_factory=lambda scheduled, instance: AbortingRuntime(
                    scheduled.episode_index, resume_runs, abort=False
                ),
                concurrency=RunConcurrencyConfig(
                    max_active_runs=1,
                    episode_batch_size=2,
                    episode_scheduling="rolling",
                ),
                wall_time=lambda: WALL_TIME,
                checkpoint_policy="epoch",
            ),
            resolved=resolved,
            suite=suite,
        ).run()
    )
    assert resume_runs == [1]
    resumed_store = SQLiteEventStore(resumed.runs[0].store_path)
    try:
        assert resumed_store.latest_seq() == complete_seq
    finally:
        resumed_store.close()


def test_rolling_resume_replays_hooks_for_already_terminal_episodes(
    tmp_path: Path,
) -> None:
    suite, resolved = _profile_c_suite(2, "rolling-resume-hooks-test")
    episode1_prepared = threading.Event()
    hooks: list[int] = []

    class FirstRunner(ExperimentRunner):
        def _prepare_batched_episode(self, *args: Any, **kwargs: Any) -> Any:
            pending = super()._prepare_batched_episode(*args, **kwargs)
            scheduled = args[1]
            if scheduled.episode_index == 1:
                episode1_prepared.set()
            return pending

    class AbortingRuntime(MockAgentRuntime):
        def __init__(self, episode_index: int, *, abort: bool) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._episode_index = episode_index
            self._abort = abort

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            if self._abort and self._episode_index == 0:
                assert episode1_prepared.wait(timeout=5)
                raise _AbortRolling()
            yield from super().run(request, tool_gateway)

    first = FirstRunner(
        ExperimentDeps(
            root=tmp_path / "rolling-resume-hooks",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: AbortingRuntime(
                scheduled.episode_index, abort=True
            ),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            wall_time=lambda: WALL_TIME,
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    )
    with pytest.raises(_AbortRolling):
        first.run()

    ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "rolling-resume-hooks",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: AbortingRuntime(
                scheduled.episode_index, abort=False
            ),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=2,
                episode_scheduling="rolling",
            ),
            wall_time=lambda: WALL_TIME,
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    ).run(after_episode=lambda scheduled, _result: hooks.append(scheduled.episode_index))

    assert 1 in hooks
    assert 0 in hooks


def test_rolling_prepare_failure_drains_active_slots_and_stops_admission(
    tmp_path: Path,
) -> None:
    suite, resolved = _profile_c_suite(4, "rolling-failure-drain-test")
    started: list[int] = []
    slot_one_failed = threading.Event()
    lock = threading.Lock()

    class DrainRuntime(MockAgentRuntime):
        def __init__(self, episode_index: int) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._episode_index = episode_index

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            if self._episode_index == 0:
                assert slot_one_failed.wait(timeout=5)
            yield from super().run(request, tool_gateway)

    def runtime_factory(scheduled: Any, instance: Any) -> MockAgentRuntime:
        del instance
        with lock:
            started.append(scheduled.episode_index)
        if scheduled.episode_index == 1:
            slot_one_failed.set()
            raise RuntimeError("slot-1 prepare failed")
        return DrainRuntime(scheduled.episode_index)

    with pytest.raises(RuntimeError, match="slot-1 prepare failed"):
        ExperimentRunner(
            ExperimentDeps(
                root=tmp_path / "rolling-drain",
                embedder_factory=lambda run: HashEmbedder(dimension=16),
                profile_factory=abc_profile_factory,
                runtime_factory=runtime_factory,
                concurrency=RunConcurrencyConfig(
                    max_active_runs=1,
                    episode_batch_size=2,
                    episode_scheduling="rolling",
                ),
                wall_time=lambda: WALL_TIME,
            ),
            resolved=resolved,
            suite=suite,
        ).run()

    assert 0 in started and 1 in started
    assert 2 not in started and 3 not in started
    run_dirs = list((tmp_path / "rolling-drain" / "runs").glob("*/events.sqlite"))
    assert len(run_dirs) == 1
    store = SQLiteEventStore(run_dirs[0])
    try:
        episodes = sorted(
            store.read_projection_snapshot().episodes.values(),
            key=lambda item: item.spec.episode_index,
        )
        assert episodes[0].status is EpisodeStatus.COMPLETE
        assert all(episode.status is not EpisodeStatus.COMPLETE for episode in episodes[1:])
        assert len(store.list_memory_entries(str(episodes[0].spec.run_id))) == 1
    finally:
        store.close()


def test_shared_bank_batch_never_straddles_an_epoch_boundary(tmp_path: Path) -> None:
    suite = SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id=f"inst-{index}",
                    query_text="compute shared",
                    expected_answer="alpha",
                )
                for index in range(3)
            ]
        )
    )
    snapshot = suite.snapshot(None)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="shared-bank-epoch-barrier-test",
            seed=17,
            epochs=2,
            replicates=1,
            instance_ids=["inst-0", "inst-1", "inst-2"],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {"profile_id": PROFILE_C_ID},
            },
            arms=[ArmSpec(arm_id="C")],
        )
    )
    active_epochs: Counter[int] = Counter()
    mixed_epoch_batches: list[tuple[int, ...]] = []
    lock = threading.Lock()

    class RecordingRuntime(MockAgentRuntime):
        def __init__(self, epoch_index: int) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._epoch_index = epoch_index

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            with lock:
                active_epochs[self._epoch_index] += 1
                if len(active_epochs) > 1:
                    mixed_epoch_batches.append(tuple(sorted(active_epochs)))
            try:
                time.sleep(0.02)
                yield from super().run(request, tool_gateway)
            finally:
                with lock:
                    active_epochs[self._epoch_index] -= 1
                    if active_epochs[self._epoch_index] == 0:
                        del active_epochs[self._epoch_index]

    ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "epoch-barrier",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: RecordingRuntime(scheduled.epoch_index),
            concurrency=RunConcurrencyConfig(max_active_runs=1, episode_batch_size=2),
            wall_time=lambda: WALL_TIME,
        ),
        resolved=resolved,
        suite=suite,
    ).run()

    assert mixed_epoch_batches == []


def test_shared_bank_batch8_balances_episode_slots_over_four_replicas(
    tmp_path: Path,
) -> None:
    suite = SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id=f"inst-{index}",
                    query_text=f"compute {index}",
                    expected_answer="alpha",
                )
                for index in range(8)
            ]
        )
    )
    snapshot = suite.snapshot(None)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="shared-bank-batch8-routing-test",
            seed=17,
            epochs=1,
            replicates=1,
            instance_ids=[f"inst-{index}" for index in range(8)],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {"profile_id": PROFILE_A_ID},
            },
            arms=[ArmSpec(arm_id="A")],
        )
    )
    barrier = threading.Barrier(8)
    routed: dict[int, str] = {}
    lock = threading.Lock()

    def replica(replica_id: str) -> RuntimeReplica:
        class RoutedRuntime(MockAgentRuntime):
            def __init__(self, episode_index: int) -> None:
                super().__init__(MockRuntimeConfig(final_text="alpha"))
                self._episode_index = episode_index

            def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
                with lock:
                    routed[self._episode_index] = replica_id
                barrier.wait(timeout=5)
                yield from super().run(request, tool_gateway)

        return RuntimeReplica(
            replica_id=replica_id,
            runtime_factory=lambda scheduled, instance: RoutedRuntime(scheduled.episode_index),
            max_active_tasks=2,
        )

    pool = RuntimeReplicaPool(
        [replica("replica-a"), replica("replica-b"), replica("replica-c"), replica("replica-d")]
    )
    result = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "batch8",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: MockAgentRuntime(
                MockRuntimeConfig(final_text="unused")
            ),
            concurrency=RunConcurrencyConfig(
                max_active_runs=1,
                episode_batch_size=8,
            ),
            runtime_replica_pool=pool,
            wall_time=lambda: WALL_TIME,
        ),
        resolved=resolved,
        suite=suite,
    ).run()

    assert len(result.runs) == 1
    assert routed == {
        0: "replica-a",
        1: "replica-b",
        2: "replica-c",
        3: "replica-d",
        4: "replica-a",
        5: "replica-b",
        6: "replica-c",
        7: "replica-d",
    }
    assert pool.active_runs == {}


def test_shared_bank_batch_resume_uses_prepared_boundary_without_reretrieval(
    tmp_path: Path,
) -> None:
    suite = SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="inst-a",
                    query_text="compute shared",
                    expected_answer="alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="inst-b",
                    query_text="compute shared",
                    expected_answer="alpha",
                ),
            ]
        )
    )
    snapshot = suite.snapshot(None)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="shared-bank-batch-resume-test",
            seed=17,
            epochs=1,
            replicates=1,
            instance_ids=["inst-a", "inst-b"],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {"profile_id": PROFILE_C_ID},
            },
            arms=[ArmSpec(arm_id="C")],
        )
    )
    root = tmp_path / "resume"

    class CountingRuntime(MockAgentRuntime):
        def __init__(self, counter: list[int]) -> None:
            super().__init__(MockRuntimeConfig(final_text="alpha"))
            self._counter = counter

        def run(self, request: Any, tool_gateway: Any) -> Iterator[RuntimeEvent]:
            self._counter[0] += 1
            yield from super().run(request, tool_gateway)

    first_counter = [0]
    interrupted = False

    def interrupt_after_first_commit(scheduled: Any, result: Any) -> None:
        del scheduled, result
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise _Interrupted

    first = ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: CountingRuntime(first_counter),
            concurrency=RunConcurrencyConfig(max_active_runs=1, episode_batch_size=2),
            wall_time=lambda: WALL_TIME,
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    )
    with pytest.raises(_Interrupted):
        first.run(after_episode=interrupt_after_first_commit)
    assert first_counter == [2]

    run_id = first.schedule[0].run_id
    store = SQLiteEventStore(root / "runs" / run_id / "events.sqlite")
    try:
        episodes = sorted(
            store.read_projection_snapshot().episodes.values(),
            key=lambda item: item.spec.episode_index,
        )
        assert [episode.status for episode in episodes] == [
            EpisodeStatus.COMPLETE,
            EpisodeStatus.OPEN,
        ]
        prepared_ids = {
            envelope.event.episode_id
            for envelope in store.iter_events()
            if envelope.event_type is EventType.EPISODE_LEARNING_PREPARED
        }
        assert prepared_ids == {str(episode.episode_id) for episode in episodes}
        assert store.read_projection_snapshot().checkpoints == {}
    finally:
        store.close()

    resume_counter = [0]
    resumed = ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: CountingRuntime(resume_counter),
            concurrency=RunConcurrencyConfig(max_active_runs=1, episode_batch_size=2),
            wall_time=lambda: WALL_TIME,
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    ).run()
    assert resume_counter == [0]
    assert [episode.status for episode in resumed.runs[0].episode_results] == [
        EpisodeStatus.COMPLETE,
        EpisodeStatus.COMPLETE,
    ]
    resumed_store = SQLiteEventStore(resumed.runs[0].store_path)
    try:
        assert len(resumed_store.list_memory_entries(resumed.runs[0].run_id)) == 2
        assert len(resumed_store.read_projection_snapshot().checkpoints) == 1
        complete_seq = resumed_store.latest_seq()
    finally:
        resumed_store.close()

    assert (
        resumed
        == ExperimentRunner(
            ExperimentDeps(
                root=root,
                embedder_factory=lambda run: HashEmbedder(dimension=16),
                profile_factory=abc_profile_factory,
                runtime_factory=lambda scheduled, instance: CountingRuntime(resume_counter),
                concurrency=RunConcurrencyConfig(max_active_runs=1, episode_batch_size=2),
                wall_time=lambda: WALL_TIME,
                checkpoint_policy="epoch",
            ),
            resolved=resolved,
            suite=suite,
        ).run()
    )
    assert resume_counter == [0]
    resumed_store = SQLiteEventStore(resumed.runs[0].store_path)
    try:
        assert resumed_store.latest_seq() == complete_seq
    finally:
        resumed_store.close()


def test_runner_routes_one_run_stickily_and_balances_runs_across_replicas(
    tmp_path: Path,
) -> None:
    suite = _suite()
    routed: dict[str, set[str]] = defaultdict(set)
    lock = threading.Lock()

    def replica(replica_id: str) -> RuntimeReplica:
        def runtime_factory(scheduled, instance):  # type: ignore[no-untyped-def]
            del instance
            with lock:
                routed[scheduled.run_id].add(replica_id)
            return MockAgentRuntime(MockRuntimeConfig(final_text="alpha"))

        return RuntimeReplica(
            replica_id=replica_id,
            runtime_factory=runtime_factory,
            max_active_tasks=1,
        )

    pool = RuntimeReplicaPool([replica("replica-a"), replica("replica-b")])
    result = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "replicas",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: MockAgentRuntime(
                MockRuntimeConfig(final_text="unused")
            ),
            concurrency=RunConcurrencyConfig(max_active_runs=2),
            runtime_replica_pool=pool,
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved(suite, replicates=4),
        suite=suite,
    ).run()

    assert all(len(replica_ids) == 1 for replica_ids in routed.values())
    assert Counter(run.runtime_replica_id for run in result.runs) == Counter(
        {"replica-a": 2, "replica-b": 2}
    )
    assert pool.active_runs == {}


def test_concurrent_hook_failure_stops_new_run_admission_and_resume_completes(
    tmp_path: Path,
) -> None:
    suite = _suite()
    root = tmp_path / "resume"
    tracker = _ConcurrencyTracker(expected_first_wave=2)
    started_runs: set[str] = set()
    started_lock = threading.Lock()

    def tracked_factory(scheduled, instance):  # type: ignore[no-untyped-def]
        del instance
        with started_lock:
            started_runs.add(scheduled.run_id)
        return _TrackedRuntime(
            run_id=scheduled.run_id,
            episode_index=scheduled.episode_index,
            tracker=tracker,
        )

    interrupted = False

    def interrupt_once(scheduled, result):  # type: ignore[no-untyped-def]
        del scheduled, result
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise _Interrupted

    first = ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=tracked_factory,
            concurrency=RunConcurrencyConfig(max_active_runs=2),
            runtime_replica_pool=RuntimeReplicaPool(
                [
                    RuntimeReplica(replica_id="resume-a", runtime_factory=tracked_factory),
                    RuntimeReplica(replica_id="resume-b", runtime_factory=tracked_factory),
                ]
            ),
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved(suite, replicates=4),
        suite=suite,
    )
    with pytest.raises(_Interrupted):
        first.run(after_episode=interrupt_once)
    assert len(started_runs) == 2

    def normal_factory(scheduled, instance):  # type: ignore[no-untyped-def]
        del scheduled, instance
        return MockAgentRuntime(MockRuntimeConfig(final_text="alpha"))

    resumed = ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=normal_factory,
            concurrency=RunConcurrencyConfig(max_active_runs=2),
            runtime_replica_pool=RuntimeReplicaPool(
                [
                    RuntimeReplica(replica_id="resume-a", runtime_factory=normal_factory),
                    RuntimeReplica(replica_id="resume-b", runtime_factory=normal_factory),
                ]
            ),
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved(suite, replicates=4),
        suite=suite,
    ).run()
    assert len(resumed.runs) == 4
    assert all(len(run.episode_results) == 2 for run in resumed.runs)
    assert [run.runtime_replica_id for run in resumed.runs] == [
        "resume-a",
        "resume-b",
        "resume-a",
        "resume-b",
    ]

    wrong_pool = RuntimeReplicaPool(
        [
            RuntimeReplica(replica_id="resume-b", runtime_factory=normal_factory),
            RuntimeReplica(replica_id="resume-a", runtime_factory=normal_factory),
        ]
    )
    wrong_resume = ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=normal_factory,
            concurrency=RunConcurrencyConfig(max_active_runs=2),
            runtime_replica_pool=wrong_pool,
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved(suite, replicates=4),
        suite=suite,
    )
    with pytest.raises(ExperimentError, match="runtime replica changed on resume"):
        wrong_resume.run()
    assert wrong_pool.active_runs == {}
