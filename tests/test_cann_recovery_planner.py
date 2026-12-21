"""Deterministic detection of recoverable CANN Episode failures."""

from __future__ import annotations

from conftest import WALL_TIME, make_episode, make_memory_entry, make_run
from memrl.domain.episode import Episode, EpisodeId, EpisodeStatus
from memrl.domain.events import Event, EventId, EventType, OperationId
from memrl.domain.task import InstanceId
from memrl.experiment.recovery import RecoveryPlanningError, plan_store_recovery
from memrl.storage.sqlite_store import SQLiteEventStore

SNAPSHOT_HASH = "a" * 64
TARGET_HASH = "b" * 64


def _event(
    event_type: EventType,
    operation_id: str,
    *,
    episode_id: str | None = None,
    payload: dict[str, object] | None = None,
) -> Event:
    return Event(
        event_id=EventId(f"event-{operation_id}"),
        operation_id=OperationId(operation_id),
        event_type=event_type,
        run_id="run-1",
        episode_id=episode_id,
        wall_time=WALL_TIME,
        payload=dict(payload or {}),
    )


def _episode(episode_id: str, instance_id: str, index: int) -> Episode:
    original = make_episode()
    return original.model_copy(
        update={
            "episode_id": EpisodeId(episode_id),
            "spec": original.spec.model_copy(
                update={
                    "instance_id": InstanceId(instance_id),
                    "episode_index": index,
                    "epoch_index": 0,
                }
            ),
        }
    )


def _setup(store: SQLiteEventStore) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="run:start", wall_time=WALL_TIME)
        txn.append_event(
            _event(
                EventType.SNAPSHOT_BOUND,
                "run:snapshot",
                payload={"snapshot_hash": SNAPSHOT_HASH},
            )
        )
        for index, (episode_id, instance_id, status) in enumerate(
            (
                ("infra-ep", "l2__arg_max", EpisodeStatus.INFRA_ERROR),
                ("budget-ep", "l2__cross_entropy_loss", EpisodeStatus.BUDGET_EXHAUSTED),
                ("task-ep", "l2__softmax", EpisodeStatus.EFFECTIVE_FAILURE),
            )
        ):
            txn.open_episode(
                _episode(episode_id, instance_id, index),
                operation_id=f"{episode_id}:open",
                wall_time=WALL_TIME,
            )
            if episode_id == "infra-ep":
                txn.append_event(
                    _event(
                        EventType.AGENT_FINISHED,
                        f"{episode_id}:agent",
                        episode_id=episode_id,
                    )
                )
                txn.append_event(
                    _event(
                        EventType.EVALUATION_STARTED,
                        f"{episode_id}:eval",
                        episode_id=episode_id,
                    )
                )
            if episode_id == "budget-ep":
                txn.append_event(
                    _event(
                        EventType.AGENT_REQUEST_RAW,
                        f"{episode_id}:request",
                        episode_id=episode_id,
                    )
                )
            txn.complete_episode(
                episode_id,
                status,
                run_id="run-1",
                operation_id=f"{episode_id}:close",
                wall_time=WALL_TIME,
            )


def test_planner_emits_only_recoverable_statuses_and_is_stable(
    store: SQLiteEventStore,
) -> None:
    _setup(store)
    first = plan_store_recovery(
        store,
        source_experiment_id="formal-exp",
        source_arm_id="C",
        target_snapshot_hash=TARGET_HASH,
        budget_profile_id="cannbot_ops_direct_leaderboard_recovery_v1",
    )
    second = plan_store_recovery(
        store,
        source_experiment_id="formal-exp",
        source_arm_id="C",
        target_snapshot_hash=TARGET_HASH,
        budget_profile_id="cannbot_ops_direct_leaderboard_recovery_v1",
    )
    assert first == second
    assert [(item.instance_id, item.reason_code) for item in first] == [
        ("l2__arg_max", "infrastructure_error"),
        ("l2__cross_entropy_loss", "episode_budget_exhausted"),
    ]
    assert first[0].agent_finished and first[0].evaluation_started
    assert not first[0].evaluation_completed
    assert first[1].provider_request_count == 1
    assert first[1].provider_response_count == 0
    assert all(item.learning_allowed is False for item in first)


def test_planner_rejects_learning_mutation_on_invalid_episode(
    store: SQLiteEventStore,
) -> None:
    _setup(store)
    with store.transaction("corrupt-source") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="infra-ep",
            operation_id="infra-ep:illegal-memory",
            wall_time=WALL_TIME,
            entries=[make_memory_entry(episode_id="infra-ep")],
        )
    try:
        plan_store_recovery(
            store,
            source_experiment_id="formal-exp",
            source_arm_id="C",
            target_snapshot_hash=TARGET_HASH,
            budget_profile_id="cannbot_ops_direct_leaderboard_recovery_v1",
        )
    except RecoveryPlanningError as exc:
        assert "learning mutations" in str(exc)
    else:
        raise AssertionError("planner accepted an invalid learning mutation")
