"""Canonical event store: ordering, idempotency, atomicity, projections."""

from __future__ import annotations

import threading
from datetime import timedelta

import pytest

from conftest import (
    WALL_TIME,
    fake_hash,
    make_decision_point,
    make_embedding_payload,
    make_episode,
    make_memory_entry,
    make_retrieval_key,
    make_run,
    make_status,
    make_utility,
)
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import (
    Event,
    EventId,
    EventType,
    OperationId,
)
from memrl.domain.memory import MemoryRelation, MemoryStatus
from memrl.storage.errors import DuplicateOperationError, StoreError
from memrl.storage.replay import replay_store
from memrl.storage.sqlite_store import SQLiteEventStore


def _audit_event(op: str, run_id: str = "run-1", episode_id: str | None = "ep-1") -> Event:
    return Event(
        event_id=EventId(f"evt-{op}"),
        operation_id=OperationId(op),
        event_type=EventType.AGENT_MESSAGE,
        run_id=run_id,
        episode_id=episode_id,
        wall_time=WALL_TIME,
        payload={"note": op},
    )


def _start_run_and_episode(store: SQLiteEventStore) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:ep", wall_time=WALL_TIME)


def test_seq_is_monotonic_and_contiguous(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with store.transaction("t2") as txn:
        txn.append_event(_audit_event("op:a"))
        txn.append_event(_audit_event("op:b"))
    seqs = [e.seq for e in store.iter_events()]
    assert seqs == [1, 2, 3, 4]


def test_shared_writer_lock_serializes_connections(tmp_path) -> None:  # type: ignore[no-untyped-def]
    shared_writer_lock = threading.RLock()
    path = tmp_path / "shared.sqlite"
    first = SQLiteEventStore(path, writer_lock=shared_writer_lock)
    _start_run_and_episode(first)
    started = threading.Event()
    finished = threading.Event()
    failures: list[BaseException] = []

    def append_from_second_connection() -> None:
        started.set()
        second: SQLiteEventStore | None = None
        try:
            second = SQLiteEventStore(path, writer_lock=shared_writer_lock)
            second.append(_audit_event("op:second-writer"))
        except BaseException as exc:  # pragma: no cover - asserted below
            failures.append(exc)
        finally:
            if second is not None:
                second.close()
            finished.set()

    shared_writer_lock.acquire()
    worker = threading.Thread(target=append_from_second_connection)
    try:
        worker.start()
        assert started.wait(timeout=1)
        assert not finished.wait(timeout=0.1)
    finally:
        shared_writer_lock.release()
    worker.join(timeout=2)
    try:
        assert not worker.is_alive()
        assert failures == []
        assert first.has_operation(OperationId("op:second-writer"))
    finally:
        first.close()


def test_run_and_episode_projections(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    snapshot = store.read_projection_snapshot()
    assert snapshot.runs["run-1"].arm_id == "A"
    episode = snapshot.episodes["ep-1"]
    assert episode.status is EpisodeStatus.OPEN
    assert episode.opened_seq == 2  # second event in the stream

    with store.transaction("close") as txn:
        txn.complete_episode(
            "ep-1",
            EpisodeStatus.COMPLETE,
            run_id="run-1",
            operation_id="op:complete",
            wall_time=WALL_TIME,
        )
    closed = store.read_projection_snapshot().episodes["ep-1"]
    assert closed.status is EpisodeStatus.COMPLETE
    assert closed.closed_seq == 3


def test_closing_unknown_episode_fails(store: SQLiteEventStore) -> None:
    with store.transaction("t") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        with pytest.raises(StoreError, match="unknown episode"):
            txn.complete_episode(
                "nope",
                EpisodeStatus.COMPLETE,
                run_id="run-1",
                operation_id="op:x",
                wall_time=WALL_TIME,
            )


def test_duplicate_operation_id_is_idempotent(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    first = store.append(_audit_event("op:dup"))
    second = store.append(_audit_event("op:dup"))
    assert first.seq == second.seq
    assert store.latest_seq() == 3
    assert store.has_operation(OperationId("op:dup"))
    assert not store.has_operation(OperationId("op:other"))


def test_conflicting_operation_id_raises(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    store.append(_audit_event("op:conflict"))
    different = Event(
        event_id=EventId("evt-other"),
        operation_id=OperationId("op:conflict"),
        event_type=EventType.AGENT_MESSAGE,
        run_id="run-1",
        episode_id="ep-1",
        wall_time=WALL_TIME,
        payload={"note": "different"},
    )
    with pytest.raises(DuplicateOperationError):
        store.append(different)


def test_idempotent_memory_commit_resume(store: SQLiteEventStore) -> None:
    """Crash-resume replay of the same commit must not double-apply."""
    _start_run_and_episode(store)
    embedding = make_embedding_payload()
    kwargs = {
        "run_id": "run-1",
        "episode_id": "ep-1",
        "operation_id": "op:mem-commit",
        "wall_time": WALL_TIME,
        "entries": [make_memory_entry()],
        "retrieval_keys": [make_retrieval_key(embedding_ref=embedding.ref.embedding_ref)],
        "embeddings": [embedding],
    }
    with store.transaction("c1") as txn:
        env1 = txn.commit_memories(**kwargs)  # type: ignore[arg-type]
    # Simulate resume: same operation replayed verbatim.
    with store.transaction("c2") as txn:
        env2 = txn.commit_memories(**kwargs)  # type: ignore[arg-type]
    assert env1.seq == env2.seq
    assert store.latest_seq() == 3
    assert len(store.list_memory_entries()) == 1
    assert len(store.list_undrained_outbox()) == 1


def test_idempotent_resume_ignores_new_attempt_wall_time(store: SQLiteEventStore) -> None:
    """A resumed operation keeps its original audit time but does not require callers to know it."""
    _start_run_and_episode(store)
    with store.transaction("first") as txn:
        first = txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem-resume",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],
        )
    with store.transaction("resume") as txn:
        resumed = txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem-resume",
            wall_time=WALL_TIME + timedelta(hours=1),
            entries=[make_memory_entry()],
        )
    assert resumed == first
    assert store.latest_seq() == 3


def test_recommitted_key_and_embedding_replay_match_live_store(
    store: SQLiteEventStore,
) -> None:
    """Store-stamped created_seq must not turn content-addressed dedupe into replay drift."""
    _start_run_and_episode(store)
    embedding = make_embedding_payload(vector=[1.0, 2.0, 3.0])
    key = make_retrieval_key(embedding_ref=embedding.ref.embedding_ref)
    for operation_id in ("op:index-first", "op:index-repeat"):
        with store.transaction(operation_id) as txn:
            txn.commit_memories(
                run_id="run-1",
                episode_id="ep-1",
                operation_id=operation_id,
                wall_time=WALL_TIME,
                entries=[make_memory_entry()],
                retrieval_keys=[key],
                embeddings=[embedding],
            )
    assert replay_store(store) == store.read_projection_snapshot()
    assert len(store.list_undrained_outbox()) == 1


def test_embedding_vector_hash_and_dimension_are_verified(
    store: SQLiteEventStore,
) -> None:
    _start_run_and_episode(store)
    valid = make_embedding_payload(vector=[1.0, 2.0, 3.0])
    bad_hash = valid.model_copy(
        update={"ref": valid.ref.model_copy(update={"vector_hash": fake_hash("wrong")})}
    )
    with (
        pytest.raises(StoreError, match="vector hash mismatch"),
        store.transaction("bad-hash") as txn,
    ):
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:bad-hash",
            wall_time=WALL_TIME,
            embeddings=[bad_hash],
        )

    bad_dimension = valid.model_copy(update={"ref": valid.ref.model_copy(update={"dimension": 4})})
    with (
        pytest.raises(StoreError, match="dimension mismatch"),
        store.transaction("bad-dimension") as txn,
    ):
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:bad-dimension",
            wall_time=WALL_TIME,
            embeddings=[bad_dimension],
        )


def test_conflicting_memory_commit_operation_raises(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with store.transaction("c1") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem",
            wall_time=WALL_TIME,
            entries=[make_memory_entry(content="v1")],
        )
    with store.transaction("c2") as txn, pytest.raises(DuplicateOperationError):
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem",
            wall_time=WALL_TIME,
            entries=[make_memory_entry(content="v2-different")],
        )


def test_transactional_memory_and_utility_commit(store: SQLiteEventStore) -> None:
    """Memory entries and utility updates commit atomically in one txn."""
    _start_run_and_episode(store)
    with store.transaction("commit") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],
        )
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:util",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.5, visits=1)],
        )
    entry = store.get_memory_entry("mem-1")
    assert entry is not None
    assert entry.created_seq == 3
    estimate = store.get_utility("mem-1", "monte_carlo", "v1")
    assert estimate is not None
    assert estimate.value == 0.5
    assert estimate.visits == 1
    assert estimate.updated_seq == 4


def test_utility_upsert_and_seq_regression_guard(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with store.transaction("u1") as txn:
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:u1",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.5, visits=1)],
        )
    with store.transaction("u2") as txn:
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:u2",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.75, visits=2)],
        )
    estimate = store.get_utility("mem-1", "monte_carlo", "v1")
    assert estimate is not None
    assert estimate.value == 0.75
    assert estimate.visits == 2
    # Idempotent replay of the OLD operation must not roll the value back.
    with store.transaction("u3") as txn:
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:u1",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.5, visits=1)],
        )
    estimate = store.get_utility("mem-1", "monte_carlo", "v1")
    assert estimate is not None
    assert estimate.value == 0.75


def test_rollback_discards_entire_transaction(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with pytest.raises(RuntimeError), store.transaction("boom") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],
        )
        txn.append_event(_audit_event("op:partial"))
        raise RuntimeError("simulated crash")
    assert store.get_memory_entry("mem-1") is None
    assert store.latest_seq() == 2  # only the setup txn committed
    assert not store.has_operation(OperationId("op:mem"))


def test_content_hash_conflict_is_fail_closed(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with store.transaction("c1") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:m1",
            wall_time=WALL_TIME,
            entries=[make_memory_entry(memory_id="mem-1", content="same")],
        )
    with store.transaction("c2") as txn, pytest.raises(StoreError, match="content hash"):
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:m2",
            wall_time=WALL_TIME,
            entries=[make_memory_entry(memory_id="mem-2", content="same")],
        )


def test_same_content_dedupes_by_memory_id(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    for op in ("op:m1", "op:m2"):
        with store.transaction(op) as txn:
            txn.commit_memories(
                run_id="run-1",
                episode_id="ep-1",
                operation_id=op,
                wall_time=WALL_TIME,
                entries=[make_memory_entry(memory_id="mem-1", content="same")],
            )
    assert len(store.list_memory_entries()) == 1


def test_status_changes_and_lineage(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with store.transaction("c1") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:m1",
            wall_time=WALL_TIME,
            entries=[make_memory_entry("mem-1", "v1"), make_memory_entry("mem-2", "v2")],
        )
    with store.transaction("c2") as txn:
        env = txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:m3",
            wall_time=WALL_TIME,
            relations=[
                MemoryRelation(
                    source_id="mem-2",  # type: ignore[arg-type]
                    relation="supersedes",
                    target_id="mem-1",  # type: ignore[arg-type]
                    created_seq=0,
                )
            ],
            status_changes=[make_status("mem-1", MemoryStatus.SUPERSEDED)],
        )
    status = store.get_memory_status("mem-1")
    assert status is not None
    assert status.status is MemoryStatus.SUPERSEDED
    assert status.event_id == env.event_id
    assert status.updated_seq == env.seq
    assert store.list_active_memory_ids("run-1") == ["mem-2"]
    snapshot = store.read_projection_snapshot()
    assert len(snapshot.relations) == 1
    assert snapshot.relations[0].relation == "supersedes"


def test_embedding_roundtrip_and_outbox(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    embedding = make_embedding_payload(vector=[1.0, 2.0, 3.0])
    with store.transaction("c1") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:emb",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],
            retrieval_keys=[make_retrieval_key(embedding_ref=embedding.ref.embedding_ref)],
            embeddings=[embedding],
        )
    got = store.get_embedding(embedding.ref.embedding_ref)
    assert got is not None
    ref, vector = got
    assert vector == pytest.approx([1.0, 2.0, 3.0], abs=1e-6)
    assert ref.dimension == 3
    outbox = store.list_undrained_outbox()
    assert len(outbox) == 1
    assert outbox[0].retrieval_key_id == "key-1"
    assert outbox[0].embedding_ref == embedding.ref.embedding_ref
    store.mark_outbox_drained([outbox[0].outbox_id], drained_seq=store.latest_seq())
    assert store.list_undrained_outbox() == []


def test_decision_point_and_retrieval_records(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    with store.transaction("dp") as txn:
        txn.open_decision_point(
            make_decision_point(),
            run_id="run-1",
            operation_id="op:dp",
            wall_time=WALL_TIME,
        )
        txn.record_retrieval_decision(
            EventType.CANDIDATES_RECALLED,
            "dp-1",
            {"candidates": ["mem-1"]},
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:recall",
            wall_time=WALL_TIME,
        )
        txn.record_retrieval_decision(
            EventType.MEMORIES_SELECTED,
            "dp-1",
            {"selected": ["mem-1"]},
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:select",
            wall_time=WALL_TIME,
        )
    snapshot = store.read_projection_snapshot()
    dp = snapshot.decision_points["dp-1"]
    assert dp.opened_seq == 3
    kinds = sorted(v[0] for v in snapshot.retrieval_decisions.values())
    assert kinds == ["candidates_recalled", "memories_selected"]


def test_register_artifact_idempotent(store: SQLiteEventStore) -> None:
    from memrl.domain.events import ArtifactRef

    ref = ArtifactRef(
        sha256=fake_hash("art-1"),
        size=3,
        mime="text/plain",
        compression="none",
        producer="test",
        artifact_schema="raw/v1",
    )
    with store.transaction("a1") as txn:
        txn.register_artifact(ref)
    with store.transaction("a2") as txn:
        txn.register_artifact(ref)  # no-op
    assert store.get_artifact_ref(ref.sha256) == ref


def test_register_artifact_reuses_content_across_logical_purposes(
    store: SQLiteEventStore,
) -> None:
    from memrl.domain.events import ArtifactRef

    first = ArtifactRef(
        sha256=fake_hash("shared-empty"),
        size=0,
        mime="text/plain",
        compression="none",
        producer="engine.runner",
        artifact_schema="memory_context/v1",
    )
    reused = first.model_copy(
        update={
            "producer": "engine.tool_gateway",
            "artifact_schema": "tool_raw_output/v1",
        }
    )
    empty_json = first.model_copy(
        update={
            "mime": "application/json",
            "producer": "engine.runner",
            "artifact_schema": "provider_raw_response/v1",
        }
    )
    with store.transaction("first-purpose") as txn:
        txn.register_artifact(first)
    with store.transaction("second-purpose") as txn:
        txn.register_artifact(reused)
    with store.transaction("empty-json-response") as txn:
        txn.register_artifact(empty_json)

    # The first physical-row annotation remains stable; logical purpose and
    # mime labels are supplied by each referencing Event.
    assert store.get_artifact_ref(first.sha256) == first


def test_register_artifact_rejects_conflicting_physical_metadata(
    store: SQLiteEventStore,
) -> None:
    from memrl.domain.events import ArtifactRef

    first = ArtifactRef(
        sha256=fake_hash("physical-conflict"),
        size=3,
        mime="text/plain",
        compression="none",
        producer="one",
        artifact_schema="one/v1",
    )
    with store.transaction("physical-first") as txn:
        txn.register_artifact(first)
    with (
        pytest.raises(StoreError, match="conflicting artifact metadata"),
        store.transaction("physical-conflict") as txn,
    ):
        txn.register_artifact(first.model_copy(update={"size": 4}))


def test_register_artifact_rejects_conflicting_compression(
    store: SQLiteEventStore,
) -> None:
    from memrl.domain.events import ArtifactRef

    first = ArtifactRef(
        sha256=fake_hash("compression-conflict"),
        size=0,
        mime="text/plain",
        compression="none",
        producer="one",
        artifact_schema="one/v1",
    )
    with store.transaction("compression-first") as txn:
        txn.register_artifact(first)
    with (
        pytest.raises(StoreError, match="conflicting artifact metadata"),
        store.transaction("compression-conflict") as txn,
    ):
        txn.register_artifact(first.model_copy(update={"compression": "gzip"}))


def test_nested_transactions_rejected(store: SQLiteEventStore) -> None:
    with store.transaction("outer"), pytest.raises(StoreError, match="nested"):
        store.transaction("inner")


def test_iter_events_after_seq(store: SQLiteEventStore) -> None:
    _start_run_and_episode(store)
    store.append(_audit_event("op:a"))
    later = list(store.iter_events(after_seq=2))
    assert [e.seq for e in later] == [3]
