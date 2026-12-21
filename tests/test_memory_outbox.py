"""Transactional key-level vector-index outbox behavior."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from conftest import (
    WALL_TIME,
    make_embedding_payload,
    make_episode,
    make_memory_entry,
    make_retrieval_key,
    make_run,
    make_status,
)
from memrl.domain.memory import EmbeddingRef, MemoryStatus, RetrievalKey
from memrl.memory.errors import IndexConfigError, MemoryPipelineError
from memrl.memory.outbox import OutboxIndexDrainer
from memrl.storage.sqlite_store import SQLiteEventStore


class RecordingKeyIndex:
    def __init__(self, index_version: str = "exact_v1", fail: bool = False) -> None:
        self._index_version = index_version
        self.fail = fail
        self.upserts: list[str] = []
        self.deletes: list[str] = []

    @property
    def index_version(self) -> str:
        return self._index_version

    def upsert_key(
        self, key: RetrievalKey, embedding: EmbeddingRef, vector: Sequence[float]
    ) -> None:
        if self.fail:
            raise RuntimeError("index unavailable")
        assert key.embedding_ref == embedding.embedding_ref
        assert len(vector) == embedding.dimension
        self.upserts.append(str(key.retrieval_key_id))

    def tombstone_key(self, retrieval_key_id: str) -> None:
        if self.fail:
            raise RuntimeError("index unavailable")
        self.deletes.append(retrieval_key_id)


def _setup(store: SQLiteEventStore) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:episode", wall_time=WALL_TIME)


def _commit_first_key(store: SQLiteEventStore) -> str:
    embedding = make_embedding_payload(vector=[1.0, 0.0, 0.0])
    with store.transaction("memory") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:first-key",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],
            retrieval_keys=[make_retrieval_key(embedding_ref=embedding.ref.embedding_ref)],
            embeddings=[embedding],
        )
    return embedding.ref.embedding_ref


def test_drain_upserts_key_and_marks_job(store: SQLiteEventStore) -> None:
    _setup(store)
    _commit_first_key(store)
    index = RecordingKeyIndex()
    assert OutboxIndexDrainer(store=store, index=index).drain_once() == 1
    assert index.upserts == ["key-1"]
    assert store.list_undrained_outbox() == []


def test_new_key_reusing_existing_embedding_gets_its_own_job(
    store: SQLiteEventStore,
) -> None:
    _setup(store)
    embedding_ref = _commit_first_key(store)
    first_index = RecordingKeyIndex()
    OutboxIndexDrainer(store=store, index=first_index).drain_once()

    second_key = make_retrieval_key(key_id="key-2", memory_id="mem-1", embedding_ref=embedding_ref)
    with store.transaction("second-key") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:second-key",
            wall_time=WALL_TIME,
            retrieval_keys=[second_key],
        )
    pending = store.list_undrained_outbox()
    assert [row.retrieval_key_id for row in pending] == ["key-2"]
    second_index = RecordingKeyIndex()
    OutboxIndexDrainer(store=store, index=second_index).drain_once()
    assert second_index.upserts == ["key-2"]


def test_tombstone_enqueues_delete_for_every_memory_key(store: SQLiteEventStore) -> None:
    _setup(store)
    embedding_ref = _commit_first_key(store)
    second_key = make_retrieval_key(key_id="key-2", memory_id="mem-1", embedding_ref=embedding_ref)
    with store.transaction("second-key") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:second-key",
            wall_time=WALL_TIME,
            retrieval_keys=[second_key],
        )
    OutboxIndexDrainer(store=store, index=RecordingKeyIndex()).drain_once()

    with store.transaction("tombstone") as txn:
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:tombstone",
            wall_time=WALL_TIME,
            status_changes=[make_status("mem-1", MemoryStatus.TOMBSTONED)],
        )
    index = RecordingKeyIndex()
    OutboxIndexDrainer(store=store, index=index).drain_once()
    assert index.deletes == ["key-1", "key-2"]


def test_reactivation_reupserts_every_memory_key(store: SQLiteEventStore) -> None:
    _setup(store)
    _commit_first_key(store)
    OutboxIndexDrainer(store=store, index=RecordingKeyIndex()).drain_once()

    for operation_id, status in (
        ("op:tombstone", MemoryStatus.TOMBSTONED),
        ("op:reactivate", MemoryStatus.ACTIVE),
    ):
        with store.transaction(operation_id) as txn:
            txn.commit_memories(
                run_id="run-1",
                episode_id="ep-1",
                operation_id=operation_id,
                wall_time=WALL_TIME,
                status_changes=[make_status("mem-1", status)],
            )
        index = RecordingKeyIndex()
        OutboxIndexDrainer(store=store, index=index).drain_once()
        if status == MemoryStatus.TOMBSTONED:
            assert index.deletes == ["key-1"]
        else:
            assert index.upserts == ["key-1"]


def test_index_failure_is_fail_closed_and_job_stays_pending(store: SQLiteEventStore) -> None:
    _setup(store)
    _commit_first_key(store)
    drainer = OutboxIndexDrainer(store=store, index=RecordingKeyIndex(fail=True))
    with pytest.raises(RuntimeError, match="index unavailable"):
        drainer.drain_once()
    assert len(store.list_undrained_outbox()) == 1


def test_index_version_mismatch_and_future_required_seq_fail(store: SQLiteEventStore) -> None:
    _setup(store)
    _commit_first_key(store)
    with pytest.raises(IndexConfigError):
        OutboxIndexDrainer(store=store, index=RecordingKeyIndex("other-v2")).drain_once()
    with pytest.raises(MemoryPipelineError, match="exceeds latest"):
        OutboxIndexDrainer(store=store, index=RecordingKeyIndex()).drain_until(
            store.latest_seq() + 1
        )
