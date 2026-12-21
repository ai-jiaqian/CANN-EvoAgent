"""Checkpoint export, checksums, and projection replay equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import (
    WALL_TIME,
    fake_hash,
    make_embedding_payload,
    make_episode,
    make_memory_entry,
    make_retrieval_key,
    make_run,
    make_utility,
)
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import ArtifactRef
from memrl.storage.export import (
    CHECKSUMS_FILE,
    EVENTS_FILE,
    MANIFEST_FILE,
    MEMORY_FILE,
    UTILITY_FILE,
    export_checkpoint,
    replay_export,
    verify_export_checksums,
)
from memrl.storage.projection import replay_events
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore


def _populate(store: SQLiteEventStore) -> None:
    embedding = make_embedding_payload()
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:ep", wall_time=WALL_TIME)
        for seed in ("payload", "searchable", "renderable"):
            txn.register_artifact(
                ArtifactRef(
                    sha256=fake_hash(f"{seed}:capsule text"),
                    size=10,
                    mime="text/plain",
                    compression="none",
                    producer="test",
                    artifact_schema="view/v1",
                )
            )
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],
            retrieval_keys=[make_retrieval_key(embedding_ref=embedding.ref.embedding_ref)],
            embeddings=[embedding],
        )
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:util",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.5, visits=1)],
        )
        txn.complete_episode(
            "ep-1",
            EpisodeStatus.COMPLETE,
            run_id="run-1",
            operation_id="op:done",
            wall_time=WALL_TIME,
        )


def test_validate_store_ok(store: SQLiteEventStore) -> None:
    _populate(store)
    report = validate_store(store)
    assert report.ok, report.issues
    assert report.event_count == 5


def test_replay_matches_live_projections(store: SQLiteEventStore) -> None:
    _populate(store)
    assert replay_store(store) == store.read_projection_snapshot()


def test_replay_from_export_matches_store(store: SQLiteEventStore, tmp_path: Path) -> None:
    _populate(store)
    result = export_checkpoint(
        store, run_id="run-1", export_dir=tmp_path / "ckpt", wall_time=WALL_TIME
    )
    replayed = replay_export(result.export_dir)
    live = store.read_projection_snapshot()
    # The live store additionally has the CHECKPOINT_WRITTEN projection.
    live.checkpoints = {}
    assert replayed == live


def test_export_files_and_checksums(store: SQLiteEventStore, tmp_path: Path) -> None:
    _populate(store)
    result = export_checkpoint(
        store, run_id="run-1", export_dir=tmp_path / "ckpt", wall_time=WALL_TIME
    )
    out = result.export_dir
    for name in (EVENTS_FILE, MEMORY_FILE, UTILITY_FILE, MANIFEST_FILE, CHECKSUMS_FILE):
        assert (out / name).is_file(), name
    assert verify_export_checksums(out) is True

    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert manifest["run_id"] == "run-1"
    assert manifest["event_count"] == 5
    assert manifest["memory_count"] == 1
    assert manifest["utility_count"] == 1
    assert manifest["up_to_seq"] == 5

    events = (out / EVENTS_FILE).read_text().strip().splitlines()
    assert len(events) == 5
    memory_lines = (out / MEMORY_FILE).read_text().strip().splitlines()
    assert len(memory_lines) == 1
    utility_lines = (out / UTILITY_FILE).read_text().strip().splitlines()
    assert len(utility_lines) == 1

    # Checkpoint event recorded in the canonical stream.
    assert store.latest_seq() == 6
    assert store.has_operation(f"checkpoint:{result.checkpoint_id}")  # type: ignore[arg-type]


def test_export_checksum_tampering_detected(store: SQLiteEventStore, tmp_path: Path) -> None:
    _populate(store)
    result = export_checkpoint(
        store, run_id="run-1", export_dir=tmp_path / "ckpt", wall_time=WALL_TIME
    )
    (result.export_dir / EVENTS_FILE).write_text("tampered\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_export_checksums(result.export_dir)
    with pytest.raises(ValueError, match="checksum mismatch"):
        replay_export(result.export_dir)


def test_validate_store_detects_unregistered_artifact(store: SQLiteEventStore) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:ep", wall_time=WALL_TIME)
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="op:mem",
            wall_time=WALL_TIME,
            entries=[make_memory_entry()],  # artifact refs never registered
        )
    report = validate_store(store)
    assert not report.ok
    assert any("unregistered artifact" in issue for issue in report.issues)


def test_validate_store_detects_seq_gap(store: SQLiteEventStore) -> None:
    _populate(store)
    # Corrupt the stream directly to simulate a lost event.
    store._conn.execute("DELETE FROM events WHERE seq = 3")
    store._conn.commit()
    report = validate_store(store)
    assert not report.ok
    assert any("seq gap" in issue for issue in report.issues)


def test_replay_events_rejects_non_monotonic() -> None:
    from memrl.domain.events import Event, EventEnvelope, EventId, EventType, OperationId
    from memrl.storage.errors import StoreError

    def env(seq: int) -> EventEnvelope:
        return EventEnvelope(
            seq=seq,
            event=Event(
                event_id=EventId(f"e{seq}"),
                operation_id=OperationId(f"op{seq}"),
                event_type=EventType.AGENT_MESSAGE,
                run_id="run-1",
                episode_id=None,
                wall_time=WALL_TIME,
                payload={},
            ),
        )

    with pytest.raises(StoreError, match="monotonically"):
        replay_events([env(2), env(1)])
