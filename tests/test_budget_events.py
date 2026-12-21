"""Canonical BUDGET_CONSUMED events: writer, fold, replay, read helpers."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from conftest import WALL_TIME, make_episode, make_run
from memrl.domain.events import EventType
from memrl.storage.errors import DuplicateOperationError
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore


def _start_run(store: SQLiteEventStore) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:episode", wall_time=WALL_TIME)


def _consume(store: SQLiteEventStore, operation_id: str = "op:budget:1") -> None:
    with store.transaction("budget") as txn:
        txn.record_budget_consumption(
            run_id="run-1",
            episode_id="ep-1",
            kind="input_tokens",
            amount=150.0,
            unit="tokens",
            operation_key=operation_id.replace("op:", "key:"),
            detail={"turn": 1},
            operation_id=operation_id,
            wall_time=WALL_TIME,
        )


def test_budget_consumption_writes_event_and_row(store: SQLiteEventStore) -> None:
    _start_run(store)
    _consume(store)
    events = list(store.iter_events())
    budget_events = [e for e in events if e.event_type is EventType.BUDGET_CONSUMED]
    assert len(budget_events) == 1
    assert budget_events[0].event.episode_id == "ep-1"
    records = store.list_budget_events("run-1")
    assert len(records) == 1
    record = records[0]
    assert record.seq == budget_events[0].seq
    assert record.kind == "input_tokens"
    assert record.amount == 150.0
    assert record.unit == "tokens"
    assert record.episode_id == "ep-1"
    assert record.operation_key == "key:budget:1"
    assert record.detail == {"turn": 1}


def test_budget_replay_matches_live_projection(store: SQLiteEventStore) -> None:
    _start_run(store)
    _consume(store, "op:budget:1")
    _consume(store, "op:budget:2")
    replayed = replay_store(store)
    live = store.read_projection_snapshot()
    assert replayed == live
    assert len(live.budget_events) == 2
    report = validate_store(store)
    assert report.ok, report.issues


def test_budget_operation_id_is_idempotent_with_fresh_wall_time(
    store: SQLiteEventStore,
) -> None:
    _start_run(store)
    _consume(store)
    later = WALL_TIME + timedelta(hours=1)
    with store.transaction("resume") as txn:
        envelope = txn.record_budget_consumption(
            run_id="run-1",
            episode_id="ep-1",
            kind="input_tokens",
            amount=150.0,
            unit="tokens",
            operation_key="key:budget:1",
            detail={"turn": 1},
            operation_id="op:budget:1",
            wall_time=later,
        )
    # Resume returns the original envelope (original wall_time kept), no double row.
    assert envelope.event.wall_time == WALL_TIME
    assert len(store.list_budget_events("run-1")) == 1
    report = validate_store(store)
    assert report.ok, report.issues


def test_budget_operation_conflict_raises(store: SQLiteEventStore) -> None:
    _start_run(store)
    _consume(store)
    with pytest.raises(DuplicateOperationError), store.transaction("conflict") as txn:
        txn.record_budget_consumption(
            run_id="run-1",
            episode_id="ep-1",
            kind="input_tokens",
            amount=999.0,
            unit="tokens",
            operation_key="key:budget:1",
            detail={"turn": 1},
            operation_id="op:budget:1",
            wall_time=WALL_TIME,
        )


def test_budget_events_rollback_with_transaction(store: SQLiteEventStore) -> None:
    _start_run(store)
    with pytest.raises(RuntimeError), store.transaction("doomed") as txn:
        txn.record_budget_consumption(
            run_id="run-1",
            episode_id="ep-1",
            kind="tool_call",
            amount=1.0,
            unit="calls",
            operation_key="key:budget:doomed",
            detail={},
            operation_id="op:budget:doomed",
            wall_time=WALL_TIME,
        )
        raise RuntimeError("boom")
    assert store.list_budget_events() == []
    assert not store.has_operation("op:budget:doomed")  # type: ignore[arg-type]


def test_episode_and_checkpoint_read_helpers(store: SQLiteEventStore, tmp_path) -> None:
    from memrl.storage.export import export_checkpoint

    _start_run(store)
    episode = store.get_episode("ep-1")
    assert episode is not None
    assert episode.spec.run_id == "run-1"
    assert store.get_episode("nope") is None

    episode_events = list(store.iter_episode_events("ep-1"))
    assert [e.event_type for e in episode_events] == [EventType.EPISODE_PREPARED]

    exported = export_checkpoint(
        store, run_id="run-1", export_dir=tmp_path / "ckpt", wall_time=WALL_TIME
    )
    checkpoint = store.get_checkpoint(exported.checkpoint_id)
    assert checkpoint is not None
    assert checkpoint.manifest_hash == exported.manifest_hash
    assert checkpoint.up_to_seq == exported.up_to_seq
    assert store.get_checkpoint("missing") is None


def test_naive_wall_time_rejected(store: SQLiteEventStore) -> None:
    _start_run(store)
    with pytest.raises(ValueError, match="timezone-aware"), store.transaction("naive") as txn:
        txn.record_budget_consumption(
            run_id="run-1",
            episode_id="ep-1",
            kind="agent_turn",
            amount=1.0,
            unit="turns",
            operation_key="key:budget:naive",
            detail={},
            operation_id="op:budget:naive",
            wall_time=datetime(2026, 7, 30, 12, 0, 0),
        )
    assert not store.has_operation("op:budget:naive")  # type: ignore[arg-type]
