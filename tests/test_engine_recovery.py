"""Engine recovery writer: owner-directed abandonment of OPEN episodes."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
from types import ModuleType

import pytest

from conftest import WALL_TIME, make_episode, make_run
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType, OperationId
from memrl.engine.recovery import (
    AbandonmentError,
    abandon_open_episodes,
    find_run_episode_ids,
)
from memrl.storage.replay import validate_store
from memrl.storage.sqlite_store import SQLiteEventStore

RUN_ID = "run-1"
REASON = "owner abandons paused episodes for rolling resume"
SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "abandon_open_episodes.py"


def _wall_time() -> datetime:
    return WALL_TIME


def _build_store(tmp_path: Path) -> Path:
    """Persist a run with two OPEN and one COMPLETE episode; return the path."""
    path = tmp_path / "events.sqlite"
    store = SQLiteEventStore(path)
    try:
        with store.transaction("setup") as txn:
            txn.start_run(make_run(RUN_ID), operation_id="op:run", wall_time=WALL_TIME)
            txn.open_episode(
                make_episode("ep-open-a", run_id=RUN_ID, index=0),
                operation_id="op:ep-open-a",
                wall_time=WALL_TIME,
            )
            txn.open_episode(
                make_episode("ep-open-b", run_id=RUN_ID, index=1),
                operation_id="op:ep-open-b",
                wall_time=WALL_TIME,
            )
            txn.open_episode(
                make_episode("ep-done", run_id=RUN_ID, index=2),
                operation_id="op:ep-done",
                wall_time=WALL_TIME,
            )
            txn.complete_episode(
                "ep-done",
                EpisodeStatus.COMPLETE,
                run_id=RUN_ID,
                operation_id="op:ep-done:complete",
                wall_time=WALL_TIME,
            )
    finally:
        store.close()
    return path


def _read_store(path: Path) -> SQLiteEventStore:
    return SQLiteEventStore(path)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("abandon_open_episodes_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_abandons_only_open_episodes(tmp_path: Path) -> None:
    path = _build_store(tmp_path)
    result = abandon_open_episodes(path, run_id=RUN_ID, reason=REASON, wall_time=_wall_time)
    assert result.abandoned == ["ep-open-a", "ep-open-b"]
    assert result.already_terminal == ["ep-done"]
    assert result.run_id == RUN_ID
    assert result.reason == REASON

    store = _read_store(path)
    try:
        for episode_id in ("ep-open-a", "ep-open-b"):
            episode = store.get_episode(episode_id)
            assert episode is not None
            assert episode.status is EpisodeStatus.CANCELLED
            events = list(store.iter_episode_events(episode_id))
            audit = [e for e in events if e.event_type is EventType.OUTCOME_CLASSIFIED]
            assert len(audit) == 1
            assert audit[0].event.payload == {
                "reason": REASON,
                "status": EpisodeStatus.CANCELLED.value,
                "actor": "owner_directed_recovery",
            }
            assert audit[0].event.operation_id == OperationId(
                f"episode:{episode_id}:classify_outcome:abandoned"
            )
            assert store.has_operation(
                OperationId(f"episode:{episode_id}:commit_episode:close:abandoned")
            )
        done = store.get_episode("ep-done")
        assert done is not None
        assert done.status is EpisodeStatus.COMPLETE
        assert [
            e.event_type
            for e in store.iter_episode_events("ep-done")
            if e.event_type is EventType.OUTCOME_CLASSIFIED
        ] == []
    finally:
        store.close()


def test_second_call_is_noop(tmp_path: Path) -> None:
    path = _build_store(tmp_path)
    first = abandon_open_episodes(path, run_id=RUN_ID, reason=REASON, wall_time=_wall_time)
    assert first.abandoned == ["ep-open-a", "ep-open-b"]

    store = _read_store(path)
    try:
        event_count = len(list(store.iter_events()))
    finally:
        store.close()

    second = abandon_open_episodes(path, run_id=RUN_ID, reason=REASON, wall_time=_wall_time)
    assert second.abandoned == []
    assert second.already_terminal == ["ep-done", "ep-open-a", "ep-open-b"]

    store = _read_store(path)
    try:
        assert len(list(store.iter_events())) == event_count
    finally:
        store.close()


def test_empty_reason_raises(tmp_path: Path) -> None:
    path = _build_store(tmp_path)
    for reason in ("", "   "):
        with pytest.raises(AbandonmentError, match="reason"):
            abandon_open_episodes(path, run_id=RUN_ID, reason=reason, wall_time=_wall_time)
    store = _read_store(path)
    try:
        episode = store.get_episode("ep-open-a")
        assert episode is not None
        assert episode.status is EpisodeStatus.OPEN
    finally:
        store.close()


def test_unknown_run_raises(tmp_path: Path) -> None:
    path = _build_store(tmp_path)
    with pytest.raises(AbandonmentError, match="unknown run"):
        abandon_open_episodes(path, run_id="run-nope", reason=REASON, wall_time=_wall_time)
    with pytest.raises(AbandonmentError, match="unknown run"):
        store = _read_store(path)
        try:
            find_run_episode_ids(store, run_id="run-nope")
        finally:
            store.close()


def test_validate_store_passes_after_abandonment(tmp_path: Path) -> None:
    path = _build_store(tmp_path)
    abandon_open_episodes(path, run_id=RUN_ID, reason=REASON, wall_time=_wall_time)
    store = _read_store(path)
    try:
        report = validate_store(store)
        assert report.ok, report.issues
        assert report.event_count == 9  # run + 3 opens + 1 complete + 2x(audit+close)
    finally:
        store.close()


def test_script_dry_run_plans_without_writing(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    path = _build_store(tmp_path)
    script = _load_script()
    rc = script.main(["--store", str(path), "--run-id", RUN_ID, "--reason", REASON])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "apply": False,
        "run_id": RUN_ID,
        "reason": REASON,
        "planned": ["ep-open-a", "ep-open-b"],
        "already_terminal": ["ep-done"],
    }
    store = _read_store(path)
    try:
        assert len(list(store.iter_events())) == 5
        episode = store.get_episode("ep-open-a")
        assert episode is not None
        assert episode.status is EpisodeStatus.OPEN
    finally:
        store.close()


def test_script_apply_abandons(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    path = _build_store(tmp_path)
    script = _load_script()
    rc = script.main(["--store", str(path), "--run-id", RUN_ID, "--reason", REASON, "--apply"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["abandoned"] == ["ep-open-a", "ep-open-b"]
    assert out["already_terminal"] == ["ep-done"]
    store = _read_store(path)
    try:
        episode = store.get_episode("ep-open-b")
        assert episode is not None
        assert episode.status is EpisodeStatus.CANCELLED
    finally:
        store.close()


def test_script_unknown_run_fails_closed(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    path = _build_store(tmp_path)
    script = _load_script()
    rc = script.main(["--store", str(path), "--run-id", "run-nope", "--reason", REASON, "--apply"])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unknown run" in captured.err
