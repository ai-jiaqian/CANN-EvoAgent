"""Verify the offline example against persisted evidence and actual rendered text."""

import json
import runpy
from contextlib import closing
from pathlib import Path

import pytest

from memrl.domain.events import EventType
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.sqlite_store import SQLiteEventStore


def test_offline_memory_loop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = Path(__file__).resolve().parents[1] / "examples" / "run_memrl_offline.py"
    example = runpy.run_path(str(script))
    run = example["run_fixture"](tmp_path)
    example["show_trace"](run)
    output = capsys.readouterr().out.splitlines()
    assert "fixture" in output[0]
    rows = [json.loads(line) for line in output if line.startswith("{")]
    assert len(rows) == 12
    assert rows[0]["injected"] == []
    assert rows[1]["updated_q"] == {"exp@0": 0.55}
    assert rows[5]["updated_q"]["exp@0"] > rows[6]["updated_q"]["exp@0"]
    assert rows[6]["reward"] == -1
    assert rows[-1]["candidates"] > rows[-1]["groups"] == 5
    for row in rows:
        assert len(row["injected"]) == min(3, row["candidates"])
        assert set(row["updated_q"]) == set(row["injected"])
        assert f"{row['operator']}@{row['epoch']}" not in row["injected"]

    artifacts = FilesystemArtifactStore(Path(run.artifact_path))
    with closing(SQLiteEventStore(run.store_path)) as store:
        assert len(store.list_memory_entries()) == 12
        events = store.iter_episode_events(run.episode_results[1].episode_id)
        rendered = next(e for e in events if e.event_type == EventType.MEMORY_CONTEXT_RENDERED)
        text = artifacts.get(rendered.event.payload["record"]["artifact_sha256"]).decode()
        assert "cann_evidence_capsule/v2" in text
        assert "CANN Bench operator: exp" in text
        assert "Fixture lesson for exp" in text
