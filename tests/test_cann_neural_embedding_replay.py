"""Historical CANN retrieval replay is evidence-bound and deterministic."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

from memrl.testing.embeddings import HashEmbedder

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "plugins" / "task-cann-bench" / "replay_neural_embedding_retrieval.py"
SPEC = importlib.util.spec_from_file_location("replay_neural_embedding_retrieval", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = replay
SPEC.loader.exec_module(replay)


def _historical_run(tmp_path: Path) -> Path:
    run_root = tmp_path / "sealed-run"
    engine = run_root / "engine" / "runs" / "run-1"
    artifact_root = engine / "artifacts" / "sha256"
    artifact_root.mkdir(parents=True)
    connection = sqlite3.connect(engine / "events.sqlite")
    connection.executescript(
        """
        CREATE TABLE memory_entries (
          memory_id TEXT, searchable_view_ref TEXT, provenance_json TEXT, created_seq INTEGER
        );
        CREATE TABLE memory_status (memory_id TEXT, status TEXT);
        CREATE TABLE retrieval_decisions (
          decision_point_id TEXT, seq INTEGER, kind TEXT, record_json TEXT
        );
        """
    )
    for index, instance in enumerate(("exp", "sigmoid"), start=1):
        text = f"CANN Bench {instance} operator kernel experience"
        import hashlib

        sha = hashlib.sha256(text.encode()).hexdigest()
        path = artifact_root / sha[:2] / sha
        path.parent.mkdir()
        path.write_text(text, encoding="utf-8")
        connection.execute(
            "INSERT INTO memory_entries VALUES (?, ?, ?, ?)",
            (f"memory-{instance}", sha, json.dumps({"instance_id": instance}), index),
        )
        connection.execute(
            "INSERT INTO memory_status VALUES (?, 'active')", (f"memory-{instance}",)
        )
        query = f"Implement the CANN Bench `{instance}` operator in the fresh workspace."
        connection.execute(
            "INSERT INTO retrieval_decisions VALUES (?, ?, 'candidates_recalled', ?)",
            (f"decision-{instance}", index, json.dumps({"query_text": query})),
        )
    connection.commit()
    connection.close()
    return run_root


def test_historical_loader_and_ranking_use_exact_cas_text(tmp_path: Path) -> None:
    memories, queries = replay.load_historical_corpus(_historical_run(tmp_path))
    assert [memory.instance_id for memory in memories] == ["exp", "sigmoid"]
    assert [query.instance_id for query in queries] == ["exp", "sigmoid"]

    result = replay.rank_historical_corpus(HashEmbedder(dimension=64), memories, queries, top_k=2)
    assert result["memory_count"] == 2
    assert result["query_count"] == 2
    assert len(result["queries"]) == 2
    assert all(row["top"] for row in result["queries"])


def test_canonical_descriptor_projection_is_symmetric_and_read_only(tmp_path: Path) -> None:
    run_root = _historical_run(tmp_path)
    public = tmp_path / "public-tasks"
    for instance in ("exp", "sigmoid"):
        task = public / instance
        task.mkdir(parents=True)
        (task / "proto.yaml").write_text(
            "operator:\n"
            f"  name: {instance}\n"
            f"  formula: y = {instance}(x)\n"
            f"  schema: {instance}(Tensor x) -> Tensor y\n",
            encoding="utf-8",
        )
    memories, queries = replay.load_historical_corpus(run_root)
    projected_memories, projected_queries = replay.project_canonical_descriptors(
        memories, queries, public_tasks_root=public
    )

    for query in projected_queries:
        prefix = f"CANN Bench operator: {query.instance_id}\n"
        assert query.query_text.startswith(prefix)
        assert any(
            memory.instance_id == query.instance_id and memory.searchable_text == query.query_text
            for memory in projected_memories
        )
    reloaded_memories, reloaded_queries = replay.load_historical_corpus(run_root)
    assert reloaded_memories == memories
    assert reloaded_queries == queries


def test_historical_loader_rejects_modified_cas_bytes(tmp_path: Path) -> None:
    run_root = _historical_run(tmp_path)
    artifact = next(
        (run_root / "engine" / "runs" / "run-1" / "artifacts").rglob("memory-exp"), None
    )
    assert artifact is None  # content-addressed files never use semantic names
    first = next((run_root / "engine" / "runs" / "run-1" / "artifacts" / "sha256").rglob("*"))
    while first.is_dir():
        first = next(first.rglob("*"))
    first.write_text("tampered", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="hash mismatch"):
        replay.load_historical_corpus(run_root)
