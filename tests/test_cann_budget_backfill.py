"""Offline budget-terminal capsule backfill: integration + idempotence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from conftest import fake_hash
from memrl.domain.base import canonical_json, new_id
from memrl.domain.episode import Episode, EpisodeSpec, EpisodeStatus, Run, RunId
from memrl.domain.events import Event, EventId, EventType, OperationId
from memrl.domain.task import InstanceId, SuiteId
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.tasks.cann_budget_backfill import run_backfill
from memrl.testing.embeddings import HashEmbedder

RUN_ID = "run-backfill-1"
EPISODE_ID = "ep-budget-1"
INSTANCE = "l2__apply_rotary_pos_emb"
DESCRIPTOR = "CANN Bench operator: apply_rotary_pos_emb kernel npu"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _append(store: SQLiteEventStore, event_type: EventType, payload: dict[str, object]) -> None:
    store.append(
        Event(
            event_id=EventId(new_id()),
            operation_id=OperationId(f"test:{event_type.value}:{new_id()}"),
            event_type=event_type,
            run_id=RUN_ID,
            episode_id=EPISODE_ID,
            wall_time=_now(),
            payload=payload,
        )
    )


def _seed_budget_episode(store: SQLiteEventStore) -> None:
    with store.transaction("seed-run") as txn:
        txn.start_run(
            Run(
                run_id=RunId(RUN_ID),
                experiment_id="exp-bf",
                arm_id="C",
                replicate_index=0,
                config_resolved_hash=fake_hash("config:backfill"),
            ),
            operation_id="run:start",
            wall_time=_now(),
        )
    with store.transaction("seed-episode") as txn:
        txn.open_episode(
            Episode(
                episode_id=EPISODE_ID,
                spec=EpisodeSpec(
                    run_id=RunId(RUN_ID),
                    suite_id=SuiteId("cann_bench"),
                    instance_id=InstanceId(INSTANCE),
                    epoch_index=1,
                    episode_index=9,
                    seed=7,
                ),
                status=EpisodeStatus.OPEN,
                opened_seq=0,
            ),
            operation_id="episode:prepare",
            wall_time=_now(),
        )
    _append(store, EventType.MEMORY_QUERY_BUILT, {"query_text": DESCRIPTOR})
    correctness = canonical_json(
        {
            "mode": "correctness",
            "submission_sha256": fake_hash("cand-1"),
            "passed_cases": 20,
            "total_cases": 20,
            "all_passed": True,
            "cases": [],
        }
    )
    _append(
        store,
        EventType.TOOL_CALL,
        {"call_id": "t1", "tool_name": "run_correctness", "arguments": {}},
    )
    _append(store, EventType.TOOL_RESULT_RAW, {"call_id": "t1", "output_text": correctness})
    with store.transaction("seed-close") as txn:
        txn.complete_episode(
            EPISODE_ID,
            EpisodeStatus.BUDGET_EXHAUSTED,
            run_id=RUN_ID,
            operation_id="close:budget",
            wall_time=_now(),
        )


def _write_trajectory(evidence_dir: Path) -> None:
    correctness = canonical_json(
        {
            "mode": "correctness",
            "submission_sha256": fake_hash("cand-1"),
            "passed_cases": 20,
            "total_cases": 20,
            "all_passed": True,
            "cases": [],
        }
    )
    performance = canonical_json(
        {
            "mode": "performance",
            "submission_sha256": fake_hash("cand-1"),
            "official_score": 61.87,
            "avg_speedup": 0.3955,
            "cases": [],
        }
    )
    lines = [
        json.dumps(
            {
                "kind": "tool_request",
                "payload": {"call_id": "t1", "tool_name": "run_correctness", "arguments": {}},
            },
            sort_keys=True,
        ),
        json.dumps(
            {"kind": "tool_result", "payload": {"call_id": "t1", "output_text": correctness}},
            sort_keys=True,
        ),
        json.dumps(
            {
                "kind": "tool_request",
                "payload": {"call_id": "t2", "tool_name": "run_performance", "arguments": {}},
            },
            sort_keys=True,
        ),
        json.dumps(
            {"kind": "tool_result", "payload": {"call_id": "t2", "output_text": performance}},
            sort_keys=True,
        ),
    ]
    (evidence_dir / f"trajectory-09-e1-C-{INSTANCE}.ndjson").write_text(
        "".join(line + "\n" for line in lines), encoding="utf-8"
    )


def test_backfill_commits_budget_capsule_once(tmp_path: Path) -> None:
    events_path = tmp_path / "engine" / "runs" / RUN_ID / "events.sqlite"
    events_path.parent.mkdir(parents=True)
    store = SQLiteEventStore(events_path)
    artifacts = FilesystemArtifactStore(events_path.parent / "artifacts")
    _seed_budget_episode(store)
    episode = store.get_episode(EPISODE_ID)
    assert episode is not None and episode.status is EpisodeStatus.BUDGET_EXHAUSTED
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    _write_trajectory(evidence_dir)
    store.close()

    embedder = HashEmbedder(dimension=16)
    report = run_backfill(events_path=events_path, evidence_dir=evidence_dir, embedder=embedder)

    assert report["run_id"] == RUN_ID
    assert report["backfilled"] == 1
    item = report["episodes"][0]
    assert item["status"] == "backfilled"
    assert item["confidence"] == "budget_terminal/self_verified"
    assert "PASSING self-verified state" in (item["cause"] or "")

    store = SQLiteEventStore(events_path)
    entries = store.list_memory_entries(namespace=RUN_ID)
    assert len(entries) == 1
    payload = json.loads(artifacts.get(entries[0].payload_ref))
    assert payload["failure_class"] == "budget_exhausted"
    assert payload["terminal"]["confidence"] == "budget_terminal/self_verified"
    assert payload["terminal"]["last_performance"]["official_score"] == 61.87
    assert entries[0].provenance.outcome_ref is None

    report_again = run_backfill(
        events_path=events_path, evidence_dir=evidence_dir, embedder=embedder
    )
    assert report_again["backfilled"] == 0
    assert report_again["episodes"][0]["status"] == "already_has_memory"
    assert len(store.list_memory_entries(namespace=RUN_ID)) == 1
    store.close()


def test_backfill_dry_run_does_not_write(tmp_path: Path) -> None:
    events_path = tmp_path / "engine" / "runs" / RUN_ID / "events.sqlite"
    events_path.parent.mkdir(parents=True)
    store = SQLiteEventStore(events_path)
    _seed_budget_episode(store)
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    _write_trajectory(evidence_dir)
    store.close()

    report = run_backfill(
        events_path=events_path,
        evidence_dir=evidence_dir,
        embedder=HashEmbedder(dimension=16),
        dry_run=True,
    )

    assert report["backfilled"] == 0
    assert report["episodes"][0]["status"] == "would_backfill"
    store = SQLiteEventStore(events_path)
    assert store.list_memory_entries(namespace=RUN_ID) == []
    store.close()


def test_backfill_with_reflection_commits_semantic_sections(tmp_path: Path) -> None:
    from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig

    events_path = tmp_path / "engine" / "runs" / RUN_ID / "events.sqlite"
    events_path.parent.mkdir(parents=True)
    store = SQLiteEventStore(events_path)
    artifacts = FilesystemArtifactStore(events_path.parent / "artifacts")
    _seed_budget_episode(store)
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    _write_trajectory(evidence_dir)
    store.close()

    report = run_backfill(
        events_path=events_path,
        evidence_dir=evidence_dir,
        embedder=HashEmbedder(dimension=16),
        reflection_runtime_factory=lambda: MockAgentRuntime(
            MockRuntimeConfig(final_text="budget grounded reflection", turns=1)
        ),
        workspace_root=evidence_dir,
    )

    assert report["backfilled"] == 1
    item = report["episodes"][0]
    assert item["status"] == "backfilled"
    assert item["reflection"] == "complete"
    store = SQLiteEventStore(events_path)
    entries = store.list_memory_entries(namespace=RUN_ID)
    assert len(entries) == 1
    payload = json.loads(artifacts.get(entries[0].payload_ref))
    assert payload["reflection"]["status"] == "complete"
    assert payload["reflection"]["source"] == "llm_reflection"
    assert payload["reflection"]["outcome_assessment"] == "budget_exhausted_self_verified"
    assert payload["memory"]["reflection"]["summary"]
    assert payload["terminal"]["confidence"] == "budget_terminal/self_verified"
    event_types = [envelope.event_type.value for envelope in store.iter_episode_events(EPISODE_ID)]
    assert "memory_reflection_request_raw" in event_types
    assert "memory_reflection_finished" in event_types
    store.close()


def test_backfill_reflection_failure_degrades_to_deterministic(tmp_path: Path) -> None:
    from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig

    class FailingReflectionRuntime(MockAgentRuntime):
        def run(self, request, tool_gateway):  # type: ignore[no-untyped-def]
            raise RuntimeError("reflection transport down")

    events_path = tmp_path / "engine" / "runs" / RUN_ID / "events.sqlite"
    events_path.parent.mkdir(parents=True)
    store = SQLiteEventStore(events_path)
    artifacts = FilesystemArtifactStore(events_path.parent / "artifacts")
    _seed_budget_episode(store)
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    _write_trajectory(evidence_dir)
    store.close()

    report = run_backfill(
        events_path=events_path,
        evidence_dir=evidence_dir,
        embedder=HashEmbedder(dimension=16),
        reflection_runtime_factory=lambda: FailingReflectionRuntime(
            MockRuntimeConfig(final_text="unused", turns=1)
        ),
        workspace_root=evidence_dir,
    )

    item = report["episodes"][0]
    assert item["status"] == "backfilled"
    assert str(item["reflection"]).startswith("error:")
    store = SQLiteEventStore(events_path)
    entries = store.list_memory_entries(namespace=RUN_ID)
    assert len(entries) == 1
    payload = json.loads(artifacts.get(entries[0].payload_ref))
    assert payload["reflection"]["status"] == "not_run"
    assert payload["terminal"]["confidence"] == "budget_terminal/self_verified"
    store.close()


def test_backfilled_capsule_is_recallable_by_group(tmp_path: Path) -> None:
    """The whole point: a later epoch's recall must surface the capsule."""
    from memrl.contracts.memory import PipelineContext
    from memrl.engine.runner import build_memory_view
    from memrl.memory.index import ExactIndexConfig
    from memrl.memory.recall import GroupAwareSimilarityRecallPolicy

    events_path = tmp_path / "engine" / "runs" / RUN_ID / "events.sqlite"
    events_path.parent.mkdir(parents=True)
    store = SQLiteEventStore(events_path)
    _seed_budget_episode(store)
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    _write_trajectory(evidence_dir)
    store.close()

    embedder = HashEmbedder(dimension=16)
    report = run_backfill(events_path=events_path, evidence_dir=evidence_dir, embedder=embedder)
    assert report["backfilled"] == 1
    expected_memory_id = report["episodes"][0]["memory_ids"][0]

    store = SQLiteEventStore(events_path)
    index_config = ExactIndexConfig(
        namespace=RUN_ID,
        index_version="exact_v1",
        model_id=embedder.model_id,
        model_version=embedder.model_version,
        dimension=embedder.dimension,
        dtype=embedder.dtype,
    )
    policy = GroupAwareSimilarityRecallPolicy(
        embedder=embedder,
        vector_source=store,
        index_config=index_config,
    )
    context = PipelineContext(
        run_id=RUN_ID,
        episode_id="ep-future-epoch-2",
        namespace=RUN_ID,
        query_text=DESCRIPTOR,
        metadata={"instance_id": INSTANCE},
    )
    candidates = policy.recall(DESCRIPTOR, build_memory_view(store, RUN_ID), context)

    recalled_ids = [str(candidate.memory_id) for candidate in candidates.candidates]
    assert expected_memory_id in recalled_ids
    group = candidates.candidates[0].recall_group_id
    assert "cann_bench" in group and INSTANCE in group
    store.close()
