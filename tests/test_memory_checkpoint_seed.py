"""Recovery Memory-bank initialization from immutable checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from conftest import (
    WALL_TIME,
    make_embedding_payload,
    make_episode,
    make_memory_entry,
    make_retrieval_key,
    make_run,
    make_status,
    make_utility,
)
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import ArtifactRef, Event, EventId, EventType, OperationId
from memrl.domain.memory import MemoryStatus
from memrl.engine.runner import build_memory_view
from memrl.experiment import memory_seed as memory_seed_module
from memrl.experiment.memory_seed import (
    CheckpointMemoryDelta,
    CheckpointMemorySeed,
    MemorySeedError,
    MemoryUtilityRebaseConfig,
    RecoveryDeltaAcceptance,
    apply_checkpoint_memory_seed,
)
from memrl.memory.index import ExactIndexConfig, ExactReferenceIndex
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import MANIFEST_FILE, export_checkpoint
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore


def _source_checkpoint(tmp_path: Path) -> tuple[Path, Path, str]:
    store = SQLiteEventStore(tmp_path / "source.sqlite")
    artifacts = FilesystemArtifactStore(tmp_path / "source-artifacts")
    entry = make_memory_entry(content="capsule text")
    refs = [
        artifacts.put(
            f"{kind}:capsule text".encode(),
            mime="text/plain",
            producer="test",
            schema="view/v1",
        )
        for kind in ("payload", "searchable", "renderable")
    ]
    assert [ref.sha256 for ref in refs] == [
        entry.payload_ref,
        entry.searchable_view_ref,
        entry.renderable_view_ref,
    ]
    embedding = make_embedding_payload()
    with store.transaction("source") as txn:
        txn.start_run(make_run(), operation_id="source:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="source:episode", wall_time=WALL_TIME)
        for ref in refs:
            txn.register_artifact(ref)
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="source:memory",
            wall_time=WALL_TIME,
            entries=[entry],
            retrieval_keys=[make_retrieval_key(embedding_ref=embedding.ref.embedding_ref)],
            embeddings=[embedding],
            status_changes=[make_status(status=MemoryStatus.ACTIVE, reason="created")],
        )
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="source:utility",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.75, visits=3)],
        )
    result = export_checkpoint(
        store,
        run_id="run-1",
        export_dir=tmp_path / "checkpoint",
        wall_time=WALL_TIME,
    )
    manifest_hash = hashlib.sha256((result.export_dir / MANIFEST_FILE).read_bytes()).hexdigest()
    store.close()
    return result.export_dir, tmp_path / "source-artifacts", manifest_hash


def _index(namespace: str) -> ExactIndexConfig:
    return ExactIndexConfig(
        namespace=namespace,
        index_version="exact_v1",
        model_id="mock-embedder",
        model_version="1.0",
        dimension=3,
        dtype="f4",
    )


def _dummy_acceptance(tmp_path: Path, name: str) -> RecoveryDeltaAcceptance:
    return RecoveryDeltaAcceptance(
        evidence_root=tmp_path / f"{name}-evidence",
        expected_evidence_ledger_hash="d" * 64,
        attestation_path=tmp_path / f"{name}-acceptance.json",
        expected_attestation_hash="e" * 64,
    )


def test_checkpoint_rebase_contract_binds_ordered_deltas(tmp_path: Path) -> None:
    first_delta = CheckpointMemoryDelta(
        checkpoint_dir=tmp_path / "delta",
        source_artifact_root=tmp_path / "delta-artifacts",
        expected_manifest_hash="b" * 64,
        acceptance=_dummy_acceptance(tmp_path, "first"),
    )
    second_delta = CheckpointMemoryDelta(
        checkpoint_dir=tmp_path / "delta-2",
        source_artifact_root=tmp_path / "delta-artifacts-2",
        expected_manifest_hash="c" * 64,
        acceptance=_dummy_acceptance(tmp_path, "second"),
    )
    seed = CheckpointMemorySeed(
        checkpoint_dir=tmp_path / "formal",
        source_artifact_root=tmp_path / "formal-artifacts",
        expected_manifest_hash="a" * 64,
        recovery_deltas=(first_delta, second_delta),
        utility_rebase=MemoryUtilityRebaseConfig(alpha=0.1, initial_value=0.5),
    )
    reversed_seed = CheckpointMemorySeed(
        checkpoint_dir=tmp_path / "formal",
        source_artifact_root=tmp_path / "formal-artifacts",
        expected_manifest_hash="a" * 64,
        recovery_deltas=(second_delta, first_delta),
        utility_rebase=MemoryUtilityRebaseConfig(alpha=0.1, initial_value=0.5),
    )

    assert seed.contract_hash != seed.expected_manifest_hash
    assert seed.contract_hash != reversed_seed.contract_hash
    assert seed.recovery_deltas == (first_delta, second_delta)


def test_checkpoint_seed_remaps_namespace_and_is_idempotent(tmp_path: Path) -> None:
    checkpoint, source_artifacts, manifest_hash = _source_checkpoint(tmp_path)
    target = SQLiteEventStore(tmp_path / "target.sqlite")
    target_artifacts = FilesystemArtifactStore(tmp_path / "target-artifacts")
    with target.transaction("target-run") as txn:
        txn.start_run(make_run("recovery-run"), operation_id="target:run", wall_time=WALL_TIME)
    seed = CheckpointMemorySeed(checkpoint, source_artifacts, manifest_hash)

    first = apply_checkpoint_memory_seed(
        store=target,
        artifacts=target_artifacts,
        run_id="recovery-run",
        index_config=_index("recovery-run"),
        seed=seed,
        wall_time=WALL_TIME,
    )
    second = apply_checkpoint_memory_seed(
        store=target,
        artifacts=target_artifacts,
        run_id="recovery-run",
        index_config=_index("recovery-run"),
        seed=seed,
        wall_time=WALL_TIME,
    )

    with pytest.raises(MemorySeedError, match="seed contract differs"):
        apply_checkpoint_memory_seed(
            store=target,
            artifacts=target_artifacts,
            run_id="recovery-run",
            index_config=_index("recovery-run"),
            seed=CheckpointMemorySeed(checkpoint, source_artifacts, "f" * 64),
            wall_time=WALL_TIME,
        )

    assert first == second
    entries = target.list_memory_entries("recovery-run")
    assert len(entries) == 1
    assert str(entries[0].memory_id) != "mem-1"
    assert target.list_active_memory_ids("recovery-run") == [str(entries[0].memory_id)]
    view = build_memory_view(target, "recovery-run")
    assert [str(item.memory_id) for item in view.entries] == [str(entries[0].memory_id)]
    assert [str(item.memory_id) for item in view.retrieval_keys] == [str(entries[0].memory_id)]
    utilities = target.list_utilities()
    assert [(str(item.memory_id), item.value, item.visits) for item in utilities] == [
        (str(entries[0].memory_id), 0.75, 3)
    ]
    assert validate_store(target).ok
    assert replay_store(target) == target.read_projection_snapshot()
    target.close()


def test_checkpoint_seed_rejects_manifest_hash_before_mutation(tmp_path: Path) -> None:
    checkpoint, source_artifacts, _manifest_hash = _source_checkpoint(tmp_path)
    target = SQLiteEventStore(tmp_path / "target.sqlite")
    target_artifacts = FilesystemArtifactStore(tmp_path / "target-artifacts")
    with target.transaction("target-run") as txn:
        txn.start_run(make_run("recovery-run"), operation_id="target:run", wall_time=WALL_TIME)

    with pytest.raises(MemorySeedError, match="manifest hash mismatch"):
        apply_checkpoint_memory_seed(
            store=target,
            artifacts=target_artifacts,
            run_id="recovery-run",
            index_config=_index("recovery-run"),
            seed=CheckpointMemorySeed(checkpoint, source_artifacts, "0" * 64),
            wall_time=WALL_TIME,
        )

    assert target.list_memory_entries() == []
    assert not target.has_operation("run:recovery-run:memory-seed")
    target.close()


def _put_entry_artifacts(artifacts: FilesystemArtifactStore, *, content: str) -> list[ArtifactRef]:
    return [
        artifacts.put(
            f"{kind}:{content}".encode(),
            mime="text/plain",
            producer="test",
            schema="view/v1",
        )
        for kind in ("payload", "searchable", "renderable")
    ]


def _checkpoint_hash(path: Path) -> str:
    return hashlib.sha256((path / MANIFEST_FILE).read_bytes()).hexdigest()


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        str(item.relative_to(path)): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _seal_recovery_acceptance(
    *,
    evidence_root: Path,
    checkpoint_dir: Path,
    source_run_id: str,
    terminal_statuses: list[str],
    summary_passed: bool = True,
    summary_failure: str | None = None,
    acceptance_basis: str = "sealed_run",
    mechanism_accepted: bool = True,
) -> RecoveryDeltaAcceptance:
    (evidence_root / "acceptance.json").write_text(
        json.dumps(
            {
                "mechanism_accepted": mechanism_accepted,
                "failures": [] if mechanism_accepted else ["mechanism rejected"],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (evidence_root / "summary.json").write_text(
        json.dumps(
            {
                "passed": summary_passed,
                "failure": summary_failure,
                "acceptance": {"mechanism_accepted": mechanism_accepted},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    entries = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
        f"{path.relative_to(evidence_root).as_posix()}"
        for path in sorted(path for path in evidence_root.rglob("*") if path.is_file())
    ]
    ledger = ("\n".join(entries) + "\n").encode()
    (evidence_root / "SHA256SUMS").write_bytes(ledger)
    ledger_hash = hashlib.sha256(ledger).hexdigest()
    (evidence_root / "SHA256SUMS.sha256").write_text(
        f"{ledger_hash}  SHA256SUMS\n", encoding="utf-8"
    )
    checkpoint_hash = _checkpoint_hash(checkpoint_dir)
    attestation = {
        "schema_version": 1,
        "accepted": True,
        "source_run_id": source_run_id,
        "source_checkpoint_manifest_hash": checkpoint_hash,
        "source_evidence_ledger_hash": ledger_hash,
        "mechanism_accepted": True,
        "task_terminal_statuses": terminal_statuses,
        "replay_valid": True,
        "checksum_valid": True,
        "scanner_blocking": False,
        "no_process_leak": True,
        "acceptance_basis": acceptance_basis,
    }
    attestation_path = evidence_root.parent / f"{evidence_root.name}-attestation.json"
    attestation_bytes = json.dumps(attestation, sort_keys=True).encode()
    attestation_path.write_bytes(attestation_bytes)
    return RecoveryDeltaAcceptance(
        evidence_root=evidence_root,
        expected_evidence_ledger_hash=ledger_hash,
        attestation_path=attestation_path,
        expected_attestation_hash=hashlib.sha256(attestation_bytes).hexdigest(),
    )


def _recovery_delta_fixture(
    tmp_path: Path,
    *,
    mechanism_accepted: bool = True,
    status: EpisodeStatus = EpisodeStatus.COMPLETE,
    acceptance_basis: str = "sealed_run",
) -> CheckpointMemoryDelta:
    evidence = tmp_path / "delta-evidence"
    evidence.mkdir(parents=True)
    store = SQLiteEventStore(evidence / "events.sqlite")
    artifacts = FilesystemArtifactStore(evidence / "artifacts")
    entry = make_memory_entry(
        memory_id="delta-memory",
        content="delta",
        namespace="delta-run",
        episode_id="delta-episode",
    )
    refs = _put_entry_artifacts(artifacts, content="delta")
    embedding = make_embedding_payload("delta-embedding", [1.0, 0.0, 0.0])
    with store.transaction("delta") as txn:
        txn.start_run(make_run("delta-run"), operation_id="delta:run", wall_time=WALL_TIME)
        txn.open_episode(
            make_episode("delta-episode", "delta-run"),
            operation_id="delta:episode",
            wall_time=WALL_TIME,
        )
        for ref in refs:
            txn.register_artifact(ref)
        txn.commit_memories(
            run_id="delta-run",
            episode_id="delta-episode",
            operation_id="delta:memory",
            wall_time=WALL_TIME,
            entries=[entry],
            retrieval_keys=[
                make_retrieval_key(
                    key_id="delta-key",
                    memory_id="delta-memory",
                    namespace="delta-run",
                    embedding_ref=embedding.ref.embedding_ref,
                )
            ],
            embeddings=[embedding],
            status_changes=[
                make_status(
                    memory_id="delta-memory",
                    status=MemoryStatus.ACTIVE,
                    reason="created",
                )
            ],
        )
        txn.append_event(
            Event(
                event_id=EventId("delta-completeness-event"),
                operation_id=OperationId("delta:completeness"),
                event_type=EventType.LOG_COMPLETENESS_VALIDATED,
                run_id="delta-run",
                episode_id="delta-episode",
                wall_time=WALL_TIME,
                payload={"ok": True, "issues": []},
            )
        )
        txn.complete_episode(
            "delta-episode",
            status,
            run_id="delta-run",
            operation_id="delta:complete",
            wall_time=WALL_TIME,
        )
    checkpoint = export_checkpoint(
        store,
        run_id="delta-run",
        export_dir=evidence / "checkpoints" / "delta",
        wall_time=WALL_TIME,
    )
    store.close()
    acceptance = _seal_recovery_acceptance(
        evidence_root=evidence,
        checkpoint_dir=checkpoint.export_dir,
        source_run_id="delta-run",
        terminal_statuses=[status.value],
        summary_passed=mechanism_accepted and acceptance_basis == "sealed_run",
        summary_failure=(
            "scanner:ValueError"
            if acceptance_basis == "observe_only_revalidation"
            else None
            if mechanism_accepted
            else "mechanism rejected"
        ),
        acceptance_basis=acceptance_basis,
        mechanism_accepted=mechanism_accepted,
    )
    return CheckpointMemoryDelta(
        checkpoint.export_dir,
        evidence / "artifacts",
        _checkpoint_hash(checkpoint.export_dir),
        acceptance=acceptance,
    )


def test_checkpoint_rebase_rejects_checksum_valid_unaccepted_delta_before_mutation(
    tmp_path: Path,
) -> None:
    formal_root = tmp_path / "formal"
    formal_root.mkdir()
    checkpoint, source_artifacts, manifest_hash = _source_checkpoint(formal_root)
    rejected_delta = _recovery_delta_fixture(tmp_path / "rejected", mechanism_accepted=False)
    target = SQLiteEventStore(tmp_path / "target.sqlite")
    target_artifacts = FilesystemArtifactStore(tmp_path / "target-artifacts")
    with target.transaction("target") as txn:
        txn.start_run(make_run("target-run"), operation_id="target:run", wall_time=WALL_TIME)

    with pytest.raises(MemorySeedError, match="mechanism was not accepted"):
        apply_checkpoint_memory_seed(
            store=target,
            artifacts=target_artifacts,
            run_id="target-run",
            index_config=_index("target-run"),
            seed=CheckpointMemorySeed(
                checkpoint,
                source_artifacts,
                manifest_hash,
                recovery_deltas=(rejected_delta,),
                utility_rebase=MemoryUtilityRebaseConfig(alpha=0.1, initial_value=0.5),
            ),
            wall_time=WALL_TIME,
        )

    assert target.list_memory_entries("target-run") == []
    assert not target.has_operation("run:target-run:memory-seed")
    target.close()


def test_checkpoint_rebase_accepts_explicit_scanner_only_revalidation(tmp_path: Path) -> None:
    scanner_delta = _recovery_delta_fixture(
        tmp_path / "scanner-delta",
        acceptance_basis="observe_only_revalidation",
    )
    verified = memory_seed_module._verify_checkpoint(
        checkpoint_dir=scanner_delta.checkpoint_dir,
        source_artifact_root=scanner_delta.source_artifact_root,
        expected_manifest_hash=scanner_delta.expected_manifest_hash,
    )
    memory_seed_module._verify_recovery_acceptance(
        delta=scanner_delta,
        checkpoint=verified,
    )


def test_checkpoint_rebase_rejects_infrastructure_terminal_delta(tmp_path: Path) -> None:
    infra_delta = _recovery_delta_fixture(
        tmp_path / "infra-delta",
        status=EpisodeStatus.INFRA_ERROR,
    )
    verified = memory_seed_module._verify_checkpoint(
        checkpoint_dir=infra_delta.checkpoint_dir,
        source_artifact_root=infra_delta.source_artifact_root,
        expected_manifest_hash=infra_delta.expected_manifest_hash,
    )
    with pytest.raises(MemorySeedError, match="unaccepted Episode terminal state"):
        memory_seed_module._verify_recovery_acceptance(
            delta=infra_delta,
            checkpoint=verified,
        )


def test_checkpoint_rebase_keeps_latest_formal_and_replays_recovery_delta_once(
    tmp_path: Path,
) -> None:
    formal_store = SQLiteEventStore(tmp_path / "formal.sqlite")
    formal_artifacts = FilesystemArtifactStore(tmp_path / "formal-artifacts")
    formal_entry = make_memory_entry(content="formal-base")
    formal_refs = _put_entry_artifacts(formal_artifacts, content="formal-base")
    formal_embedding = make_embedding_payload()
    with formal_store.transaction("formal-base") as txn:
        txn.start_run(make_run(), operation_id="formal:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="formal:episode-1", wall_time=WALL_TIME)
        for ref in formal_refs:
            txn.register_artifact(ref)
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="formal:memory-1",
            wall_time=WALL_TIME,
            entries=[formal_entry],
            retrieval_keys=[make_retrieval_key(embedding_ref=formal_embedding.ref.embedding_ref)],
            embeddings=[formal_embedding],
            status_changes=[make_status(status=MemoryStatus.ACTIVE, reason="created")],
        )
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-1",
            operation_id="formal:utility-1",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.75, visits=3)],
        )
    formal_v1 = export_checkpoint(
        formal_store,
        run_id="run-1",
        export_dir=tmp_path / "formal-v1",
        wall_time=WALL_TIME,
    )

    recovery_evidence = tmp_path / "recovery-evidence"
    recovery_evidence.mkdir()
    recovery_store = SQLiteEventStore(recovery_evidence / "events.sqlite")
    recovery_artifacts = FilesystemArtifactStore(recovery_evidence / "artifacts")
    with recovery_store.transaction("recovery-run") as txn:
        txn.start_run(make_run("recovery-1"), operation_id="recovery:run", wall_time=WALL_TIME)
    apply_checkpoint_memory_seed(
        store=recovery_store,
        artifacts=recovery_artifacts,
        run_id="recovery-1",
        index_config=_index("recovery-1"),
        seed=CheckpointMemorySeed(
            formal_v1.export_dir,
            tmp_path / "formal-artifacts",
            _checkpoint_hash(formal_v1.export_dir),
        ),
        wall_time=WALL_TIME,
    )
    imported_id = str(recovery_store.list_memory_entries("recovery-1")[0].memory_id)
    recovery_entry = make_memory_entry(
        memory_id="recovery-memory",
        content="recovery-delta",
        namespace="recovery-1",
        episode_id="recovery-ep",
    )
    recovery_refs = _put_entry_artifacts(recovery_artifacts, content="recovery-delta")
    recovery_embedding = make_embedding_payload("recovery-embedding", [0.0, 1.0, 0.0])
    with recovery_store.transaction("recovery-learning") as txn:
        txn.open_episode(
            make_episode("recovery-ep", "recovery-1"),
            operation_id="recovery:episode",
            wall_time=WALL_TIME,
        )
        txn.append_event(
            Event(
                event_id=EventId("recovery-credit-event"),
                operation_id=OperationId("recovery:credit"),
                event_type=EventType.CREDITS_ASSIGNED,
                run_id="recovery-1",
                episode_id="recovery-ep",
                wall_time=WALL_TIME,
                payload={
                    "credits": [
                        {
                            "memory_id": imported_id,
                            "credit_weight": 1.0,
                            "reward_component": 1.0,
                            "reason": "injected_uniform",
                        }
                    ],
                    "reward": 1.0,
                },
            )
        )
        txn.commit_utilities(
            run_id="recovery-1",
            episode_id="recovery-ep",
            operation_id="recovery:utility",
            wall_time=WALL_TIME,
            estimates=[make_utility(imported_id, value=0.775, visits=4)],
        )
        for ref in recovery_refs:
            txn.register_artifact(ref)
        txn.commit_memories(
            run_id="recovery-1",
            episode_id="recovery-ep",
            operation_id="recovery:memory",
            wall_time=WALL_TIME,
            entries=[recovery_entry],
            retrieval_keys=[
                make_retrieval_key(
                    key_id="recovery-key",
                    memory_id="recovery-memory",
                    namespace="recovery-1",
                    embedding_ref=recovery_embedding.ref.embedding_ref,
                )
            ],
            embeddings=[recovery_embedding],
            status_changes=[
                make_status(
                    memory_id="recovery-memory",
                    status=MemoryStatus.ACTIVE,
                    reason="created",
                )
            ],
        )
        txn.append_event(
            Event(
                event_id=EventId("recovery-completeness-event"),
                operation_id=OperationId("recovery:completeness"),
                event_type=EventType.LOG_COMPLETENESS_VALIDATED,
                run_id="recovery-1",
                episode_id="recovery-ep",
                wall_time=WALL_TIME,
                payload={"ok": True, "issues": []},
            )
        )
        txn.complete_episode(
            "recovery-ep",
            EpisodeStatus.COMPLETE,
            run_id="recovery-1",
            operation_id="recovery:complete",
            wall_time=WALL_TIME,
        )
    recovery_checkpoint = export_checkpoint(
        recovery_store,
        run_id="recovery-1",
        export_dir=recovery_evidence / "checkpoints" / "recovery-checkpoint",
        wall_time=WALL_TIME,
    )
    recovery_store.close()
    recovery_acceptance = _seal_recovery_acceptance(
        evidence_root=recovery_evidence,
        checkpoint_dir=recovery_checkpoint.export_dir,
        source_run_id="recovery-1",
        terminal_statuses=["complete"],
    )

    new_formal_entry = make_memory_entry(
        memory_id="formal-new",
        content="formal-new",
        episode_id="ep-2",
    )
    new_formal_refs = _put_entry_artifacts(formal_artifacts, content="formal-new")
    new_formal_embedding = make_embedding_payload("formal-new-embedding", [0.0, 0.0, 1.0])
    with formal_store.transaction("formal-advance") as txn:
        txn.open_episode(
            make_episode("ep-2", index=1),
            operation_id="formal:episode-2",
            wall_time=WALL_TIME,
        )
        for ref in new_formal_refs:
            txn.register_artifact(ref)
        txn.commit_memories(
            run_id="run-1",
            episode_id="ep-2",
            operation_id="formal:memory-2",
            wall_time=WALL_TIME,
            entries=[new_formal_entry],
            retrieval_keys=[
                make_retrieval_key(
                    key_id="formal-new-key",
                    memory_id="formal-new",
                    embedding_ref=new_formal_embedding.ref.embedding_ref,
                )
            ],
            embeddings=[new_formal_embedding],
            status_changes=[
                make_status(
                    memory_id="formal-new",
                    status=MemoryStatus.ACTIVE,
                    reason="created",
                )
            ],
        )
        txn.commit_utilities(
            run_id="run-1",
            episode_id="ep-2",
            operation_id="formal:utility-2",
            wall_time=WALL_TIME,
            estimates=[make_utility(value=0.9, visits=4)],
        )
    formal_v2 = export_checkpoint(
        formal_store,
        run_id="run-1",
        export_dir=tmp_path / "formal-v2",
        wall_time=WALL_TIME,
    )
    formal_store.close()
    formal_before = {
        "sqlite": hashlib.sha256((tmp_path / "formal.sqlite").read_bytes()).hexdigest(),
        **{
            f"formal-v2/{name}": digest
            for name, digest in _tree_hashes(formal_v2.export_dir).items()
        },
    }

    target = SQLiteEventStore(tmp_path / "target.sqlite")
    target_artifacts = FilesystemArtifactStore(tmp_path / "target-artifacts")
    with target.transaction("target-run") as txn:
        txn.start_run(make_run("recovery-next"), operation_id="target:run", wall_time=WALL_TIME)
    seed = CheckpointMemorySeed(
        formal_v2.export_dir,
        tmp_path / "formal-artifacts",
        _checkpoint_hash(formal_v2.export_dir),
        recovery_deltas=(
            CheckpointMemoryDelta(
                recovery_checkpoint.export_dir,
                recovery_evidence / "artifacts",
                _checkpoint_hash(recovery_checkpoint.export_dir),
                acceptance=recovery_acceptance,
            ),
        ),
        utility_rebase=MemoryUtilityRebaseConfig(alpha=0.1, initial_value=0.5),
    )
    first = apply_checkpoint_memory_seed(
        store=target,
        artifacts=target_artifacts,
        run_id="recovery-next",
        index_config=_index("recovery-next"),
        seed=seed,
        wall_time=WALL_TIME,
    )
    second = apply_checkpoint_memory_seed(
        store=target,
        artifacts=target_artifacts,
        run_id="recovery-next",
        index_config=_index("recovery-next"),
        seed=seed,
        wall_time=WALL_TIME,
    )

    assert first == second
    assert first.memory_count == 3
    assert first.recovery_checkpoint_manifest_hashes == (
        _checkpoint_hash(recovery_checkpoint.export_dir),
    )
    view = build_memory_view(target, "recovery-next")
    assert {entry.payload_ref for entry in view.entries} == {
        formal_entry.payload_ref,
        new_formal_entry.payload_ref,
        recovery_entry.payload_ref,
    }
    assert len(view.retrieval_keys) == 3
    index = ExactReferenceIndex(
        keys=view.retrieval_keys,
        active_ids=target.list_active_memory_ids("recovery-next"),
        vector_source=target,
        config=_index("recovery-next"),
    )
    entry_by_id = {str(entry.memory_id): entry for entry in view.entries}
    formal_hit = index.search([0.0, 0.0, 1.0], 1)[0]
    recovery_hit = index.search([0.0, 1.0, 0.0], 1)[0]
    assert entry_by_id[formal_hit.memory_id].payload_ref == new_formal_entry.payload_ref
    assert entry_by_id[recovery_hit.memory_id].payload_ref == recovery_entry.payload_ref
    rebased_formal = next(
        entry for entry in view.entries if entry.payload_ref == formal_entry.payload_ref
    )
    rebased_utility = target.get_utility(
        str(rebased_formal.memory_id), "monte_carlo", "v1", "global"
    )
    assert rebased_utility is not None
    assert rebased_utility.value == pytest.approx(0.91)
    assert rebased_utility.visits == 5
    assert (
        sum(
            envelope.event_type is EventType.MEMORY_BANK_SEEDED for envelope in target.iter_events()
        )
        == 1
    )
    assert validate_store(target).ok
    assert replay_store(target) == target.read_projection_snapshot()
    target.close()

    formal_after = {
        "sqlite": hashlib.sha256((tmp_path / "formal.sqlite").read_bytes()).hexdigest(),
        **{
            f"formal-v2/{name}": digest
            for name, digest in _tree_hashes(formal_v2.export_dir).items()
        },
    }
    assert formal_after == formal_before
