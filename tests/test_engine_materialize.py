"""Command materialization: deterministic CAS/domain rows, stable ids."""

from __future__ import annotations

import hashlib

import pytest

from conftest import WALL_TIME, fake_hash, make_episode, make_run
from memrl.contracts.memory import MemoryCommand, MemoryDraft
from memrl.domain.memory import (
    MemoryProvenance,
    MemoryStatus,
)
from memrl.engine.materialize import (
    DEFAULT_KEY_TYPE,
    MaterializationError,
    materialize_commands,
)
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.storage.vectors import encode_vector
from memrl.testing.embeddings import HashEmbedder


def _provenance(episode_id: str = "ep-1") -> MemoryProvenance:
    return MemoryProvenance(
        suite_id="synthetic",  # type: ignore[arg-type]
        instance_id="inst-1",  # type: ignore[arg-type]
        episode_id=episode_id,
        event_range=(1, 5),
        outcome_ref=None,
    )


def _draft(
    payload: str = "payload text",
    searchable: str = "searchable text",
    renderable: str = "renderable text",
    namespace: str = "run-1",
    kind: str = "episode",
) -> MemoryDraft:
    return MemoryDraft(
        kind=kind,
        namespace=namespace,
        payload_text=payload,
        searchable_text=searchable,
        renderable_text=renderable,
    )


def _materialize(
    artifacts: FilesystemArtifactStore,
    commands: list[MemoryCommand],
    *,
    episode_id: str = "ep-1",
):
    return materialize_commands(
        commands,
        embedder=HashEmbedder(dimension=8),
        index_version="exact_v1",
        artifact_store=artifacts,
        provenance=_provenance(episode_id),
    )


def test_add_entry_produces_cas_views_and_domain_rows(
    artifacts: FilesystemArtifactStore,
) -> None:
    out = _materialize(artifacts, [MemoryCommand(command="add_entry", draft=_draft())])
    assert len(out.entries) == 1
    assert len(out.retrieval_keys) == 1
    assert len(out.embeddings) == 1
    assert len(out.status_changes) == 1
    assert len(out.artifacts) == 3

    entry = out.entries[0]
    # View refs are the CAS addresses of the exact view texts.
    assert artifacts.get(entry.payload_ref) == b"payload text"
    assert artifacts.get(entry.searchable_view_ref) == b"searchable text"
    assert artifacts.get(entry.renderable_view_ref) == b"renderable text"
    # memory_id == content_hash, both 64-hex.
    assert entry.memory_id == entry.content_hash
    assert len(entry.memory_id) == 64
    assert entry.kind.value == "episode"
    assert entry.namespace == "run-1"
    assert entry.provenance == _provenance()
    assert entry.created_seq == 0  # store-stamped later

    key = out.retrieval_keys[0]
    assert key.memory_id == entry.memory_id
    assert key.key_type == DEFAULT_KEY_TYPE
    assert key.index_version == "exact_v1"
    assert key.text_ref == entry.searchable_view_ref
    assert key.embedding_ref == out.embeddings[0].ref.embedding_ref

    status = out.status_changes[0]
    assert status.status is MemoryStatus.ACTIVE
    assert status.updated_seq == 0
    assert status.event_id == "pending"  # store-stamped later


def test_embedding_derivation_is_content_addressed(
    artifacts: FilesystemArtifactStore,
) -> None:
    embedder = HashEmbedder(dimension=8)
    out = _materialize(artifacts, [MemoryCommand(command="add_entry", draft=_draft())])
    payload = out.embeddings[0]
    vector = embedder.embed("searchable text")
    assert payload.vector == vector
    expected_vector_hash = hashlib.sha256(encode_vector(vector, "f4")).hexdigest()
    assert payload.ref.vector_hash == expected_vector_hash
    assert payload.ref.model_id == embedder.model_id
    assert payload.ref.model_version == embedder.model_version
    assert payload.ref.dimension == 8
    assert payload.ref.dtype == "f4"
    assert payload.ref.normalized is True


def test_equal_view_texts_share_one_artifact_schema(
    artifacts: FilesystemArtifactStore,
) -> None:
    out = _materialize(
        artifacts,
        [MemoryCommand(command="add_entry", draft=_draft("same", "same", "same"))],
    )
    assert len({ref.sha256 for ref in out.artifacts}) == 1
    assert len({ref.artifact_schema for ref in out.artifacts}) == 1


def test_existing_content_is_skipped_before_projection_commit(
    artifacts: FilesystemArtifactStore,
) -> None:
    command = MemoryCommand(command="add_entry", draft=_draft())
    first = _materialize(artifacts, [command])
    skipped = materialize_commands(
        [command],
        embedder=HashEmbedder(dimension=8),
        index_version="exact_v1",
        artifact_store=artifacts,
        provenance=_provenance("later-episode"),
        existing_memory_ids=[str(first.entries[0].memory_id)],
    )
    assert skipped.entries == []
    assert skipped.retrieval_keys == []
    assert skipped.embeddings == []
    assert skipped.status_changes == []


def test_deterministic_rematerialization(artifacts: FilesystemArtifactStore) -> None:
    commands = [MemoryCommand(command="add_entry", draft=_draft())]
    first = _materialize(artifacts, commands)
    second = _materialize(artifacts, commands)
    assert first == second
    assert first.entries[0].memory_id == second.entries[0].memory_id
    assert first.retrieval_keys[0].retrieval_key_id == second.retrieval_keys[0].retrieval_key_id


def test_namespace_and_content_change_identity(artifacts: FilesystemArtifactStore) -> None:
    base = _materialize(artifacts, [MemoryCommand(command="add_entry", draft=_draft())])
    other_ns = _materialize(
        artifacts,
        [MemoryCommand(command="add_entry", draft=_draft(namespace="run-2"))],
    )
    assert base.entries[0].memory_id != other_ns.entries[0].memory_id
    other_text = _materialize(
        artifacts,
        [MemoryCommand(command="add_entry", draft=_draft(payload="different"))],
    )
    assert base.entries[0].memory_id != other_text.entries[0].memory_id
    # Same searchable text => same embedding identity despite different payload.
    assert base.embeddings[0].ref.embedding_ref == other_text.embeddings[0].ref.embedding_ref
    # But retrieval key ids differ because the memory id differs.
    assert base.retrieval_keys[0].retrieval_key_id != other_text.retrieval_keys[0].retrieval_key_id


def test_add_retrieval_key_targets_existing_memory(
    artifacts: FilesystemArtifactStore,
) -> None:
    existing_id = fake_hash("existing-memory")
    out = _materialize(
        artifacts,
        [
            MemoryCommand(
                command="add_retrieval_key",
                source_id=existing_id,  # type: ignore[arg-type]
                draft=_draft(searchable="alternate view"),
            )
        ],
    )
    assert out.entries == []
    assert len(out.retrieval_keys) == 1
    key = out.retrieval_keys[0]
    assert key.memory_id == existing_id
    assert key.namespace == "run-1"
    # CAS holds the alternate searchable view.
    assert artifacts.get(key.text_ref) == b"alternate view"  # type: ignore[arg-type]


def test_relation_and_status_commands(artifacts: FilesystemArtifactStore) -> None:
    out = _materialize(
        artifacts,
        [
            MemoryCommand(
                command="add_relation",
                source_id=fake_hash("a"),  # type: ignore[arg-type]
                relation="supports",
                target_id=fake_hash("b"),  # type: ignore[arg-type]
            ),
            MemoryCommand(
                command="supersede",
                source_id=fake_hash("a"),  # type: ignore[arg-type]
                reason="merged into b",
            ),
            MemoryCommand(
                command="tombstone",
                source_id=fake_hash("c"),  # type: ignore[arg-type]
                reason="stale",
            ),
        ],
    )
    assert out.entries == []
    assert len(out.relations) == 1
    relation = out.relations[0]
    assert relation.relation == "supports"
    assert relation.created_seq == 0
    assert [s.status for s in out.status_changes] == [
        MemoryStatus.SUPERSEDED,
        MemoryStatus.TOMBSTONED,
    ]
    assert out.status_changes[0].reason == "merged into b"


def test_malformed_commands_fail_closed(artifacts: FilesystemArtifactStore) -> None:
    with pytest.raises(MaterializationError, match="requires a draft"):
        _materialize(artifacts, [MemoryCommand(command="add_entry")])
    with pytest.raises(MaterializationError, match="requires source_id"):
        _materialize(artifacts, [MemoryCommand(command="tombstone")])
    with pytest.raises(MaterializationError, match="requires relation and target_id"):
        _materialize(
            artifacts,
            [MemoryCommand(command="add_relation", source_id=fake_hash("a"))],  # type: ignore[arg-type]
        )
    with pytest.raises(MaterializationError, match="unknown memory kind"):
        _materialize(
            artifacts,
            [MemoryCommand(command="add_entry", draft=_draft(kind="bogus"))],
        )
    with pytest.raises(MaterializationError, match="requires source_id"):
        _materialize(
            artifacts,
            [MemoryCommand(command="add_retrieval_key", draft=_draft())],
        )


def test_contradictory_command_fields_fail_closed(
    artifacts: FilesystemArtifactStore,
) -> None:
    with pytest.raises(MaterializationError, match="contradictory fields"):
        _materialize(
            artifacts,
            [
                MemoryCommand(
                    command="add_entry",
                    draft=_draft(),
                    source_id=fake_hash("unexpected"),  # type: ignore[arg-type]
                )
            ],
        )
    with pytest.raises(MaterializationError, match="contradictory fields"):
        _materialize(
            artifacts,
            [
                MemoryCommand(
                    command="tombstone",
                    source_id=fake_hash("existing"),  # type: ignore[arg-type]
                    draft=_draft(),
                )
            ],
        )


def test_normalization_must_be_declared_or_explicit(
    artifacts: FilesystemArtifactStore,
) -> None:
    class UndeclaredEmbedder:
        model_id = "unknown"
        model_version = "v1"
        dimension = 2
        dtype = "f4"

        def embed(self, text: str) -> list[float]:
            return [1.0, 0.0]

    with pytest.raises(MaterializationError, match="normalization"):
        materialize_commands(
            [MemoryCommand(command="add_entry", draft=_draft())],
            embedder=UndeclaredEmbedder(),  # type: ignore[arg-type]
            index_version="exact_v1",
            artifact_store=artifacts,
            provenance=_provenance(),
        )


def test_embedder_dimension_mismatch_fails_closed(
    artifacts: FilesystemArtifactStore,
) -> None:
    class BadEmbedder(HashEmbedder):
        def embed(self, text: str) -> list[float]:
            return [1.0, 2.0]  # wrong dimension (declared 8)

    with pytest.raises(MaterializationError, match="dimension"):
        materialize_commands(
            [MemoryCommand(command="add_entry", draft=_draft())],
            embedder=BadEmbedder(dimension=8),
            index_version="exact_v1",
            artifact_store=artifacts,
            provenance=_provenance(),
        )


def test_materialize_commit_resume_outbox_and_replay_smoke(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:episode", wall_time=WALL_TIME)

    materialized = _materialize(
        artifacts,
        [MemoryCommand(command="add_entry", draft=_draft("same", "same", "same"))],
    )
    kwargs = {
        "run_id": "run-1",
        "episode_id": "ep-1",
        "operation_id": "op:materialized-memory",
        "wall_time": WALL_TIME,
        "entries": materialized.entries,
        "retrieval_keys": materialized.retrieval_keys,
        "embeddings": materialized.embeddings,
        "relations": materialized.relations,
        "status_changes": materialized.status_changes,
    }
    with store.transaction("memory") as txn:
        for ref in materialized.artifacts:
            txn.register_artifact(ref)
        first = txn.commit_memories(**kwargs)  # type: ignore[arg-type]
    with store.transaction("resume") as txn:
        for ref in materialized.artifacts:
            txn.register_artifact(ref)
        second = txn.commit_memories(**kwargs)  # type: ignore[arg-type]

    assert second == first
    assert len(store.list_memory_entries("run-1")) == 1
    assert len(store.list_undrained_outbox()) == 1
    assert replay_store(store) == store.read_projection_snapshot()
    report = validate_store(store)
    assert report.ok, report.issues


def test_materializer_writes_only_cas_not_sqlite(
    artifacts: FilesystemArtifactStore,
) -> None:
    # The materializer receives no store handle at all; prove the CAS side
    # effects are exactly the view artifacts it reports.
    out = _materialize(artifacts, [MemoryCommand(command="add_entry", draft=_draft())])
    for ref in out.artifacts:
        assert artifacts.exists(ref.sha256)
        assert artifacts.verify(ref.sha256)
