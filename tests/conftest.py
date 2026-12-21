"""Shared test fixtures and deterministic builders."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from memrl.contracts.memory import MemoryView, PipelineContext
from memrl.domain.episode import (
    DecisionPoint,
    Episode,
    EpisodeId,
    EpisodeSpec,
    EpisodeStatus,
    Run,
    RunId,
)
from memrl.domain.memory import (
    EmbeddingRef,
    Lineage,
    MemoryEntry,
    MemoryId,
    MemoryKind,
    MemoryProvenance,
    MemoryStatus,
    MemoryStatusProjection,
    RetrievalKey,
    RetrievalKeyId,
    UtilityEstimate,
)
from memrl.domain.outcome import (
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.payloads import EmbeddingPayload
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.storage.vectors import encode_vector

WALL_TIME = datetime(2026, 7, 30, 12, 0, 0, tzinfo=timezone.utc)


def fake_hash(seed: str) -> str:
    """Deterministic 64-char hex digest for tests."""
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def make_run(run_id: str = "run-1") -> Run:
    return Run(
        run_id=RunId(run_id),
        experiment_id="exp-1",
        arm_id="A",
        replicate_index=0,
        config_resolved_hash=fake_hash(f"config:{run_id}"),
    )


def make_episode(episode_id: str = "ep-1", run_id: str = "run-1", index: int = 0) -> Episode:
    return Episode(
        episode_id=EpisodeId(episode_id),
        spec=EpisodeSpec(
            run_id=RunId(run_id),
            suite_id="synthetic",  # type: ignore[arg-type]
            instance_id="inst-1",  # type: ignore[arg-type]
            epoch_index=0,
            episode_index=index,
            seed=42,
        ),
        status=EpisodeStatus.OPEN,
        opened_seq=0,  # stamped by the store
    )


def make_decision_point(
    dp_id: str = "dp-1", episode_id: str = "ep-1", ordinal: int = 0
) -> DecisionPoint:
    return DecisionPoint(
        decision_point_id=dp_id,  # type: ignore[arg-type]
        episode_id=EpisodeId(episode_id),
        kind="episode_start",
        ordinal=ordinal,
        opened_seq=0,  # stamped by the store
    )


def make_memory_entry(
    memory_id: str = "mem-1",
    content: str = "capsule text",
    namespace: str = "run-1",
    episode_id: str = "ep-1",
) -> MemoryEntry:
    return MemoryEntry(
        memory_id=MemoryId(memory_id),
        kind=MemoryKind.EPISODE,
        namespace=namespace,
        payload_ref=fake_hash(f"payload:{content}"),
        searchable_view_ref=fake_hash(f"searchable:{content}"),
        renderable_view_ref=fake_hash(f"renderable:{content}"),
        provenance=MemoryProvenance(
            suite_id="synthetic",  # type: ignore[arg-type]
            instance_id="inst-1",  # type: ignore[arg-type]
            episode_id=episode_id,
            event_range=(1, 2),
            outcome_ref=None,
        ),
        lineage=Lineage(),
        created_seq=0,  # stamped by the store
        content_hash=fake_hash(f"content:{content}"),  # type: ignore[arg-type]
    )


def make_retrieval_key(
    key_id: str = "key-1",
    memory_id: str = "mem-1",
    namespace: str = "run-1",
    embedding_ref: str | None = None,
) -> RetrievalKey:
    return RetrievalKey(
        retrieval_key_id=RetrievalKeyId(key_id),
        memory_id=MemoryId(memory_id),
        namespace=namespace,
        key_type="intent_embedding",
        text_ref=None,
        embedding_ref=embedding_ref,
        index_version="exact_v1",
        created_seq=0,  # stamped by the store
    )


def make_embedding_payload(
    embedding_ref: str = "emb-1",
    vector: list[float] | None = None,
    dtype: str = "f4",
) -> EmbeddingPayload:
    vec = vector if vector is not None else [1.0, 0.0, 0.0]
    return EmbeddingPayload(
        ref=EmbeddingRef(
            embedding_ref=fake_hash(f"embedding:{embedding_ref}"),
            model_id="mock-embedder",
            model_version="1.0",
            dimension=len(vec),
            dtype=dtype,
            normalized=False,
            vector_hash=hashlib.sha256(encode_vector(vec, dtype)).hexdigest(),  # type: ignore[arg-type]
            created_seq=0,  # stamped by the store
        ),
        index_version="exact_v1",
        vector=vec,
    )


def make_utility(memory_id: str = "mem-1", value: float = 0.0, visits: int = 0) -> UtilityEstimate:
    return UtilityEstimate(
        memory_id=MemoryId(memory_id),
        learner_id="monte_carlo",
        learner_version="v1",
        context_key="global",
        value=value,
        visits=visits,
        state_json="",
        updated_seq=0,  # stamped by the store
    )


def make_status(
    memory_id: str = "mem-1",
    status: MemoryStatus = MemoryStatus.SUPERSEDED,
    reason: str = "merged",
) -> MemoryStatusProjection:
    return MemoryStatusProjection(
        memory_id=MemoryId(memory_id),
        status=status,
        reason=reason,
        event_id="placeholder",  # stamped by the store
        updated_seq=0,  # stamped by the store
    )


def make_outcome(
    episode_id: str = "ep-1",
    failure_class: FailureClass = FailureClass.SUCCESS,
    task_status: TaskStatus = TaskStatus.PASS,
    task_metrics: dict[str, float] | None = None,
) -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref=OutcomeRef(fake_hash(f"outcome:{episode_id}")),
        episode_id=episode_id,
        task_status=task_status,
        failure_class=failure_class,
        task_metrics=dict(task_metrics or {}),
    )


def make_context(
    namespace: str = "run-1",
    query_text: str = "intent text",
    episode_id: str = "ep-1",
    metadata: dict[str, object] | None = None,
) -> PipelineContext:
    return PipelineContext(
        run_id="run-1",
        episode_id=episode_id,
        namespace=namespace,
        query_text=query_text,
        metadata=dict(metadata or {}),
    )


def make_memory_view(
    entries: tuple[MemoryEntry, ...] = (),
    keys: tuple[RetrievalKey, ...] = (),
    utilities: tuple[UtilityEstimate, ...] = (),
    active_ids: tuple[str, ...] | None = None,
) -> MemoryView:
    ids = active_ids if active_ids is not None else tuple(str(e.memory_id) for e in entries)
    return MemoryView(
        entries=entries,
        retrieval_keys=keys,
        utilities=utilities,
        active_ids=ids,  # type: ignore[arg-type]
    )


class FakeEmbedder:
    """Deterministic QueryEmbedder with per-text fixed vectors."""

    def __init__(
        self,
        vectors: dict[str, list[float]] | None = None,
        default: list[float] | None = None,
        dimension: int = 2,
        dtype: str = "f4",
    ) -> None:
        self._vectors = vectors or {}
        self._default = default if default is not None else [1.0] + [0.0] * (dimension - 1)
        self._dimension = dimension
        self._dtype = dtype

    @property
    def model_id(self) -> str:
        return "mock-embedder"

    @property
    def model_version(self) -> str:
        return "1.0"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def dtype(self) -> str:
        return self._dtype

    def embed(self, text: str) -> list[float]:
        return list(self._vectors.get(text, self._default))


class DictVectorSource:
    """In-memory embedding projection source."""

    def __init__(self, embeddings: dict[str, tuple[EmbeddingRef, list[float]]]) -> None:
        self._embeddings = embeddings

    def get_embedding(self, embedding_ref: str) -> tuple[EmbeddingRef, list[float]] | None:
        return self._embeddings.get(embedding_ref)


class DictTextSource:
    """In-memory artifact text source (byte-oriented like the CAS)."""

    def __init__(self, texts: dict[str, str]) -> None:
        self._texts = texts

    def get(self, sha256: str) -> bytes:
        return self._texts[sha256].encode("utf-8")


@pytest.fixture
def store(tmp_path: Path) -> SQLiteEventStore:
    s = SQLiteEventStore(tmp_path / "events.sqlite")
    yield s  # type: ignore[misc]
    s.close()


@pytest.fixture
def artifacts(tmp_path: Path) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(tmp_path / "artifacts")
