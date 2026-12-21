"""Deterministic projection fold over the canonical event stream.

``apply_envelope`` is the single definition of how each projection-bearing
event type mutates state. The SQLite commit path, checkpoint export
validation and replay all route through it via a ``ProjectionWriter``, so
commit-time projections and offline replay cannot diverge in semantics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from memrl.domain.base import canonical_json
from memrl.domain.episode import (
    DecisionPoint,
    Episode,
    EpisodeStatus,
    Run,
    is_legal_episode_close,
)
from memrl.domain.events import EventEnvelope, EventType
from memrl.domain.memory import (
    EmbeddingRef,
    MemoryEntry,
    MemoryRelation,
    MemoryStatusProjection,
    RetrievalKey,
    UtilityEstimate,
)
from memrl.storage.errors import StoreError
from memrl.storage.payloads import (
    BudgetConsumedPayload,
    BudgetEventRecord,
    CheckpointWrittenPayload,
    DecisionPointOpenedPayload,
    EpisodeCompletedPayload,
    EpisodePreparedPayload,
    MemoriesCommittedPayload,
    MemoryBankSeededPayload,
    RetrievalDecisionPayload,
    RunStartedPayload,
    UtilitiesUpdatedPayload,
)
from memrl.storage.vectors import decode_vector, encode_vector

UtilityKey = tuple[str, str, str, str]


@runtime_checkable
class ProjectionWriter(Protocol):
    """Target of the projection fold (SQLite rows or in-memory snapshot)."""

    def put_run(self, run: Run, created_seq: int) -> None: ...
    def put_episode(self, episode: Episode) -> None: ...
    def close_episode(self, episode_id: str, status: EpisodeStatus, closed_seq: int) -> None: ...
    def put_decision_point(self, decision_point: DecisionPoint) -> None: ...
    def put_retrieval_decision(
        self, decision_point_id: str, seq: int, kind: str, record: dict[str, Any]
    ) -> None: ...
    def put_memory_entry(self, entry: MemoryEntry) -> None: ...
    def put_retrieval_key(self, key: RetrievalKey) -> None: ...
    def put_embedding(self, ref: EmbeddingRef, vector: Sequence[float]) -> None: ...
    def put_relation(self, relation: MemoryRelation) -> None: ...
    def put_memory_status(self, status: MemoryStatusProjection) -> None: ...
    def put_utility(self, estimate: UtilityEstimate) -> None: ...
    def put_checkpoint(self, payload: CheckpointWrittenPayload) -> None: ...
    def put_budget_event(self, record: BudgetEventRecord) -> None: ...


def same_memory_entry(a: MemoryEntry, b: MemoryEntry) -> bool:
    """Entry equality ignoring ``created_seq`` (first commit wins on dedupe)."""
    return a.model_copy(update={"created_seq": b.created_seq}) == b


def same_retrieval_key(a: RetrievalKey, b: RetrievalKey) -> bool:
    """Retrieval-key equality ignoring ``created_seq`` (first commit wins).

    ``created_seq`` is store-stamped bookkeeping; every other field is
    immutable identity/metadata and must match on dedupe. Used identically
    by the live SQL writer and replay so the two paths cannot diverge.
    """
    return a.model_copy(update={"created_seq": b.created_seq}) == b


def same_embedding_ref(a: EmbeddingRef, b: EmbeddingRef) -> bool:
    """Embedding-ref equality ignoring ``created_seq`` (first commit wins).

    All reproducibility metadata (model id/version, dimension, dtype,
    normalization) and the content hash are immutable and must match on
    dedupe; ``created_seq`` is store-stamped bookkeeping. Used identically
    by the live SQL writer and replay.
    """
    return a.model_copy(update={"created_seq": b.created_seq}) == b


_RETRIEVAL_KIND_BY_EVENT = {
    EventType.CANDIDATES_RECALLED: "candidates_recalled",
    EventType.MEMORIES_SELECTED: "memories_selected",
    EventType.MEMORY_CONTEXT_RENDERED: "memory_context_rendered",
}


def apply_envelope(writer: ProjectionWriter, envelope: EventEnvelope) -> None:
    """Fold one canonical event into a projection writer.

    Fail-closed: payloads that do not match their typed schema raise
    ``pydantic.ValidationError``; conflicting duplicates raise
    ``StoreError``.
    """
    # Payloads arrive as parsed JSON; validate through pydantic's JSON mode
    # so JSON-native forms (enum values, ISO datetimes, arrays-as-tuples)
    # round-trip while strict-mode semantics are preserved.
    raw = canonical_json(envelope.event.payload)
    event_type = envelope.event_type

    if event_type is EventType.RUN_STARTED:
        run_started = RunStartedPayload.model_validate_json(raw)
        writer.put_run(run_started.run, envelope.seq)
    elif event_type is EventType.EPISODE_PREPARED:
        prepared = EpisodePreparedPayload.model_validate_json(raw)
        writer.put_episode(prepared.episode)
    elif event_type is EventType.EPISODE_COMPLETED:
        completed = EpisodeCompletedPayload.model_validate_json(raw)
        writer.close_episode(completed.episode_id, completed.status, envelope.seq)
    elif event_type is EventType.DECISION_POINT_OPENED:
        opened = DecisionPointOpenedPayload.model_validate_json(raw)
        writer.put_decision_point(opened.decision_point)
    elif event_type in _RETRIEVAL_KIND_BY_EVENT:
        decision = RetrievalDecisionPayload.model_validate_json(raw)
        writer.put_retrieval_decision(
            decision.decision_point_id,
            envelope.seq,
            _RETRIEVAL_KIND_BY_EVENT[event_type],
            decision.record,
        )
    elif event_type in (EventType.MEMORIES_COMMITTED, EventType.MEMORY_BANK_SEEDED):
        committed = (
            MemoriesCommittedPayload.model_validate_json(raw)
            if event_type is EventType.MEMORIES_COMMITTED
            else MemoryBankSeededPayload.model_validate_json(raw)
        )
        for entry in committed.entries:
            writer.put_memory_entry(entry)
        for key in committed.retrieval_keys:
            writer.put_retrieval_key(key)
        for embedding in committed.embeddings:
            writer.put_embedding(embedding.ref, embedding.vector)
        for relation in committed.relations:
            writer.put_relation(relation)
        for status in committed.status_changes:
            writer.put_memory_status(status)
        if isinstance(committed, MemoryBankSeededPayload):
            for estimate in committed.utilities:
                writer.put_utility(estimate)
    elif event_type is EventType.UTILITIES_UPDATED:
        updated = UtilitiesUpdatedPayload.model_validate_json(raw)
        for estimate in updated.estimates:
            writer.put_utility(estimate)
    elif event_type is EventType.CHECKPOINT_WRITTEN:
        checkpoint = CheckpointWrittenPayload.model_validate_json(raw)
        writer.put_checkpoint(checkpoint)
    elif event_type is EventType.BUDGET_CONSUMED:
        consumed = BudgetConsumedPayload.model_validate_json(raw)
        writer.put_budget_event(
            BudgetEventRecord(
                seq=envelope.seq,
                run_id=envelope.event.run_id,
                episode_id=consumed.episode_id,
                kind=consumed.kind,
                amount=consumed.amount,
                unit=consumed.unit,
                operation_key=consumed.operation_key,
                detail=consumed.detail,
            )
        )
    # All other event types are audit-only records.


@dataclass
class ProjectionSnapshot:
    """In-memory projection state. Equality is full structural equality."""

    runs: dict[str, Run] = field(default_factory=dict)
    run_created_seq: dict[str, int] = field(default_factory=dict)
    episodes: dict[str, Episode] = field(default_factory=dict)
    decision_points: dict[str, DecisionPoint] = field(default_factory=dict)
    retrieval_decisions: dict[tuple[str, int], tuple[str, dict[str, Any]]] = field(
        default_factory=dict
    )
    memory_entries: dict[str, MemoryEntry] = field(default_factory=dict)
    retrieval_keys: dict[str, RetrievalKey] = field(default_factory=dict)
    embeddings: dict[str, tuple[EmbeddingRef, list[float]]] = field(default_factory=dict)
    relations: list[MemoryRelation] = field(default_factory=list)
    statuses: dict[str, MemoryStatusProjection] = field(default_factory=dict)
    utilities: dict[UtilityKey, UtilityEstimate] = field(default_factory=dict)
    checkpoints: dict[str, CheckpointWrittenPayload] = field(default_factory=dict)
    budget_events: dict[int, BudgetEventRecord] = field(default_factory=dict)


class InMemoryProjection:
    """In-memory ``ProjectionWriter`` used by replay and validation."""

    def __init__(self, snapshot: ProjectionSnapshot | None = None) -> None:
        self.snapshot = snapshot if snapshot is not None else ProjectionSnapshot()
        self._content_hash_index: dict[str, str] = {}
        if snapshot is not None:
            for entry in snapshot.memory_entries.values():
                self._content_hash_index[entry.content_hash] = entry.memory_id

    def put_run(self, run: Run, created_seq: int) -> None:
        existing = self.snapshot.runs.get(run.run_id)
        if existing is not None and existing != run:
            raise StoreError(f"conflicting run redefinition: {run.run_id}")
        self.snapshot.runs[run.run_id] = run
        self.snapshot.run_created_seq.setdefault(run.run_id, created_seq)

    def put_episode(self, episode: Episode) -> None:
        existing = self.snapshot.episodes.get(episode.episode_id)
        if existing is not None and existing != episode:
            raise StoreError(f"conflicting episode redefinition: {episode.episode_id}")
        self.snapshot.episodes[episode.episode_id] = episode

    def close_episode(self, episode_id: str, status: EpisodeStatus, closed_seq: int) -> None:
        episode = self.snapshot.episodes.get(episode_id)
        if episode is None:
            raise StoreError(f"closing unknown episode: {episode_id}")
        if not is_legal_episode_close(episode.status, status):
            raise StoreError(
                f"illegal episode transition: {episode_id} {episode.status.value} -> {status.value}"
            )
        self.snapshot.episodes[episode_id] = episode.model_copy(
            update={"status": status, "closed_seq": closed_seq}
        )

    def put_decision_point(self, decision_point: DecisionPoint) -> None:
        existing = self.snapshot.decision_points.get(decision_point.decision_point_id)
        if existing is not None and existing != decision_point:
            raise StoreError(
                f"conflicting decision point redefinition: {decision_point.decision_point_id}"
            )
        self.snapshot.decision_points[decision_point.decision_point_id] = decision_point

    def put_retrieval_decision(
        self, decision_point_id: str, seq: int, kind: str, record: dict[str, Any]
    ) -> None:
        self.snapshot.retrieval_decisions[(decision_point_id, seq)] = (kind, record)

    def put_memory_entry(self, entry: MemoryEntry) -> None:
        existing_id = self._content_hash_index.get(entry.content_hash)
        if existing_id is not None and existing_id != entry.memory_id:
            raise StoreError(
                f"content hash {entry.content_hash} already bound to memory {existing_id}"
            )
        existing = self.snapshot.memory_entries.get(entry.memory_id)
        if existing is not None:
            if not same_memory_entry(existing, entry):
                raise StoreError(f"conflicting memory entry redefinition: {entry.memory_id}")
            return
        self.snapshot.memory_entries[entry.memory_id] = entry
        self._content_hash_index[entry.content_hash] = entry.memory_id

    def put_retrieval_key(self, key: RetrievalKey) -> None:
        existing = self.snapshot.retrieval_keys.get(key.retrieval_key_id)
        if existing is not None:
            if not same_retrieval_key(existing, key):
                raise StoreError(f"conflicting retrieval key redefinition: {key.retrieval_key_id}")
            return
        self.snapshot.retrieval_keys[key.retrieval_key_id] = key

    def put_embedding(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        # Canonicalize through the declared dtype so in-memory replay is
        # bit-identical to values persisted as blobs.
        canonical = decode_vector(encode_vector(vector, ref.dtype), ref.dtype)  # type: ignore[arg-type]
        existing = self.snapshot.embeddings.get(ref.embedding_ref)
        if existing is not None:
            if not same_embedding_ref(existing[0], ref) or existing[1] != canonical:
                raise StoreError(f"conflicting embedding redefinition: {ref.embedding_ref}")
            return
        self.snapshot.embeddings[ref.embedding_ref] = (ref, canonical)

    def put_relation(self, relation: MemoryRelation) -> None:
        key = (relation.source_id, relation.relation, relation.target_id)
        existing_keys = {(r.source_id, r.relation, r.target_id) for r in self.snapshot.relations}
        if key not in existing_keys:
            self.snapshot.relations.append(relation)

    def put_memory_status(self, status: MemoryStatusProjection) -> None:
        existing = self.snapshot.statuses.get(status.memory_id)
        if existing is not None and existing.updated_seq > status.updated_seq:
            raise StoreError(f"memory status for {status.memory_id} moved backwards in seq")
        self.snapshot.statuses[status.memory_id] = status

    def put_utility(self, estimate: UtilityEstimate) -> None:
        key = (
            estimate.memory_id,
            estimate.learner_id,
            estimate.learner_version,
            estimate.context_key,
        )
        existing = self.snapshot.utilities.get(key)
        if existing is not None and existing.updated_seq > estimate.updated_seq:
            raise StoreError(f"utility for {key} moved backwards in seq")
        self.snapshot.utilities[key] = estimate

    def put_checkpoint(self, payload: CheckpointWrittenPayload) -> None:
        self.snapshot.checkpoints[payload.checkpoint_id] = payload

    def put_budget_event(self, record: BudgetEventRecord) -> None:
        if record.seq in self.snapshot.budget_events:
            raise StoreError(f"duplicate budget event seq: {record.seq}")
        self.snapshot.budget_events[record.seq] = record


def replay_events(
    envelopes: Sequence[EventEnvelope], snapshot: ProjectionSnapshot | None = None
) -> ProjectionSnapshot:
    """Fold a sequence of canonical events into a projection snapshot."""
    projection = InMemoryProjection(snapshot)
    last_seq = 0
    for envelope in envelopes:
        if envelope.seq <= last_seq:
            raise StoreError(
                f"event seq not monotonically increasing: {envelope.seq} after {last_seq}"
            )
        last_seq = envelope.seq
        apply_envelope(projection, envelope)
    return projection.snapshot
