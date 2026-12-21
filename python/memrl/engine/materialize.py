"""Deterministic MemoryCommand materialization (architecture sections 8, 11).

Turns organizer/maintainer ``MemoryCommand`` lists into domain projection
rows plus CAS artifacts. The materializer writes *only* to the
content-addressed artifact store (puts are idempotent by hash); it never
touches SQLite. The episode runner feeds the returned ``Materialization``
to ``commit_memories`` inside the single atomic commit transaction, so a
crash can never leave a partially applied memory mutation.

Identity rules (all SHA-256 over ``canonical_json``; pure functions of
content, never wall-clock/RNG/object identity):

- The three view texts are CAS-put under one shared text-format schema; their
  semantic roles live in ``MemoryEntry`` fields, so equal text across roles
  dedupes to one artifact without conflicting metadata.
- ``content_hash`` covers schema version, kind, namespace and the three view
  refs; ``memory_id`` equals ``content_hash`` (domain docstring: id derives
  from content + namespace), so identical content dedupes deterministically.
- ``vector_hash`` covers the dtype-encoded vector bytes; ``embedding_ref``
  covers the full model identity plus ``vector_hash``.
- ``retrieval_key_id`` covers memory id, key type, index version and
  embedding ref, so repeated materialization reproduces the same key while
  an ``add_retrieval_key`` command for a *different* embedding of the same
  memory never collides with the entry's primary key.
- Content identity intentionally excludes provenance. The first committed
  provenance wins; callers pass existing Memory IDs so repeated content from a
  later episode is skipped rather than conflicting with the immutable entry.

``created_seq`` / ``updated_seq`` stay ``0`` and status ``event_id`` stays
the ``"pending"`` placeholder: the store stamps them at commit time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence
from typing import Literal

from pydantic import Field

from memrl.contracts.memory import MemoryCommand, MemoryDraft
from memrl.contracts.storage import ArtifactStore
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.events import ArtifactRef
from memrl.domain.memory import (
    ContentHash,
    EmbeddingRef,
    Lineage,
    MemoryEntry,
    MemoryId,
    MemoryKind,
    MemoryProvenance,
    MemoryRelation,
    MemoryStatus,
    MemoryStatusProjection,
    RetrievalKey,
    RetrievalKeyId,
)
from memrl.engine.errors import EngineError
from memrl.memory.embeddings import QueryEmbedder
from memrl.storage.payloads import EmbeddingPayload
from memrl.storage.vectors import encode_vector

#: All three views share one bytes-format schema. Their roles are represented by
#: the corresponding ``MemoryEntry`` columns, not artifact metadata.
MEMORY_VIEW_TEXT_SCHEMA = "memory_view_text/v1"
PAYLOAD_VIEW_SCHEMA = MEMORY_VIEW_TEXT_SCHEMA
SEARCHABLE_VIEW_SCHEMA = MEMORY_VIEW_TEXT_SCHEMA
RENDERABLE_VIEW_SCHEMA = MEMORY_VIEW_TEXT_SCHEMA

#: Default retrieval-key type for embedding search (M2 convention).
DEFAULT_KEY_TYPE = "intent_embedding"

#: Placeholder for store-stamped status event ids (replaced at commit).
PENDING_EVENT_ID = "pending"


class MaterializationError(EngineError):
    """A memory command was malformed or inconsistent (fail-closed)."""


class Materialization(StrictModel):
    """Domain rows and CAS refs produced from a command list.

    Feeds ``SQLiteTransaction.commit_memories`` directly; ``artifacts``
    lists every CAS object written so the runner can register them in the
    same transaction (``register_artifact`` dedupes identical descriptors).
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    entries: list[MemoryEntry] = Field(default_factory=list)
    retrieval_keys: list[RetrievalKey] = Field(default_factory=list)
    embeddings: list[EmbeddingPayload] = Field(default_factory=list)
    relations: list[MemoryRelation] = Field(default_factory=list)
    status_changes: list[MemoryStatusProjection] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    memory_ids: list[str] = Field(default_factory=list)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _require_draft(command: MemoryCommand) -> MemoryDraft:
    if command.draft is None:
        raise MaterializationError(f"{command.command} command requires a draft")
    return command.draft


def _require_source(command: MemoryCommand) -> MemoryId:
    if command.source_id is None:
        raise MaterializationError(f"{command.command} command requires source_id")
    return command.source_id


class CommandMaterializer:
    """Materialize MemoryCommands against one embedder/index configuration.

    One instance per episode commit: the embedder identity, index version,
    key type and provenance are fixed for the batch, which keeps every
    derived id a pure function of the episode's logical content.
    """

    component_id = "command_materializer_v1"

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        index_version: str,
        artifact_store: ArtifactStore,
        provenance: MemoryProvenance,
        key_type: str = DEFAULT_KEY_TYPE,
        normalized: bool | None = None,
        existing_memory_ids: Collection[str] = (),
    ) -> None:
        if not index_version:
            raise MaterializationError("index_version is required")
        self._embedder = embedder
        self._index_version = index_version
        self._artifacts = artifact_store
        self._provenance = provenance
        self._key_type = key_type
        declared_normalized = getattr(embedder, "normalized", None)
        if normalized is None:
            if not isinstance(declared_normalized, bool):
                raise MaterializationError(
                    "embedding normalization must be declared by the embedder or configuration"
                )
            normalized_value = declared_normalized
        else:
            normalized_value = normalized
        self._normalized: bool = normalized_value
        self._existing_memory_ids = set(existing_memory_ids)

    @property
    def provenance(self) -> MemoryProvenance:
        return self._provenance

    def _put_view(self, text: str, schema: str) -> ArtifactRef:
        return self._artifacts.put_text(
            text,
            mime="text/plain",
            producer="engine.materialize",
            schema=schema,
        )

    def _embed(self, text: str) -> EmbeddingPayload:
        vector = list(self._embedder.embed(text))
        if len(vector) != self._embedder.dimension:
            raise MaterializationError(
                f"embedder returned dimension {len(vector)}, expected {self._embedder.dimension}"
            )
        vector_hash = hashlib.sha256(encode_vector(vector, self._embedder.dtype)).hexdigest()
        embedding_ref = _sha256_text(
            canonical_json(
                [
                    self._embedder.model_id,
                    self._embedder.model_version,
                    self._embedder.dimension,
                    self._embedder.dtype,
                    vector_hash,
                ]
            )
        )
        return EmbeddingPayload(
            ref=EmbeddingRef(
                embedding_ref=embedding_ref,
                model_id=self._embedder.model_id,
                model_version=self._embedder.model_version,
                dimension=self._embedder.dimension,
                dtype=self._embedder.dtype,
                normalized=self._normalized,
                vector_hash=vector_hash,
                created_seq=0,  # stamped by the store
            ),
            index_version=self._index_version,
            vector=vector,
        )

    def _retrieval_key(
        self, memory_id: MemoryId, namespace: str, embedding: EmbeddingPayload, text_ref: str
    ) -> RetrievalKey:
        key_id = _sha256_text(
            canonical_json(
                [
                    "retrieval-key",
                    str(memory_id),
                    self._key_type,
                    self._index_version,
                    embedding.ref.embedding_ref,
                ]
            )
        )
        return RetrievalKey(
            retrieval_key_id=RetrievalKeyId(key_id),
            memory_id=memory_id,
            namespace=namespace,
            key_type=self._key_type,
            text_ref=text_ref,
            embedding_ref=embedding.ref.embedding_ref,
            index_version=self._index_version,
            created_seq=0,  # stamped by the store
        )

    def _materialize_entry(self, draft: MemoryDraft, out: Materialization) -> None:
        try:
            kind = MemoryKind(draft.kind)
        except ValueError as exc:
            raise MaterializationError(f"unknown memory kind: {draft.kind!r}") from exc

        payload_ref = self._put_view(draft.payload_text, PAYLOAD_VIEW_SCHEMA)
        searchable_ref = self._put_view(draft.searchable_text, SEARCHABLE_VIEW_SCHEMA)
        renderable_ref = self._put_view(draft.renderable_text, RENDERABLE_VIEW_SCHEMA)

        content_hash = _sha256_text(
            canonical_json(
                {
                    "schema_version": DOMAIN_SCHEMA_VERSION,
                    "kind": kind.value,
                    "namespace": draft.namespace,
                    "payload_ref": payload_ref.sha256,
                    "searchable_view_ref": searchable_ref.sha256,
                    "renderable_view_ref": renderable_ref.sha256,
                }
            )
        )
        memory_id = MemoryId(content_hash)
        entry = MemoryEntry(
            memory_id=memory_id,
            kind=kind,
            namespace=draft.namespace,
            payload_ref=payload_ref.sha256,
            searchable_view_ref=searchable_ref.sha256,
            renderable_view_ref=renderable_ref.sha256,
            provenance=self._provenance,
            lineage=Lineage(),
            created_seq=0,  # stamped by the store
            content_hash=ContentHash(content_hash),
        )
        if str(memory_id) in self._existing_memory_ids or str(memory_id) in out.memory_ids:
            return
        out.artifacts.extend([payload_ref, searchable_ref, renderable_ref])
        out.entries.append(entry)
        out.memory_ids.append(str(memory_id))

        embedding = self._embed(draft.searchable_text)
        out.embeddings.append(embedding)
        out.retrieval_keys.append(
            self._retrieval_key(memory_id, draft.namespace, embedding, searchable_ref.sha256)
        )
        out.status_changes.append(
            MemoryStatusProjection(
                memory_id=memory_id,
                status=MemoryStatus.ACTIVE,
                reason="created",
                event_id=PENDING_EVENT_ID,  # stamped by the store
                updated_seq=0,  # stamped by the store
            )
        )

    def materialize(self, commands: Sequence[MemoryCommand]) -> Materialization:
        """Materialize commands in order into CAS artifacts and domain rows."""
        out = Materialization()
        for command in commands:
            self._validate_command_shape(command)
            if command.command == "add_entry":
                self._materialize_entry(_require_draft(command), out)
            elif command.command == "add_retrieval_key":
                source_id = _require_source(command)
                draft = _require_draft(command)
                searchable_ref = self._put_view(draft.searchable_text, SEARCHABLE_VIEW_SCHEMA)
                out.artifacts.append(searchable_ref)
                embedding = self._embed(draft.searchable_text)
                out.embeddings.append(embedding)
                out.retrieval_keys.append(
                    self._retrieval_key(
                        source_id, draft.namespace, embedding, searchable_ref.sha256
                    )
                )
            elif command.command == "add_relation":
                source_id = _require_source(command)
                if command.target_id is None or not command.relation:
                    raise MaterializationError(
                        "add_relation command requires relation and target_id"
                    )
                out.relations.append(
                    MemoryRelation(
                        source_id=source_id,
                        relation=command.relation,
                        target_id=command.target_id,
                        created_seq=0,  # stamped by the store
                    )
                )
            elif command.command in ("supersede", "tombstone"):
                source_id = _require_source(command)
                status = (
                    MemoryStatus.SUPERSEDED
                    if command.command == "supersede"
                    else MemoryStatus.TOMBSTONED
                )
                out.status_changes.append(
                    MemoryStatusProjection(
                        memory_id=source_id,
                        status=status,
                        reason=command.reason,
                        event_id=PENDING_EVENT_ID,  # stamped by the store
                        updated_seq=0,  # stamped by the store
                    )
                )
            else:  # pragma: no cover - Literal type is exhaustive
                raise MaterializationError(f"unknown memory command: {command.command!r}")
        return out

    @staticmethod
    def _validate_command_shape(command: MemoryCommand) -> None:
        """Reject contradictory fields instead of silently ignoring them."""
        unexpected: list[str] = []
        if command.command == "add_entry":
            if command.source_id is not None:
                unexpected.append("source_id")
            if command.relation is not None:
                unexpected.append("relation")
            if command.target_id is not None:
                unexpected.append("target_id")
        elif command.command == "add_retrieval_key":
            if command.relation is not None:
                unexpected.append("relation")
            if command.target_id is not None:
                unexpected.append("target_id")
        elif command.command == "add_relation":
            if command.draft is not None:
                unexpected.append("draft")
        elif command.command in ("supersede", "tombstone"):
            if command.draft is not None:
                unexpected.append("draft")
            if command.relation is not None:
                unexpected.append("relation")
            if command.target_id is not None:
                unexpected.append("target_id")
        if unexpected:
            raise MaterializationError(
                f"{command.command} command has contradictory fields: {sorted(unexpected)}"
            )


def materialize_commands(
    commands: Sequence[MemoryCommand],
    *,
    embedder: QueryEmbedder,
    index_version: str,
    artifact_store: ArtifactStore,
    provenance: MemoryProvenance,
    key_type: str = DEFAULT_KEY_TYPE,
    normalized: bool | None = None,
    existing_memory_ids: Collection[str] = (),
) -> Materialization:
    """Convenience wrapper around ``CommandMaterializer.materialize``."""
    return CommandMaterializer(
        embedder=embedder,
        index_version=index_version,
        artifact_store=artifact_store,
        provenance=provenance,
        key_type=key_type,
        normalized=normalized,
        existing_memory_ids=existing_memory_ids,
    ).materialize(commands)
