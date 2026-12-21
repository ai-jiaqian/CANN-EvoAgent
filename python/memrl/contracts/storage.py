"""Storage contracts (architecture sections 14-15).

The SQLite event store is the canonical runtime truth; the vector index is
a rebuildable projection fed through a transactional outbox; the artifact
store is content-addressed. Implementations must preserve: monotonic
logical ``seq``, idempotent ``operation_id`` semantics, and atomic
multi-projection commits.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from pydantic import Field, model_validator

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.events import ArtifactRef, Event, EventEnvelope, OperationId
from memrl.domain.memory import EmbeddingRef

if TYPE_CHECKING:
    from memrl.domain.episode import Episode
    from memrl.storage.payloads import BudgetEventRecord, CheckpointWrittenPayload


class IndexOperation(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Operational vector-index mutation queued transactionally."""

    UPSERT = "upsert"
    DELETE = "delete"


class IndexOutboxEntry(StrictModel):
    """One pending key-level vector-index mutation.

    The outbox stores one operation per *retrieval key* (not per embedding):
    the vector index holds one point per key, and a new key may reuse an
    already indexed embedding. Rows are committed in the same transaction as
    the memory event; a drainer applies them idempotently later. Vector
    index failures can never corrupt canonical state. ``embedding_ref`` is
    None for delete operations; ``drained_seq`` is operational bookkeeping
    excluded from canonical replay.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    outbox_id: int = Field(gt=0)
    operation: IndexOperation
    retrieval_key_id: str = Field(min_length=1)
    embedding_ref: str | None = Field(default=None, min_length=64, max_length=64)
    index_version: str = Field(min_length=1)
    created_seq: int = Field(gt=0)
    drained_seq: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _embedding_ref_matches_operation(self) -> IndexOutboxEntry:
        """Upsert requires the embedding to index; delete carries no ref."""
        if self.operation is IndexOperation.UPSERT and self.embedding_ref is None:
            raise ValueError("embedding_ref is required for upsert operations")
        if self.operation is IndexOperation.DELETE and self.embedding_ref is not None:
            raise ValueError("embedding_ref must be None for delete operations")
        return self


@runtime_checkable
class Transaction(Protocol):
    """One atomic unit of work across events and all projections."""

    def append_event(self, event: Event) -> EventEnvelope:
        """Assign ``seq`` and stage the event. Idempotent by ``operation_id``."""
        ...

    def register_artifact(self, ref: ArtifactRef) -> None:
        """Register artifact metadata (content already lives in the CAS).

        Idempotent for an identical digest. Size and compression must match;
        producer, schema, and mime may differ and keep the first row.
        """
        ...

    def __enter__(self) -> Transaction: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


@runtime_checkable
class EventStore(Protocol):
    """Canonical append-only event store with projections."""

    def transaction(self, name: str) -> Transaction:
        """Open a named transaction. Commits are all-or-nothing."""
        ...

    def append(self, event: Event) -> EventEnvelope:
        """Single-event transaction convenience wrapper."""
        ...

    def append_with_artifact(self, event: Event, ref: ArtifactRef) -> EventEnvelope:
        """Atomically register artifact metadata and append the event.

        Used when an event references a raw artifact (tool results, raw
        transport): the artifact descriptor row and the referencing event
        commit in one transaction, so a crash can never leave an event
        pointing at an unregistered artifact.
        """
        ...

    def has_operation(self, operation_id: OperationId) -> bool:
        """Whether an operation id has already been committed."""
        ...

    def iter_events(self, after_seq: int = 0) -> Iterator[EventEnvelope]:
        """Iterate committed events in ascending ``seq`` order."""
        ...

    def iter_episode_events(self, episode_id: str) -> Iterator[EventEnvelope]:
        """Iterate committed events of one episode in ascending ``seq`` order."""
        ...

    def get_episode(self, episode_id: str) -> Episode | None:
        """Return the episode projection row, if it exists."""
        ...

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointWrittenPayload | None:
        """Return one checkpoint projection row, if it exists."""
        ...

    def list_budget_events(self, run_id: str | None = None) -> list[BudgetEventRecord]:
        """Return persisted budget consumption rows, optionally per run."""
        ...

    def latest_seq(self) -> int:
        """Highest committed sequence number (0 when empty)."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class ArtifactStore(Protocol):
    """Content-addressed artifact store (sha256)."""

    def put(self, data: bytes, *, mime: str, producer: str, schema: str) -> ArtifactRef:
        """Store bytes via temp-write/fsync/hash/atomic-rename. Dedupes by hash."""
        ...

    def put_text(self, text: str, *, mime: str, producer: str, schema: str) -> ArtifactRef:
        """Encode as UTF-8 and store."""
        ...

    def exists(self, sha256: str) -> bool: ...

    def get(self, sha256: str) -> bytes:
        """Read bytes; raises ``KeyError`` when missing."""
        ...

    def verify(self, sha256: str) -> bool:
        """Re-hash the stored bytes and compare with the address."""
        ...


class ScoredPoint(StrictModel):
    """One exact-search result from a vector index."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    embedding_ref: str = Field(min_length=64, max_length=64)
    score: float


@runtime_checkable
class VectorIndex(Protocol):
    """Rebuildable vector index. Never the source of content or utility."""

    @property
    def index_version(self) -> str: ...

    def upsert(self, embedding: EmbeddingRef, vector: Sequence[float]) -> None:
        """Insert or replace one vector keyed by ``embedding_ref``."""
        ...

    def search(self, vector: Sequence[float], k: int) -> list[ScoredPoint]:
        """Exact top-k cosine search with deterministic ``(-score, ref)`` ties."""
        ...

    def remove(self, embedding_ref: str) -> None: ...
