"""Transactional outbox drainer for rebuildable vector indexes.

Each canonical retrieval key produces an ``upsert`` job; lifecycle changes
produce ``delete`` jobs. Jobs are committed in the same SQLite transaction as
the memory event, while drain progress is operational bookkeeping. A crash
after index mutation but before marking a job drained only causes an idempotent
retry.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from memrl.domain.memory import EmbeddingRef, RetrievalKey
from memrl.memory.errors import IndexConfigError, MemoryPipelineError
from memrl.storage.payloads import IndexOperation, IndexOutboxRecord


@runtime_checkable
class KeyVectorIndex(Protocol):
    """Rebuildable key-level vector index target."""

    @property
    def index_version(self) -> str: ...

    def upsert_key(
        self, key: RetrievalKey, embedding: EmbeddingRef, vector: Sequence[float]
    ) -> None: ...

    def tombstone_key(self, retrieval_key_id: str) -> None: ...


@runtime_checkable
class OutboxStore(Protocol):
    """Canonical-store reads and operational bookkeeping required by the drainer."""

    def list_undrained_outbox(self) -> list[IndexOutboxRecord]: ...

    def mark_outbox_drained(self, outbox_ids: Sequence[int], drained_seq: int) -> None: ...

    def get_retrieval_key(self, retrieval_key_id: str) -> RetrievalKey | None: ...

    def get_embedding(self, embedding_ref: str) -> tuple[EmbeddingRef, list[float]] | None: ...

    def latest_seq(self) -> int: ...


class OutboxIndexDrainer:
    """Drain key-level index jobs without fallback or hidden loss."""

    def __init__(self, *, store: OutboxStore, index: KeyVectorIndex) -> None:
        self._store = store
        self._index = index

    def _drain_row(self, row: IndexOutboxRecord) -> None:
        if row.index_version != self._index.index_version:
            raise IndexConfigError(
                f"outbox row {row.outbox_id} targets index version "
                f"{row.index_version!r} but the drainer index is "
                f"{self._index.index_version!r}"
            )
        if row.operation == IndexOperation.DELETE:
            self._index.tombstone_key(row.retrieval_key_id)
            return

        key = self._store.get_retrieval_key(row.retrieval_key_id)
        if key is None:
            raise MemoryPipelineError(
                f"outbox row {row.outbox_id} references missing retrieval key "
                f"{row.retrieval_key_id}"
            )
        if row.embedding_ref is None or key.embedding_ref != row.embedding_ref:
            raise MemoryPipelineError(
                f"outbox row {row.outbox_id} has inconsistent embedding reference"
            )
        got = self._store.get_embedding(row.embedding_ref)
        if got is None:
            raise MemoryPipelineError(
                f"outbox row {row.outbox_id} references missing embedding {row.embedding_ref}"
            )
        embedding, vector = got
        self._index.upsert_key(key, embedding, vector)

    def _drain_rows(self, rows: Sequence[IndexOutboxRecord], drained_seq: int) -> int:
        drained: list[int] = []
        for row in rows:
            self._drain_row(row)
            drained.append(row.outbox_id)
        if drained:
            self._store.mark_outbox_drained(drained, drained_seq)
        return len(drained)

    def drain_once(self, *, limit: int | None = None) -> int:
        """Drain pending jobs in order; failures propagate and remain pending."""
        rows = self._store.list_undrained_outbox()
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative")
            rows = rows[:limit]
        return self._drain_rows(rows, self._store.latest_seq())

    def drain_until(self, required_seq: int) -> int:
        """Drain every pending job created at or before ``required_seq``."""
        latest = self._store.latest_seq()
        if required_seq > latest:
            raise MemoryPipelineError(
                f"required_seq {required_seq} exceeds latest committed seq {latest}"
            )
        due = [
            row for row in self._store.list_undrained_outbox() if row.created_seq <= required_seq
        ]
        drained = self._drain_rows(due, latest)
        remaining = [
            row for row in self._store.list_undrained_outbox() if row.created_seq <= required_seq
        ]
        if remaining:
            raise MemoryPipelineError(
                f"{len(remaining)} outbox rows up to seq {required_seq} remain undrained"
            )
        return drained

    def wait_drained(
        self,
        required_seq: int,
        *,
        timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 0.05,
    ) -> int:
        """Wait until jobs through ``required_seq`` are indexed or fail closed."""
        if timeout_seconds < 0 or poll_interval_seconds <= 0:
            raise ValueError("timeout must be non-negative and poll interval positive")
        deadline = time.monotonic() + timeout_seconds
        total = 0
        while True:
            total += self.drain_until(required_seq)
            remaining = [
                row
                for row in self._store.list_undrained_outbox()
                if row.created_seq <= required_seq
            ]
            if not remaining:
                return total
            if time.monotonic() >= deadline:
                raise MemoryPipelineError(
                    f"timed out waiting for {len(remaining)} outbox rows up to "
                    f"seq {required_seq} to drain"
                )
            time.sleep(poll_interval_seconds)
