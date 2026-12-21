"""Canonical SQLite event store (architecture section 14).

WAL-mode, single-writer, append-only ``events`` table is the source of
truth. All projection mutations (runs, episodes, memory, keys, embeddings,
utility, index outbox, checkpoints) are folds of the same events, applied
in the same transaction by ``apply_envelope``. Every logical mutation
carries a caller-supplied ``operation_id``; re-applying an identical
operation is a no-op, so crash resume is idempotent. Operation identity is
event type + run/episode scope + payload; ``wall_time`` is audit metadata
recorded at first commit and never part of the identity check.

Operational bookkeeping that is not part of the canonical stream
(``index_outbox.drained_seq``, ``artifacts.created_seq``) is mutated
outside events, excluded from checkpoint exports and replay equivalence,
and is fully rebuildable/ignorable (architecture section 14.1).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from memrl.domain.base import canonical_json, new_id
from memrl.domain.episode import (
    DecisionPoint,
    Episode,
    EpisodeId,
    EpisodeStatus,
    Run,
    is_legal_episode_close,
)
from memrl.domain.events import (
    ArtifactRef,
    Event,
    EventEnvelope,
    EventId,
    EventType,
    OperationId,
)
from memrl.domain.memory import (
    EmbeddingRef,
    MemoryEntry,
    MemoryRelation,
    MemoryStatus,
    MemoryStatusProjection,
    RetrievalKey,
    UtilityEstimate,
)
from memrl.storage.errors import DuplicateOperationError, StoreError
from memrl.storage.payloads import (
    BudgetConsumedPayload,
    BudgetEventRecord,
    CheckpointWrittenPayload,
    DecisionPointOpenedPayload,
    EmbeddingPayload,
    EpisodeCompletedPayload,
    EpisodePreparedPayload,
    IndexOperation,
    IndexOutboxRecord,
    MemoriesCommittedPayload,
    MemoryBankSeededPayload,
    RecoveryCheckpointDeltaPayload,
    RetrievalDecisionPayload,
    RunStartedPayload,
    UtilitiesUpdatedPayload,
)
from memrl.storage.projection import (
    ProjectionSnapshot,
    apply_envelope,
    same_embedding_ref,
    same_memory_entry,
    same_retrieval_key,
)
from memrl.storage.schema import MIGRATIONS, SCHEMA_VERSION
from memrl.storage.vectors import decode_vector, encode_vector

_EVENT_COLUMNS = (
    "seq, event_id, operation_id, event_type, run_id, episode_id, wall_time, payload_json"
)


class SQLiteWriterLock(Protocol):
    """Process-local lock shared by every connection writing one database."""

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool: ...

    def release(self) -> None: ...


class _SQLProjectionWriter:
    """``ProjectionWriter`` that applies folds to SQLite rows in a transaction."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def put_run(self, run: Run, created_seq: int) -> None:
        row = self._conn.execute(
            "SELECT experiment_id, arm_id, replicate_index, config_resolved_hash"
            " FROM runs WHERE run_id = ?",
            (run.run_id,),
        ).fetchone()
        if row is not None:
            if tuple(row) != (
                run.experiment_id,
                run.arm_id,
                run.replicate_index,
                run.config_resolved_hash,
            ):
                raise StoreError(f"conflicting run redefinition: {run.run_id}")
            return
        self._conn.execute(
            "INSERT INTO runs (run_id, experiment_id, arm_id, replicate_index,"
            " config_resolved_hash, created_seq) VALUES (?, ?, ?, ?, ?, ?)",
            (
                run.run_id,
                run.experiment_id,
                run.arm_id,
                run.replicate_index,
                run.config_resolved_hash,
                created_seq,
            ),
        )

    def put_episode(self, episode: Episode) -> None:
        row = self._conn.execute(
            "SELECT run_id, suite_id, instance_id, epoch_index, episode_index, seed,"
            " status, opened_seq, closed_seq FROM episodes WHERE episode_id = ?",
            (episode.episode_id,),
        ).fetchone()
        if row is not None:
            if self._episode_from_row(episode.episode_id, row) != episode:
                raise StoreError(f"conflicting episode redefinition: {episode.episode_id}")
            return
        spec = episode.spec
        self._conn.execute(
            "INSERT INTO episodes (episode_id, run_id, suite_id, instance_id, epoch_index,"
            " episode_index, seed, status, opened_seq, closed_seq)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                episode.episode_id,
                spec.run_id,
                spec.suite_id,
                spec.instance_id,
                spec.epoch_index,
                spec.episode_index,
                spec.seed,
                episode.status.value,
                episode.opened_seq,
                episode.closed_seq,
            ),
        )

    @staticmethod
    def _episode_from_row(episode_id: str, row: tuple[Any, ...]) -> Episode:
        from memrl.domain.episode import EpisodeSpec

        return Episode(
            episode_id=EpisodeId(episode_id),
            spec=EpisodeSpec(
                run_id=row[0],
                suite_id=row[1],
                instance_id=row[2],
                epoch_index=row[3],
                episode_index=row[4],
                seed=row[5],
            ),
            status=EpisodeStatus(row[6]),
            opened_seq=row[7],
            closed_seq=row[8],
        )

    def close_episode(self, episode_id: str, status: EpisodeStatus, closed_seq: int) -> None:
        row = self._conn.execute(
            "SELECT status FROM episodes WHERE episode_id = ?", (episode_id,)
        ).fetchone()
        if row is None:
            raise StoreError(f"closing unknown episode: {episode_id}")
        current = EpisodeStatus(row[0])
        if not is_legal_episode_close(current, status):
            raise StoreError(
                f"illegal episode transition: {episode_id} {current.value} -> {status.value}"
            )
        self._conn.execute(
            "UPDATE episodes SET status = ?, closed_seq = ? WHERE episode_id = ?",
            (status.value, closed_seq, episode_id),
        )

    def put_decision_point(self, decision_point: DecisionPoint) -> None:
        row = self._conn.execute(
            "SELECT episode_id, kind, ordinal, opened_seq, closed_seq"
            " FROM decision_points WHERE decision_point_id = ?",
            (decision_point.decision_point_id,),
        ).fetchone()
        if row is not None:
            if tuple(row) != (
                decision_point.episode_id,
                decision_point.kind,
                decision_point.ordinal,
                decision_point.opened_seq,
                decision_point.closed_seq,
            ):
                raise StoreError(
                    f"conflicting decision point redefinition: {decision_point.decision_point_id}"
                )
            return
        self._conn.execute(
            "INSERT INTO decision_points (decision_point_id, episode_id, kind, ordinal,"
            " opened_seq, closed_seq) VALUES (?, ?, ?, ?, ?, ?)",
            (
                decision_point.decision_point_id,
                decision_point.episode_id,
                decision_point.kind,
                decision_point.ordinal,
                decision_point.opened_seq,
                decision_point.closed_seq,
            ),
        )

    def put_retrieval_decision(
        self, decision_point_id: str, seq: int, kind: str, record: dict[str, Any]
    ) -> None:
        self._conn.execute(
            "INSERT INTO retrieval_decisions (decision_point_id, seq, kind, record_json)"
            " VALUES (?, ?, ?, ?)",
            (decision_point_id, seq, kind, canonical_json(record)),
        )

    def put_memory_entry(self, entry: MemoryEntry) -> None:
        row = self._conn.execute(
            "SELECT memory_id FROM memory_entries WHERE content_hash = ?",
            (entry.content_hash,),
        ).fetchone()
        if row is not None and row[0] != entry.memory_id:
            raise StoreError(f"content hash {entry.content_hash} already bound to memory {row[0]}")
        existing = self._conn.execute(
            "SELECT memory_id FROM memory_entries WHERE memory_id = ?", (entry.memory_id,)
        ).fetchone()
        if existing is not None:
            stored = self.get_memory_entry(entry.memory_id)
            if stored is None or not same_memory_entry(stored, entry):
                raise StoreError(f"conflicting memory entry redefinition: {entry.memory_id}")
            return
        self._conn.execute(
            "INSERT INTO memory_entries (memory_id, kind, namespace, payload_ref,"
            " searchable_view_ref, renderable_view_ref, provenance_json, lineage_json,"
            " created_seq, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry.memory_id,
                entry.kind.value,
                entry.namespace,
                entry.payload_ref,
                entry.searchable_view_ref,
                entry.renderable_view_ref,
                canonical_json(entry.provenance),
                canonical_json(entry.lineage),
                entry.created_seq,
                entry.content_hash,
            ),
        )

    def get_memory_entry(self, memory_id: str) -> MemoryEntry | None:
        row = self._conn.execute(
            "SELECT kind, namespace, payload_ref, searchable_view_ref, renderable_view_ref,"
            " provenance_json, lineage_json, created_seq, content_hash"
            " FROM memory_entries WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        return _memory_entry_from_row(memory_id, row)

    def put_retrieval_key(self, key: RetrievalKey) -> None:
        stored = self._conn.execute(
            "SELECT memory_id, namespace, key_type, text_ref, embedding_ref,"
            " index_version, created_seq FROM retrieval_keys WHERE retrieval_key_id = ?",
            (key.retrieval_key_id,),
        ).fetchone()
        if stored is not None:
            existing = _retrieval_key_from_row(key.retrieval_key_id, stored)
            if not same_retrieval_key(existing, key):
                raise StoreError(f"conflicting retrieval key redefinition: {key.retrieval_key_id}")
            return
        self._conn.execute(
            "INSERT INTO retrieval_keys (retrieval_key_id, memory_id, namespace, key_type,"
            " text_ref, embedding_ref, index_version, created_seq)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key.retrieval_key_id,
                key.memory_id,
                key.namespace,
                key.key_type,
                key.text_ref,
                key.embedding_ref,
                key.index_version,
                key.created_seq,
            ),
        )

    def put_embedding(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        if len(vector) != ref.dimension:
            raise StoreError(
                f"embedding {ref.embedding_ref} dimension mismatch: "
                f"declared {ref.dimension}, got {len(vector)}"
            )
        blob = encode_vector(vector, ref.dtype)  # type: ignore[arg-type]
        actual_vector_hash = hashlib.sha256(blob).hexdigest()
        if actual_vector_hash != ref.vector_hash:
            raise StoreError(
                f"embedding {ref.embedding_ref} vector hash mismatch: "
                f"declared {ref.vector_hash}, got {actual_vector_hash}"
            )
        row = self._conn.execute(
            "SELECT model_id, model_version, dimension, dtype, normalized, vector_hash,"
            " vector, created_seq FROM embeddings WHERE embedding_ref = ?",
            (ref.embedding_ref,),
        ).fetchone()
        if row is not None:
            # Dedupe identically to replay: compare all immutable metadata and
            # the vector bytes; only the store-stamped created_seq may differ.
            stored = EmbeddingRef(
                embedding_ref=ref.embedding_ref,
                model_id=row[0],
                model_version=row[1],
                dimension=row[2],
                dtype=row[3],
                normalized=bool(row[4]),
                vector_hash=row[5],
                created_seq=row[7],
            )
            if not same_embedding_ref(stored, ref) or bytes(row[6]) != blob:
                raise StoreError(f"conflicting embedding redefinition: {ref.embedding_ref}")
            return
        self._conn.execute(
            "INSERT INTO embeddings (embedding_ref, model_id, model_version, dimension,"
            " dtype, normalized, vector_hash, vector, created_seq)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ref.embedding_ref,
                ref.model_id,
                ref.model_version,
                ref.dimension,
                ref.dtype,
                int(ref.normalized),
                ref.vector_hash,
                blob,
                ref.created_seq,
            ),
        )

    def put_relation(self, relation: MemoryRelation) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO memory_relations (source_id, relation, target_id,"
            " created_seq) VALUES (?, ?, ?, ?)",
            (relation.source_id, relation.relation, relation.target_id, relation.created_seq),
        )

    def put_memory_status(self, status: MemoryStatusProjection) -> None:
        row = self._conn.execute(
            "SELECT updated_seq FROM memory_status WHERE memory_id = ?", (status.memory_id,)
        ).fetchone()
        if row is not None and row[0] > status.updated_seq:
            raise StoreError(f"memory status for {status.memory_id} moved backwards in seq")
        self._conn.execute(
            "INSERT INTO memory_status (memory_id, status, reason, event_id, updated_seq)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(memory_id) DO UPDATE SET status = excluded.status,"
            " reason = excluded.reason, event_id = excluded.event_id,"
            " updated_seq = excluded.updated_seq",
            (
                status.memory_id,
                status.status.value,
                status.reason,
                status.event_id,
                status.updated_seq,
            ),
        )

    def put_utility(self, estimate: UtilityEstimate) -> None:
        row = self._conn.execute(
            "SELECT updated_seq FROM utility_estimates WHERE memory_id = ? AND learner_id = ?"
            " AND learner_version = ? AND context_key = ?",
            (
                estimate.memory_id,
                estimate.learner_id,
                estimate.learner_version,
                estimate.context_key,
            ),
        ).fetchone()
        if row is not None and row[0] > estimate.updated_seq:
            raise StoreError("utility estimate moved backwards in seq")
        self._conn.execute(
            "INSERT INTO utility_estimates (memory_id, learner_id, learner_version,"
            " context_key, value, visits, state_json, updated_seq)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(memory_id, learner_id, learner_version, context_key)"
            " DO UPDATE SET value = excluded.value, visits = excluded.visits,"
            " state_json = excluded.state_json, updated_seq = excluded.updated_seq",
            (
                estimate.memory_id,
                estimate.learner_id,
                estimate.learner_version,
                estimate.context_key,
                estimate.value,
                estimate.visits,
                estimate.state_json,
                estimate.updated_seq,
            ),
        )

    def put_checkpoint(self, payload: CheckpointWrittenPayload) -> None:
        self._conn.execute(
            "INSERT INTO checkpoints (checkpoint_id, run_id, up_to_seq, manifest_hash,"
            " export_path, exported_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                payload.checkpoint_id,
                payload.run_id,
                payload.up_to_seq,
                payload.manifest_hash,
                payload.export_path,
                payload.exported_at.isoformat(),
            ),
        )

    def put_budget_event(self, record: BudgetEventRecord) -> None:
        self._conn.execute(
            "INSERT INTO budget_events (seq, run_id, kind, amount, unit, payload_json)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                record.seq,
                record.run_id,
                record.kind,
                record.amount,
                record.unit,
                canonical_json(
                    {
                        "episode_id": record.episode_id,
                        "operation_key": record.operation_key,
                        "detail": record.detail,
                    }
                ),
            ),
        )


def _memory_entry_from_row(memory_id: str, row: tuple[Any, ...]) -> MemoryEntry:
    from memrl.domain.memory import Lineage, MemoryKind, MemoryProvenance

    return MemoryEntry(
        memory_id=memory_id,  # type: ignore[arg-type]
        kind=MemoryKind(row[0]),
        namespace=row[1],
        payload_ref=row[2],
        searchable_view_ref=row[3],
        renderable_view_ref=row[4],
        provenance=MemoryProvenance.model_validate_json(row[5]),
        lineage=Lineage.model_validate_json(row[6]),
        created_seq=row[7],
        content_hash=row[8],
    )


def _retrieval_key_from_row(key_id: str, row: tuple[Any, ...]) -> RetrievalKey:
    return RetrievalKey(
        retrieval_key_id=key_id,  # type: ignore[arg-type]
        memory_id=row[0],
        namespace=row[1],
        key_type=row[2],
        text_ref=row[3],
        embedding_ref=row[4],
        index_version=row[5],
        created_seq=row[6],
    )


def _budget_record_from_row(row: tuple[Any, ...]) -> BudgetEventRecord:
    payload = json.loads(row[5])
    operation_key = payload.get("operation_key")
    if not isinstance(operation_key, str) or not operation_key:
        raise StoreError(f"budget event row seq={row[0]} is missing its operation_key")
    return BudgetEventRecord(
        seq=row[0],
        run_id=row[1],
        kind=row[2],
        amount=row[3],
        unit=row[4],
        episode_id=payload.get("episode_id"),
        operation_key=operation_key,
        detail=payload.get("detail", {}),
    )


def _envelope_from_row(row: tuple[Any, ...]) -> EventEnvelope:
    return EventEnvelope(
        seq=row[0],
        event=Event(
            event_id=EventId(row[1]),
            operation_id=OperationId(row[2]),
            event_type=EventType(row[3]),
            run_id=row[4],
            episode_id=row[5],
            wall_time=datetime.fromisoformat(row[6]),
            payload=json.loads(row[7]),
        ),
    )


class SQLiteEventStore:
    """File-backed canonical event store. Single writer, WAL mode."""

    def __init__(
        self,
        path: Path | str,
        *,
        writer_lock: SQLiteWriterLock | None = None,
    ) -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._writer_lock = writer_lock or threading.RLock()
        # Autocommit mode: every write happens inside an explicit
        # BEGIN IMMEDIATE ... COMMIT (see ``transaction`` and ``_migrate``),
        # so partial transactions can never be committed by implicit
        # pysqlite transaction control.
        self._conn = sqlite3.connect(self._path, isolation_level=None)
        self._writer_lock.acquire()
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._migrate()
        except BaseException:
            self._conn.close()
            raise
        finally:
            self._writer_lock.release()
        self._txn_depth = 0

    @property
    def path(self) -> str:
        return self._path

    def _migrate(self) -> None:
        meta_exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
        ).fetchone()
        row = (
            self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if meta_exists is not None
            else None
        )
        current = int(row[0]) if row is not None else 0
        if current > SCHEMA_VERSION:
            raise StoreError(
                f"store schema version {current} newer than supported {SCHEMA_VERSION}"
            )
        # Crash-safe: all pending migrations and the version bump commit
        # atomically. A crash mid-migration rolls everything back, so a
        # partially applied schema can never be recorded (or re-attempted
        # against half-created tables).
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in MIGRATIONS[version]:
                    self._conn.execute(statement)
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)"
                    " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(version),),
                )
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------
    # Transactions
    # ------------------------------------------------------------------

    def transaction(self, name: str) -> SQLiteTransaction:
        """Open a named transaction. Only one may be active at a time."""
        if self._txn_depth != 0:
            raise StoreError(f"nested transactions are not supported (wanted: {name})")
        return SQLiteTransaction(self, name)

    def append(self, event: Event) -> EventEnvelope:
        """Append a single audit-only event in its own transaction."""
        with self.transaction("append") as txn:
            return txn.append_event(event)

    def append_with_artifact(self, event: Event, ref: ArtifactRef) -> EventEnvelope:
        """Atomically register artifact metadata and append the event.

        The artifact descriptor row and the referencing event commit in one
        transaction, so a crash can never leave an event pointing at an
        unregistered artifact.
        """
        with self.transaction("append_with_artifact") as txn:
            txn.register_artifact(ref)
            return txn.append_event(event)

    def has_operation(self, operation_id: OperationId) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM events WHERE operation_id = ?", (operation_id,)
        ).fetchone()
        return row is not None

    def get_operation(self, operation_id: OperationId) -> EventEnvelope | None:
        """Return the committed envelope for an operation id, if any.

        Resume logic can use this to recover the original event (including
        its original ``wall_time`` and stamped ``seq``) before deciding to
        re-apply an operation idempotently.
        """
        row = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM events WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        return _envelope_from_row(tuple(row)) if row is not None else None

    def latest_seq(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()
        return int(row[0])

    def iter_events(self, after_seq: int = 0) -> Iterator[EventEnvelope]:
        cursor = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM events WHERE seq > ? ORDER BY seq ASC",
            (after_seq,),
        )
        for row in cursor:
            yield _envelope_from_row(tuple(row))

    def iter_episode_events(self, episode_id: str) -> Iterator[EventEnvelope]:
        """Iterate all canonical events belonging to one episode, in seq order."""
        cursor = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM events WHERE episode_id = ? ORDER BY seq ASC",
            (episode_id,),
        )
        for row in cursor:
            yield _envelope_from_row(tuple(row))

    def get_episode(self, episode_id: str) -> Episode | None:
        """Return the episode projection row, if it exists."""
        row = self._conn.execute(
            "SELECT run_id, suite_id, instance_id, epoch_index, episode_index, seed,"
            " status, opened_seq, closed_seq FROM episodes WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        if row is None:
            return None
        return _SQLProjectionWriter._episode_from_row(episode_id, tuple(row))

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointWrittenPayload | None:
        """Return one checkpoint projection row, if it exists."""
        row = self._conn.execute(
            "SELECT run_id, up_to_seq, manifest_hash, export_path, exported_at"
            " FROM checkpoints WHERE checkpoint_id = ?",
            (checkpoint_id,),
        ).fetchone()
        if row is None:
            return None
        return CheckpointWrittenPayload(
            checkpoint_id=checkpoint_id,
            run_id=row[0],
            up_to_seq=row[1],
            manifest_hash=row[2],
            export_path=row[3],
            exported_at=datetime.fromisoformat(row[4]),
        )

    def list_budget_events(self, run_id: str | None = None) -> list[BudgetEventRecord]:
        """Return persisted budget consumption rows, optionally per run."""
        if run_id is None:
            cursor = self._conn.execute(
                "SELECT seq, run_id, kind, amount, unit, payload_json"
                " FROM budget_events ORDER BY seq"
            )
        else:
            cursor = self._conn.execute(
                "SELECT seq, run_id, kind, amount, unit, payload_json"
                " FROM budget_events WHERE run_id = ? ORDER BY seq",
                (run_id,),
            )
        return [_budget_record_from_row(row) for row in cursor]

    # ------------------------------------------------------------------
    # Projection reads
    # ------------------------------------------------------------------

    def get_memory_entry(self, memory_id: str) -> MemoryEntry | None:
        return _SQLProjectionWriter(self._conn).get_memory_entry(memory_id)

    def list_memory_entries(self, namespace: str | None = None) -> list[MemoryEntry]:
        if namespace is None:
            cursor = self._conn.execute(
                "SELECT memory_id, kind, namespace, payload_ref, searchable_view_ref,"
                " renderable_view_ref, provenance_json, lineage_json, created_seq,"
                " content_hash FROM memory_entries ORDER BY created_seq, memory_id"
            )
        else:
            cursor = self._conn.execute(
                "SELECT memory_id, kind, namespace, payload_ref, searchable_view_ref,"
                " renderable_view_ref, provenance_json, lineage_json, created_seq,"
                " content_hash FROM memory_entries WHERE namespace = ?"
                " ORDER BY created_seq, memory_id",
                (namespace,),
            )
        return [_memory_entry_from_row(row[0], tuple(row[1:])) for row in cursor]

    def list_active_memory_ids(self, namespace: str) -> list[str]:
        cursor = self._conn.execute(
            "SELECT m.memory_id FROM memory_entries m"
            " LEFT JOIN memory_status s ON s.memory_id = m.memory_id"
            " WHERE m.namespace = ? AND (s.status IS NULL OR s.status = 'active')"
            " ORDER BY m.created_seq, m.memory_id",
            (namespace,),
        )
        return [row[0] for row in cursor]

    def get_memory_status(self, memory_id: str) -> MemoryStatusProjection | None:
        row = self._conn.execute(
            "SELECT status, reason, event_id, updated_seq FROM memory_status WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        from memrl.domain.memory import MemoryStatus

        return MemoryStatusProjection(
            memory_id=memory_id,  # type: ignore[arg-type]
            status=MemoryStatus(row[0]),
            reason=row[1],
            event_id=row[2],
            updated_seq=row[3],
        )

    def get_retrieval_key(self, retrieval_key_id: str) -> RetrievalKey | None:
        row = self._conn.execute(
            "SELECT memory_id, namespace, key_type, text_ref, embedding_ref,"
            " index_version, created_seq FROM retrieval_keys WHERE retrieval_key_id = ?",
            (retrieval_key_id,),
        ).fetchone()
        if row is None:
            return None
        return _retrieval_key_from_row(retrieval_key_id, tuple(row))

    def list_retrieval_keys(self, memory_id: str) -> list[RetrievalKey]:
        cursor = self._conn.execute(
            "SELECT retrieval_key_id, memory_id, namespace, key_type, text_ref,"
            " embedding_ref, index_version, created_seq FROM retrieval_keys"
            " WHERE memory_id = ? ORDER BY created_seq, retrieval_key_id",
            (memory_id,),
        )
        return [_retrieval_key_from_row(row[0], tuple(row[1:])) for row in cursor]

    def list_retrieval_keys_by_embedding(self, embedding_ref: str) -> list[RetrievalKey]:
        """All retrieval keys referencing one embedding (outbox drain fan-out)."""
        cursor = self._conn.execute(
            "SELECT retrieval_key_id, memory_id, namespace, key_type, text_ref,"
            " embedding_ref, index_version, created_seq FROM retrieval_keys"
            " WHERE embedding_ref = ? ORDER BY created_seq, retrieval_key_id",
            (embedding_ref,),
        )
        return [_retrieval_key_from_row(row[0], tuple(row[1:])) for row in cursor]

    def get_embedding(self, embedding_ref: str) -> tuple[EmbeddingRef, list[float]] | None:
        row = self._conn.execute(
            "SELECT model_id, model_version, dimension, dtype, normalized, vector_hash,"
            " vector, created_seq FROM embeddings WHERE embedding_ref = ?",
            (embedding_ref,),
        ).fetchone()
        if row is None:
            return None
        ref = EmbeddingRef(
            embedding_ref=embedding_ref,
            model_id=row[0],
            model_version=row[1],
            dimension=row[2],
            dtype=row[3],
            normalized=bool(row[4]),
            vector_hash=row[5],
            created_seq=row[7],
        )
        return ref, decode_vector(row[6], row[3])

    def get_utility(
        self,
        memory_id: str,
        learner_id: str,
        learner_version: str,
        context_key: str = "global",
    ) -> UtilityEstimate | None:
        row = self._conn.execute(
            "SELECT value, visits, state_json, updated_seq FROM utility_estimates"
            " WHERE memory_id = ? AND learner_id = ? AND learner_version = ?"
            " AND context_key = ?",
            (memory_id, learner_id, learner_version, context_key),
        ).fetchone()
        if row is None:
            return None
        return UtilityEstimate(
            memory_id=memory_id,  # type: ignore[arg-type]
            learner_id=learner_id,
            learner_version=learner_version,
            context_key=context_key,
            value=row[0],
            visits=row[1],
            state_json=row[2],
            updated_seq=row[3],
        )

    def list_utilities(self) -> list[UtilityEstimate]:
        cursor = self._conn.execute(
            "SELECT memory_id, learner_id, learner_version, context_key, value, visits,"
            " state_json, updated_seq FROM utility_estimates"
            " ORDER BY memory_id, learner_id, learner_version, context_key"
        )
        return [
            UtilityEstimate(
                memory_id=row[0],
                learner_id=row[1],
                learner_version=row[2],
                context_key=row[3],
                value=row[4],
                visits=row[5],
                state_json=row[6],
                updated_seq=row[7],
            )
            for row in cursor
        ]

    def get_artifact_ref(self, sha256: str) -> ArtifactRef | None:
        row = self._conn.execute(
            "SELECT size, mime, compression, producer, artifact_schema FROM artifacts"
            " WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        if row is None:
            return None
        return ArtifactRef(
            sha256=sha256,
            size=row[0],
            mime=row[1],
            compression=row[2],
            producer=row[3],
            artifact_schema=row[4],
        )

    def list_undrained_outbox(self) -> list[IndexOutboxRecord]:
        """Return pending key-level vector-index operations in commit order."""
        cursor = self._conn.execute(
            "SELECT outbox_id, operation, retrieval_key_id, embedding_ref,"
            " index_version, created_seq FROM index_outbox"
            " WHERE drained_seq IS NULL ORDER BY outbox_id"
        )
        return [
            IndexOutboxRecord(
                outbox_id=row[0],
                operation=IndexOperation(row[1]),
                retrieval_key_id=row[2],
                embedding_ref=row[3],
                index_version=row[4],
                created_seq=row[5],
            )
            for row in cursor
        ]

    def mark_outbox_drained(self, outbox_ids: Sequence[int], drained_seq: int) -> None:
        """Mark outbox rows drained. Operational bookkeeping only.

        Deliberately *not* a canonical event: the vector index is a
        rebuildable projection, so drain progress has no replay semantics
        and is excluded from checkpoint exports and replay equivalence.
        Losing ``drained_seq`` on crash only causes harmless index re-upserts.
        """
        with self.transaction("drain_outbox"):
            for outbox_id in outbox_ids:
                self._conn.execute(
                    "UPDATE index_outbox SET drained_seq = ? WHERE outbox_id = ?",
                    (drained_seq, outbox_id),
                )

    def read_projection_snapshot(self) -> ProjectionSnapshot:
        """Read all projection tables into an in-memory snapshot.

        Used by checkpoint export validation and replay equivalence checks.
        """
        from memrl.storage.payloads import CheckpointWrittenPayload as _CP

        snapshot = ProjectionSnapshot()
        for row in self._conn.execute(
            "SELECT run_id, experiment_id, arm_id, replicate_index,"
            " config_resolved_hash, created_seq FROM runs"
        ):
            run = Run(
                run_id=row[0],
                experiment_id=row[1],
                arm_id=row[2],
                replicate_index=row[3],
                config_resolved_hash=row[4],
            )
            snapshot.runs[run.run_id] = run
            snapshot.run_created_seq[run.run_id] = row[5]
        for row in self._conn.execute(
            "SELECT episode_id, run_id, suite_id, instance_id, epoch_index,"
            " episode_index, seed, status, opened_seq, closed_seq FROM episodes"
        ):
            episode = _SQLProjectionWriter._episode_from_row(row[0], tuple(row[1:]))
            snapshot.episodes[episode.episode_id] = episode
        for row in self._conn.execute(
            "SELECT decision_point_id, episode_id, kind, ordinal, opened_seq,"
            " closed_seq FROM decision_points"
        ):
            dp = DecisionPoint(
                decision_point_id=row[0],
                episode_id=row[1],
                kind=row[2],
                ordinal=row[3],
                opened_seq=row[4],
                closed_seq=row[5],
            )
            snapshot.decision_points[dp.decision_point_id] = dp
        for row in self._conn.execute(
            "SELECT decision_point_id, seq, kind, record_json FROM retrieval_decisions"
        ):
            snapshot.retrieval_decisions[(row[0], row[1])] = (row[2], json.loads(row[3]))
        for entry in self.list_memory_entries():
            snapshot.memory_entries[entry.memory_id] = entry
        for row in self._conn.execute(
            "SELECT retrieval_key_id, memory_id, namespace, key_type, text_ref,"
            " embedding_ref, index_version, created_seq FROM retrieval_keys"
        ):
            key = _retrieval_key_from_row(row[0], tuple(row[1:]))
            snapshot.retrieval_keys[key.retrieval_key_id] = key
        for row in self._conn.execute("SELECT embedding_ref FROM embeddings"):
            got = self.get_embedding(row[0])
            if got is not None:
                snapshot.embeddings[row[0]] = got
        for row in self._conn.execute(
            "SELECT source_id, relation, target_id, created_seq FROM memory_relations"
            " ORDER BY rowid"
        ):
            snapshot.relations.append(
                MemoryRelation(
                    source_id=row[0],
                    relation=row[1],
                    target_id=row[2],
                    created_seq=row[3],
                )
            )
        for row in self._conn.execute("SELECT memory_id FROM memory_status"):
            status = self.get_memory_status(row[0])
            if status is not None:
                snapshot.statuses[status.memory_id] = status
        for estimate in self.list_utilities():
            snapshot.utilities[
                (
                    estimate.memory_id,
                    estimate.learner_id,
                    estimate.learner_version,
                    estimate.context_key,
                )
            ] = estimate
        for row in self._conn.execute(
            "SELECT checkpoint_id, run_id, up_to_seq, manifest_hash, export_path,"
            " exported_at FROM checkpoints"
        ):
            snapshot.checkpoints[row[0]] = _CP(
                checkpoint_id=row[0],
                run_id=row[1],
                up_to_seq=row[2],
                manifest_hash=row[3],
                export_path=row[4],
                exported_at=datetime.fromisoformat(row[5]),
            )
        for record in self.list_budget_events():
            snapshot.budget_events[record.seq] = record
        return snapshot

    def close(self) -> None:
        self._conn.close()


class SQLiteTransaction:
    """One atomic unit of work. Context manager: commit on clean exit."""

    def __init__(self, store: SQLiteEventStore, name: str) -> None:
        self._store = store
        self._name = name
        self._conn = store._conn
        self._writer = _SQLProjectionWriter(self._conn)
        self._next_seq = 0
        self._closed = False
        self._writer_lock_acquired = False
        self._transaction_started = False

    def __enter__(self) -> SQLiteTransaction:
        self._store._writer_lock.acquire()
        self._writer_lock_acquired = True
        try:
            if self._store._txn_depth != 0:
                raise StoreError(f"nested transactions are not supported (wanted: {self._name})")
            self._conn.execute("BEGIN IMMEDIATE")
            self._transaction_started = True
            self._store._txn_depth += 1
            self._next_seq = self._store.latest_seq() + 1
            return self
        except BaseException:
            if self._transaction_started:
                self._conn.rollback()
                self._store._txn_depth -= 1
                self._transaction_started = False
            self._writer_lock_acquired = False
            self._store._writer_lock.release()
            raise

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._store._txn_depth -= 1
            self._transaction_started = False
            self._closed = True
            if self._writer_lock_acquired:
                self._writer_lock_acquired = False
                self._store._writer_lock.release()

    # ------------------------------------------------------------------
    # Event primitives
    # ------------------------------------------------------------------

    def _insert_event(
        self,
        *,
        event_type: EventType,
        run_id: str,
        episode_id: str | None,
        operation_id: str,
        wall_time: datetime,
        build_payload: Callable[[int, str], dict[str, Any]],
    ) -> EventEnvelope:
        """Insert one canonical event and fold it into projections.

        ``build_payload(seq, event_id)`` produces the payload with all
        seq-dependent fields stamped. Idempotency: if ``operation_id`` is
        already committed, the payload is rebuilt with the *original*
        seq/event_id and compared; identical content returns the existing
        envelope (no double mutation), conflicting content raises
        ``DuplicateOperationError``.

        ``wall_time`` is audit metadata recorded at first commit, not part
        of the operation identity: crash resume legitimately re-applies an
        operation with a fresh wall-clock reading and must not conflict.
        The stored envelope keeps the original ``wall_time``.
        """
        existing = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM events WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        if existing is not None:
            envelope = _envelope_from_row(tuple(existing))
            event = envelope.event
            expected = build_payload(envelope.seq, event.event_id)
            same = (
                event.event_type is event_type
                and event.run_id == run_id
                and event.episode_id == episode_id
                and json.loads(canonical_json(event.payload))
                == json.loads(canonical_json(expected))
            )
            if not same:
                raise DuplicateOperationError(
                    f"operation_id {operation_id} already committed with different content"
                )
            return envelope

        seq = self._next_seq
        self._next_seq += 1
        event_id = new_id()
        payload = build_payload(seq, event_id)
        event = Event(
            event_id=EventId(event_id),
            operation_id=OperationId(operation_id),
            event_type=event_type,
            run_id=run_id,
            episode_id=episode_id,
            wall_time=wall_time,
            payload=payload,
        )
        self._conn.execute(
            "INSERT INTO events (seq, event_id, operation_id, event_type, run_id,"
            " episode_id, wall_time, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                seq,
                event.event_id,
                event.operation_id,
                event.event_type.value,
                event.run_id,
                event.episode_id,
                event.wall_time.isoformat(),
                canonical_json(payload),
            ),
        )
        envelope = EventEnvelope(seq=seq, event=event)
        apply_envelope(self._writer, envelope)
        return envelope

    def append_event(self, event: Event) -> EventEnvelope:
        """Append an audit-only event (no projection effect for unknown types)."""
        return self._insert_event(
            event_type=event.event_type,
            run_id=event.run_id,
            episode_id=event.episode_id,
            operation_id=event.operation_id,
            wall_time=event.wall_time,
            build_payload=lambda _seq, _event_id: event.payload,
        )

    def register_artifact(self, ref: ArtifactRef) -> None:
        """Register a physical artifact descriptor. Content itself lives in the CAS.

        The SHA-256 address identifies bytes, not the event-specific purpose of
        those bytes.  Identical content may therefore be reused by different
        producers, logical schemas, and mime labels (the empty byte string is
        the common case: empty Memory inject is ``text/plain``, an empty
        provider body is ``application/json``).  The first producer/schema/mime
        remain the canonical physical-row annotation; each referencing Event
        carries its own semantic context.  Size and compression must still
        agree so a bad hash/descriptor cannot be silently accepted.
        """
        existing = self._store.get_artifact_ref(ref.sha256)
        if existing is not None:
            if (existing.size, existing.compression) != (ref.size, ref.compression):
                raise StoreError(f"conflicting artifact metadata: {ref.sha256}")
            return
        self._conn.execute(
            "INSERT INTO artifacts (sha256, size, mime, compression, producer,"
            " artifact_schema, created_seq) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ref.sha256,
                ref.size,
                ref.mime,
                ref.compression,
                ref.producer,
                ref.artifact_schema,
                self._next_seq,
            ),
        )

    # ------------------------------------------------------------------
    # Stamped projection-bearing helpers
    # ------------------------------------------------------------------
    # Seq-dependent fields (created_seq, opened_seq, updated_seq, ...) are
    # assigned by the store from the event's logical sequence number; callers
    # pass models with those fields set to 0 and receive the stamped values
    # back through the returned envelope.

    def start_run(self, run: Run, *, operation_id: str, wall_time: datetime) -> EventEnvelope:
        return self._insert_event(
            event_type=EventType.RUN_STARTED,
            run_id=run.run_id,
            episode_id=None,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=lambda _seq, _eid: RunStartedPayload(run=run).model_dump(mode="json"),
        )

    def open_episode(
        self, episode: Episode, *, operation_id: str, wall_time: datetime
    ) -> EventEnvelope:
        def build(seq: int, _eid: str) -> dict[str, Any]:
            stamped = episode.model_copy(update={"opened_seq": seq})
            return EpisodePreparedPayload(episode=stamped).model_dump(mode="json")

        return self._insert_event(
            event_type=EventType.EPISODE_PREPARED,
            run_id=episode.spec.run_id,
            episode_id=episode.episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=build,
        )

    def complete_episode(
        self,
        episode_id: str,
        status: EpisodeStatus,
        *,
        run_id: str,
        operation_id: str,
        wall_time: datetime,
    ) -> EventEnvelope:
        return self._insert_event(
            event_type=EventType.EPISODE_COMPLETED,
            run_id=run_id,
            episode_id=episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=lambda _seq, _eid: EpisodeCompletedPayload(
                episode_id=episode_id, status=status
            ).model_dump(mode="json"),
        )

    def open_decision_point(
        self,
        decision_point: DecisionPoint,
        *,
        run_id: str,
        operation_id: str,
        wall_time: datetime,
    ) -> EventEnvelope:
        def build(seq: int, _eid: str) -> dict[str, Any]:
            stamped = decision_point.model_copy(update={"opened_seq": seq})
            return DecisionPointOpenedPayload(decision_point=stamped).model_dump(mode="json")

        return self._insert_event(
            event_type=EventType.DECISION_POINT_OPENED,
            run_id=run_id,
            episode_id=decision_point.episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=build,
        )

    def record_retrieval_decision(
        self,
        event_type: EventType,
        decision_point_id: str,
        record: dict[str, Any],
        *,
        run_id: str,
        episode_id: str,
        operation_id: str,
        wall_time: datetime,
    ) -> EventEnvelope:
        """Record one recall/selection/render stage of a decision point."""
        from memrl.storage.projection import _RETRIEVAL_KIND_BY_EVENT

        if event_type not in _RETRIEVAL_KIND_BY_EVENT:
            raise StoreError(f"not a retrieval decision event type: {event_type}")
        return self._insert_event(
            event_type=event_type,
            run_id=run_id,
            episode_id=episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=lambda _seq, _eid: RetrievalDecisionPayload(
                decision_point_id=decision_point_id, record=record
            ).model_dump(mode="json"),
        )

    def commit_memories(
        self,
        *,
        run_id: str,
        episode_id: str,
        operation_id: str,
        wall_time: datetime,
        entries: Sequence[MemoryEntry] = (),
        retrieval_keys: Sequence[RetrievalKey] = (),
        embeddings: Sequence[EmbeddingPayload] = (),
        relations: Sequence[MemoryRelation] = (),
        status_changes: Sequence[MemoryStatusProjection] = (),
    ) -> EventEnvelope:
        """Atomically commit memory entries, keys, embeddings and lineage.

        ``created_seq`` / ``updated_seq`` / status ``event_id`` fields are
        stamped with this event's sequence number.
        """

        def build(seq: int, event_id: str) -> dict[str, Any]:
            return MemoriesCommittedPayload(
                entries=[e.model_copy(update={"created_seq": seq}) for e in entries],
                retrieval_keys=[k.model_copy(update={"created_seq": seq}) for k in retrieval_keys],
                embeddings=[
                    EmbeddingPayload(
                        ref=p.ref.model_copy(update={"created_seq": seq}),
                        index_version=p.index_version,
                        vector=p.vector,
                    )
                    for p in embeddings
                ],
                relations=[r.model_copy(update={"created_seq": seq}) for r in relations],
                status_changes=[
                    s.model_copy(update={"updated_seq": seq, "event_id": event_id})
                    for s in status_changes
                ],
            ).model_dump(mode="json")

        already_committed = (
            self._conn.execute(
                "SELECT 1 FROM events WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            is not None
        )
        envelope = self._insert_event(
            event_type=EventType.MEMORIES_COMMITTED,
            run_id=run_id,
            episode_id=episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=build,
        )
        if not already_committed:
            queued_outbox: set[tuple[str, str, str]] = set()

            def queue_outbox(
                operation: str,
                key: RetrievalKey,
                embedding_ref: str | None,
            ) -> None:
                identity = (operation, str(key.retrieval_key_id), key.index_version)
                if identity in queued_outbox:
                    return
                queued_outbox.add(identity)
                self._conn.execute(
                    "INSERT INTO index_outbox (operation, retrieval_key_id,"
                    " embedding_ref, index_version, created_seq, drained_seq)"
                    " VALUES (?, ?, ?, ?, ?, NULL)",
                    (
                        operation,
                        key.retrieval_key_id,
                        embedding_ref,
                        key.index_version,
                        envelope.seq,
                    ),
                )

            # Queue mutations at retrieval-key granularity because the vector
            # index stores one point per key. A new key may reuse an old
            # embedding and must still receive its own upsert job.
            for key in retrieval_keys:
                if key.embedding_ref is None:
                    continue
                created_here = self._conn.execute(
                    "SELECT 1 FROM retrieval_keys WHERE retrieval_key_id = ? AND created_seq = ?",
                    (key.retrieval_key_id, envelope.seq),
                ).fetchone()
                if created_here is not None:
                    queue_outbox("upsert", key, key.embedding_ref)

            # Lifecycle changes synchronize every key point with canonical
            # visibility. Reactivation re-upserts keys (including keys whose
            # original job was drained long ago); inactive states remove them.
            for status in status_changes:
                for key in self._store.list_retrieval_keys(str(status.memory_id)):
                    if status.status == MemoryStatus.ACTIVE:
                        if key.embedding_ref is None:
                            continue
                        queue_outbox("upsert", key, key.embedding_ref)
                    else:
                        queue_outbox("delete", key, None)
        return envelope

    def seed_memory_bank(
        self,
        *,
        run_id: str,
        operation_id: str,
        wall_time: datetime,
        source_run_id: str,
        source_checkpoint_id: str,
        source_checkpoint_manifest_hash: str,
        source_up_to_seq: int,
        source_namespace: str,
        target_namespace: str,
        entries: Sequence[MemoryEntry] = (),
        retrieval_keys: Sequence[RetrievalKey] = (),
        embeddings: Sequence[EmbeddingPayload] = (),
        relations: Sequence[MemoryRelation] = (),
        status_changes: Sequence[MemoryStatusProjection] = (),
        utilities: Sequence[UtilityEstimate] = (),
        seed_contract_hash: str | None = None,
        recovery_deltas: Sequence[RecoveryCheckpointDeltaPayload] = (),
    ) -> EventEnvelope:
        """Initialize a new Run bank from one verified immutable checkpoint."""

        def build(seq: int, event_id: str) -> dict[str, Any]:
            return MemoryBankSeededPayload(
                source_run_id=source_run_id,
                source_checkpoint_id=source_checkpoint_id,
                source_checkpoint_manifest_hash=source_checkpoint_manifest_hash,
                source_up_to_seq=source_up_to_seq,
                source_namespace=source_namespace,
                target_namespace=target_namespace,
                entries=[e.model_copy(update={"created_seq": seq}) for e in entries],
                retrieval_keys=[
                    key.model_copy(update={"created_seq": seq}) for key in retrieval_keys
                ],
                embeddings=[
                    EmbeddingPayload(
                        ref=item.ref.model_copy(update={"created_seq": seq}),
                        index_version=item.index_version,
                        vector=item.vector,
                    )
                    for item in embeddings
                ],
                relations=[item.model_copy(update={"created_seq": seq}) for item in relations],
                status_changes=[
                    item.model_copy(update={"updated_seq": seq, "event_id": event_id})
                    for item in status_changes
                ],
                utilities=[item.model_copy(update={"updated_seq": seq}) for item in utilities],
                seed_contract_hash=seed_contract_hash,
                recovery_deltas=list(recovery_deltas),
            ).model_dump(mode="json")

        already_seeded = (
            self._conn.execute(
                "SELECT 1 FROM events WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            is not None
        )
        envelope = self._insert_event(
            event_type=EventType.MEMORY_BANK_SEEDED,
            run_id=run_id,
            episode_id=None,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=build,
        )
        if not already_seeded:
            status_by_memory = {str(item.memory_id): item.status for item in status_changes}
            for key in retrieval_keys:
                if key.embedding_ref is None:
                    continue
                operation = (
                    "upsert"
                    if status_by_memory.get(str(key.memory_id), MemoryStatus.ACTIVE)
                    == MemoryStatus.ACTIVE
                    else "delete"
                )
                self._conn.execute(
                    "INSERT INTO index_outbox (operation, retrieval_key_id,"
                    " embedding_ref, index_version, created_seq, drained_seq)"
                    " VALUES (?, ?, ?, ?, ?, NULL)",
                    (
                        operation,
                        key.retrieval_key_id,
                        key.embedding_ref if operation == "upsert" else None,
                        key.index_version,
                        envelope.seq,
                    ),
                )
        return envelope

    def commit_utilities(
        self,
        *,
        run_id: str,
        episode_id: str,
        operation_id: str,
        wall_time: datetime,
        estimates: Sequence[UtilityEstimate],
    ) -> EventEnvelope:
        """Atomically upsert utility estimates; ``updated_seq`` is stamped."""

        def build(seq: int, _eid: str) -> dict[str, Any]:
            stamped = [e.model_copy(update={"updated_seq": seq}) for e in estimates]
            return UtilitiesUpdatedPayload(estimates=stamped).model_dump(mode="json")

        return self._insert_event(
            event_type=EventType.UTILITIES_UPDATED,
            run_id=run_id,
            episode_id=episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=build,
        )

    def record_budget_consumption(
        self,
        *,
        run_id: str,
        episode_id: str | None,
        kind: str,
        amount: float,
        unit: str,
        operation_key: str,
        detail: dict[str, Any] | None = None,
        operation_id: str,
        wall_time: datetime,
    ) -> EventEnvelope:
        """Append one canonical budget consumption event and fold the row.

        ``operation_key`` is the caller-chosen stable identity of the
        consumption (persisted in the payload and the folded row); the
        caller derives ``operation_id`` from it so resume dedupes by key.
        """
        return self._insert_event(
            event_type=EventType.BUDGET_CONSUMED,
            run_id=run_id,
            episode_id=episode_id,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=lambda _seq, _eid: BudgetConsumedPayload(
                episode_id=episode_id,
                kind=kind,
                amount=amount,
                unit=unit,
                operation_key=operation_key,
                detail=detail or {},
            ).model_dump(mode="json"),
        )

    def write_checkpoint(
        self,
        *,
        checkpoint_id: str,
        run_id: str,
        manifest_hash: str,
        export_path: str,
        operation_id: str,
        wall_time: datetime,
    ) -> EventEnvelope:
        """Record a checkpoint export.

        ``up_to_seq`` is the highest event seq covered by the export: every
        event committed before this checkpoint event, i.e. ``seq - 1``. The
        checkpoint event is never part of its own export, so this matches
        the exported manifest exactly.
        """

        def build(seq: int, _eid: str) -> dict[str, Any]:
            return CheckpointWrittenPayload(
                checkpoint_id=checkpoint_id,
                run_id=run_id,
                up_to_seq=seq - 1,
                manifest_hash=manifest_hash,
                export_path=export_path,
                exported_at=wall_time,
            ).model_dump(mode="json")

        return self._insert_event(
            event_type=EventType.CHECKPOINT_WRITTEN,
            run_id=run_id,
            episode_id=None,
            operation_id=operation_id,
            wall_time=wall_time,
            build_payload=build,
        )
