"""Owner-directed recovery: abandon OPEN episodes of a paused run.

A paused run can leave in-flight episodes at ``EpisodeStatus.OPEN``.  The
rolling scheduler only skips terminal episodes (an OPEN one is re-prepared
and aborts the resume), so the owner may deliberately abandon them: each
OPEN episode is closed as ``CANCELLED`` with an ``OUTCOME_CLASSIFIED``
audit event, mirroring the engine's no-learning closes.  No memory,
utility, credit or draft writes ever happen here.

Both the audit event and the close use deterministic operation ids
(``episode_operation_id``), and episodes already terminal are skipped
before writing, so re-running after a successful call is a no-op.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, new_id
from memrl.domain.episode import TERMINAL_STATUSES, EpisodeStatus
from memrl.domain.events import Event, EventId, EventType, OperationId
from memrl.engine.errors import EngineError
from memrl.engine.state import EpisodePhase, episode_operation_id
from memrl.storage.sqlite_store import SQLiteEventStore, SQLiteWriterLock


class AbandonmentError(EngineError):
    """The abandonment request is unsafe to apply (fail-closed)."""


class AbandonmentResult(StrictModel):
    """Outcome of one ``abandon_open_episodes`` call."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    #: Episodes closed as CANCELLED by this call, sorted by episode id.
    abandoned: list[str]
    #: Episodes already terminal at read time (skipped), sorted by id.
    already_terminal: list[str]


def find_run_episode_ids(store: SQLiteEventStore, *, run_id: str) -> tuple[list[str], list[str]]:
    """Return ``(open, terminal)`` episode ids of ``run_id``, sorted by id.

    Read-only and fail-closed: a run absent from the store projection
    raises ``AbandonmentError`` rather than abandoning nothing silently.
    """
    snapshot = store.read_projection_snapshot()
    if run_id not in snapshot.runs:
        raise AbandonmentError(f"unknown run: {run_id}")
    open_ids: list[str] = []
    terminal_ids: list[str] = []
    for episode_id, episode in snapshot.episodes.items():
        if episode.spec.run_id != run_id:
            continue
        if episode.status is EpisodeStatus.OPEN:
            open_ids.append(episode_id)
        elif episode.status in TERMINAL_STATUSES:
            terminal_ids.append(episode_id)
        else:
            raise AbandonmentError(
                f"episode {episode_id} has unexpected status {episode.status.value}"
            )
    return sorted(open_ids), sorted(terminal_ids)


def abandon_open_episodes(
    store_path: Path,
    *,
    run_id: str,
    reason: str,
    wall_time: Callable[[], datetime] | None = None,
    writer_lock: SQLiteWriterLock | None = None,
) -> AbandonmentResult:
    """Close every OPEN episode of ``run_id`` as ``CANCELLED``.

    Per episode, one store transaction appends an ``OUTCOME_CLASSIFIED``
    audit event (``reason``, ``status``, ``actor`` attestation) and closes
    the episode via ``complete_episode`` — the same shape as the engine's
    no-learning closes.  Episodes already terminal are skipped before
    writing, so a re-run after success returns empty ``abandoned`` instead
    of raising a duplicate-operation or illegal-transition error.
    """
    if not reason.strip():
        raise AbandonmentError("reason must be non-empty")
    now = wall_time if wall_time is not None else lambda: datetime.now(timezone.utc)
    store = SQLiteEventStore(store_path, writer_lock=writer_lock)
    try:
        open_ids, terminal_ids = find_run_episode_ids(store, run_id=run_id)
        abandoned: list[str] = []
        for episode_id in open_ids:
            with store.transaction("abandon_open_episode") as txn:
                txn.append_event(
                    Event(
                        event_id=EventId(new_id()),
                        operation_id=OperationId(
                            episode_operation_id(
                                episode_id, EpisodePhase.CLASSIFY_OUTCOME, "abandoned"
                            )
                        ),
                        event_type=EventType.OUTCOME_CLASSIFIED,
                        run_id=run_id,
                        episode_id=episode_id,
                        wall_time=now(),
                        payload={
                            "reason": reason,
                            "status": EpisodeStatus.CANCELLED.value,
                            "actor": "owner_directed_recovery",
                        },
                    )
                )
                txn.complete_episode(
                    episode_id,
                    EpisodeStatus.CANCELLED,
                    run_id=run_id,
                    operation_id=episode_operation_id(
                        episode_id, EpisodePhase.COMMIT_EPISODE, "close:abandoned"
                    ),
                    wall_time=now(),
                )
            abandoned.append(episode_id)
    finally:
        store.close()
    return AbandonmentResult(
        run_id=run_id,
        reason=reason,
        abandoned=abandoned,
        already_terminal=terminal_ids,
    )
