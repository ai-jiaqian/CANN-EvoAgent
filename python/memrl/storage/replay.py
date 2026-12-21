"""Projection replay and store validation (architecture section 16).

Only ``ProjectionReplay`` is in M1 scope: rebuild store, utility and metric
projections from canonical events. Recorded-agent, decision and live replays
arrive with later milestones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from memrl.storage.projection import ProjectionSnapshot, replay_events
from memrl.storage.sqlite_store import SQLiteEventStore


def replay_store(store: SQLiteEventStore) -> ProjectionSnapshot:
    """Rebuild the full projection snapshot from the canonical event stream."""
    return replay_events(list(store.iter_events()))


@dataclass
class ValidationReport:
    """Result of validating a store against its own event stream."""

    ok: bool
    issues: list[str] = field(default_factory=list)
    event_count: int = 0


def validate_store(store: SQLiteEventStore) -> ValidationReport:
    """Fail-closed validation of canonical store invariants.

    Checks: contiguous monotonic ``seq`` starting at 1; unique operation
    ids (enforced by schema); every memory entry's artifact refs registered;
    and replayed projections identical to the live projection tables.
    """
    issues: list[str] = []
    envelopes = list(store.iter_events())
    for expected, envelope in enumerate(envelopes, start=1):
        if envelope.seq != expected:
            issues.append(f"event seq gap: expected {expected}, found {envelope.seq}")
            break

    replayed = replay_events(envelopes)
    live = store.read_projection_snapshot()
    if replayed != live:
        diffs = _snapshot_diff(replayed, live)
        issues.extend(diffs)

    for entry in live.memory_entries.values():
        for ref in (entry.payload_ref, entry.searchable_view_ref, entry.renderable_view_ref):
            if store.get_artifact_ref(ref) is None:
                issues.append(f"memory {entry.memory_id} references unregistered artifact {ref}")
    for key in live.retrieval_keys.values():
        if key.text_ref is not None and store.get_artifact_ref(key.text_ref) is None:
            issues.append(f"retrieval key {key.retrieval_key_id} references unregistered artifact")

    return ValidationReport(ok=not issues, issues=issues, event_count=len(envelopes))


def _snapshot_diff(a: ProjectionSnapshot, b: ProjectionSnapshot) -> list[str]:
    issues: list[str] = []
    for name in (
        "runs",
        "run_created_seq",
        "episodes",
        "decision_points",
        "retrieval_decisions",
        "memory_entries",
        "retrieval_keys",
        "embeddings",
        "relations",
        "statuses",
        "utilities",
        "checkpoints",
        "budget_events",
    ):
        va = getattr(a, name)
        vb = getattr(b, name)
        if va != vb:
            issues.append(f"projection mismatch in {name}")
    return issues
