"""Deterministic planning for infrastructure-invalid Episode recovery."""

from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType
from memrl.storage.sqlite_store import SQLiteEventStore


class RecoveryPlanningError(ValueError):
    """Formal evidence is unsafe or ambiguous for automatic recovery."""


class RecoveryAction(str, Enum):
    """Accepted recovery actions for leaderboard collection."""

    FULL_EPISODE_RERUN = "full_episode_rerun"


class RecoveryCandidate(StrictModel):
    """One source Episode bound to an idempotent recovery contract."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    recovery_id: str = Field(min_length=64, max_length=64)
    source_experiment_id: str = Field(min_length=1)
    source_run_id: str = Field(min_length=1)
    source_arm_id: str = Field(min_length=1)
    source_episode_id: str = Field(min_length=1)
    instance_id: str = Field(min_length=1)
    epoch_index: int = Field(ge=0)
    source_status: EpisodeStatus
    reason_code: str = Field(min_length=1)
    action: RecoveryAction
    source_snapshot_hash: str = Field(min_length=64, max_length=64)
    target_snapshot_hash: str = Field(min_length=64, max_length=64)
    budget_profile_id: str = Field(min_length=1)
    agent_finished: bool
    evaluation_started: bool
    evaluation_completed: bool
    provider_request_count: int = Field(ge=0)
    provider_response_count: int = Field(ge=0)
    learning_allowed: Literal[False] = False


class RecoveryPlan(StrictModel):
    """Stable plan emitted repeatedly by hourly monitoring."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    planner_id: Literal["cann_recovery_planner_v1"] = "cann_recovery_planner_v1"
    source_experiment_id: str = Field(min_length=1)
    target_snapshot_hash: str = Field(min_length=64, max_length=64)
    budget_profile_id: str = Field(min_length=1)
    candidates: list[RecoveryCandidate]


_RECOVERABLE = {
    EpisodeStatus.INFRA_ERROR: "infrastructure_error",
    EpisodeStatus.BUDGET_EXHAUSTED: "episode_budget_exhausted",
    EpisodeStatus.INVALID_LOG: "invalid_runtime_log",
}


def _stable_id(*parts: object) -> str:
    return hashlib.sha256(canonical_json([str(part) for part in parts]).encode("utf-8")).hexdigest()


def _source_snapshot_hash(store: SQLiteEventStore) -> str:
    hashes = {
        str(envelope.event.payload.get("snapshot_hash"))
        for envelope in store.iter_events()
        if envelope.event_type is EventType.SNAPSHOT_BOUND
    }
    if len(hashes) != 1:
        raise RecoveryPlanningError(f"expected one source snapshot binding, got {sorted(hashes)}")
    value = hashes.pop()
    if len(value) != 64:
        raise RecoveryPlanningError("source snapshot binding is not sha256")
    return value


def plan_store_recovery(
    store: SQLiteEventStore,
    *,
    source_experiment_id: str,
    source_arm_id: str,
    target_snapshot_hash: str,
    budget_profile_id: str,
) -> list[RecoveryCandidate]:
    """Classify recoverable terminal Episodes without mutating the source store."""

    source_snapshot_hash = _source_snapshot_hash(store)
    snapshot = store.read_projection_snapshot()
    candidates: list[RecoveryCandidate] = []
    for episode in sorted(snapshot.episodes.values(), key=lambda item: item.spec.episode_index):
        reason_code = _RECOVERABLE.get(episode.status)
        if reason_code is None:
            continue
        envelopes = list(store.iter_episode_events(str(episode.episode_id)))
        mutation_events = [
            envelope
            for envelope in envelopes
            if envelope.event_type
            in {
                EventType.MEMORIES_COMMITTED,
                EventType.UTILITIES_UPDATED,
                EventType.CREDITS_ASSIGNED,
            }
            and any(envelope.event.payload.get(key) for key in ("entries", "estimates", "credits"))
        ]
        if mutation_events:
            raise RecoveryPlanningError(
                f"invalid source Episode {episode.episode_id} contains learning mutations"
            )
        event_types = [envelope.event_type for envelope in envelopes]
        request_count = event_types.count(EventType.AGENT_REQUEST_RAW)
        response_count = event_types.count(EventType.AGENT_RESPONSE_RAW)
        recovery_id = _stable_id(
            "cann-recovery-v1",
            source_experiment_id,
            source_arm_id,
            episode.episode_id,
            RecoveryAction.FULL_EPISODE_RERUN.value,
            target_snapshot_hash,
            budget_profile_id,
        )
        candidates.append(
            RecoveryCandidate(
                recovery_id=recovery_id,
                source_experiment_id=source_experiment_id,
                source_run_id=str(episode.spec.run_id),
                source_arm_id=source_arm_id,
                source_episode_id=str(episode.episode_id),
                instance_id=str(episode.spec.instance_id),
                epoch_index=episode.spec.epoch_index,
                source_status=episode.status,
                reason_code=reason_code,
                action=RecoveryAction.FULL_EPISODE_RERUN,
                source_snapshot_hash=source_snapshot_hash,
                target_snapshot_hash=target_snapshot_hash,
                budget_profile_id=budget_profile_id,
                agent_finished=EventType.AGENT_FINISHED in event_types,
                evaluation_started=EventType.EVALUATION_STARTED in event_types,
                evaluation_completed=EventType.EVALUATION_COMPLETED in event_types,
                provider_request_count=request_count,
                provider_response_count=response_count,
            )
        )
    return candidates


def plan_evidence_roots(
    roots: dict[str, Path],
    *,
    source_experiment_id: str,
    target_snapshot_hash: str,
    budget_profile_id: str,
) -> RecoveryPlan:
    """Plan every isolated Arm root and deduplicate by recovery identity."""

    by_id: dict[str, RecoveryCandidate] = {}
    for arm_id, evidence_root in sorted(roots.items()):
        stores = sorted((evidence_root / "engine" / "runs").glob("*/events.sqlite"))
        if len(stores) != 1:
            raise RecoveryPlanningError(
                f"arm {arm_id} must contain exactly one canonical SQLite store"
            )
        store = SQLiteEventStore(stores[0])
        try:
            for candidate in plan_store_recovery(
                store,
                source_experiment_id=source_experiment_id,
                source_arm_id=arm_id,
                target_snapshot_hash=target_snapshot_hash,
                budget_profile_id=budget_profile_id,
            ):
                previous = by_id.get(candidate.recovery_id)
                if previous is not None and previous != candidate:
                    raise RecoveryPlanningError(
                        f"conflicting recovery identity: {candidate.recovery_id}"
                    )
                by_id[candidate.recovery_id] = candidate
        finally:
            store.close()
    return RecoveryPlan(
        source_experiment_id=source_experiment_id,
        target_snapshot_hash=target_snapshot_hash,
        budget_profile_id=budget_profile_id,
        candidates=[by_id[key] for key in sorted(by_id)],
    )
