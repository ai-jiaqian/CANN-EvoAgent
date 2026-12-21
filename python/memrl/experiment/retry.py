"""Bounded infra recovery over immutable Episode attempts and canonical events."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Literal

from pydantic import Field, field_validator

from memrl.domain.base import StrictModel, canonical_json, new_id, utc_aware
from memrl.domain.episode import TERMINAL_STATUSES, EpisodeStatus
from memrl.domain.events import Event, EventId, EventType, OperationId
from memrl.engine.errors import EpisodePaused
from memrl.experiment.scheduler import ScheduledEpisode, stable_id
from memrl.storage.sqlite_store import SQLiteEventStore

# A task can finish normally without succeeding. Invalid/cancelled evidence
# cannot resolve a sample and must remain blocked across process restarts.
RESOLVED_STATUSES = frozenset(
    {
        EpisodeStatus.COMPLETE,
        EpisodeStatus.EFFECTIVE_FAILURE,
        EpisodeStatus.BUDGET_EXHAUSTED,
        EpisodeStatus.RED_LINE_VIOLATION,
    }
)
BLOCKING_STATUSES = TERMINAL_STATUSES - RESOLVED_STATUSES - {EpisodeStatus.INFRA_ERROR}


class EpisodeRetryPolicy(StrictModel):
    schema_version: Literal[1] = 1
    policy_id: Literal["infra_epoch_retry_v1"] = "infra_epoch_retry_v1"
    max_retries: Literal[2] = 2
    backoff_seconds: tuple[float, float] = (60.0, 300.0)
    pause_after_consecutive_infra: int = Field(default=4, gt=0)
    recover_cancelled_episode_ids: tuple[str, ...] = ()

    @field_validator("backoff_seconds")
    @classmethod
    def valid_backoff(cls, values: tuple[float, float]) -> tuple[float, float]:
        import math

        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("retry backoff must be finite and nonnegative")
        return values

    @field_validator("recover_cancelled_episode_ids")
    @classmethod
    def valid_cancelled_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)) or any(
            re.fullmatch(r"[0-9a-f]{64}", value) is None for value in values
        ):
            raise ValueError("cancelled recovery Episode IDs must be unique lowercase sha256")
        if tuple(sorted(values)) != values:
            raise ValueError("cancelled recovery Episode IDs must be sorted")
        return values


class RetryDecision(StrictModel):
    schema_version: Literal[1] = 1
    logical_episode_id: str
    source_episode_id: str
    source_closed_seq: int = Field(gt=0)
    attempt_index: int = Field(gt=0)
    cycle_start: int = Field(ge=0)
    trigger: Literal["automatic", "resume"]
    action: Literal["schedule", "block"]
    reason: str
    policy_hash: str
    child: ScheduledEpisode
    not_before: datetime

    @field_validator("not_before")
    @classmethod
    def utc_deadline(cls, value: datetime) -> datetime:
        return utc_aware(value)


class LogicalTaskResult(StrictModel):
    logical_episode_id: str
    instance_id: str
    epoch_index: int
    attempt_ids: list[str]
    selected_episode_id: str | None
    resolution: Literal["resolved", "pending", "blocked"]
    recorded_budget_usage: dict[str, float] = Field(default_factory=dict)


def assert_no_learning(store: SQLiteEventStore, episode_id: str) -> None:
    for env in store.iter_episode_events(episode_id):
        if env.event_type in {
            EventType.CREDITS_ASSIGNED,
            EventType.UTILITIES_UPDATED,
            EventType.MEMORIES_COMMITTED,
        } and any(
            env.event.payload.get(key)
            for key in (
                "credits",
                "estimates",
                "entries",
                "retrieval_keys",
                "embeddings",
                "relations",
                "status_changes",
            )
        ):
            raise ValueError(f"infra attempt contains learning mutations: {episode_id}")


class RetryTracker:
    """One Run owner; no database other than the existing event stream."""

    def __init__(
        self,
        store: SQLiteEventStore,
        roots: Sequence[ScheduledEpisode],
        policy: EpisodeRetryPolicy,
        wall_time: Callable[[], datetime],
    ) -> None:
        self.store, self.policy, self.wall_time = store, policy, wall_time
        self.roots = {r.episode_id: r for r in roots}
        self.attempts = {r.episode_id: [r] for r in roots}
        self.root_of = {r.episode_id: r.episode_id for r in roots}
        self.decisions: dict[str, RetryDecision] = {}
        self.blocked: set[str] = set()
        self.hash = stable_id("infra-retry-policy", canonical_json(policy))
        self.run_id = roots[0].run_id
        snapshot = store.read_projection_snapshot()
        self.entry_seq = store.latest_seq()
        started = [e.spec.epoch_index for e in snapshot.episodes.values()]
        self.current_epoch = max(started) if started else None
        if self.current_epoch is not None:
            checkpoint_id = stable_id("checkpoint", self.run_id, "epoch", self.current_epoch)
            if store.get_checkpoint(checkpoint_id) is not None:
                self.current_epoch = None
        self.consecutive_infra = 0
        for env in store.iter_events():
            if env.event_type is EventType.EPISODE_RETRY_DECIDED:
                decision = RetryDecision.model_validate_json(canonical_json(env.event.payload))
                if decision.source_closed_seq >= env.seq:
                    raise ValueError("retry decision precedes its source terminal")
                self._restore(decision)
        if set(snapshot.episodes) - set(self.root_of):
            raise ValueError("unbound/orphan Episode in retry run")
        for episode_id in self.policy.recover_cancelled_episode_ids:
            if episode_id not in self.root_of:
                raise ValueError("cancelled recovery Episode is absent from the run")
            root = self.roots[self.root_of[episode_id]]
            episode = store.get_episode(episode_id)
            consumed = episode_id in self.decisions
            if (
                episode is None
                or episode.status is not EpisodeStatus.CANCELLED
                or (
                    not consumed
                    and (
                        root.epoch_index != self.current_epoch
                        or self.latest(root).episode_id != episode_id
                    )
                )
            ):
                raise ValueError("cancelled recovery Episode is not the current unresolved attempt")
            assert_no_learning(store, episode_id)
        for eid, episode in snapshot.episodes.items():
            expected = next(s for s in self.attempts[self.root_of[eid]] if s.episode_id == eid)
            if (
                episode.spec.run_id != expected.run_id
                or episode.spec.epoch_index != expected.epoch_index
                or episode.spec.episode_index != expected.episode_index
                or episode.spec.instance_id != expected.instance_id
                or episode.spec.seed != expected.seed
            ):
                raise ValueError("retry Episode projection differs from its schedule")
        self.historical_epochs = {
            epoch
            for epoch in {r.epoch_index for r in roots}
            if store.get_checkpoint(stable_id("checkpoint", self.run_id, "epoch", epoch))
            is not None
        }
        if started:
            self.historical_epochs.update(range(max(started)))
        # A terminal row is not an epoch completion marker. Only the explicit
        # epoch export, later epoch activity, or a complete legacy *episode*
        # checkpoint set can establish that the last epoch is historical.
        binding = store.get_operation(OperationId(f"run:{self.run_id}:infra-retry-policy"))
        policy_start = binding.seq if binding is not None else store.latest_seq() + 1
        execution = {}
        for envelope in store.iter_events():
            if envelope.event_type in {EventType.CONFIG_RESOLVED, EventType.CONFIG_CONTINUED}:
                execution = envelope.event.payload.get("execution", {})
        if (
            started
            and self.current_epoch is not None
            and execution.get("checkpoint_policy") == "episode"
        ):
            epoch_roots = [r for r in roots if r.epoch_index == self.current_epoch]
            if all(
                (closed_episode := store.get_episode(self.latest(r).episode_id)) is not None
                and closed_episode.status in TERMINAL_STATUSES
                and (
                    checkpoint := store.get_checkpoint(
                        stable_id("checkpoint", self.run_id, str(closed_episode.episode_id))
                    )
                )
                is not None
                and checkpoint.up_to_seq < policy_start
                for r in epoch_roots
            ):
                self.historical_epochs.add(self.current_epoch)
                self.current_epoch = None

    def _restore(self, d: RetryDecision) -> None:
        root = self.roots.get(d.logical_episode_id)
        if root is None or d.policy_hash != self.hash:
            raise ValueError("retry decision root/policy differs from run")
        parent = self.store.get_episode(d.source_episode_id)
        cancelled_resume = (
            parent is not None
            and parent.status is EpisodeStatus.CANCELLED
            and d.trigger == "resume"
            and d.source_episode_id in self.policy.recover_cancelled_episode_ids
        )
        if (
            parent is None
            or (parent.status is not EpisodeStatus.INFRA_ERROR and not cancelled_resume)
            or parent.closed_seq != d.source_closed_seq
        ):
            raise ValueError("retry decision parent is not an authorized terminal")
        assert_no_learning(self.store, d.source_episode_id)
        previous = next(
            (
                item
                for item in self.decisions.values()
                if item.child.episode_id == d.source_episode_id
            ),
            None,
        )
        if d.trigger == "automatic":
            if d.cycle_start != (previous.cycle_start if previous else 0):
                raise ValueError("automatic retry reset its cycle budget")
            if d.action == "schedule" and (
                d.attempt_index - d.cycle_start > self.policy.max_retries
                or self._reason(d.source_episode_id) != "transient_infrastructure"
            ):
                raise ValueError("automatic retry lacks eligibility or budget")
        elif d.cycle_start != d.attempt_index:
            raise ValueError("resume retry cycle is not bound to its new attempt")
        expected = self.child(root, d.attempt_index)
        if d.child != expected or d.source_episode_id not in self.root_of:
            raise ValueError("retry child identity or lineage differs")
        chain = self.attempts[root.episode_id]
        if d.attempt_index != len(chain) or d.cycle_start > d.attempt_index:
            raise ValueError("retry attempt/cycle index is not contiguous")
        if d.action == "block":
            if chain[-1].episode_id != d.source_episode_id:
                raise ValueError("retry block is not on the latest attempt")
            self.blocked.add(d.source_episode_id)
            return
        if (
            d.source_episode_id in self.decisions
            or chain[-1].episode_id != d.source_episode_id
            or d.attempt_index != len(chain)
        ):
            raise ValueError("duplicate or non-contiguous retry child")
        self.decisions[d.source_episode_id] = d
        self.blocked.discard(d.source_episode_id)
        self.root_of[d.child.episode_id] = root.episode_id
        chain.append(d.child)

    def child(self, root: ScheduledEpisode, attempt: int) -> ScheduledEpisode:
        index = root.episode_index + attempt * len(self.roots)
        eid = stable_id("episode", root.run_id, root.epoch_index, root.instance_id, index)
        return root.model_copy(
            update={
                "episode_index": index,
                "episode_id": eid,
                "decision_point_id": stable_id("decision-point", eid, "episode_start", 0),
            }
        )

    def latest(self, root: ScheduledEpisode) -> ScheduledEpisode:
        return self.attempts[root.episode_id][-1]

    def _append(self, d: RetryDecision) -> None:
        op = f"retry:{d.source_episode_id}:{d.trigger}:{d.action}"
        with self.store.transaction("retry_decision") as txn:
            txn.append_event(
                Event(
                    event_id=EventId(new_id()),
                    operation_id=OperationId(op),
                    event_type=EventType.EPISODE_RETRY_DECIDED,
                    run_id=self.run_id,
                    episode_id=d.source_episode_id,
                    wall_time=self.wall_time(),
                    payload=d.model_dump(mode="json"),
                )
            )
        self._restore(d)

    def next_attempt(
        self, scheduled: ScheduledEpisode, *, resume: bool = False
    ) -> ScheduledEpisode:
        existing = self.decisions.get(scheduled.episode_id)
        if existing is not None:
            return existing.child
        root = self.roots[self.root_of[scheduled.episode_id]]
        parent = self.store.get_episode(scheduled.episode_id)
        cancelled_resume = (
            parent is not None
            and parent.status is EpisodeStatus.CANCELLED
            and scheduled.episode_id in self.policy.recover_cancelled_episode_ids
        )
        if (
            parent is None
            or (parent.status is not EpisodeStatus.INFRA_ERROR and not cancelled_resume)
            or parent.closed_seq is None
        ):
            raise ValueError("retry requires an authorized terminal Episode")
        assert_no_learning(self.store, scheduled.episode_id)
        a = len(self.attempts[root.episode_id])
        prior = next(
            (d for d in self.decisions.values() if d.child.episode_id == scheduled.episode_id), None
        )
        cycle = prior.cycle_start if prior else 0
        # Resume admits an old unresolved infra once; durable pending children are reused.
        resume = (
            resume
            and root.epoch_index == self.current_epoch
            and parent.closed_seq <= self.entry_seq
        )
        if cancelled_resume and not resume:
            raise ValueError("cancelled recovery requires an explicit current-epoch resume")
        reason = (
            "resume_current_epoch_cancelled"
            if resume and cancelled_resume
            else "resume_current_epoch"
            if resume
            else self._reason(scheduled.episode_id)
        )
        if resume:
            cycle = a
        blocked = not resume and (
            a - cycle > self.policy.max_retries or reason != "transient_infrastructure"
        )
        child = self.child(root, a)
        delay = 0.0 if resume or blocked else self.policy.backoff_seconds[a - cycle - 1]
        d = RetryDecision(
            logical_episode_id=root.episode_id,
            source_episode_id=scheduled.episode_id,
            source_closed_seq=parent.closed_seq,
            attempt_index=a,
            cycle_start=cycle,
            trigger="resume" if resume else "automatic",
            action="block" if blocked else "schedule",
            reason="retry_exhausted"
            if a - cycle > self.policy.max_retries and not resume
            else reason,
            policy_hash=self.hash,
            child=child,
            not_before=self.wall_time() + timedelta(seconds=delay),
        )
        if scheduled.episode_id in self.blocked and not resume:
            raise EpisodePaused(f"infra retry blocked: {root.instance_id}")
        self._append(d)
        if blocked:
            raise EpisodePaused(
                f"infra retry {d.reason}: {root.instance_id}; resume current epoch after repair"
            )
        return child

    def can_resume_cancelled(self, scheduled: ScheduledEpisode) -> bool:
        root = self.roots[self.root_of[scheduled.episode_id]]
        episode = self.store.get_episode(scheduled.episode_id)
        return (
            scheduled.episode_id in self.policy.recover_cancelled_episode_ids
            and root.epoch_index == self.current_epoch
            and episode is not None
            and episode.status is EpisodeStatus.CANCELLED
            and episode.closed_seq is not None
            and episode.closed_seq <= self.entry_seq
        )

    def _reason(self, eid: str) -> str:
        for env in self.store.iter_episode_events(eid):
            p = env.event.payload
            if (
                env.event_type is EventType.INFRASTRUCTURE_ERROR_CLASSIFIED
                and p.get("retryable") is True
            ):
                return "transient_infrastructure"
            if env.event_type is EventType.EVALUATION_COMPLETED:
                metadata = p.get("task_metadata", {})
                if isinstance(metadata, dict) and metadata.get("infra_retryable") is True:
                    return "transient_infrastructure"
        return "unclassified_or_persistent_infrastructure"

    def ready_at(self, scheduled: ScheduledEpisode) -> datetime | None:
        return next(
            (
                d.not_before
                for d in self.decisions.values()
                if d.child.episode_id == scheduled.episode_id
            ),
            None,
        )

    def logical_results(self) -> list[LogicalTaskResult]:
        rows = []
        budgets = self.store.list_budget_events(self.run_id)
        for root in self.roots.values():
            chain = self.attempts[root.episode_id]
            episode = self.store.get_episode(chain[-1].episode_id)
            resolved = episode is not None and episode.status in RESOLVED_STATUSES
            costs: dict[str, float] = {}
            for usage in budgets:
                if usage.episode_id in {item.episode_id for item in chain}:
                    key = f"{usage.kind}:{usage.unit}"
                    costs[key] = costs.get(key, 0.0) + usage.amount
            rows.append(
                LogicalTaskResult(
                    logical_episode_id=root.episode_id,
                    instance_id=root.instance_id,
                    epoch_index=root.epoch_index,
                    attempt_ids=[s.episode_id for s in chain],
                    selected_episode_id=chain[-1].episode_id if resolved else None,
                    recorded_budget_usage=costs,
                    resolution="resolved"
                    if resolved
                    else "blocked"
                    if chain[-1].episode_id in self.blocked
                    or (episode is not None and episode.status in BLOCKING_STATUSES)
                    else "pending",
                )
            )
        return rows
