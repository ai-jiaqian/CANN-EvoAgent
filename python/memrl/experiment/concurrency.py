"""Benchmark-independent concurrency and runtime-replica primitives.

The framework supports independent-Run concurrency plus synchronous or rolling
Episode windows over one shared Bank. Replica leases are stable work-slot
assignments; the ExperimentRunner holds them for a whole Run in legacy serial
mode and for one Episode during shared-Bank concurrent inference.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from memrl.contracts.runtime import AgentRuntime
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.task import TaskInstance
from memrl.experiment.scheduler import ScheduledEpisode

RuntimeFactory = Callable[[ScheduledEpisode, TaskInstance], AgentRuntime]
RunResourceRequirementsFactory = Callable[[ScheduledEpisode], Sequence["RunResourceRequest"]]


class RunConcurrencyConfig(StrictModel):
    """Orthogonal Run and shared-Bank Episode concurrency limits.

    ``max_active_runs`` controls independent Bank lanes. ``episode_batch_size``
    is the maximum number of in-flight Episodes sharing one Bank.
    ``synchronous`` freezes one batch-start view and waits for the whole batch,
    then folds learning in ``episode_index`` order. ``rolling`` starts the first
    window immediately, writes Memory/Q when an Episode finishes prepare, and
    immediately admits the next not-yet-started Episode from the remaining
    schedule. There are no fixed slot lanes.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    max_active_runs: int = Field(default=1, gt=0)
    episode_batch_size: int = Field(default=1, gt=0)
    episode_scheduling: Literal["synchronous", "rolling"] = "synchronous"
    failure_policy: Literal["drain_active_then_stop"] = "drain_active_then_stop"


@dataclass(frozen=True)
class RuntimeReplica:
    """One interchangeable runtime replica and its concurrent work capacity."""

    replica_id: str
    runtime_factory: RuntimeFactory
    max_active_tasks: int = 1
    reflection_runtime_factory: RuntimeFactory | None = None

    def __post_init__(self) -> None:
        if not self.replica_id:
            raise ValueError("replica_id must not be empty")
        if self.max_active_tasks <= 0:
            raise ValueError("max_active_tasks must be positive")


class RuntimeReplicaLease:
    """Idempotently releasable lease binding one Run to one replica."""

    def __init__(
        self,
        pool: RuntimeReplicaPool,
        *,
        run_id: str,
        replica: RuntimeReplica,
    ) -> None:
        self._pool = pool
        self.run_id = run_id
        self.replica = replica
        self._released = False
        self._release_lock = threading.Lock()

    def release(self) -> None:
        with self._release_lock:
            if self._released:
                return
            self._released = True
        self._pool._release(self.run_id, self.replica.replica_id)

    def __enter__(self) -> RuntimeReplicaLease:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.release()


class RuntimeReplicaPool:
    """Thread-safe, deterministic least-loaded pool of runtime replicas.

    Admission happens in the coordinator's deterministic Run order. Selection
    uses active-Run count and declaration order as the tie breaker, producing
    round-robin behavior when replicas have equal capacities.
    """

    def __init__(self, replicas: Sequence[RuntimeReplica]) -> None:
        if not replicas:
            raise ValueError("runtime replica pool must contain at least one replica")
        replica_ids = [replica.replica_id for replica in replicas]
        if len(replica_ids) != len(set(replica_ids)):
            raise ValueError("runtime replica ids must be unique")
        self._replicas = tuple(replicas)
        self._order = {replica.replica_id: index for index, replica in enumerate(replicas)}
        self._assignment_slots = tuple(
            replica
            for unit in range(max(replica.max_active_tasks for replica in replicas))
            for replica in replicas
            if unit < replica.max_active_tasks
        )
        self._active_counts = {replica.replica_id: 0 for replica in replicas}
        self._active_runs: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def total_capacity(self) -> int:
        return sum(replica.max_active_tasks for replica in self._replicas)

    @property
    def replicas(self) -> tuple[RuntimeReplica, ...]:
        return self._replicas

    @property
    def active_runs(self) -> Mapping[str, str]:
        with self._lock:
            return dict(self._active_runs)

    def try_acquire(
        self,
        run_id: str,
        *,
        assignment_index: int | None = None,
    ) -> RuntimeReplicaLease | None:
        """Acquire a whole-Run lease without blocking, or return ``None``.

        The Experiment coordinator supplies the stable Run-lane index. That
        maps to a deterministic capacity slot, so crash resume cannot silently
        move a Run to another replica. Direct callers may omit it to request
        least-loaded selection.
        """
        if not run_id:
            raise ValueError("run_id must not be empty")
        if assignment_index is not None and assignment_index < 0:
            raise ValueError("assignment_index must be non-negative")
        with self._lock:
            if run_id in self._active_runs:
                raise ValueError(f"run {run_id!r} already holds a runtime replica lease")
            available = [
                replica
                for replica in self._replicas
                if self._active_counts[replica.replica_id] < replica.max_active_tasks
            ]
            if not available:
                return None
            if assignment_index is None:
                replica = min(
                    available,
                    key=lambda candidate: (
                        self._active_counts[candidate.replica_id],
                        self._order[candidate.replica_id],
                    ),
                )
            else:
                replica = self._assignment_slots[assignment_index % len(self._assignment_slots)]
                if replica not in available:
                    return None
            self._active_counts[replica.replica_id] += 1
            self._active_runs[run_id] = replica.replica_id
        return RuntimeReplicaLease(self, run_id=run_id, replica=replica)

    def _release(self, run_id: str, replica_id: str) -> None:
        with self._lock:
            bound = self._active_runs.get(run_id)
            if bound != replica_id:
                raise RuntimeError(
                    f"runtime replica lease mismatch for run {run_id!r}: "
                    f"expected {bound!r}, got {replica_id!r}"
                )
            del self._active_runs[run_id]
            self._active_counts[replica_id] -= 1


class RunResourceRequest(StrictModel):
    """Declarative whole-Run requirement for a benchmark/infrastructure resource."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    resource_id: str = Field(min_length=1)
    units: int = Field(default=1, gt=0)


class RunResourceLease:
    """Idempotently releasable set of named whole-Run resources."""

    def __init__(
        self,
        pool: RunResourcePool,
        *,
        run_id: str,
        requests: tuple[RunResourceRequest, ...],
    ) -> None:
        self._pool = pool
        self.run_id = run_id
        self.requests = requests
        self._released = False
        self._release_lock = threading.Lock()

    def release(self) -> None:
        with self._release_lock:
            if self._released:
                return
            self._released = True
        self._pool._release(self.run_id, self.requests)

    def __enter__(self) -> RunResourceLease:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.release()


class RunResourcePool:
    """Capacity pool for benchmark-declared named resources.

    Examples include a sandbox cluster, evaluator slot or external account.
    Requirements are supplied declaratively at the Experiment boundary; the
    scheduler remains benchmark-independent.
    """

    def __init__(self, capacities: Mapping[str, int]) -> None:
        if not capacities:
            raise ValueError("run resource pool must declare at least one capacity")
        if any(not resource_id or capacity <= 0 for resource_id, capacity in capacities.items()):
            raise ValueError("resource ids must be non-empty and capacities must be positive")
        self._capacities = dict(capacities)
        self._used = dict.fromkeys(capacities, 0)
        self._active_runs: dict[str, tuple[RunResourceRequest, ...]] = {}
        self._lock = threading.Lock()

    @property
    def active_runs(self) -> Mapping[str, tuple[RunResourceRequest, ...]]:
        with self._lock:
            return dict(self._active_runs)

    def try_acquire(
        self,
        run_id: str,
        requests: Sequence[RunResourceRequest],
    ) -> RunResourceLease | None:
        """Atomically acquire all requirements, returning ``None`` at capacity."""
        combined: dict[str, int] = {}
        for request in requests:
            combined[request.resource_id] = combined.get(request.resource_id, 0) + request.units
        normalized = tuple(
            RunResourceRequest(resource_id=resource_id, units=units)
            for resource_id, units in sorted(combined.items())
        )
        with self._lock:
            if run_id in self._active_runs:
                raise ValueError(f"run {run_id!r} already holds a resource lease")
            unknown = [
                request.resource_id
                for request in normalized
                if request.resource_id not in self._capacities
            ]
            if unknown:
                raise ValueError(f"unknown Run resources: {unknown}")
            impossible = [
                request.resource_id
                for request in normalized
                if request.units > self._capacities[request.resource_id]
            ]
            if impossible:
                raise ValueError(f"Run resource request exceeds capacity: {impossible}")
            if any(
                self._used[request.resource_id] + request.units
                > self._capacities[request.resource_id]
                for request in normalized
            ):
                return None
            for request in normalized:
                self._used[request.resource_id] += request.units
            self._active_runs[run_id] = normalized
        return RunResourceLease(self, run_id=run_id, requests=normalized)

    def _release(self, run_id: str, requests: tuple[RunResourceRequest, ...]) -> None:
        with self._lock:
            bound = self._active_runs.get(run_id)
            if bound != requests:
                raise RuntimeError(f"Run resource lease mismatch for run {run_id!r}")
            del self._active_runs[run_id]
            for request in requests:
                self._used[request.resource_id] -= request.units
