#!/usr/bin/env python3
"""Read-only utilization and queue-wait report over the shared evaluator queue.

The admission queue (``evaluator-queue.py``) already timestamps every job
(``enqueue_at`` / ``started_at`` / ``finished_at``) and the task already
persists per-invocation ``queue_wait_seconds`` into episode evidence. What
was missing is the aggregate view: how busy the 8 NPUs actually were, how
long jobs waited, and which Episodes absorbed the waiting.

The same report serves both queue schemas, auto-detected per database: the
per-NPU ``evaluator_jobs`` table of ``evaluator-queue.py`` (policy
``cann_evaluator_per_npu_v4``) and the global-pool ``evaluator_pool_jobs``
table of ``evaluator-queue-pool.py`` (policy
``cann_evaluator_global_pool_v1``, where the device is assigned at
admission time and a waiting performance request may hold a reservation).
The document gains a ``queue_policy`` field identifying which one produced
it; pool rows that never received a device stay unattributed per card.

This tool is deliberately launcher-side and strictly read-only (SQLite
``mode=ro``): it never modifies the queue, so it cannot perturb admission
and needs no change to the digest-pinned ``run-evaluator.sh`` contract.
Episode attribution comes free because the task exports
``MEMRL_CANN_EVALUATOR_REQUEST_ID`` as the engine operation id
``episode:{episode_id}:run_agent:tool-call:{call_id}``.

Busy time is the on-card interval ``[started_at, finished_at]`` clipped to
the report window; queue wait is ``started_at - enqueue_at``. Running jobs
contribute busy time up to ``now`` and are counted separately from released
jobs so a mid-run report never double counts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STATS_SCHEMA = "cann_evaluator_queue_stats/v1"
DEFAULT_QUEUE_DB = Path("/data/evoagent/memrl-services/cann-evaluator-queue.sqlite")
DEFAULT_DEVICE_COUNT = 8
_EPISODE_REQUEST = re.compile(r"^episode:(?P<episode>[^:]+):")
_PERCENTILE_LABELS = (50, 95)


def _percentile(sorted_values: list[float], percent: float) -> float:
    """Nearest-rank percentile of an already ascending list.

    The nearest-rank definition takes the value at rank ceil(p/100 * N).
    """

    if not sorted_values:
        return 0.0
    rank = max(1, min(len(sorted_values), math.ceil(percent / 100 * len(sorted_values))))
    return sorted_values[rank - 1]


def _wait_summary(waits: list[float]) -> dict[str, float]:
    ordered = sorted(waits)
    return {
        "jobs": float(len(ordered)),
        "wait_mean_seconds": round(sum(ordered) / len(ordered), 3) if ordered else 0.0,
        **{
            f"wait_p{label}_seconds": round(_percentile(ordered, label), 3)
            for label in _PERCENTILE_LABELS
        },
        "wait_max_seconds": round(ordered[-1], 3) if ordered else 0.0,
    }


@dataclass(frozen=True)
class QueueRow:
    """One queue row reduced to the fields this report needs.

    ``device_id`` is the assigned NPU. It is ``None`` only for global-pool
    rows that never reached admission (queued, reserved, or expired while
    waiting); ``reserved_device_id`` carries a pool reservation, which is
    the card the request is draining on.
    """

    request_id: str
    mode: str
    device_id: int | None
    state: str
    enqueue_at: float
    started_at: float | None
    finished_at: float | None
    reserved_device_id: int | None = None


def _episode_of(request_id: str) -> str:
    match = _EPISODE_REQUEST.match(request_id)
    return match.group("episode") if match else "unattributed"


def _clip(value: float, start: float, end: float) -> float:
    return max(start, min(value, end))


def compute_stats(
    rows: list[QueueRow],
    *,
    now: float,
    window_start: float,
    device_count: int,
    queue_policy: str = "cann_evaluator_per_npu_v4",
) -> dict[str, Any]:
    """Aggregate queue rows into the versioned stats document.

    ``window_start`` opens the report window; the window closes at ``now``.
    ``queue_policy`` names the queue schema the rows came from; pool rows
    that never received a device stay unattributed per card.
    """

    window_seconds = max(0.0, now - window_start)
    devices_seen: set[int] = set()
    per_mode: dict[str, dict[str, float]] = {}
    per_device: dict[int, dict[str, Any]] = {}
    per_episode: dict[str, dict[str, float]] = {}
    released_jobs = 0
    expired_jobs = 0
    running_jobs = 0
    queued_jobs = 0
    reserved_jobs = 0
    queued_wait_seconds = 0.0
    busy_seconds = 0.0

    def mode_bucket(mode: str) -> dict[str, float]:
        return per_mode.setdefault(mode, {"jobs": 0.0, "busy_seconds": 0.0, "wait_total": 0.0})

    def device_bucket(device: int) -> dict[str, Any]:
        return per_device.setdefault(
            device,
            {
                "released_jobs": 0,
                "expired_jobs": 0,
                "running_now": 0,
                "queued_now": 0,
                "reserved_now": 0,
                "busy_seconds": 0.0,
                "waits": [],
            },
        )

    def attribute(device: int | None) -> dict[str, Any] | None:
        if device is None:
            return None
        devices_seen.add(device)
        return device_bucket(device)

    for row in rows:
        # Terminal jobs that closed before the window belong to another
        # report; skip them before any aggregation so they cannot pollute
        # devices_seen, per-device or per-mode buckets. Terminal rows
        # without a finished_at cannot be placed in a window either.
        if row.state in {"released", "expired"} and (
            row.finished_at is None or row.finished_at <= window_start
        ):
            continue
        mode = mode_bucket(row.mode)
        if row.state == "released" and row.started_at is not None and row.finished_at is not None:
            if row.finished_at <= window_start:
                continue
            released_jobs += 1
            wait = max(0.0, row.started_at - row.enqueue_at)
            busy_in_window = max(
                0.0,
                _clip(row.finished_at, window_start, now)
                - _clip(row.started_at, window_start, now),
            )
            busy_seconds += busy_in_window
            mode["jobs"] += 1
            mode["busy_seconds"] += busy_in_window
            mode["wait_total"] += wait
            device = attribute(row.device_id)
            if device is not None:
                device["released_jobs"] += 1
                device["busy_seconds"] += busy_in_window
                device["waits"].append(wait)
            episode = per_episode.setdefault(
                _episode_of(row.request_id),
                {"jobs": 0.0, "wait_seconds": 0.0, "busy_seconds": 0.0},
            )
            episode["jobs"] += 1
            episode["wait_seconds"] += wait
            episode["busy_seconds"] += max(0.0, row.finished_at - row.started_at)
        elif row.state == "expired":
            expired_jobs += 1
            device = attribute(row.device_id)
            if device is not None:
                device["expired_jobs"] += 1
        elif row.state == "running" and row.started_at is not None:
            running_jobs += 1
            busy_in_window = max(0.0, now - _clip(row.started_at, window_start, now))
            busy_seconds += busy_in_window
            mode["jobs"] += 1
            mode["busy_seconds"] += busy_in_window
            device = attribute(row.device_id)
            if device is not None:
                device["running_now"] += 1
                device["busy_seconds"] += busy_in_window
        elif row.state == "queued":
            queued_jobs += 1
            queued_wait_seconds += max(0.0, now - row.enqueue_at)
            device = attribute(row.device_id)
            if device is not None:
                device["queued_now"] += 1
        elif row.state == "reserved":
            reserved_jobs += 1
            device = attribute(row.reserved_device_id)
            if device is not None:
                device["reserved_now"] += 1

    released_waits = [
        max(0.0, row.started_at - row.enqueue_at)
        for row in rows
        if row.state == "released"
        and row.started_at is not None
        and row.finished_at is not None
        and row.finished_at > window_start
    ]
    capacity_seconds = max(1e-9, window_seconds * max(device_count, 1))
    device_capacity_seconds = max(1e-9, window_seconds)
    episodes = [
        {
            "episode_id": episode_id,
            "jobs": round(values["jobs"]),
            "queue_wait_seconds": round(values["wait_seconds"], 3),
            "busy_seconds": round(values["busy_seconds"], 3),
        }
        for episode_id, values in sorted(
            per_episode.items(), key=lambda item: (-item[1]["wait_seconds"], item[0])
        )
    ]
    return {
        "schema": STATS_SCHEMA,
        "queue_policy": queue_policy,
        "window": {
            "start_epoch": round(window_start, 3),
            "end_epoch": round(now, 3),
            "seconds": round(window_seconds, 3),
            "device_count": device_count,
        },
        "overall": {
            "released_jobs": released_jobs,
            "expired_jobs": expired_jobs,
            "running_jobs": running_jobs,
            "queued_jobs": queued_jobs,
            "reserved_jobs": reserved_jobs,
            "queued_wait_seconds_total": round(queued_wait_seconds, 3),
            "busy_device_seconds": round(busy_seconds, 3),
            "device_utilization": round(busy_seconds / capacity_seconds, 6),
            **_wait_summary(released_waits),
        },
        "by_mode": {
            mode: {
                "jobs": round(values["jobs"]),
                "busy_seconds": round(values["busy_seconds"], 3),
                "wait_mean_seconds": round(values["wait_total"] / values["jobs"], 3)
                if values["jobs"]
                else 0.0,
            }
            for mode, values in sorted(per_mode.items())
        },
        "by_device": {
            str(device): {
                "released_jobs": values["released_jobs"],
                "expired_jobs": values["expired_jobs"],
                "running_now": values["running_now"],
                "queued_now": values["queued_now"],
                "reserved_now": values["reserved_now"],
                "busy_seconds": round(values["busy_seconds"], 3),
                # Per-card share of its own window, not of the whole pool.
                "utilization": round(values["busy_seconds"] / device_capacity_seconds, 6),
                **_wait_summary(values["waits"]),
            }
            for device, values in sorted(per_device.items())
        },
        "devices_with_jobs": sorted(devices_seen),
        "episodes_by_queue_wait": episodes,
    }


def _render_text(stats: dict[str, Any]) -> str:
    window = stats["window"]
    overall = stats["overall"]
    lines = [
        f"queue stats {stats['schema']}  policy={stats['queue_policy']} "
        f"window={window['seconds']:.0f}s devices={window['device_count']}",
        (
            f"  jobs: released={overall['released_jobs']} expired={overall['expired_jobs']} "
            f"running={overall['running_jobs']} queued={overall['queued_jobs']} "
            f"reserved={overall['reserved_jobs']}"
        ),
        (
            f"  busy {overall['busy_device_seconds']:.1f} device-seconds "
            f"({overall['device_utilization'] * 100:.1f}% of {window['device_count']} cards)"
        ),
        (
            f"  wait: mean={overall['wait_mean_seconds']:.1f}s "
            f"p50={overall['wait_p50_seconds']:.1f}s p95={overall['wait_p95_seconds']:.1f}s "
            f"max={overall['wait_max_seconds']:.1f}s"
        ),
        "  by device:",
    ]
    for device, values in stats["by_device"].items():
        lines.append(
            f"    card {device}: busy={values['busy_seconds']:.1f}s "
            f"({values['utilization'] * 100:.1f}%) released={values['released_jobs']} "
            f"run={values['running_now']} queue={values['queued_now']} "
            f"reserved={values['reserved_now']} "
            f"wait p95={values['wait_p95_seconds']:.1f}s"
        )
    for mode, values in stats["by_mode"].items():
        lines.append(
            f"  {mode}: jobs={values['jobs']} busy={values['busy_seconds']:.1f}s "
            f"wait mean={values['wait_mean_seconds']:.1f}s"
        )
    lines.append("  top episodes by queue wait:")
    for episode in stats["episodes_by_queue_wait"][:10]:
        lines.append(
            f"    {episode['episode_id']}: jobs={episode['jobs']} "
            f"wait={episode['queue_wait_seconds']:.1f}s busy={episode['busy_seconds']:.1f}s"
        )
    return "\n".join(lines)


V4_POLICY = "cann_evaluator_per_npu_v4"
POOL_POLICY = "cann_evaluator_global_pool_v1"


def _row_of(values: tuple[Any, ...], *, pool: bool) -> QueueRow:
    device_id = int(values[2]) if values[2] is not None else None
    reserved_device_id = int(values[7]) if pool and values[7] is not None else None
    return QueueRow(
        request_id=str(values[0]),
        mode=str(values[1]),
        device_id=device_id,
        state=str(values[3]),
        enqueue_at=float(values[4]),
        started_at=float(values[5]) if values[5] is not None else None,
        finished_at=float(values[6]) if values[6] is not None else None,
        reserved_device_id=reserved_device_id,
    )


def _load_rows(queue_db: Path) -> tuple[list[QueueRow], str]:
    """Read all rows, auto-detecting the per-NPU or global-pool schema."""
    if not queue_db.is_file():
        raise SystemExit(f"queue database not found: {queue_db}")
    try:
        connection = sqlite3.connect(f"file:{queue_db}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise SystemExit(f"cannot open queue database read-only: {exc}") from exc
    try:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "evaluator_jobs" in tables:
            rows = connection.execute(
                "SELECT request_id, mode, device_id, state, enqueue_at, started_at, "
                "finished_at FROM evaluator_jobs"
            ).fetchall()
            return [_row_of(row, pool=False) for row in rows], V4_POLICY
        if "evaluator_pool_jobs" in tables:
            rows = connection.execute(
                "SELECT request_id, mode, assigned_device_id, state, enqueue_at, started_at, "
                "finished_at, reserved_device_id FROM evaluator_pool_jobs"
            ).fetchall()
            return [_row_of(row, pool=True) for row in rows], POOL_POLICY
        raise SystemExit(f"{queue_db} has neither evaluator_jobs nor evaluator_pool_jobs")
    except sqlite3.Error as exc:
        raise SystemExit(f"cannot read queue jobs: {exc}") from exc
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queue-db",
        default=os.environ.get("MEMRL_CANN_EVALUATOR_QUEUE_DB", str(DEFAULT_QUEUE_DB)),
        help="shared evaluator queue SQLite path (default: the host-wide queue)",
    )
    parser.add_argument(
        "--last-hours",
        type=float,
        default=None,
        help="restrict the report to the last N hours (default: all history)",
    )
    parser.add_argument(
        "--device-count",
        type=int,
        default=DEFAULT_DEVICE_COUNT,
        help=f"pool size for utilization (default: {DEFAULT_DEVICE_COUNT})",
    )
    parser.add_argument("--json", action="store_true", help="emit the raw stats document")
    args = parser.parse_args()

    rows, policy = _load_rows(Path(args.queue_db).resolve())
    now = time.time()
    window_start = (
        now - args.last_hours * 3600.0
        if args.last_hours is not None
        else (min((row.enqueue_at for row in rows), default=now))
    )
    if args.device_count <= 0:
        raise SystemExit("--device-count must be positive")
    stats = compute_stats(
        rows,
        now=now,
        window_start=window_start,
        device_count=args.device_count,
        queue_policy=policy,
    )
    if args.json:
        print(json.dumps(stats, indent=2, sort_keys=False))
    else:
        print(_render_text(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
