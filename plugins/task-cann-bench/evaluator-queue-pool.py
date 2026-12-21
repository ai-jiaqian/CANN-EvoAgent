#!/usr/bin/env python3
"""Global admission pool for the CANN trusted evaluator.

Policy ``cann_evaluator_global_pool_v1`` is the side-by-side successor of the
per-NPU ``cann_evaluator_per_npu_v4`` queue.  A caller no longer binds an
Episode to one NPU at creation time: every real evaluation request joins one
shared waiting pool with the set of NPUs it may run on, and the scheduler
assigns a concrete idle NPU only at admission time.  Multiple experiments
sharing the same queue database therefore share every evaluator resource; an
agent that is busy with model inference or workspace writes holds no card.

Scheduling semantics (global FIFO with runnable-first admission):

- waiting requests order by ``job_id``; every enqueue, release, cancel or
  lease expiry recomputes the full assignment inside one transaction;
- correctness may use one of ``correctness_slots`` bounded per-NPU slots and
  is packed onto the busiest eligible NPU so idle NPUs stay available for
  performance;
- performance requires a fully idle eligible NPU, is exclusive on that NPU,
  and runs in parallel with everything on other NPUs;
- the earliest waiting performance that cannot run yet reserves the eligible
  NPU with the fewest active correctness jobs (smaller id breaks ties); a
  reserved NPU admits no new correctness until the reservation converts to
  an admission or moves, which prevents correctness streams from starving a
  queued performance request.  Reservations are recomputed from scratch on
  every transaction, so a reservation migrates to a newly idle NPU instead
  of pinning the request to a slow-draining one.

Like the v4 queue this is a launcher-side resource, not a framework service:
all state transitions happen under ``BEGIN IMMEDIATE`` in a host-local
SQLite database that is separate from any v4 queue database, and the
launcher still takes the per-NPU ``flock`` safety fence from
``evaluator-locks.sh`` afterwards.  The v4 helper, launcher and their
digest pins stay untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

POLICY_ID = "cann_evaluator_global_pool_v1"
POLL_SECONDS = 0.1
LEASE_SECONDS = 30.0
WAITING_STATES = ("queued", "reserved")
TERMINAL_STATES = ("released", "expired")


def _now() -> float:
    return time.time()


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _canonical_pool(values: list[int]) -> list[int]:
    if not values:
        raise ValueError("eligible device pool must not be empty")
    if any(isinstance(value, bool) or value < 0 for value in values):
        raise ValueError("eligible device ids must be non-negative integers")
    if len(set(values)) != len(values):
        raise ValueError("duplicate eligible device id")
    return sorted(values)


def _pool_text(values: list[int]) -> str:
    return json.dumps(_canonical_pool(values), separators=(",", ":"))


def _pool_values(text: str) -> list[int]:
    return _canonical_pool([int(value) for value in json.loads(text)])


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30.0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluator_pool_jobs (
                job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL UNIQUE,
                mode TEXT NOT NULL CHECK(mode IN ('correctness', 'performance')),
                eligible_device_ids TEXT NOT NULL,
                state TEXT NOT NULL CHECK(
                    state IN ('queued', 'reserved', 'running', 'released', 'expired')
                ),
                assigned_device_id INTEGER,
                reserved_device_id INTEGER,
                enqueue_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                lease_expires_at REAL,
                owner_pid INTEGER,
                owner_token TEXT,
                note TEXT,
                attempt_generation INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluator_pool_attempt_history (
                request_id TEXT NOT NULL,
                attempt_generation INTEGER NOT NULL,
                job_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                eligible_device_ids TEXT NOT NULL,
                state TEXT NOT NULL,
                assigned_device_id INTEGER,
                reserved_device_id INTEGER,
                enqueue_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                lease_expires_at REAL,
                owner_pid INTEGER,
                owner_token TEXT,
                note TEXT,
                archived_at REAL NOT NULL,
                PRIMARY KEY (request_id, attempt_generation)
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS evaluator_pool_jobs_state_order "
            "ON evaluator_pool_jobs(state, job_id)"
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    return connection


def _row_payload(
    row: sqlite3.Row, *, now: float, initial_position: int | None = None
) -> dict[str, Any]:
    started = row["started_at"]
    queue_wait = max(0.0, (started if started is not None else now) - float(row["enqueue_at"]))
    payload: dict[str, Any] = {
        "policy_id": POLICY_ID,
        "job_id": int(row["job_id"]),
        "request_id": str(row["request_id"]),
        "attempt_generation": int(row["attempt_generation"]),
        "mode": str(row["mode"]),
        "eligible_device_ids": _pool_values(str(row["eligible_device_ids"])),
        "assigned_device_id": (
            int(row["assigned_device_id"]) if row["assigned_device_id"] is not None else None
        ),
        "state": str(row["state"]),
        "enqueued_at_unix": float(row["enqueue_at"]),
        "started_at_unix": float(started) if started is not None else None,
        "queue_wait_seconds": queue_wait,
    }
    if row["reserved_device_id"] is not None:
        payload["reserved_device_id"] = int(row["reserved_device_id"])
    if initial_position is not None:
        payload["initial_queue_position"] = initial_position
    return payload


def _reclaim_dead_leases(connection: sqlite3.Connection, now: float) -> None:
    rows = connection.execute(
        "SELECT job_id, owner_pid FROM evaluator_pool_jobs "
        "WHERE state = 'running' AND lease_expires_at < ?",
        (now,),
    ).fetchall()
    for row in rows:
        pid = int(row["owner_pid"] or 0)
        if not _alive(pid):
            connection.execute(
                "UPDATE evaluator_pool_jobs SET state = 'expired', finished_at = ?, "
                "note = 'owner lease expired after process exit' "
                "WHERE job_id = ? AND state = 'running'",
                (now, int(row["job_id"])),
            )


def _reclaim_dead_waiters(connection: sqlite3.Connection, now: float) -> None:
    """Expire queued or reserved jobs whose launcher exited before admission."""
    rows = connection.execute(
        "SELECT job_id, owner_pid FROM evaluator_pool_jobs "
        "WHERE state IN ('queued', 'reserved') AND owner_pid IS NOT NULL"
    ).fetchall()
    for row in rows:
        pid = int(row["owner_pid"])
        if not _alive(pid):
            connection.execute(
                "UPDATE evaluator_pool_jobs SET state = 'expired', finished_at = ?, "
                "note = 'waiting owner exited before admission' "
                "WHERE job_id = ? AND state IN ('queued', 'reserved')",
                (now, int(row["job_id"])),
            )


def _recompute(
    connection: sqlite3.Connection, correctness_slots: int, now: float
) -> dict[int, int]:
    """Derive the full assignment from scratch; return admissible job->device.

    Reservations are recomputed, not accumulated: every previously reserved
    waiting job is demoted to ``queued`` before the pass, so the earliest
    non-runnable performance may reserve a different NPU after any state
    change (a reservation migrates to a newly idle NPU instead of pinning
    the request to a slow-draining one).  ``reserved_device_id`` is the most
    recent reservation of the current attempt and deliberately survives the
    demotion and the later admission so the terminal payload can prove that
    the request drained on a reserved NPU.  Only the reservation is persisted
    here; each launcher transitions its own row to ``running`` when it sees
    its job in the returned admissible set.  In-pass admissions consume
    capacity immediately so a later job can never take a resource that the
    global order would give to an earlier waiting job.
    """
    connection.execute("UPDATE evaluator_pool_jobs SET state = 'queued' WHERE state = 'reserved'")
    running = connection.execute(
        "SELECT mode, assigned_device_id FROM evaluator_pool_jobs "
        "WHERE state = 'running' ORDER BY job_id"
    ).fetchall()
    perf_busy = {
        int(row["assigned_device_id"]) for row in running if str(row["mode"]) == "performance"
    }
    active_correctness: dict[int, int] = {}
    for row in running:
        if str(row["mode"]) == "correctness":
            device = int(row["assigned_device_id"])
            active_correctness[device] = active_correctness.get(device, 0) + 1

    waiting = connection.execute(
        "SELECT job_id, mode, eligible_device_ids FROM evaluator_pool_jobs "
        "WHERE state = 'queued' ORDER BY job_id"
    ).fetchall()
    admissible: dict[int, int] = {}
    reserved_devices: set[int] = set()
    reservation_owner: int | None = None
    for row in waiting:
        job_id = int(row["job_id"])
        eligible = _pool_values(str(row["eligible_device_ids"]))
        if str(row["mode"]) == "performance":
            idle = sorted(
                device
                for device in eligible
                if device not in perf_busy and active_correctness.get(device, 0) == 0
            )
            if idle:
                device = idle[0]
                admissible[job_id] = device
                perf_busy.add(device)
                continue
            if reservation_owner is None:
                candidates = [device for device in eligible if device not in perf_busy]
                if candidates:
                    # Every candidate carries active correctness (a fully idle
                    # eligible NPU would have been admitted above); drain the
                    # least loaded one, smaller id breaks ties.
                    device = min(
                        candidates, key=lambda item: (active_correctness.get(item, 0), item)
                    )
                    reservation_owner = job_id
                    reserved_devices.add(device)
                    connection.execute(
                        "UPDATE evaluator_pool_jobs SET state = 'reserved', "
                        "reserved_device_id = ? WHERE job_id = ? AND state = 'queued'",
                        (device, job_id),
                    )
            continue
        candidates = [
            device
            for device in eligible
            if device not in perf_busy
            and device not in reserved_devices
            and active_correctness.get(device, 0) < correctness_slots
        ]
        if candidates:
            # Pack onto the busiest eligible NPU (smaller id breaks ties) so
            # spare idle NPUs remain available for waiting performance.
            device = min(candidates, key=lambda item: (-active_correctness.get(item, 0), item))
            admissible[job_id] = device
            active_correctness[device] = active_correctness.get(device, 0) + 1
    return admissible


def _enqueue_or_existing(
    connection: sqlite3.Connection,
    *,
    request_id: str,
    mode: str,
    eligible_device_ids: str,
    owner_pid: int,
    now: float,
) -> sqlite3.Row:
    connection.execute("BEGIN IMMEDIATE")
    try:
        _reclaim_dead_leases(connection, now)
        _reclaim_dead_waiters(connection, now)
        connection.execute(
            "INSERT OR IGNORE INTO evaluator_pool_jobs "
            "(request_id, mode, eligible_device_ids, state, enqueue_at, owner_pid) "
            "VALUES (?, ?, ?, 'queued', ?, ?)",
            (request_id, mode, eligible_device_ids, now, owner_pid),
        )
        row = connection.execute(
            "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (request_id,)
        ).fetchone()
        if row is None:  # pragma: no cover - protected by unique insert
            raise RuntimeError("queue job disappeared after insertion")
        if (
            str(row["state"]) in TERMINAL_STATES
            and str(row["mode"]) == mode
            and str(row["eligible_device_ids"]) == eligible_device_ids
        ):
            previous_generation = int(row["attempt_generation"])
            connection.execute(
                """
                INSERT OR IGNORE INTO evaluator_pool_attempt_history (
                    request_id, attempt_generation, job_id, mode,
                    eligible_device_ids, state, assigned_device_id,
                    reserved_device_id, enqueue_at, started_at, finished_at,
                    lease_expires_at, owner_pid, owner_token, note, archived_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(row["request_id"]),
                    previous_generation,
                    int(row["job_id"]),
                    str(row["mode"]),
                    str(row["eligible_device_ids"]),
                    str(row["state"]),
                    row["assigned_device_id"],
                    row["reserved_device_id"],
                    float(row["enqueue_at"]),
                    row["started_at"],
                    row["finished_at"],
                    row["lease_expires_at"],
                    row["owner_pid"],
                    row["owner_token"],
                    row["note"],
                    now,
                ),
            )
            connection.execute(
                "UPDATE evaluator_pool_jobs SET state = 'queued', enqueue_at = ?, "
                "started_at = NULL, finished_at = NULL, lease_expires_at = NULL, "
                "assigned_device_id = NULL, reserved_device_id = NULL, "
                "owner_pid = ?, owner_token = NULL, note = ?, "
                "attempt_generation = ? "
                "WHERE job_id = ? AND state IN ('released', 'expired')",
                (
                    now,
                    owner_pid,
                    f"retry of terminal generation {previous_generation}",
                    previous_generation + 1,
                    int(row["job_id"]),
                ),
            )
            row = connection.execute(
                "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (request_id,)
            ).fetchone()
            if row is None:  # pragma: no cover - protected by the transaction
                raise RuntimeError("queue job disappeared after retry generation")
        connection.execute("COMMIT")
        return row
    except Exception:
        connection.execute("ROLLBACK")
        raise


def acquire(args: argparse.Namespace) -> int:
    db = Path(args.queue_db).resolve()
    connection = _connect(db)
    try:
        request_id = args.request_id or f"pid-{os.getpid()}-{secrets.token_hex(12)}"
        pool_text = _pool_text(args.eligible_device_ids)
        initial_row = _enqueue_or_existing(
            connection,
            request_id=request_id,
            mode=args.mode,
            eligible_device_ids=pool_text,
            owner_pid=args.owner_pid,
            now=_now(),
        )
        if (
            str(initial_row["mode"]) != args.mode
            or str(initial_row["eligible_device_ids"]) != pool_text
        ):
            payload = _row_payload(initial_row, now=_now())
            payload["reason"] = "stable_request_configuration_mismatch"
            print(json.dumps(payload))
            return 76
        initial_position = int(
            connection.execute(
                "SELECT COUNT(*) FROM evaluator_pool_jobs "
                "WHERE state IN ('queued', 'reserved') AND job_id <= ?",
                (int(initial_row["job_id"]),),
            ).fetchone()[0]
        )
        deadline = time.monotonic() + args.max_wait_seconds
        # Hex only: a urlsafe token can start with '-', which argparse then
        # rejects as an option when release/heartbeat pass it back.
        token = secrets.token_hex(24)
        while True:
            now = _now()
            connection.execute("BEGIN IMMEDIATE")
            try:
                _reclaim_dead_leases(connection, now)
                _reclaim_dead_waiters(connection, now)
                row = connection.execute(
                    "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (request_id,)
                ).fetchone()
                if row is None:
                    raise RuntimeError("queue job disappeared")
                state = str(row["state"])
                if state in WAITING_STATES and int(row["owner_pid"] or -1) != args.owner_pid:
                    connection.execute("COMMIT")
                    print(
                        json.dumps(
                            {
                                **_row_payload(row, now=now, initial_position=initial_position),
                                "reason": "already_queued_by_another_owner",
                            }
                        )
                    )
                    return 76
                if state == "running":
                    connection.execute("COMMIT")
                    print(
                        json.dumps(
                            {
                                **_row_payload(row, now=now, initial_position=initial_position),
                                "reason": "already_running",
                            }
                        )
                    )
                    return 76
                if state in TERMINAL_STATES:
                    connection.execute("COMMIT")
                    print(json.dumps(_row_payload(row, now=now, initial_position=initial_position)))
                    return 76
                admissible = _recompute(connection, args.correctness_slots, now)
                device = admissible.get(int(row["job_id"]))
                if device is not None:
                    connection.execute(
                        "UPDATE evaluator_pool_jobs SET state = 'running', "
                        "assigned_device_id = ?, started_at = ?, "
                        "lease_expires_at = ?, owner_pid = ?, owner_token = ?, note = NULL "
                        "WHERE job_id = ? AND state IN ('queued', 'reserved')",
                        (
                            device,
                            now,
                            now + LEASE_SECONDS,
                            args.owner_pid,
                            token,
                            int(row["job_id"]),
                        ),
                    )
                    row = connection.execute(
                        "SELECT * FROM evaluator_pool_jobs WHERE job_id = ?", (int(row["job_id"]),)
                    ).fetchone()
                    connection.execute("COMMIT")
                    payload = _row_payload(row, now=now, initial_position=initial_position)
                    payload["lease_token"] = token
                    print(json.dumps(payload))
                    return 0
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            if time.monotonic() >= deadline:
                now = _now()
                connection.execute("BEGIN IMMEDIATE")
                try:
                    row = connection.execute(
                        "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (request_id,)
                    ).fetchone()
                    if row is not None and str(row["state"]) in WAITING_STATES:
                        connection.execute(
                            "UPDATE evaluator_pool_jobs SET state = 'expired', finished_at = ?, "
                            "note = 'queue wait budget exceeded' WHERE job_id = ?",
                            (now, int(row["job_id"])),
                        )
                        row = connection.execute(
                            "SELECT * FROM evaluator_pool_jobs WHERE job_id = ?",
                            (int(row["job_id"]),),
                        ).fetchone()
                    connection.execute("COMMIT")
                except Exception:
                    connection.execute("ROLLBACK")
                    raise
                payload = (
                    _row_payload(row, now=now, initial_position=initial_position) if row else {}
                )
                payload.update(
                    {
                        "policy_id": POLICY_ID,
                        "request_id": request_id,
                        "reason": "queue_wait_budget_exceeded",
                    }
                )
                print(json.dumps(payload))
                return 75
            time.sleep(POLL_SECONDS)
    finally:
        connection.close()


def heartbeat(args: argparse.Namespace) -> int:
    connection = _connect(Path(args.queue_db).resolve())
    try:
        now = _now()
        connection.execute("BEGIN IMMEDIATE")
        try:
            updated = connection.execute(
                "UPDATE evaluator_pool_jobs SET lease_expires_at = ? WHERE request_id = ? "
                "AND state = 'running' AND owner_pid = ? AND owner_token = ?",
                (now + LEASE_SECONDS, args.request_id, args.owner_pid, args.lease_token),
            ).rowcount
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return 0 if updated == 1 else 76
    finally:
        connection.close()


def release(args: argparse.Namespace) -> int:
    connection = _connect(Path(args.queue_db).resolve())
    try:
        now = _now()
        connection.execute("BEGIN IMMEDIATE")
        try:
            updated = connection.execute(
                "UPDATE evaluator_pool_jobs SET state = 'released', finished_at = ?, "
                "lease_expires_at = NULL "
                "WHERE request_id = ? AND state = 'running' AND owner_pid = ? "
                "AND owner_token = ?",
                (now, args.request_id, args.owner_pid, args.lease_token),
            ).rowcount
            row = connection.execute(
                "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (args.request_id,)
            ).fetchone()
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        if updated == 1 and row is not None:
            print(json.dumps(_row_payload(row, now=now)))
            return 0
        return 76
    finally:
        connection.close()


def cancel(args: argparse.Namespace) -> int:
    """Cancel only a queued or reserved request owned by the calling launcher."""
    connection = _connect(Path(args.queue_db).resolve())
    try:
        now = _now()
        connection.execute("BEGIN IMMEDIATE")
        try:
            updated = connection.execute(
                "UPDATE evaluator_pool_jobs SET state = 'expired', finished_at = ?, "
                "note = 'waiting request cancelled by owner' "
                "WHERE request_id = ? AND state IN ('queued', 'reserved') AND owner_pid = ?",
                (now, args.request_id, args.owner_pid),
            ).rowcount
            row = connection.execute(
                "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (args.request_id,)
            ).fetchone()
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        if updated == 1 and row is not None:
            payload = _row_payload(row, now=now)
            payload["reason"] = "waiting_request_cancelled"
            print(json.dumps(payload))
            return 0
        return 76
    finally:
        connection.close()


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    acquire_parser = commands.add_parser("acquire")
    acquire_parser.add_argument("--queue-db", required=True)
    acquire_parser.add_argument("--mode", required=True, choices=("correctness", "performance"))
    acquire_parser.add_argument(
        "--eligible-device-ids",
        required=True,
        type=lambda text: _canonical_pool([int(item) for item in text.split(",")]),
        metavar="0,1,2",
        help="comma-separated eligible physical NPU ids",
    )
    acquire_parser.add_argument("--correctness-slots", type=int, default=4)
    acquire_parser.add_argument("--max-wait-seconds", type=float, default=7200.0)
    acquire_parser.add_argument("--request-id")
    acquire_parser.add_argument("--owner-pid", type=int, default=os.getpid())
    heartbeat_parser = commands.add_parser("heartbeat")
    release_parser = commands.add_parser("release")
    cancel_parser = commands.add_parser("cancel")
    for child in (heartbeat_parser, release_parser):
        child.add_argument("--queue-db", required=True)
        child.add_argument("--request-id", required=True)
        child.add_argument("--owner-pid", required=True, type=int)
        child.add_argument("--lease-token", required=True)
    cancel_parser.add_argument("--queue-db", required=True)
    cancel_parser.add_argument("--request-id", required=True)
    cancel_parser.add_argument("--owner-pid", required=True, type=int)
    return root


def main() -> int:
    args = parser().parse_args()
    if getattr(args, "correctness_slots", 4) < 1 or getattr(args, "correctness_slots", 4) > 32:
        raise SystemExit("--correctness-slots must be in [1, 32]")
    if getattr(args, "max_wait_seconds", 1.0) <= 0:
        raise SystemExit("--max-wait-seconds must be positive")
    if args.command == "acquire":
        return acquire(args)
    if args.command == "heartbeat":
        return heartbeat(args)
    if args.command == "release":
        return release(args)
    return cancel(args)


if __name__ == "__main__":
    raise SystemExit(main())
