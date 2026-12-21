#!/usr/bin/env python3
"""Durable fair admission queue for the CANN trusted evaluator.

The evaluator has two execution modes with per-NPU concurrency rules:
correctness uses a private OverlayFS environment and may use a bounded
number of per-NPU slots; performance mutates a trusted environment and
must be exclusive per NPU — one operator per NPU at a time — while
distinct NPUs profile in parallel.  Advisory locks alone provide exclusion
but not fairness: a stream of correctness callers can repeatedly overtake
a waiting performance caller.

This small SQLite coordinator is deliberately a launcher-side resource, not a
framework service.  It records every admission in a host-local database,
provides per-device FIFO performance barriers, and is safe to invoke
concurrently from many frozen task workspaces.  The launcher remains
responsible for a final per-device ``flock`` safety fence against legacy
callers that have not yet adopted this queue.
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

POLICY_ID = "cann_evaluator_per_npu_v4"
POLL_SECONDS = 0.1
LEASE_SECONDS = 30.0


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
            CREATE TABLE IF NOT EXISTS evaluator_jobs (
                job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL UNIQUE,
                mode TEXT NOT NULL CHECK(mode IN ('correctness', 'performance')),
                device_id INTEGER NOT NULL CHECK(device_id >= 0),
                state TEXT NOT NULL CHECK(state IN ('queued', 'running', 'released', 'expired')),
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
        columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(evaluator_jobs)")}
        if "attempt_generation" not in columns:
            connection.execute(
                "ALTER TABLE evaluator_jobs ADD COLUMN "
                "attempt_generation INTEGER NOT NULL DEFAULT 1"
            )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluator_job_attempt_history (
                request_id TEXT NOT NULL,
                attempt_generation INTEGER NOT NULL,
                job_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                device_id INTEGER NOT NULL,
                state TEXT NOT NULL,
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
            "CREATE INDEX IF NOT EXISTS evaluator_jobs_state_order ON evaluator_jobs(state, job_id)"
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
        "device_id": int(row["device_id"]),
        "state": str(row["state"]),
        "enqueued_at_unix": float(row["enqueue_at"]),
        "started_at_unix": float(started) if started is not None else None,
        "queue_wait_seconds": queue_wait,
    }
    if initial_position is not None:
        payload["initial_queue_position"] = initial_position
    return payload


def _reclaim_dead_leases(connection: sqlite3.Connection, now: float) -> None:
    rows = connection.execute(
        "SELECT job_id, owner_pid FROM evaluator_jobs "
        "WHERE state = 'running' AND lease_expires_at < ?",
        (now,),
    ).fetchall()
    for row in rows:
        pid = int(row["owner_pid"] or 0)
        if not _alive(pid):
            connection.execute(
                "UPDATE evaluator_jobs SET state = 'expired', finished_at = ?, "
                "note = 'owner lease expired after process exit' "
                "WHERE job_id = ? AND state = 'running'",
                (now, int(row["job_id"])),
            )


def _reclaim_dead_waiters(connection: sqlite3.Connection, now: float) -> None:
    """Expire queued jobs whose launcher exited before admission.

    Legacy v2 rows have no queued owner PID. They are intentionally left
    untouched because guessing ownership would risk cancelling a live waiter;
    production migration of those historical rows is a separate operation.
    """
    rows = connection.execute(
        "SELECT job_id, owner_pid FROM evaluator_jobs "
        "WHERE state = 'queued' AND owner_pid IS NOT NULL"
    ).fetchall()
    for row in rows:
        pid = int(row["owner_pid"])
        if not _alive(pid):
            connection.execute(
                "UPDATE evaluator_jobs SET state = 'expired', finished_at = ?, "
                "note = 'queued owner exited before admission' "
                "WHERE job_id = ? AND state = 'queued' AND owner_pid = ?",
                (now, int(row["job_id"]), pid),
            )


def _admissible_job_ids(connection: sqlite3.Connection, correctness_slots: int) -> set[int]:
    running = connection.execute(
        "SELECT mode, device_id FROM evaluator_jobs WHERE state = 'running' ORDER BY job_id"
    ).fetchall()
    # A running performance job excludes everything else on its own NPU only;
    # other NPUs remain fully schedulable.
    blocked_devices = {
        int(row["device_id"]) for row in running if str(row["mode"]) == "performance"
    }
    active_correctness: dict[int, int] = {}
    for row in running:
        if str(row["mode"]) == "correctness":
            device = int(row["device_id"])
            active_correctness[device] = active_correctness.get(device, 0) + 1

    queued = connection.execute(
        "SELECT job_id, mode, device_id FROM evaluator_jobs WHERE state = 'queued' ORDER BY job_id"
    ).fetchall()
    permitted: set[int] = set()
    pending_correctness: set[int] = set()
    for row in queued:
        device = int(row["device_id"])
        if device in blocked_devices:
            # Either a performance job is running on this NPU, or a queued
            # performance job below formed a per-device FIFO barrier.
            continue
        if str(row["mode"]) == "performance":
            if active_correctness.get(device, 0) == 0:
                permitted.add(int(row["job_id"]))
            # Admitted or not, a queued performance job is a barrier: nothing
            # later on this NPU may overtake it.
            blocked_devices.add(device)
            continue
        if device in pending_correctness:
            # Per-device FIFO: a later correctness job on this NPU cannot
            # overtake an earlier queued job that has not received a slot.
            continue
        if active_correctness.get(device, 0) < correctness_slots:
            permitted.add(int(row["job_id"]))
            active_correctness[device] = active_correctness.get(device, 0) + 1
        else:
            pending_correctness.add(device)
    return permitted


def _enqueue_or_existing(
    connection: sqlite3.Connection,
    *,
    request_id: str,
    mode: str,
    device_id: int,
    owner_pid: int,
    now: float,
) -> sqlite3.Row:
    connection.execute("BEGIN IMMEDIATE")
    try:
        _reclaim_dead_leases(connection, now)
        _reclaim_dead_waiters(connection, now)
        connection.execute(
            "INSERT OR IGNORE INTO evaluator_jobs "
            "(request_id, mode, device_id, state, enqueue_at, owner_pid) "
            "VALUES (?, ?, ?, 'queued', ?, ?)",
            (request_id, mode, device_id, now, owner_pid),
        )
        row = connection.execute(
            "SELECT * FROM evaluator_jobs WHERE request_id = ?", (request_id,)
        ).fetchone()
        if row is None:  # pragma: no cover - protected by unique insert
            raise RuntimeError("queue job disappeared after insertion")
        if (
            str(row["state"]) in {"released", "expired"}
            and str(row["mode"]) == mode
            and int(row["device_id"]) == device_id
        ):
            previous_generation = int(row["attempt_generation"])
            connection.execute(
                """
                INSERT OR IGNORE INTO evaluator_job_attempt_history (
                    request_id, attempt_generation, job_id, mode, device_id, state,
                    enqueue_at, started_at, finished_at, lease_expires_at,
                    owner_pid, owner_token, note, archived_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(row["request_id"]),
                    previous_generation,
                    int(row["job_id"]),
                    str(row["mode"]),
                    int(row["device_id"]),
                    str(row["state"]),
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
                "UPDATE evaluator_jobs SET state = 'queued', enqueue_at = ?, "
                "started_at = NULL, finished_at = NULL, lease_expires_at = NULL, "
                "owner_pid = ?, owner_token = NULL, note = ?, "
                "attempt_generation = ? WHERE job_id = ? AND state IN ('released', 'expired')",
                (
                    now,
                    owner_pid,
                    f"retry of terminal generation {previous_generation}",
                    previous_generation + 1,
                    int(row["job_id"]),
                ),
            )
            row = connection.execute(
                "SELECT * FROM evaluator_jobs WHERE request_id = ?", (request_id,)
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
        initial_row = _enqueue_or_existing(
            connection,
            request_id=request_id,
            mode=args.mode,
            device_id=args.device_id,
            owner_pid=args.owner_pid,
            now=_now(),
        )
        if str(initial_row["mode"]) != args.mode or int(initial_row["device_id"]) != args.device_id:
            payload = _row_payload(initial_row, now=_now())
            payload["reason"] = "stable_request_configuration_mismatch"
            print(json.dumps(payload))
            return 76
        initial_position = int(
            connection.execute(
                "SELECT COUNT(*) FROM evaluator_jobs WHERE state = 'queued' AND job_id <= ?",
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
                    "SELECT * FROM evaluator_jobs WHERE request_id = ?", (request_id,)
                ).fetchone()
                if row is None:
                    raise RuntimeError("queue job disappeared")
                state = str(row["state"])
                if state == "queued" and int(row["owner_pid"] or -1) != args.owner_pid:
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
                if state in {"released", "expired"}:
                    connection.execute("COMMIT")
                    print(json.dumps(_row_payload(row, now=now, initial_position=initial_position)))
                    return 76
                admissible = _admissible_job_ids(connection, args.correctness_slots)
                if int(row["job_id"]) in admissible:
                    connection.execute(
                        "UPDATE evaluator_jobs SET state = 'running', started_at = ?, "
                        "lease_expires_at = ?, owner_pid = ?, owner_token = ?, note = NULL "
                        "WHERE job_id = ? AND state = 'queued'",
                        (now, now + LEASE_SECONDS, args.owner_pid, token, int(row["job_id"])),
                    )
                    row = connection.execute(
                        "SELECT * FROM evaluator_jobs WHERE job_id = ?", (int(row["job_id"]),)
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
                        "SELECT * FROM evaluator_jobs WHERE request_id = ?", (request_id,)
                    ).fetchone()
                    if row is not None and str(row["state"]) == "queued":
                        connection.execute(
                            "UPDATE evaluator_jobs SET state = 'expired', finished_at = ?, "
                            "note = 'queue wait budget exceeded' WHERE job_id = ?",
                            (now, int(row["job_id"])),
                        )
                        row = connection.execute(
                            "SELECT * FROM evaluator_jobs WHERE job_id = ?", (int(row["job_id"]),)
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
                "UPDATE evaluator_jobs SET lease_expires_at = ? WHERE request_id = ? "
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
                "UPDATE evaluator_jobs SET state = 'released', finished_at = ?, "
                "lease_expires_at = NULL "
                "WHERE request_id = ? AND state = 'running' AND owner_pid = ? AND owner_token = ?",
                (now, args.request_id, args.owner_pid, args.lease_token),
            ).rowcount
            row = connection.execute(
                "SELECT * FROM evaluator_jobs WHERE request_id = ?", (args.request_id,)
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
    """Cancel only a queued request owned by the calling launcher."""
    connection = _connect(Path(args.queue_db).resolve())
    try:
        now = _now()
        connection.execute("BEGIN IMMEDIATE")
        try:
            updated = connection.execute(
                "UPDATE evaluator_jobs SET state = 'expired', finished_at = ?, "
                "note = 'queued request cancelled by owner' "
                "WHERE request_id = ? AND state = 'queued' AND owner_pid = ?",
                (now, args.request_id, args.owner_pid),
            ).rowcount
            row = connection.execute(
                "SELECT * FROM evaluator_jobs WHERE request_id = ?", (args.request_id,)
            ).fetchone()
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        if updated == 1 and row is not None:
            payload = _row_payload(row, now=now)
            payload["reason"] = "queued_request_cancelled"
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
    acquire_parser.add_argument("--device-id", required=True, type=int)
    acquire_parser.add_argument("--correctness-slots", type=int, default=2)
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
    if getattr(args, "correctness_slots", 2) < 1 or getattr(args, "correctness_slots", 2) > 32:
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
