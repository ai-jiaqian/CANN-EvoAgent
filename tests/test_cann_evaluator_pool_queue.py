from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
POOL_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-queue-pool.py"
POOL_LAUNCHER = ROOT / "plugins" / "task-cann-bench" / "run-evaluator-pool.sh"
LOCK_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-locks.sh"
V4_LAUNCHER = ROOT / "plugins" / "task-cann-bench" / "run-evaluator.sh"
V4_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-queue.py"


def _pool_acquire(
    queue_db: Path,
    *,
    request_id: str,
    mode: str,
    devices: list[int],
    slots: int = 2,
    wait_seconds: float = 3.0,
    owner_pid: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(POOL_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--mode",
            mode,
            "--eligible-device-ids",
            ",".join(str(device) for device in devices),
            "--correctness-slots",
            str(slots),
            "--max-wait-seconds",
            str(wait_seconds),
            "--owner-pid",
            str(owner_pid if owner_pid is not None else os.getpid()),
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def _pool_acquire_async(
    queue_db: Path,
    *,
    request_id: str,
    mode: str,
    devices: list[int],
    slots: int = 2,
    wait_seconds: float = 5.0,
    self_owned: bool = False,
) -> subprocess.Popen[str]:
    if self_owned:
        # A real launcher stays alive after admission while it runs the
        # evaluator, so the queue owner ($$ = this bash) survives acquire and
        # can be killed to reproduce a holder that dies mid-lease.
        script = (
            '"$1" "$2" acquire --queue-db "$3" --request-id "$4" '
            '--mode "$5" --eligible-device-ids "$6" --correctness-slots "$7" '
            '--max-wait-seconds "$8" --owner-pid "$$" >/dev/null 2>&1 && sleep 30'
        )
        return subprocess.Popen(
            [
                "bash",
                "-c",
                script,
                "pool-self-owner",
                sys.executable,
                str(POOL_HELPER),
                str(queue_db),
                request_id,
                mode,
                ",".join(str(device) for device in devices),
                str(slots),
                str(wait_seconds),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    return subprocess.Popen(
        [
            sys.executable,
            str(POOL_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--mode",
            mode,
            "--eligible-device-ids",
            ",".join(str(device) for device in devices),
            "--correctness-slots",
            str(slots),
            "--max-wait-seconds",
            str(wait_seconds),
            "--owner-pid",
            str(os.getpid()),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _pool_release(queue_db: Path, record: dict[str, Any]) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(POOL_HELPER),
            "release",
            "--queue-db",
            str(queue_db),
            "--request-id",
            str(record["request_id"]),
            "--owner-pid",
            str(os.getpid()),
            "--lease-token",
            str(record["lease_token"]),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _pool_cancel(queue_db: Path, *, request_id: str) -> int:
    completed = subprocess.run(
        [
            sys.executable,
            str(POOL_HELPER),
            "cancel",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--owner-pid",
            str(os.getpid()),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.returncode


def _pool_row(queue_db: Path, request_id: str) -> dict[str, Any]:
    connection = sqlite3.connect(queue_db, timeout=10.0)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (request_id,)
        ).fetchone()
    finally:
        connection.close()
    assert row is not None
    keys = row.keys()
    return {key: row[key] for key in keys}


def _pool_wait_row(queue_db: Path, request_id: str, timeout: float = 2.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = _pool_state(queue_db, request_id)
        if row is not None:
            return row
        time.sleep(0.02)
    raise AssertionError(f"queue did not persist {request_id}")


def _pool_state(queue_db: Path, request_id: str) -> dict[str, Any] | None:
    if not queue_db.is_file():
        return None
    connection = sqlite3.connect(queue_db, timeout=10.0)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT * FROM evaluator_pool_jobs WHERE request_id = ?", (request_id,)
        ).fetchone()
    except sqlite3.OperationalError:
        # The acquire subprocess may not have created the schema yet.
        return None
    finally:
        connection.close()
    if row is None:
        return None
    keys = row.keys()
    return {key: row[key] for key in keys}


def _wait_reserved(queue_db: Path, request_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        row = _pool_state(queue_db, request_id)
        if row is not None and row["state"] == "reserved":
            return row
        time.sleep(0.02)
    raise AssertionError(f"{request_id} never reached state reserved")


def _wait_stdout(process: subprocess.Popen[str], timeout: float = 4.0) -> dict[str, Any]:
    stdout, stderr = process.communicate(timeout=timeout)
    assert process.returncode == 0, stderr
    return json.loads(stdout)


def _stop(*processes: subprocess.Popen[str]) -> None:
    for process in processes:
        if process.poll() is None:
            process.kill()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2.0)


def _admitted(completed: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_pool_launcher_pins_current_helper_digests() -> None:
    source = POOL_LAUNCHER.read_text(encoding="utf-8")
    lock_digest = hashlib.sha256(LOCK_HELPER.read_bytes()).hexdigest()
    pool_digest = hashlib.sha256(POOL_HELPER.read_bytes()).hexdigest()
    assert f'LOCK_HELPER_SHA256="{lock_digest}"' in source
    assert f'QUEUE_HELPER_SHA256="{pool_digest}"' in source
    assert "run-evaluator-pool.sh SNAPSHOT_ROOT SUBMISSION REPORT_DIR TASK DEVICE_POOL" in source
    assert '--eligible-device-ids "$DEVICE_POOL"' in source

    # v4 launcher, helper and pins must remain untouched side-by-side.
    v4_source = V4_LAUNCHER.read_text(encoding="utf-8")
    v4_digest = hashlib.sha256(V4_HELPER.read_bytes()).hexdigest()
    assert f'QUEUE_HELPER_SHA256="{v4_digest}"' in v4_source
    assert "evaluator-queue.py" in v4_source
    assert "evaluator-queue-pool.py" not in v4_source


def test_first_correctness_admits_with_global_pool_payload_contract(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    record = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[3, 5, 1])
    )
    assert record["policy_id"] == "cann_evaluator_global_pool_v1"
    assert record["state"] == "running"
    assert record["assigned_device_id"] == 1
    assert record["eligible_device_ids"] == [1, 3, 5]
    assert record["mode"] == "correctness"
    assert record["initial_queue_position"] == 1
    assert record["queue_wait_seconds"] >= 0.0
    assert record["lease_token"]
    row = _pool_row(queue_db, "c1")
    assert row["assigned_device_id"] == record["assigned_device_id"]
    _pool_release(queue_db, record)
    assert _pool_row(queue_db, "c1")["state"] == "released"


def test_interleaved_runs_share_the_whole_pool_not_preference_devices(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    run_a = _admitted(
        _pool_acquire(queue_db, request_id="a1", mode="correctness", devices=[0, 1], slots=1)
    )
    run_b = _admitted(
        _pool_acquire(queue_db, request_id="b1", mode="correctness", devices=[0, 1], slots=1)
    )
    # Both episodes would prefer device 0 at creation time under the legacy
    # policy; the pool instead fills both idle devices.
    assert run_a["assigned_device_id"] == 0
    assert run_b["assigned_device_id"] == 1
    waiter = _pool_acquire_async(
        queue_db, request_id="b2", mode="correctness", devices=[0, 1], slots=1
    )
    _pool_wait_row(queue_db, "b2")
    _pool_release(queue_db, run_a)
    admitted = _wait_stdout(waiter)
    assert admitted["assigned_device_id"] == 0
    _pool_release(queue_db, run_b)
    _pool_release(queue_db, admitted)


def test_correctness_slots_bound_per_device_concurrency(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=2)
    )
    second = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0], slots=2)
    )
    assert first["assigned_device_id"] == second["assigned_device_id"] == 0
    third = _pool_acquire_async(queue_db, request_id="c3", mode="correctness", devices=[0], slots=2)
    _pool_wait_row(queue_db, "c3")
    time.sleep(0.3)
    assert third.poll() is None
    _pool_release(queue_db, first)
    admitted = _wait_stdout(third)
    assert admitted["assigned_device_id"] == 0
    _pool_release(queue_db, second)
    _pool_release(queue_db, admitted)


def test_performance_is_exclusive_per_device_and_parallel_across_devices(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    perf_a = _admitted(_pool_acquire(queue_db, request_id="p1", mode="performance", devices=[0]))
    perf_b = _admitted(_pool_acquire(queue_db, request_id="p2", mode="performance", devices=[1]))
    assert perf_a["assigned_device_id"] == 0
    assert perf_b["assigned_device_id"] == 1
    blocked = _pool_acquire_async(queue_db, request_id="c1", mode="correctness", devices=[0])
    _pool_wait_row(queue_db, "c1")
    time.sleep(0.3)
    assert blocked.poll() is None
    _pool_release(queue_db, perf_a)
    admitted = _wait_stdout(blocked)
    assert admitted["assigned_device_id"] == 0
    _pool_release(queue_db, perf_b)
    _pool_release(queue_db, admitted)


def test_waiting_performance_reserves_least_loaded_device_against_new_correctness(
    tmp_path: Path,
) -> None:
    queue_db = tmp_path / "pool.sqlite"
    first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=2)
    )
    second = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0], slots=2)
    )
    assert first["assigned_device_id"] == second["assigned_device_id"] == 0
    performance = _pool_acquire_async(queue_db, request_id="p1", mode="performance", devices=[0])
    assert _wait_reserved(queue_db, "p1")["reserved_device_id"] == 0
    later_correctness = _pool_acquire_async(
        queue_db, request_id="c3", mode="correctness", devices=[0]
    )
    _pool_wait_row(queue_db, "c3")
    time.sleep(0.3)
    # The reservation stops new correctness from overtaking the drain.
    assert later_correctness.poll() is None
    _pool_release(queue_db, first)
    time.sleep(0.3)
    assert performance.poll() is None
    assert later_correctness.poll() is None
    _pool_release(queue_db, second)
    performance_record = _wait_stdout(performance)
    assert performance_record["assigned_device_id"] == 0
    assert performance_record["reserved_device_id"] == 0
    _pool_release(queue_db, performance_record)
    correctness_record = _wait_stdout(later_correctness)
    assert correctness_record["assigned_device_id"] == 0
    _pool_release(queue_db, correctness_record)


def test_reservation_migrates_to_a_newly_idle_device(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    busy_first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=2)
    )
    busy_second = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0], slots=2)
    )
    single = _admitted(_pool_acquire(queue_db, request_id="c3", mode="correctness", devices=[1]))
    performance = _pool_acquire_async(queue_db, request_id="p1", mode="performance", devices=[0, 1])
    # Device 1 carries fewer active correctness jobs, so it is reserved.
    assert _wait_reserved(queue_db, "p1")["reserved_device_id"] == 1
    _pool_release(queue_db, single)
    record = _wait_stdout(performance)
    # The reservation migrated: device 1 became fully idle and the request
    # ran there instead of waiting for device 0 to drain.
    assert record["assigned_device_id"] == 1
    _pool_release(queue_db, record)
    _pool_release(queue_db, busy_first)
    _pool_release(queue_db, busy_second)


def test_correctness_packs_onto_busiest_device_preserving_idle_for_performance(
    tmp_path: Path,
) -> None:
    queue_db = tmp_path / "pool.sqlite"
    first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0, 1], slots=4)
    )
    second = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0, 1], slots=4)
    )
    assert first["assigned_device_id"] == 0
    assert second["assigned_device_id"] == 0
    performance = _admitted(
        _pool_acquire(queue_db, request_id="p1", mode="performance", devices=[1])
    )
    assert performance["assigned_device_id"] == 1
    _pool_release(queue_db, performance)
    _pool_release(queue_db, first)
    _pool_release(queue_db, second)


def test_global_fifo_among_compatible_waiting_correctness(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0, 1], slots=1)
    )
    second = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0, 1], slots=1)
    )
    third = _pool_acquire_async(
        queue_db, request_id="c3", mode="correctness", devices=[0, 1], slots=1
    )
    # Guarantee the job_id FIFO order before starting the later request.
    _pool_wait_row(queue_db, "c3")
    fourth = _pool_acquire_async(
        queue_db, request_id="c4", mode="correctness", devices=[0, 1], slots=1
    )
    _pool_wait_row(queue_db, "c4")
    _pool_release(queue_db, second)
    admitted = _wait_stdout(third)
    assert admitted["request_id"] == "c3"
    time.sleep(0.2)
    assert fourth.poll() is None
    _pool_release(queue_db, first)
    fourth_record = _wait_stdout(fourth)
    _pool_release(queue_db, admitted)
    _pool_release(queue_db, fourth_record)


def test_dead_running_owner_lease_is_reclaimed_without_slot_leak(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    holder = _pool_acquire_async(
        queue_db, request_id="c1", mode="correctness", devices=[0], slots=1, self_owned=True
    )
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        row = _pool_state(queue_db, "c1")
        if row is not None and row["state"] == "running":
            break
        time.sleep(0.02)
    assert _pool_row(queue_db, "c1")["state"] == "running"
    assert holder.poll() is None
    holder_pid = holder.pid
    holder.kill()
    holder.wait(timeout=2.0)
    if holder.stdout is not None:
        holder.stdout.close()
    if holder.stderr is not None:
        holder.stderr.close()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(holder_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break
    connection = sqlite3.connect(queue_db, timeout=10.0)
    try:
        connection.execute(
            "UPDATE evaluator_pool_jobs SET lease_expires_at = 1.0 WHERE request_id = 'c1'"
        )
        connection.commit()
    finally:
        connection.close()
    successor = _pool_acquire_async(
        queue_db, request_id="c2", mode="correctness", devices=[0], slots=1
    )
    record = _wait_stdout(successor)
    assert record["assigned_device_id"] == 0
    assert _pool_row(queue_db, "c1")["state"] == "expired"
    _pool_release(queue_db, record)


def test_expired_lease_with_live_owner_is_not_reclaimed(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    holder = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=1)
    )
    connection = sqlite3.connect(queue_db, timeout=10.0)
    try:
        connection.execute(
            "UPDATE evaluator_pool_jobs SET lease_expires_at = 1.0 WHERE request_id = 'c1'"
        )
        connection.commit()
    finally:
        connection.close()
    waiter = _pool_acquire_async(
        queue_db, request_id="c2", mode="correctness", devices=[0], slots=1
    )
    _pool_wait_row(queue_db, "c2")
    time.sleep(0.4)
    assert waiter.poll() is None
    assert _pool_row(queue_db, "c1")["state"] == "running"
    _stop(waiter)
    _pool_release(queue_db, holder)


def test_wait_budget_expiry_is_a_terminal_timeout(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    holder = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=1)
    )
    timed_out = _pool_acquire(
        queue_db,
        request_id="c2",
        mode="correctness",
        devices=[0],
        slots=1,
        wait_seconds=0.4,
    )
    assert timed_out.returncode == 75
    payload = json.loads(timed_out.stdout)
    assert payload["reason"] == "queue_wait_budget_exceeded"
    assert _pool_row(queue_db, "c2")["state"] == "expired"
    _pool_release(queue_db, holder)


def test_cancel_removes_queued_and_reserved_waiters(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    holder = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=1)
    )
    queued = _pool_acquire_async(
        queue_db, request_id="c2", mode="correctness", devices=[0], slots=1
    )
    _pool_wait_row(queue_db, "c2")
    assert _pool_cancel(queue_db, request_id="c2") == 0
    assert _pool_row(queue_db, "c2")["state"] == "expired"
    _stop(queued)

    performance = _pool_acquire_async(
        queue_db, request_id="p1", mode="performance", devices=[0], slots=1
    )
    assert _wait_reserved(queue_db, "p1")["state"] == "reserved"
    assert _pool_cancel(queue_db, request_id="p1") == 0
    cancelled = _pool_row(queue_db, "p1")
    assert cancelled["state"] == "expired"
    # The most recent reservation survives cancellation as evidence.
    assert cancelled["reserved_device_id"] == 0
    # The released reservation lets correctness use the device again.
    refilled = _pool_acquire_async(
        queue_db, request_id="c3", mode="correctness", devices=[0], slots=1
    )
    _pool_wait_row(queue_db, "c3")
    time.sleep(0.3)
    assert refilled.poll() is None
    _pool_release(queue_db, holder)
    record = _wait_stdout(refilled)
    _pool_release(queue_db, record)
    _stop(performance)


def test_retry_preserves_attempt_history_and_reassigns_devices(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0, 1], slots=1)
    )
    assert first["assigned_device_id"] == 0
    _pool_release(queue_db, first)
    # A different configuration for the same request id is rejected; retry
    # means the same stable identity, then scheduling may pick a new device.
    mismatch = _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[1, 2])
    assert mismatch.returncode == 76
    occupant = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0, 1], slots=1)
    )
    assert occupant["assigned_device_id"] == 0
    second = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0, 1], slots=1)
    )
    assert second["attempt_generation"] == 2
    assert second["assigned_device_id"] == 1
    connection = sqlite3.connect(queue_db, timeout=10.0)
    try:
        history = connection.execute(
            "SELECT attempt_generation, state, eligible_device_ids "
            "FROM evaluator_pool_attempt_history WHERE request_id = 'c1'"
        ).fetchall()
    finally:
        connection.close()
    assert history == [(1, "released", "[0,1]")]
    _pool_release(queue_db, second)
    _pool_release(queue_db, occupant)


def test_request_identity_conflicts_fail_closed(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    holder = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=1)
    )
    mismatch = _pool_acquire(queue_db, request_id="c1", mode="performance", devices=[0])
    assert mismatch.returncode == 76
    assert json.loads(mismatch.stdout)["reason"] == "stable_request_configuration_mismatch"
    # A live foreign owner (never getpid()+1, whose liveness is not
    # deterministic) keeps the waiting row reclaimable only by its wait
    # budget, so the terminal outcome is the queue timeout.
    foreign_owner = subprocess.Popen(["sleep", "10"])
    try:
        other_owner = _pool_acquire(
            queue_db,
            request_id="c2",
            mode="correctness",
            devices=[0],
            slots=1,
            owner_pid=foreign_owner.pid,
            wait_seconds=0.5,
        )
        assert other_owner.returncode == 75
        assert _pool_row(queue_db, "c2")["state"] == "expired"
    finally:
        foreign_owner.kill()
        foreign_owner.wait()
    _pool_release(queue_db, holder)


def test_second_owner_cannot_steal_a_waiting_or_reserved_request(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    holder = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=1)
    )
    waiter = _pool_acquire_async(
        queue_db,
        request_id="c2",
        mode="correctness",
        devices=[0],
        slots=1,
    )
    _pool_wait_row(queue_db, "c2")
    thief = _pool_acquire(
        queue_db,
        request_id="c2",
        mode="correctness",
        devices=[0],
        owner_pid=os.getpid() + 1,
        wait_seconds=0.4,
    )
    assert thief.returncode == 76
    assert json.loads(thief.stdout)["reason"] == "already_queued_by_another_owner"
    assert _pool_row(queue_db, "c2")["state"] == "queued"
    _stop(waiter)

    performance = _pool_acquire_async(queue_db, request_id="p1", mode="performance", devices=[0])
    assert _wait_reserved(queue_db, "p1")["state"] == "reserved"
    reserved_thief = _pool_acquire(
        queue_db,
        request_id="p1",
        mode="performance",
        devices=[0],
        owner_pid=os.getpid() + 1,
        wait_seconds=0.4,
    )
    assert reserved_thief.returncode == 76
    assert json.loads(reserved_thief.stdout)["reason"] == "already_queued_by_another_owner"
    assert _pool_row(queue_db, "p1")["state"] == "reserved"
    _stop(performance)
    _pool_release(queue_db, holder)


def test_cli_rejects_invalid_pools(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    for pool in ("", "x", "1,,2", "-1,2"):
        completed = subprocess.run(
            [
                sys.executable,
                str(POOL_HELPER),
                "acquire",
                "--queue-db",
                str(queue_db),
                "--mode",
                "correctness",
                "--eligible-device-ids",
                pool,
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode != 0, pool


def test_heartbeat_extends_the_lease(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    record = _admitted(_pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0]))
    connection = sqlite3.connect(queue_db, timeout=10.0)
    try:
        connection.execute(
            "UPDATE evaluator_pool_jobs SET lease_expires_at = 1.0 WHERE request_id = 'c1'"
        )
        connection.commit()
    finally:
        connection.close()
    completed = subprocess.run(
        [
            sys.executable,
            str(POOL_HELPER),
            "heartbeat",
            "--queue-db",
            str(queue_db),
            "--request-id",
            "c1",
            "--owner-pid",
            str(os.getpid()),
            "--lease-token",
            str(record["lease_token"]),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0
    assert _pool_row(queue_db, "c1")["lease_expires_at"] > 1.0
    _pool_release(queue_db, record)


def test_reservation_payload_is_visible_in_terminal_release_record(tmp_path: Path) -> None:
    queue_db = tmp_path / "pool.sqlite"
    first = _admitted(
        _pool_acquire(queue_db, request_id="c1", mode="correctness", devices=[0], slots=2)
    )
    second = _admitted(
        _pool_acquire(queue_db, request_id="c2", mode="correctness", devices=[0], slots=2)
    )
    performance = _pool_acquire_async(queue_db, request_id="p1", mode="performance", devices=[0])
    assert _wait_reserved(queue_db, "p1")["reserved_device_id"] == 0
    _pool_release(queue_db, first)
    _pool_release(queue_db, second)
    record = _wait_stdout(performance)
    assert record["reserved_device_id"] == 0
    _pool_release(queue_db, record)
