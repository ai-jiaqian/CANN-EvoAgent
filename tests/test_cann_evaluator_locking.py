from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "plugins" / "task-cann-bench" / "run-evaluator.sh"
LOCK_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-locks.sh"
QUEUE_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-queue.py"


def test_correctness_launcher_has_private_environment_and_device_contract() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    helper_digest = hashlib.sha256(LOCK_HELPER.read_bytes()).hexdigest()
    queue_digest = hashlib.sha256(QUEUE_HELPER.read_bytes()).hexdigest()

    assert f'LOCK_HELPER_SHA256="{helper_digest}"' in source
    assert f'QUEUE_HELPER_SHA256="{queue_digest}"' in source
    assert "unshare --user --map-root-user --mount --pid --fork --net" in source
    assert "mount -t overlay overlay" in source
    assert "pivot_root . .oldroot" in source
    assert 'ASCEND_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"' in source
    assert 'ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"' in source
    assert 'mount --bind "/dev/davinci${PHYSICAL_DEVICE_ID}" "$ROOTFS/dev/davinci0"' in source
    assert "--device-id 0" in source
    assert "--no-perf -v" in source
    assert "python -m pip uninstall cann-bench -y" in source
    assert "exec setpriv --no-new-privs" in source
    assert "--bounding-set=-all" not in source
    assert 'CORRECTNESS_SLOTS_PER_NPU="${MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS:-4}"' in source
    assert "evaluator-queue.py" in source
    assert "evaluator-queue.json" in source
    assert "MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS" in source
    assert (
        'OPERATOR_TIMEOUT_SECONDS="${MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS:-1200}"'
        in source
    )
    assert '--op-timeout-sec "$OPERATOR_TIMEOUT_SECONDS"' in source
    assert source.index("trap queue_cleanup EXIT") < source.index(" acquire \\")
    normal_exit = source.rsplit('exit "$status"', 1)[0]
    assert normal_exit.rstrip().endswith("queue_cleanup\ntrap - EXIT")
    assert "timeout --signal=TERM --kill-after=30s" in source
    assert 'TASK_PATH="tasks/level1/$TASK_SPEC"' in source
    assert '[[ "$TASK_SPEC" =~ ^tasks/level[1-4]/[a-z0-9_]+$ ]]' in source
    assert '--task-dir "$TASK_PATH"' in source


def test_correctness_launcher_pins_and_applies_the_f115_f116_evaluator_patch() -> None:
    """The F115/F116 evaluator patch is hash-pinned and applied to the copy.

    F115 propagates --no-perf into per-operator child processes so correctness
    skips the profiler; F116 fast-fails an operator after consecutive NPU
    device errors. The launcher must apply the pinned patch to the disposable
    source copy only, refusing a missing/symlinked or hash-mismatched patch.
    """
    source = LAUNCHER.read_text(encoding="utf-8")
    patch_file = (
        ROOT
        / "plugins"
        / "task-cann-bench"
        / "evaluator-patches"
        / "memrl-f115-f116-20260814.patch"
    )
    patch_digest = hashlib.sha256(patch_file.read_bytes()).hexdigest()

    assert f'EVALUATOR_PATCH_SHA256="{patch_digest}"' in source
    assert (
        'EVALUATOR_PATCH="$SCRIPT_DIR/evaluator-patches/memrl-f115-f116-20260814.patch"' in source
    )
    assert '[[ ! -f "$EVALUATOR_PATCH" || -L "$EVALUATOR_PATCH" ]]' in source
    assert 'patch -p1 -d "$TMP_ROOT/source" < "$EVALUATOR_PATCH"' in source
    # The patch applies after the frozen tree is copied into TMP_ROOT and
    # before the submission copy, so the frozen snapshot stays pristine.
    assert (
        source.index('cp -a "$SNAPSHOT_ROOT/source" "$TMP_ROOT/source"')
        < source.index('patch -p1 -d "$TMP_ROOT/source"')
        < source.index('cp -a "$SUBMISSION" "$TMP_ROOT/submission"')
    )

    # The pinned patch keeps its intended scope: exactly the three evaluator
    # modules carrying F115 (--no-perf propagation) and F116 (device-error
    # circuit breaker plus sink-scan wiring).
    patch_text = patch_file.read_text(encoding="utf-8")
    assert patch_text.count("diff --git ") == 3
    for module in ("eval/evaluator.py", "eval/perf_eval.py", "eval/subprocess_runner.py"):
        assert f"a/src/kernel_eval/{module}" in patch_text
    assert 'cmd.append("--no-perf")' in patch_text
    assert "KERNEL_EVAL_DEVICE_ERROR_ABORT" in patch_text
    assert "acl stream synchronize failed" in patch_text
    assert "npu_device_errors" in patch_text


def test_performance_launcher_maps_selected_physical_device_to_logical_zero() -> None:
    """Performance children inherit the queue-selected physical NPU."""
    source = LAUNCHER.read_text(encoding="utf-8")

    # A private mount namespace with an OverlayFS venv upper keeps concurrent
    # cross-NPU candidate install/uninstall race-free...
    assert "unshare --user --map-root-user --mount --fork" in source
    assert "exclusive per NPU" in source
    assert "private performance venv" in source
    # ...without the correctness-only full sandbox. The frozen evaluator's
    # profiling child omits --device-id, so visibility must map the
    # queue-selected physical NPU to the child's default logical device zero.
    perf_body = source.split("run_performance_trusted() {", 1)[1]
    perf_heredoc = perf_body.split("<<'PERFSANDBOX'", 1)[1].split("PERFSANDBOX", 1)[0]
    assert "pivot_root" not in perf_heredoc
    assert "--pid --fork --net" not in perf_body
    assert "PHYSICAL_DEVICE_ID=$6" in perf_heredoc
    assert 'ASCEND_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"' in perf_heredoc
    assert 'ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"' in perf_heredoc
    assert "--device-id 0" in perf_heredoc
    assert '--device-id "$DEVICE_ID"' not in perf_heredoc


requires_linux_flock = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("flock") is None,
    reason="requires Linux flock semantics",
)


def _holder(
    lock_root: Path,
    marker: Path,
    *,
    mode: str,
    device_id: int,
    hold_seconds: float,
    correctness_slots: int = 2,
) -> subprocess.Popen[str]:
    script = (
        'source "$1"; '
        'memrl_acquire_evaluator_locks "$2" "$3" "$4" 4 "$5"; '
        'printf acquired >"$6"; '
        'sleep "$7"'
    )
    return subprocess.Popen(
        [
            "bash",
            "-c",
            script,
            "lock-test",
            str(LOCK_HELPER),
            mode,
            str(device_id),
            str(lock_root),
            str(correctness_slots),
            str(marker),
            str(hold_seconds),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_for_marker(marker: Path, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if marker.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"lock holder did not acquire in {timeout}s: {marker}")


def _stop(*processes: subprocess.Popen[str]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=2)


@requires_linux_flock
def test_different_npu_correctness_locks_overlap(tmp_path: Path) -> None:
    lock_root = tmp_path / "locks"
    first_marker = tmp_path / "first"
    second_marker = tmp_path / "second"
    first = _holder(lock_root, first_marker, mode="correctness", device_id=2, hold_seconds=1)
    second: subprocess.Popen[str] | None = None
    try:
        _wait_for_marker(first_marker)
        second = _holder(
            lock_root, second_marker, mode="correctness", device_id=3, hold_seconds=0.1
        )
        _wait_for_marker(second_marker, timeout=0.5)
        assert first.poll() is None
    finally:
        if second is None:
            _stop(first)
        else:
            _stop(first, second)


@requires_linux_flock
def test_two_same_npu_correctness_slots_overlap(tmp_path: Path) -> None:
    lock_root = tmp_path / "locks"
    first_marker = tmp_path / "first"
    second_marker = tmp_path / "second"
    first = _holder(lock_root, first_marker, mode="correctness", device_id=2, hold_seconds=1)
    second: subprocess.Popen[str] | None = None
    try:
        _wait_for_marker(first_marker)
        second = _holder(
            lock_root, second_marker, mode="correctness", device_id=2, hold_seconds=0.1
        )
        _wait_for_marker(second_marker, timeout=0.5)
        assert first.poll() is None
    finally:
        if second is None:
            _stop(first)
        else:
            _stop(first, second)


@requires_linux_flock
def test_third_same_npu_correctness_waits_for_a_slot(tmp_path: Path) -> None:
    lock_root = tmp_path / "locks"
    first_marker = tmp_path / "first"
    second_marker = tmp_path / "second"
    third_marker = tmp_path / "third"
    first = _holder(lock_root, first_marker, mode="correctness", device_id=2, hold_seconds=0.8)
    second = _holder(lock_root, second_marker, mode="correctness", device_id=2, hold_seconds=0.8)
    third: subprocess.Popen[str] | None = None
    try:
        _wait_for_marker(first_marker)
        _wait_for_marker(second_marker)
        third = _holder(lock_root, third_marker, mode="correctness", device_id=2, hold_seconds=0.1)
        time.sleep(0.25)
        assert not third_marker.exists()
        assert first.wait(timeout=2) == 0
        _wait_for_marker(third_marker)
        assert third.wait(timeout=2) == 0
    finally:
        if third is None:
            _stop(first, second)
        else:
            _stop(first, second, third)


@pytest.mark.parametrize(
    ("first_mode", "second_mode"),
    [
        ("correctness", "performance"),
        ("performance", "correctness"),
        ("performance", "performance"),
    ],
)
@requires_linux_flock
def test_same_npu_conflicting_locks_serialize(
    tmp_path: Path,
    first_mode: str,
    second_mode: str,
) -> None:
    lock_root = tmp_path / "locks"
    first_marker = tmp_path / "first"
    second_marker = tmp_path / "second"
    first = _holder(lock_root, first_marker, mode=first_mode, device_id=2, hold_seconds=0.8)
    second: subprocess.Popen[str] | None = None
    try:
        _wait_for_marker(first_marker)
        second = _holder(lock_root, second_marker, mode=second_mode, device_id=2, hold_seconds=0.1)
        time.sleep(0.25)
        assert not second_marker.exists()
        assert first.wait(timeout=2) == 0
        _wait_for_marker(second_marker)
        assert second.wait(timeout=2) == 0
    finally:
        if second is None:
            _stop(first)
        else:
            _stop(first, second)


@pytest.mark.parametrize(
    ("first_mode", "second_mode"),
    [
        ("correctness", "performance"),
        ("performance", "correctness"),
        ("performance", "performance"),
    ],
)
@requires_linux_flock
def test_different_npu_locks_never_serialize(
    tmp_path: Path,
    first_mode: str,
    second_mode: str,
) -> None:
    lock_root = tmp_path / "locks"
    first_marker = tmp_path / "first"
    second_marker = tmp_path / "second"
    first = _holder(lock_root, first_marker, mode=first_mode, device_id=2, hold_seconds=1)
    second: subprocess.Popen[str] | None = None
    try:
        _wait_for_marker(first_marker)
        second = _holder(lock_root, second_marker, mode=second_mode, device_id=3, hold_seconds=0.1)
        _wait_for_marker(second_marker, timeout=0.5)
        assert first.poll() is None
    finally:
        if second is None:
            _stop(first)
        else:
            _stop(first, second)


@requires_linux_flock
def test_lock_helper_rejects_invalid_mode(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; memrl_acquire_evaluator_locks invalid 0 "$2" 1 2',
            "lock-test",
            str(LOCK_HELPER),
            str(tmp_path / "locks"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 64


def _queue_acquire(
    queue_db: Path,
    *,
    request_id: str,
    mode: str,
    device_id: int,
    wait_seconds: float = 3.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--mode",
            mode,
            "--device-id",
            str(device_id),
            "--owner-pid",
            str(os.getpid()),
            "--max-wait-seconds",
            str(wait_seconds),
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def _queue_release(queue_db: Path, record: dict[str, object]) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(QUEUE_HELPER),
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
    assert completed.returncode in {0, 76}, completed.stderr


def _queue_cancel(
    queue_db: Path, *, request_id: str, owner_pid: int
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "cancel",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--owner-pid",
            str(owner_pid),
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def _wait_stdout(process: subprocess.Popen[str], timeout: float = 2.0) -> dict[str, object]:
    stdout, stderr = process.communicate(timeout=timeout)
    assert process.returncode == 0, stderr
    return json.loads(stdout)


def _wait_queue_job(queue_db: Path, request_id: str, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        connection = sqlite3.connect(queue_db)
        try:
            row = connection.execute(
                "SELECT 1 FROM evaluator_jobs WHERE request_id = ?", (request_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is not None:
            return
        time.sleep(0.02)
    raise AssertionError(f"queue did not persist {request_id}")


def _queue_acquire_async(
    queue_db: Path,
    *,
    request_id: str,
    mode: str,
    device_id: int,
    wait_seconds: float = 3.0,
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--mode",
            mode,
            "--device-id",
            str(device_id),
            "--owner-pid",
            str(os.getpid()),
            "--max-wait-seconds",
            str(wait_seconds),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _queue_acquire_self_owned_async(
    queue_db: Path,
    *,
    request_id: str,
    mode: str,
    device_id: int,
    wait_seconds: float = 3.0,
) -> subprocess.Popen[str]:
    # bash is replaced with the helper, so its $$ remains the acquire process
    # PID and lets this test reproduce a launcher that dies while queued.
    script = (
        'exec "$1" "$2" acquire --queue-db "$3" --request-id "$4" '
        '--mode "$5" --device-id "$6" --owner-pid "$$" --max-wait-seconds "$7"'
    )
    return subprocess.Popen(
        [
            "bash",
            "-c",
            script,
            "queue-self-owner",
            sys.executable,
            str(QUEUE_HELPER),
            str(queue_db),
            request_id,
            mode,
            str(device_id),
            str(wait_seconds),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_queue_performance_barrier_is_per_device(tmp_path: Path) -> None:
    """A queued performance job blocks only later jobs on its own NPU."""
    queue_db = tmp_path / "evaluator.sqlite"
    first = _queue_acquire(queue_db, request_id="correctness-1", mode="correctness", device_id=0)
    second = _queue_acquire(queue_db, request_id="correctness-2", mode="correctness", device_id=0)
    assert first.returncode == second.returncode == 0
    first_record = json.loads(first.stdout)
    second_record = json.loads(second.stdout)
    performance = _queue_acquire_async(
        queue_db, request_id="performance", mode="performance", device_id=0
    )
    _wait_queue_job(queue_db, "performance")
    same_device = _queue_acquire_async(
        queue_db, request_id="correctness-same-device", mode="correctness", device_id=0
    )
    _wait_queue_job(queue_db, "correctness-same-device")
    other_device = _queue_acquire_async(
        queue_db, request_id="correctness-other-device", mode="correctness", device_id=1
    )
    performance_record: dict[str, object] | None = None
    same_record: dict[str, object] | None = None
    other_record: dict[str, object] | None = None
    try:
        # Cross-device correctness is admitted despite the device-0 barrier.
        other_record = _wait_stdout(other_device)
        time.sleep(0.25)
        assert performance.poll() is None
        assert same_device.poll() is None
        _queue_release(queue_db, first_record)
        _queue_release(queue_db, second_record)
        performance_record = _wait_stdout(performance)
        # The queued performance barrier still blocks same-device overtake.
        assert same_device.poll() is None
        _queue_release(queue_db, performance_record)
        same_record = _wait_stdout(same_device)
    finally:
        for record in (performance_record, same_record, other_record):
            if record is not None:
                _queue_release(queue_db, record)
        _stop(performance, same_device, other_device)


def test_queue_performance_jobs_overlap_across_devices(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    first = _queue_acquire(queue_db, request_id="perf-a", mode="performance", device_id=0)
    second = _queue_acquire(queue_db, request_id="perf-b", mode="performance", device_id=1)
    try:
        assert first.returncode == second.returncode == 0
        assert json.loads(first.stdout)["state"] == "running"
        assert json.loads(second.stdout)["state"] == "running"
    finally:
        if first.returncode == 0:
            _queue_release(queue_db, json.loads(first.stdout))
        if second.returncode == 0:
            _queue_release(queue_db, json.loads(second.stdout))


def test_queue_same_device_performance_jobs_serialize(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    running = _queue_acquire(queue_db, request_id="perf-a", mode="performance", device_id=0)
    assert running.returncode == 0
    waiting = _queue_acquire_async(
        queue_db, request_id="perf-b", mode="performance", device_id=0, wait_seconds=3
    )
    _wait_queue_job(queue_db, "perf-b")
    waiting_record: dict[str, object] | None = None
    try:
        time.sleep(0.25)
        assert waiting.poll() is None
        _queue_release(queue_db, json.loads(running.stdout))
        waiting_record = _wait_stdout(waiting)
        assert waiting_record["state"] == "running"
    finally:
        if waiting_record is not None:
            _queue_release(queue_db, waiting_record)
        _stop(waiting)


def test_queue_same_npu_preserves_fifo_after_slots_fill(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    first = json.loads(
        _queue_acquire(queue_db, request_id="c1", mode="correctness", device_id=2).stdout
    )
    second = json.loads(
        _queue_acquire(queue_db, request_id="c2", mode="correctness", device_id=2).stdout
    )
    third = subprocess.Popen(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--request-id",
            "c3",
            "--mode",
            "correctness",
            "--device-id",
            "2",
            "--owner-pid",
            str(os.getpid()),
            "--max-wait-seconds",
            "3",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    _wait_queue_job(queue_db, "c3")
    fourth = subprocess.Popen(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--request-id",
            "c4",
            "--mode",
            "correctness",
            "--device-id",
            "2",
            "--owner-pid",
            str(os.getpid()),
            "--max-wait-seconds",
            "3",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    third_record: dict[str, object] | None = None
    fourth_record: dict[str, object] | None = None
    try:
        time.sleep(0.25)
        assert third.poll() is None and fourth.poll() is None
        _queue_release(queue_db, first)
        third_record = _wait_stdout(third)
        assert fourth.poll() is None
        _queue_release(queue_db, second)
        fourth_record = _wait_stdout(fourth)
        assert int(third_record["job_id"]) < int(fourth_record["job_id"])
    finally:
        for record in (first, second, third_record, fourth_record):
            if record is not None:
                _queue_release(queue_db, record)
        _stop(third, fourth)


def test_queue_timeout_is_explicit_and_auditable(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    running = json.loads(
        _queue_acquire(queue_db, request_id="performance-1", mode="performance", device_id=0).stdout
    )
    try:
        timed_out = _queue_acquire(
            queue_db,
            request_id="performance-2",
            mode="performance",
            device_id=0,
            wait_seconds=0.15,
        )
        assert timed_out.returncode == 75
        record = json.loads(timed_out.stdout)
        assert record["reason"] == "queue_wait_budget_exceeded"
        assert record["state"] == "expired"
        assert float(record["queue_wait_seconds"]) > 0
    finally:
        _queue_release(queue_db, running)


def test_queue_released_stable_request_reacquires_as_new_generation(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    first = _queue_acquire(
        queue_db,
        request_id="stable-evaluation-operation",
        mode="performance",
        device_id=0,
    )
    assert first.returncode == 0, first.stderr
    first_record = json.loads(first.stdout)
    assert first_record["attempt_generation"] == 1
    _queue_release(queue_db, first_record)

    retry = _queue_acquire(
        queue_db,
        request_id="stable-evaluation-operation",
        mode="performance",
        device_id=0,
    )
    assert retry.returncode == 0, retry.stderr
    retry_record = json.loads(retry.stdout)
    try:
        assert retry_record["attempt_generation"] == 2
        assert retry_record["job_id"] == first_record["job_id"]
        assert retry_record["lease_token"] != first_record["lease_token"]
        connection = sqlite3.connect(queue_db)
        try:
            archived = connection.execute(
                "SELECT state, attempt_generation FROM evaluator_job_attempt_history "
                "WHERE request_id = ?",
                ("stable-evaluation-operation",),
            ).fetchall()
        finally:
            connection.close()
        assert archived == [("released", 1)]
    finally:
        _queue_release(queue_db, retry_record)


def test_queue_v3_database_migrates_before_stable_retry(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    connection = sqlite3.connect(queue_db)
    try:
        connection.execute(
            """
            CREATE TABLE evaluator_jobs (
                job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL UNIQUE,
                mode TEXT NOT NULL,
                device_id INTEGER NOT NULL,
                state TEXT NOT NULL,
                enqueue_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                lease_expires_at REAL,
                owner_pid INTEGER,
                owner_token TEXT,
                note TEXT
            )
            """
        )
        connection.execute(
            "INSERT INTO evaluator_jobs "
            "(request_id, mode, device_id, state, enqueue_at, started_at, finished_at) "
            "VALUES ('v3-stable-operation', 'performance', 1, 'released', 1.0, 2.0, 3.0)"
        )
        connection.commit()
    finally:
        connection.close()

    retry = _queue_acquire(
        queue_db,
        request_id="v3-stable-operation",
        mode="performance",
        device_id=1,
    )
    assert retry.returncode == 0, retry.stderr
    record = json.loads(retry.stdout)
    try:
        assert record["attempt_generation"] == 2
        connection = sqlite3.connect(queue_db)
        try:
            migrated_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(evaluator_jobs)")
            }
            history = connection.execute(
                "SELECT state, attempt_generation FROM evaluator_job_attempt_history"
            ).fetchall()
        finally:
            connection.close()
        assert "attempt_generation" in migrated_columns
        assert history == [("released", 1)]
    finally:
        _queue_release(queue_db, record)


def test_queue_expired_stable_request_reacquires_as_new_generation(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    blocker = json.loads(
        _queue_acquire(queue_db, request_id="blocker", mode="performance", device_id=0).stdout
    )
    expired = _queue_acquire(
        queue_db,
        request_id="stable-expired-operation",
        mode="performance",
        device_id=0,
        wait_seconds=0.15,
    )
    assert expired.returncode == 75, expired.stderr
    assert json.loads(expired.stdout)["attempt_generation"] == 1
    _queue_release(queue_db, blocker)

    retry = _queue_acquire(
        queue_db,
        request_id="stable-expired-operation",
        mode="performance",
        device_id=0,
    )
    assert retry.returncode == 0, retry.stderr
    retry_record = json.loads(retry.stdout)
    try:
        assert retry_record["attempt_generation"] == 2
    finally:
        _queue_release(queue_db, retry_record)


def test_queue_terminal_retry_has_exactly_one_concurrent_owner(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    initial = _queue_acquire(
        queue_db,
        request_id="stable-concurrent-operation",
        mode="performance",
        device_id=0,
    )
    assert initial.returncode == 0, initial.stderr
    _queue_release(queue_db, json.loads(initial.stdout))

    contenders = [
        _queue_acquire_self_owned_async(
            queue_db,
            request_id="stable-concurrent-operation",
            mode="performance",
            device_id=0,
        )
        for _ in range(2)
    ]
    try:
        results = [process.communicate(timeout=2) for process in contenders]
        returncodes = [process.returncode for process in contenders]
        assert sorted(returncodes) == [0, 76]
        records = [json.loads(stdout) for stdout, _stderr in results]
        winner = records[returncodes.index(0)]
        loser = records[returncodes.index(76)]
        assert winner["attempt_generation"] == 2
        assert loser["attempt_generation"] == 2
        assert loser["reason"] in {"already_queued_by_another_owner", "already_running"}
    finally:
        _stop(*contenders)


def test_queue_stable_request_retry_rejects_mode_or_device_drift(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    first = _queue_acquire(
        queue_db,
        request_id="stable-drift-operation",
        mode="correctness",
        device_id=2,
    )
    assert first.returncode == 0, first.stderr
    _queue_release(queue_db, json.loads(first.stdout))

    drifted = _queue_acquire(
        queue_db,
        request_id="stable-drift-operation",
        mode="performance",
        device_id=2,
    )
    assert drifted.returncode == 76
    record = json.loads(drifted.stdout)
    assert record["reason"] == "stable_request_configuration_mismatch"
    assert record["attempt_generation"] == 1


def test_queue_cancel_expires_only_matching_queued_owner(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    running = json.loads(
        _queue_acquire(queue_db, request_id="running", mode="performance", device_id=0).stdout
    )
    waiting = _queue_acquire_self_owned_async(
        queue_db, request_id="waiting", mode="performance", device_id=0
    )
    try:
        _wait_queue_job(queue_db, "waiting")
        wrong_owner = _queue_cancel(queue_db, request_id="waiting", owner_pid=waiting.pid + 1)
        assert wrong_owner.returncode == 76
        cancelled = _queue_cancel(queue_db, request_id="waiting", owner_pid=waiting.pid)
        assert cancelled.returncode == 0, cancelled.stderr
        record = json.loads(cancelled.stdout)
        assert record["state"] == "expired"
        assert record["reason"] == "queued_request_cancelled"
        stdout, _ = waiting.communicate(timeout=2)
        assert waiting.returncode == 76
        assert json.loads(stdout)["state"] == "expired"
    finally:
        _queue_release(queue_db, running)
        _stop(waiting)


def test_queue_reclaims_dead_waiter_before_fifo_admission(tmp_path: Path) -> None:
    queue_db = tmp_path / "evaluator.sqlite"
    running = json.loads(
        _queue_acquire(queue_db, request_id="running", mode="performance", device_id=0).stdout
    )
    orphan = _queue_acquire_self_owned_async(
        queue_db, request_id="orphan", mode="performance", device_id=0
    )
    successor: subprocess.CompletedProcess[str] | None = None
    try:
        _wait_queue_job(queue_db, "orphan")
        orphan.terminate()
        orphan.communicate(timeout=2)
        _queue_release(queue_db, running)
        successor = _queue_acquire(
            queue_db,
            request_id="successor",
            mode="performance",
            device_id=0,
            wait_seconds=1.0,
        )
        assert successor.returncode == 0, successor.stderr
        connection = sqlite3.connect(queue_db)
        try:
            orphan_row = connection.execute(
                "SELECT state, note, owner_pid FROM evaluator_jobs WHERE request_id = 'orphan'"
            ).fetchone()
        finally:
            connection.close()
        assert orphan_row == (
            "expired",
            "queued owner exited before admission",
            orphan.pid,
        )
    finally:
        if successor is not None and successor.returncode == 0:
            _queue_release(queue_db, json.loads(successor.stdout))
        _queue_release(queue_db, running)
        _stop(orphan)
