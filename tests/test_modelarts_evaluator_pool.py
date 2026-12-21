"""Linux subprocess contracts for ModelArts pool admission and lane execution."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "plugins/task-cann-bench"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux setsid/flock")


@pytest.fixture
def pool_setup(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(SCRIPTS / "evaluator-queue-pool.py", scripts)
    shutil.copy(SCRIPTS / "evaluator-locks.sh", scripts)
    child = scripts / "modelarts-run-evaluator.sh"
    child.write_text("""#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/evaluator-locks.sh"
memrl_acquire_evaluator_locks "$6" "$5" "$MEMRL_CANN_EVALUATOR_LANE_ROOT/.pool-locks" \\
  5 "$MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS"
exec python3 - "$@" <<'PY_CHILD'
import json,os,signal,sys,time,runpy
from pathlib import Path
report=Path(sys.argv[3]); device=sys.argv[5]; mode=sys.argv[6]
def stop(sig,frame):
    (report/"ended").write_text(str(time.time()))
    sys.exit(143)
signal.signal(signal.SIGTERM,stop)
(report/"started").write_text(json.dumps({"device":device,"mode":mode,"pid":os.getpid(),"time":time.time(),"slot":os.environ.get("MEMRL_CORRECTNESS_SLOT")}))
if os.environ.get("TEST_NESTED"):
    runpy.run_path(str(Path(os.environ["TEST_SCRIPTS"])/"nested.py"))
gate=os.environ.get("TEST_GATE")
if gate:
    while not Path(gate).exists(): time.sleep(0.01)
else: time.sleep(0.05)
(report/"ended").write_text(str(time.time()))
print("candidate-output")
print("candidate-stderr",file=sys.stderr)
sys.exit(int(os.environ.get("TEST_EXIT","0")))
PY_CHILD
""")
    # Exercise the exact patched upstream Popen statement with a profiler fork.
    nested = scripts / "src/kernel_eval/eval/subprocess_runner.py"
    nested.parent.mkdir(parents=True)
    nested.write_text(
        "import os,subprocess,sys\n"
        "if True:\n    if True:\n        if True:\n"
        "            env=os.environ.copy()\n"
        "            cmd=[sys.executable, '-c', '''import os,signal,time,json\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child=os.fork()\n"
        "if child: Path(os.environ['TEST_NESTED']).write_text(json.dumps([os.getpid(),child]))\n"
        "time.sleep(30)\n''']\n"
        "            proc = subprocess.Popen(cmd, start_new_session=True, env=env)\n"
    )
    subprocess.run(
        [
            "patch",
            "-p1",
            "-i",
            str(
                SCRIPTS / "evaluator-patches" / "memrl-modelarts-pool-process-group-20260914.patch"
            ),
        ],
        cwd=scripts,
        check=True,
        capture_output=True,
    )
    shutil.copy(nested, scripts / "nested.py")
    child.chmod(0o755)
    wrapper = scripts / "modelarts-run-evaluator-pool.sh"
    source = (SCRIPTS / wrapper.name).read_text()
    old_hash = hashlib.sha256((SCRIPTS / child.name).read_bytes()).hexdigest()
    assert old_hash in source
    source = source.replace(old_hash, hashlib.sha256(child.read_bytes()).hexdigest())
    wrapper.write_text(source)
    wrapper.chmod(0o755)
    lanes = tmp_path / "lanes"
    for device in (0, 1):
        for relative in ["bin/python", *(f"slot-{i}/bin/python" for i in range(4))]:
            binary = lanes / f"device-{device}" / relative
            binary.parent.mkdir(parents=True)
            binary.symlink_to(sys.executable)
    (tmp_path / "snapshot").mkdir()
    env = {
        **os.environ,
        "MEMRL_CANN_EVALUATOR_LANE_ROOT": str(lanes),
        "TEST_SCRIPTS": str(scripts),
        "MEMRL_CANN_WORKSPACE_PARENT": str(tmp_path),
        "MEMRL_CANN_EVALUATOR_QUEUE_DB": str(tmp_path / "queue.sqlite"),
        "MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS": "1",
        "MEMRL_CANN_EVALUATOR_QUEUE_MAX_WAIT_SECONDS": "5",
        "MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS": "8",
    }
    return wrapper, env


def launch(
    tmp_path: Path,
    setup: tuple[Path, dict[str, str]],
    name: str,
    devices: str = "0",
    mode: str = "correctness",
    **extra: str,
) -> subprocess.Popen[str]:
    wrapper, env = setup
    submission = tmp_path / name / "submission"
    submission.mkdir(parents=True)
    return subprocess.Popen(
        [
            str(wrapper),
            str(tmp_path / "snapshot"),
            str(submission),
            str(tmp_path / name / "report"),
            "add",
            devices,
            mode,
        ],
        env={**env, "MEMRL_CANN_EVALUATOR_REQUEST_ID": name, **extra},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_file(path: Path) -> None:
    until = time.monotonic() + 6
    while not path.exists():
        assert time.monotonic() < until, str(path)
        time.sleep(0.01)


def wait_queued(db: Path, name: str, state: str = "queued") -> None:
    until = time.monotonic() + 6
    while True:
        with sqlite3.connect(db) as connection:
            row = connection.execute(
                "select state from evaluator_pool_jobs where request_id=?", (name,)
            ).fetchone()
        if row and row[0] == state:
            return
        assert time.monotonic() < until
        time.sleep(0.01)


def finish(process: subprocess.Popen[str], expected: int = 0) -> tuple[str, str]:
    out, err = process.communicate(timeout=10)
    assert process.returncode == expected, (out, err)
    return out, err


def test_shared_fifo_and_parallel_cards(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]]
) -> None:
    gate = tmp_path / "release"
    a = launch(tmp_path, pool_setup, "experiment-a", TEST_GATE=str(gate))
    try:
        wait_file(tmp_path / "experiment-a/report/started")
        b = launch(tmp_path, pool_setup, "experiment-b", mode="performance")
        try:
            wait_queued(tmp_path / "queue.sqlite", "experiment-b", "reserved")
            c = launch(tmp_path, pool_setup, "experiment-c", "1")
            out, err = finish(c)
            assert "candidate-output" in out and "candidate-stderr" in err
            assert not (tmp_path / "experiment-b/report/started").exists()
            gate.touch()
            finish(a)
            finish(b)
            first_end = float((tmp_path / "experiment-a/report/ended").read_text())
            second = json.loads((tmp_path / "experiment-b/report/started").read_text())
            assert second["time"] >= first_end
            record = json.loads((tmp_path / "experiment-b/report/evaluator-queue.json").read_text())
            assert record["state"] == "released" and record["assigned_device_id"] == 0
            assert record["queue_wait_seconds"] > 0
            assert record["mode"] == "performance"
            assert second["mode"] == "performance"
        finally:
            if b.poll() is None:
                b.terminate()
            b.communicate(timeout=10)
    finally:
        if a.poll() is None:
            a.terminate()
        a.communicate(timeout=10)


def test_waiting_cancel_does_not_execute(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]]
) -> None:
    a = launch(tmp_path, pool_setup, "holder", TEST_GATE=str(tmp_path / "never"))
    try:
        wait_file(tmp_path / "holder/report/started")
        b = launch(tmp_path, pool_setup, "waiter")
        wait_queued(tmp_path / "queue.sqlite", "waiter")
        b.terminate()
        finish(b, 143)
        assert not (tmp_path / "waiter/report/started").exists()
        record = json.loads((tmp_path / "waiter/report/evaluator-queue.json").read_text())
        assert record["state"] == "expired"
    finally:
        a.terminate()
        finish(a, 143)


@pytest.mark.parametrize("timeout", [False, True])
def test_running_cancel_or_timeout_releases_after_child(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]], timeout: bool
) -> None:
    extra = {"MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS": "0.8"} if timeout else {}
    a = launch(tmp_path, pool_setup, "running", TEST_GATE=str(tmp_path / "never"), **extra)
    wait_file(tmp_path / "running/report/started")
    if not timeout:
        a.terminate()
    finish(a, 124 if timeout else 143)
    assert (tmp_path / "running/report/ended").exists()
    record = json.loads((tmp_path / "running/report/evaluator-queue.json").read_text())
    assert record["state"] == "released"
    finish(launch(tmp_path, pool_setup, "next"))


def test_exit_code_and_pin_and_slot_rejection(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]]
) -> None:
    finish(launch(tmp_path, pool_setup, "candidate-fail", TEST_EXIT="42"), 42)
    finish(
        launch(tmp_path, pool_setup, "bad-slots", MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS="5"), 64
    )
    assert not (tmp_path / "bad-slots/report/started").exists()
    child = pool_setup[0].with_name("modelarts-run-evaluator.sh")
    child.write_text(child.read_text() + "\n# changed\n")
    finish(launch(tmp_path, pool_setup, "bad-pin"), 68)
    assert not (tmp_path / "bad-pin/report/started").exists()


def test_dead_owner_cannot_bypass_surviving_lane_lock(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]]
) -> None:
    gate = tmp_path / "release-orphan"
    a = launch(tmp_path, pool_setup, "dead-owner", TEST_GATE=str(gate))
    wait_file(tmp_path / "dead-owner/report/started")
    a.kill()
    a.wait(timeout=3)
    # Advance the existing lease expiry without sleeping thirty seconds.
    with sqlite3.connect(tmp_path / "queue.sqlite") as connection:
        connection.execute(
            "update evaluator_pool_jobs set lease_expires_at=0 where request_id='dead-owner'"
        )
    b = launch(tmp_path, pool_setup, "following")
    try:
        wait_queued(tmp_path / "queue.sqlite", "following", "running")
        assert not (tmp_path / "following/report/started").exists()
        gate.touch()
        a.communicate(timeout=4)
        finish(b)
        previous_end = float((tmp_path / "dead-owner/report/ended").read_text())
        following = json.loads((tmp_path / "following/report/started").read_text())
        assert following["time"] >= previous_end
    finally:
        gate.touch()
        a.communicate(timeout=4)
        if b.poll() is None:
            b.terminate()
            b.communicate(timeout=10)


def test_queue_deadline_preserves_evidence_without_execution(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]]
) -> None:
    a = launch(tmp_path, pool_setup, "holder", TEST_GATE=str(tmp_path / "never"))
    try:
        wait_file(tmp_path / "holder/report/started")
        b = launch(
            tmp_path, pool_setup, "expired", MEMRL_CANN_EVALUATOR_QUEUE_MAX_WAIT_SECONDS="0.2"
        )
        finish(b, 75)
        record = json.loads((tmp_path / "expired/report/evaluator-queue.json").read_text())
        assert record["state"] == "expired"
        assert not (tmp_path / "expired/report/started").exists()
    finally:
        a.terminate()
        finish(a, 143)


@pytest.mark.parametrize("ending", ["failure", "cancel", "timeout"])
def test_nested_profiler_processes_stop_before_next_job(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]], ending: str
) -> None:
    nested = tmp_path / "nested.json"
    gate = tmp_path / "finish"
    extra = {"MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS": "0.8"} if ending == "timeout" else {}
    a = launch(
        tmp_path,
        pool_setup,
        "nested",
        TEST_NESTED=str(nested),
        TEST_GATE=str(gate),
        TEST_EXIT="20",
        **extra,
    )
    pids: list[int] = []
    try:
        wait_file(nested)
        pids = json.loads(nested.read_text())
        if ending == "failure":
            gate.touch()
        elif ending == "cancel":
            a.terminate()
        finish(a, {"failure": 20, "cancel": 143, "timeout": 124}[ending])
        # Killed orphans may briefly remain zombies until PID1 reaps them.
        for pid in pids:
            stat = Path(f"/proc/{pid}/stat")
            assert not stat.exists() or stat.read_text().split()[2] == "Z", pid
        record = json.loads((tmp_path / "nested/report/evaluator-queue.json").read_text())
        assert record["state"] == "released"
        finish(launch(tmp_path, pool_setup, "after-nested"))
    finally:
        for pid in pids:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        if a.poll() is None:
            a.terminate()
        a.communicate(timeout=10)


def test_four_slots_then_performance_excludes_following_correctness(
    tmp_path: Path, pool_setup: tuple[Path, dict[str, str]]
) -> None:
    wrapper, env = pool_setup
    setup = wrapper, {**env, "MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS": "4"}
    gate = tmp_path / "release-four"
    performance_gate = tmp_path / "release-performance"
    processes: list[subprocess.Popen[str]] = []
    try:
        for index in range(4):
            processes.append(launch(tmp_path, setup, f"c{index}", TEST_GATE=str(gate)))
            wait_file(tmp_path / f"c{index}/report/started")
        slots = {
            json.loads((tmp_path / f"c{i}/report/started").read_text())["slot"] for i in range(4)
        }
        assert slots == {"0", "1", "2", "3"}
        fifth = launch(tmp_path, setup, "fifth", TEST_GATE=str(gate))
        processes.append(fifth)
        wait_queued(tmp_path / "queue.sqlite", "fifth")
        assert not (tmp_path / "fifth/report/started").exists()
        perf = launch(tmp_path, setup, "perf", mode="performance", TEST_GATE=str(performance_gate))
        processes.append(perf)
        wait_queued(tmp_path / "queue.sqlite", "perf", "reserved")
        later = launch(tmp_path, setup, "later")
        processes.append(later)
        wait_queued(tmp_path / "queue.sqlite", "later")
        gate.touch()
        for process in processes[:5]:
            finish(process)
        wait_file(tmp_path / "perf/report/started")
        perf_start = json.loads((tmp_path / "perf/report/started").read_text())["time"]
        assert all(
            float((tmp_path / f"{name}/report/ended").read_text()) <= perf_start
            for name in ["c0", "c1", "c2", "c3", "fifth"]
        )
        assert not (tmp_path / "later/report/started").exists()
        performance_gate.touch()
        finish(perf)
        finish(later)
        assert json.loads((tmp_path / "later/report/started").read_text())["time"] >= float(
            (tmp_path / "perf/report/ended").read_text()
        )
    finally:
        gate.touch()
        performance_gate.touch()
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=10)
