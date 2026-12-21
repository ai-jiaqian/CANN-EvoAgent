from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATS_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-queue-stats.py"
QUEUE_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-queue.py"

NOW = 10_000.0
WINDOW_START = 9_000.0
DEVICES = 8
_STATS_MODULE: ModuleType | None = None


def _stats() -> ModuleType:
    global _STATS_MODULE
    if _STATS_MODULE is None:
        spec = importlib.util.spec_from_file_location("evaluator_queue_stats", STATS_HELPER)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # dataclass creation looks its owning module up in sys.modules.
        sys.modules["evaluator_queue_stats"] = module
        spec.loader.exec_module(module)
        _STATS_MODULE = module
    return _STATS_MODULE


def _row(
    *,
    request_id: str = "episode:ep-a:run_agent:tool-call:c1",
    mode: str = "correctness",
    device_id: int = 2,
    state: str = "released",
    enqueue_at: float = 8_900.0,
    started_at: float | None = 9_000.0,
    finished_at: float | None = 9_040.0,
) -> Any:
    return _stats().QueueRow(
        request_id=request_id,
        mode=mode,
        device_id=device_id,
        state=state,
        enqueue_at=enqueue_at,
        started_at=started_at,
        finished_at=finished_at,
    )


def _compute(rows: list[Any]) -> dict[str, Any]:
    return _stats().compute_stats(rows, now=NOW, window_start=WINDOW_START, device_count=DEVICES)


def test_released_job_accounts_wait_busy_and_episode() -> None:
    stats = _compute([_row()])
    assert stats["schema"] == "cann_evaluator_queue_stats/v1"
    assert stats["overall"]["released_jobs"] == 1
    assert stats["overall"]["busy_device_seconds"] == 40.0
    assert stats["overall"]["device_utilization"] == round(40.0 / (1_000.0 * DEVICES), 6)
    assert stats["overall"]["wait_mean_seconds"] == 100.0
    assert stats["by_device"]["2"]["busy_seconds"] == 40.0
    assert stats["by_mode"]["correctness"]["busy_seconds"] == 40.0
    assert stats["by_mode"]["correctness"]["wait_mean_seconds"] == 100.0
    episode = stats["episodes_by_queue_wait"][0]
    assert episode["episode_id"] == "ep-a"
    assert episode["queue_wait_seconds"] == 100.0
    assert episode["busy_seconds"] == 40.0


def test_window_excludes_old_jobs_and_clips_straddlers() -> None:
    old = _row(
        request_id="episode:ep-old:run_agent:tool-call:c0",
        device_id=7,
        enqueue_at=400,
        started_at=500,
        finished_at=700,
    )
    straddler = _row(
        request_id="episode:ep-b:run_agent:tool-call:c1",
        enqueue_at=8_800.0,
        started_at=8_950.0,
        finished_at=9_100.0,
    )
    stats = _compute([old, straddler])
    assert stats["overall"]["released_jobs"] == 1
    # Only the 100 seconds that fall inside the window count as busy, and the
    # pre-window card never enters the device lists.
    assert stats["overall"]["busy_device_seconds"] == 100.0
    assert list(stats["by_device"]) == ["2"]
    assert stats["devices_with_jobs"] == [2]


def test_full_card_window_reports_100_percent_for_that_card() -> None:
    saturated = _row(
        request_id="episode:ep-full:run_agent:tool-call:c1",
        device_id=4,
        enqueue_at=WINDOW_START,
        started_at=WINDOW_START,
        finished_at=NOW,
    )
    stats = _compute([saturated])
    assert stats["by_device"]["4"]["busy_seconds"] == 1_000.0
    assert stats["by_device"]["4"]["utilization"] == 1.0
    # The pool view still divides by all eight cards.
    assert stats["overall"]["device_utilization"] == round(1_000.0 / (1_000.0 * DEVICES), 6)


def test_running_and_queued_jobs_are_reported_separately() -> None:
    running = _row(
        request_id="episode:ep-run:run_agent:tool-call:c2",
        state="running",
        enqueue_at=9_400.0,
        started_at=9_500.0,
        finished_at=None,
    )
    queued = _row(
        request_id="episode:ep-q:run_agent:tool-call:c3",
        state="queued",
        enqueue_at=9_800.0,
        started_at=None,
        finished_at=None,
    )
    stats = _compute([running, queued])
    assert stats["overall"]["running_jobs"] == 1
    assert stats["overall"]["queued_jobs"] == 1
    assert stats["overall"]["queued_wait_seconds_total"] == 200.0
    assert stats["overall"]["busy_device_seconds"] == 500.0
    assert stats["by_device"]["2"]["running_now"] == 1
    assert stats["by_device"]["2"]["queued_now"] == 1
    assert stats["by_mode"]["correctness"]["busy_seconds"] == 500.0


def test_expired_jobs_and_unattributed_requests() -> None:
    expired = _row(state="expired", started_at=None, finished_at=9_050.0)
    expired_before_window = _row(
        request_id="episode:ep-old-exp:run_agent:tool-call:c9",
        state="expired",
        device_id=6,
        enqueue_at=800.0,
        started_at=900.0,
        finished_at=950.0,
    )
    manual = _row(request_id="evaluator-4242-7", device_id=5)
    stats = _compute([expired, expired_before_window, manual])
    assert stats["overall"]["expired_jobs"] == 1
    assert stats["overall"]["released_jobs"] == 1
    assert stats["by_device"]["2"]["expired_jobs"] == 1
    assert "6" not in stats["by_device"]
    assert stats["devices_with_jobs"] == [2, 5]
    assert stats["episodes_by_queue_wait"][0]["episode_id"] == "unattributed"


def test_wait_percentiles_use_nearest_rank() -> None:
    rows = [
        _row(
            request_id=f"episode:ep-p{i}:run_agent:tool-call:c{i}",
            enqueue_at=9_000.0 - i,
            started_at=9_000.0,
            finished_at=9_010.0,
        )
        for i in range(1, 11)
    ]
    overall = _compute(rows)["overall"]
    assert overall["wait_p50_seconds"] == 5.0
    assert overall["wait_p95_seconds"] == 10.0
    assert overall["wait_max_seconds"] == 10.0


def test_percentile_rank_is_ceiling_not_rounding() -> None:
    # Five samples: nearest-rank p50 is the 3rd value (ceil(2.5) = 3);
    # the previous round() implementation wrongly returned the 2nd.
    five = [
        _row(
            request_id=f"episode:ep-ce5-{i}:run_agent:tool-call:c{i}",
            enqueue_at=9_000.0 - 10 * i,
            started_at=9_000.0,
            finished_at=9_010.0,
        )
        for i in range(1, 6)
    ]
    overall = _compute(five)["overall"]
    assert overall["wait_p50_seconds"] == 30.0
    # Thirty samples: nearest-rank p95 is the 29th value (ceil(28.5) = 29);
    # round() would have picked the 28th.
    thirty = [
        _row(
            request_id=f"episode:ep-ce30-{i}:run_agent:tool-call:c{i}",
            enqueue_at=9_000.0 - i,
            started_at=9_000.0,
            finished_at=9_010.0,
        )
        for i in range(1, 31)
    ]
    overall = _compute(thirty)["overall"]
    assert overall["wait_p95_seconds"] == 29.0


def test_cli_reports_over_a_real_queue_database(tmp_path: Any) -> None:
    queue_db = tmp_path / "queue.sqlite"
    request_id = "episode:ep-cli:run_agent:tool-call:c1"
    acquire = subprocess.run(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--mode",
            "correctness",
            "--device-id",
            "3",
            "--request-id",
            request_id,
            "--owner-pid",
            str(os.getpid()),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    lease_token = json.loads(acquire.stdout)["lease_token"]
    subprocess.run(
        [
            sys.executable,
            str(QUEUE_HELPER),
            "release",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--owner-pid",
            str(os.getpid()),
            "--lease-token",
            lease_token,
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    report = subprocess.run(
        [
            sys.executable,
            str(STATS_HELPER),
            "--queue-db",
            str(queue_db),
            "--json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    stats = json.loads(report.stdout)
    assert stats["schema"] == "cann_evaluator_queue_stats/v1"
    assert stats["overall"]["released_jobs"] == 1
    assert stats["devices_with_jobs"] == [3]
    assert stats["by_device"]["3"]["released_jobs"] == 1
    assert stats["episodes_by_queue_wait"][0]["episode_id"] == "ep-cli"
    human = subprocess.run(
        [sys.executable, str(STATS_HELPER), "--queue-db", str(queue_db)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert "card 3" in human.stdout
    assert "top episodes by queue wait" in human.stdout


POOL_HELPER = ROOT / "plugins" / "task-cann-bench" / "evaluator-queue-pool.py"


def test_pool_reserved_row_attributes_to_reserved_device() -> None:
    stats = _stats().compute_stats(
        [
            _stats().QueueRow(
                request_id="episode:ep-r:run_agent:tool-call:c1",
                mode="performance",
                device_id=None,
                state="reserved",
                enqueue_at=9_500.0,
                started_at=None,
                finished_at=None,
                reserved_device_id=4,
            )
        ],
        now=NOW,
        window_start=WINDOW_START,
        device_count=DEVICES,
    )
    assert stats["queue_policy"] == "cann_evaluator_per_npu_v4"
    assert stats["overall"]["reserved_jobs"] == 1
    assert stats["overall"]["busy_device_seconds"] == 0.0
    assert stats["by_device"]["4"]["reserved_now"] == 1
    assert stats["devices_with_jobs"] == [4]


def test_pool_waiting_rows_without_device_stay_unattributed() -> None:
    stats = _stats().compute_stats(
        [
            _stats().QueueRow(
                request_id="episode:ep-q:run_agent:tool-call:c2",
                mode="correctness",
                device_id=None,
                state="queued",
                enqueue_at=9_800.0,
                started_at=None,
                finished_at=None,
            ),
            _stats().QueueRow(
                request_id="episode:ep-x:run_agent:tool-call:c3",
                mode="correctness",
                device_id=None,
                state="expired",
                enqueue_at=9_000.0,
                started_at=None,
                finished_at=9_900.0,
            ),
            _stats().QueueRow(
                request_id="episode:ep-ok:run_agent:tool-call:c4",
                mode="correctness",
                device_id=1,
                state="released",
                enqueue_at=9_000.0,
                started_at=9_100.0,
                finished_at=9_150.0,
            ),
        ],
        now=NOW,
        window_start=WINDOW_START,
        device_count=DEVICES,
        queue_policy="cann_evaluator_global_pool_v1",
    )
    assert stats["queue_policy"] == "cann_evaluator_global_pool_v1"
    overall = stats["overall"]
    assert overall["queued_jobs"] == 1
    assert overall["reserved_jobs"] == 0
    assert overall["expired_jobs"] == 1
    assert overall["released_jobs"] == 1
    assert overall["queued_wait_seconds_total"] == 200.0
    assert stats["by_device"].keys() == {"1"}
    assert stats["devices_with_jobs"] == [1]


def test_cli_reports_over_a_real_global_pool_database(tmp_path: Any) -> None:
    queue_db = tmp_path / "pool.sqlite"
    request_id = "episode:ep-pool:run_agent:tool-call:c1"
    acquire = subprocess.run(
        [
            sys.executable,
            str(POOL_HELPER),
            "acquire",
            "--queue-db",
            str(queue_db),
            "--mode",
            "correctness",
            "--eligible-device-ids",
            "2,6",
            "--request-id",
            request_id,
            "--owner-pid",
            str(os.getpid()),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    lease_token = json.loads(acquire.stdout)["lease_token"]
    subprocess.run(
        [
            sys.executable,
            str(POOL_HELPER),
            "release",
            "--queue-db",
            str(queue_db),
            "--request-id",
            request_id,
            "--owner-pid",
            str(os.getpid()),
            "--lease-token",
            lease_token,
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    report = subprocess.run(
        [
            sys.executable,
            str(STATS_HELPER),
            "--queue-db",
            str(queue_db),
            "--json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    stats = json.loads(report.stdout)
    assert stats["schema"] == "cann_evaluator_queue_stats/v1"
    assert stats["queue_policy"] == "cann_evaluator_global_pool_v1"
    assert stats["overall"]["released_jobs"] == 1
    assert stats["devices_with_jobs"] == [2]
    assert stats["by_device"]["2"]["released_jobs"] == 1
    assert stats["episodes_by_queue_wait"][0]["episode_id"] == "ep-pool"
    human = subprocess.run(
        [sys.executable, str(STATS_HELPER), "--queue-db", str(queue_db)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert "policy=cann_evaluator_global_pool_v1" in human.stdout
    assert "card 2" in human.stdout


def test_cli_rejects_database_without_known_schema(tmp_path: Any) -> None:
    queue_db = tmp_path / "unrelated.sqlite"
    connection = sqlite3.connect(queue_db)
    connection.execute("CREATE TABLE other(x)")
    connection.commit()
    connection.close()
    report = subprocess.run(
        [sys.executable, str(STATS_HELPER), "--queue-db", str(queue_db), "--json"],
        capture_output=True,
        text=True,
    )
    assert report.returncode != 0
    assert "neither evaluator_jobs nor evaluator_pool_jobs" in report.stderr
