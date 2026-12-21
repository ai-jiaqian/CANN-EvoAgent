"""Offline contracts for versioned CANN host profiles."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from memrl.tasks.cann_host_profiles import (
    CANNHostProfileError,
    cann_host_profile_provenance,
    load_cann_host_profile_registry,
    resolve_cann_host_profile,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/cann-host-profiles.v1.json"


def test_bundled_profiles_keep_task_isolation_and_separate_claim_levels() -> None:
    loaded = load_cann_host_profile_registry(REGISTRY)
    formal = resolve_cann_host_profile(loaded, "910b2_formal_v1")
    modelarts = resolve_cann_host_profile(loaded, "modelarts_910b3_test_v1")

    assert formal.spec.evidence_level == "formal"
    assert formal.spec.namespace_sandbox is True
    assert formal.spec.trusted_operational_root == Path("/data/evoagent")
    assert modelarts.spec.evidence_level == "test_only"
    assert modelarts.spec.namespace_sandbox is False
    assert modelarts.spec.trusted_operational_root == Path("/home/ma-user/work/evoagent")
    assert formal.spec.evaluator_operator_isolation == "subprocess_per_op"
    assert modelarts.spec.evaluator_operator_isolation == "subprocess_per_op"
    assert formal.spec.worker_proxy is None
    assert modelarts.spec.worker_proxy is None
    root = modelarts.spec.trusted_operational_root
    assert modelarts.spec.snapshot_root == root / "snapshot"
    assert modelarts.spec.static_knowledge_root == root / "knowledge/content"
    assert modelarts.spec.evaluator_lane_root == root / "lanes"
    assert modelarts.spec.worker_node_binary == Path("/home/ma-user/work/evoagent/node24/bin/node")
    provenance = cann_host_profile_provenance(modelarts)
    assert len(provenance["entry_sha256"]) == 64
    assert len(provenance["registry_sha256"]) == 64


def test_registry_rejects_unknown_profile_and_duplicate_json_key(tmp_path: Path) -> None:
    loaded = load_cann_host_profile_registry(REGISTRY)
    with pytest.raises(CANNHostProfileError, match="unknown"):
        resolve_cann_host_profile(loaded, "missing_v1")

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version":1,"profiles":{},"profiles":{}}')
    with pytest.raises(CANNHostProfileError, match="duplicate"):
        load_cann_host_profile_registry(duplicate)


def test_formal_profile_cannot_disable_namespace_sandbox(tmp_path: Path) -> None:
    document = json.loads(REGISTRY.read_text())
    document["profiles"] = {"broken_v1": document["profiles"]["910b2_formal_v1"]}
    document["profiles"]["broken_v1"]["namespace_sandbox"] = False
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(document))
    with pytest.raises(CANNHostProfileError, match="namespace"):
        load_cann_host_profile_registry(path)


def test_modelarts_launcher_applies_pinned_patch_without_disabling_subprocess() -> None:
    launcher = (ROOT / "plugins/task-cann-bench/modelarts-run-evaluator.sh").read_text()
    assert "4415a8733732ede8be7f7580cbb55c29a44be13e316ee23afc74417a81aa2336" in launcher
    latest_patch = (
        ROOT
        / "plugins/task-cann-bench/evaluator-patches"
        / "memrl-official-tasks-v112-20260920.patch"
    )
    assert "08d519c503843bce5fd4672ffa2259abeb22fb00" in launcher
    assert hashlib.sha256(latest_patch.read_bytes()).hexdigest() in launcher
    latest_text = latest_patch.read_text()
    assert "if tensor is not None:" in latest_text
    assert "if attr_key not in params and attr_val is not None:" in latest_text
    assert "MEMRL_CANN_EVALUATOR_SHARED_PROCESS_GROUP" in latest_text
    assert "patch -p1" in launcher
    assert "--no-subprocess-isolation" not in launcher
    assert 'flock -w "$LOCK_WAIT_SECONDS"' in launcher
    assert 'LANE_DIR="$LANE_ROOT/device-$DEVICE_ID"' in launcher
    assert 'PYTHONPATH=src "$EVALUATOR_PYTHON"' in launcher


def test_modelarts_lane_provisioner_is_fresh_and_device_local() -> None:
    provisioner = (
        ROOT / "plugins/task-cann-bench/prepare-modelarts-evaluator-lanes.sh"
    ).read_text()
    assert "lane root must be fresh and absent" in provisioner
    assert 'LANES=("$LANE_ROOT/device-$DEVICE_ID")' in provisioner
    assert "$LANE_ROOT/device-$DEVICE_ID/slot-$slot" in provisioner
    assert "cann_bench*|pip*|setuptools*" in provisioner
    assert 'ln -s "$ENTRY" "$LANE_SITE/$NAME"' in provisioner
    assert 'find_spec("cann_bench") is None' in provisioner
    assert 'source "$MEMRL_CANN_SET_ENV_SCRIPT"' in provisioner


def test_candidate_import_patch_replaces_stale_package_before_loading(tmp_path: Path) -> None:
    """A crashing installed package must not run before the new candidate is installed."""
    patch = (
        ROOT
        / "plugins/task-cann-bench/evaluator-patches"
        / "memrl-defer-candidate-import-20260913.patch"
    )
    launcher = (ROOT / "plugins/task-cann-bench/modelarts-run-evaluator.sh").read_text()
    assert hashlib.sha256(patch.read_bytes()).hexdigest() in launcher
    assert launcher.index("flock -w") < launcher.index(
        'patch -p1 -d "$TMP_ROOT/source" < "$CANDIDATE_IMPORT_PATCH"'
    )
    cli = tmp_path / "src/kernel_eval/cli.py"
    cli.parent.mkdir(parents=True)
    # Exact upstream eager-import block; a deterministic nonzero exit stands in
    # for C++ abort so this process regression is portable and needs no NPU.
    cli.write_text(
        "# fixture\n" * 41
        + "# 尝试导入 cann_bench（用户提交的算子包），触发 torch.ops.cann_bench 注册\n"  # noqa: RUF001
        + "try:\n    import cann_bench\nexcept ImportError:\n    pass\n"
        + "from pathlib import Path\n"
        + "Path(__file__).with_name('cann_bench.py').write_text('value = 42\\n')\n"
        + "import cann_bench\nassert cann_bench.value == 42\n"
    )
    stale = cli.with_name("cann_bench.py")
    stale.write_text("import os\nos._exit(86)\n")
    before = subprocess.run([sys.executable, "-B", str(cli)], check=False)
    assert before.returncode == 86
    subprocess.run(
        ["patch", "-p1", "-i", str(patch)], cwd=tmp_path, check=True, capture_output=True
    )
    after = subprocess.run([sys.executable, "-B", str(cli)], check=False)
    assert after.returncode == 0


def test_modelarts_pool_group_patch_is_pinned_and_opt_in() -> None:
    scripts = ROOT / "plugins/task-cann-bench"
    launcher = (scripts / "modelarts-run-evaluator.sh").read_text()
    pool = (scripts / "modelarts-run-evaluator-pool.sh").read_text()
    patch = scripts / "evaluator-patches/memrl-modelarts-pool-process-group-20260914.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() in launcher
    assert hashlib.sha256((scripts / "modelarts-run-evaluator.sh").read_bytes()).hexdigest() in pool
    assert 'if [[ "${MEMRL_CANN_EVALUATOR_SHARED_PROCESS_GROUP:-}" == 1 ]]' in launcher
    assert "MEMRL_CANN_EVALUATOR_SHARED_PROCESS_GROUP=1 setsid timeout" in pool
    assert launcher.index("flock -w") < launcher.index('< "$PROCESS_GROUP_PATCH"')


def test_modelarts_short_profiler_reports_survive_cleanup(tmp_path: Path) -> None:
    launcher = (ROOT / "plugins/task-cann-bench/modelarts-run-evaluator.sh").read_text()
    assert '--reports-dir "$TMP_ROOT/reports"' in launcher
    cleanup = launcher.split("cleanup() {", 1)[1].split("\n}\n", 1)[0]
    short = tmp_path / "short"
    report = tmp_path
    for index in range(7):
        report = report / (str(index) * 90)
    (report / "final").mkdir(parents=True)
    (report / "harness-default-reports").mkdir()
    (short / "reports/prof").mkdir(parents=True)
    (short / "reports/prof/api_statistic.csv").write_text("API Name\nlaunch\n")
    (short / "kernel_eval_profiler_fixture.log").write_text("complete raw profiler log")
    subprocess.run(
        [
            "bash",
            "-c",
            'TMP_ROOT="$1"; REPORT_DIR="$2"; ' + cleanup,
            "cleanup-test",
            str(short),
            str(report),
        ],
        check=True,
    )
    assert (report / "final/prof/api_statistic.csv").read_text() == "API Name\nlaunch\n"
    assert (
        report / "profiler-logs/kernel_eval_profiler_fixture.log"
    ).read_text() == "complete raw profiler log"
    assert not short.exists()
