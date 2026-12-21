from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "plugins/task-cann-bench"


def _load_lane_reset_module():
    path = SCRIPTS / "evaluator-lane-reset.py"
    spec = importlib.util.spec_from_file_location("evaluator_lane_reset", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lane_reset_removes_only_previous_candidate(tmp_path: Path) -> None:
    module = _load_lane_reset_module()
    lane = tmp_path / "device-2"
    purelib = lane / "lib/python3.10/site-packages"
    (purelib / "cann_bench").mkdir(parents=True)
    (purelib / "cann_bench/_C.abi3.so").write_bytes(b"old")
    (purelib / "cann_bench-1.0.0.dist-info").mkdir()
    (purelib / "cann_bench-1.0.0.dist-info/RECORD").write_text("old")
    (purelib / "cann_bench.libs").mkdir()
    (purelib / "torch").mkdir()
    (purelib / "torch/keep").write_text("keep")

    result = module.reset_candidate_install(lane_dir=lane, purelib=purelib)

    assert result["removed"] == [
        "cann_bench",
        "cann_bench-1.0.0.dist-info",
        "cann_bench.libs",
    ]
    assert not (purelib / "cann_bench").exists()
    assert not (purelib / "cann_bench-1.0.0.dist-info").exists()
    assert not (purelib / "cann_bench.libs").exists()
    assert (purelib / "torch/keep").read_text() == "keep"


def test_lane_reset_rejects_site_packages_outside_lane(tmp_path: Path) -> None:
    module = _load_lane_reset_module()
    lane = tmp_path / "device-2"
    lane.mkdir()
    purelib = tmp_path / "other/site-packages"
    purelib.mkdir(parents=True)

    with pytest.raises(ValueError, match="escapes lane"):
        module.reset_candidate_install(lane_dir=lane, purelib=purelib)


def test_modelarts_launcher_resets_candidate_after_lane_lock() -> None:
    source = (SCRIPTS / "modelarts-run-evaluator.sh").read_text()
    assert source.index("memrl_acquire_evaluator_locks") < source.index(
        '"$EVALUATOR_PYTHON" "$LANE_RESET_HELPER"'
    )
    assert source.index('"$EVALUATOR_PYTHON" "$LANE_RESET_HELPER"') < source.index(
        'PYTHONPATH=src "$EVALUATOR_PYTHON" -m kernel_eval.cli eval'
    )


def test_modelarts_performance_launcher_ensures_v112_profiler_extension() -> None:
    source = (SCRIPTS / "modelarts-run-evaluator.sh").read_text()
    lock = source.index("memrl_acquire_evaluator_locks")
    ensure = source.index("ensure_cann_bench_utils\n")
    evaluate = source.index('PYTHONPATH=src "$EVALUATOR_PYTHON" -m kernel_eval.cli eval')

    assert lock < ensure < evaluate
    assert '[[ "$MODE" == "performance"' in source
    assert '"$REPORT_DIR/evaluator-cann-bench-utils.json"' in source
    assert "cann_bench_utils did not load from the acquired evaluator lane" in source
