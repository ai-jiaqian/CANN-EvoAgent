#!/usr/bin/env bash
# TEST-ONLY ModelArts evaluator launcher. It lacks the formal namespace
# boundary, but retains the frozen evaluator's subprocess-per-operator mode
# and applies the same pinned F115/F116 patch as the formal 910B2 launcher.
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: modelarts-run-evaluator.sh SNAPSHOT_ROOT SUBMISSION REPORT_DIR TASK DEVICE_ID [correctness|performance]" >&2
  exit 64
fi
: "${MEMRL_CANN_WORKSPACE_PARENT:?missing host-profile workspace parent}"
: "${MEMRL_CANN_SET_ENV_SCRIPT:?missing host-profile CANN environment script}"
: "${MEMRL_CANN_EVALUATOR_PYTHON:?missing host-profile evaluator Python}"
: "${MEMRL_CANN_TMP_ROOT:?missing host-profile temporary root}"

SNAPSHOT_ROOT="$(realpath -e -- "$1")"
SUBMISSION="$(realpath -e -- "$2")"
REPORT_DIR="$(realpath -m -- "$3")"
TASK_SPEC="$4"
DEVICE_ID="$5"
MODE="${6:-correctness}"
WORKSPACE_PARENT="$(realpath -e -- "$MEMRL_CANN_WORKSPACE_PARENT")"
case "$SUBMISSION" in "$WORKSPACE_PARENT"/*/submission) ;; *) exit 65 ;; esac
if [[ "$TASK_SPEC" =~ ^[a-z0-9_]+$ ]]; then
  TASK_PATH="tasks/level1/$TASK_SPEC"
elif [[ "$TASK_SPEC" =~ ^tasks/level[1-4]/[a-z0-9_]+$ ]]; then
  TASK_PATH="$TASK_SPEC"
else
  exit 64
fi
[[ "$DEVICE_ID" =~ ^[0-9]+$ ]] || exit 64
case "$MODE" in correctness|performance) ;; *) exit 67 ;; esac
[[ -f "$MEMRL_CANN_SET_ENV_SCRIPT" && -x "$MEMRL_CANN_EVALUATOR_PYTHON" ]] || exit 68

EVALUATOR_PYTHON="$MEMRL_CANN_EVALUATOR_PYTHON"
if [[ -n "${MEMRL_CANN_EVALUATOR_LANE_ROOT:-}" ]]; then
  LANE_ROOT="$(realpath -e -- "$MEMRL_CANN_EVALUATOR_LANE_ROOT")"
  LANE_DIR="$LANE_ROOT/device-$DEVICE_ID"
  EVALUATOR_PYTHON="$LANE_DIR/bin/python"
  [[ -x "$EVALUATOR_PYTHON" ]] || {
    echo "ModelArts evaluator lane is unavailable for device $DEVICE_ID" >&2
    exit 68
  }
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SNAPSHOT_COMMIT="$(tr -d '\r\n' < "$SNAPSHOT_ROOT/FROZEN_COMMIT")"
LEGACY_SNAPSHOT_COMMIT="04a1e8acbe89528ea1476a537080131202c8d9c3"
OFFICIAL_TASKS_V112_COMMIT="08d519c503843bce5fd4672ffa2259abeb22fb00"
case "$SNAPSHOT_COMMIT" in
  "$LEGACY_SNAPSHOT_COMMIT")
    EVALUATOR_PATCH="$SCRIPT_DIR/evaluator-patches/memrl-f115-f116-20260814.patch"
    EVALUATOR_PATCH_SHA256="4415a8733732ede8be7f7580cbb55c29a44be13e316ee23afc74417a81aa2336"
    ;;
  "$OFFICIAL_TASKS_V112_COMMIT")
    EVALUATOR_PATCH="$SCRIPT_DIR/evaluator-patches/memrl-official-tasks-v112-20260920.patch"
    EVALUATOR_PATCH_SHA256="d2d613674d3656253bfad4bf9995934c44557290a63a94f94c99ab5837df3a3b"
    ;;
  *)
    echo "unsupported frozen CANNBench source commit: $SNAPSHOT_COMMIT" >&2
    exit 68
    ;;
esac
if [[ ! -f "$EVALUATOR_PATCH" || -L "$EVALUATOR_PATCH" ]]; then
  echo "trusted evaluator patch is unavailable" >&2
  exit 68
fi
if [[ "$(sha256sum "$EVALUATOR_PATCH" | awk '{print $1}')" != "$EVALUATOR_PATCH_SHA256" ]]; then
  echo "trusted evaluator patch hash mismatch" >&2
  exit 68
fi

# Keep the frozen source untouched; apply the import-order repair to its copy.
CANDIDATE_IMPORT_PATCH="$SCRIPT_DIR/evaluator-patches/memrl-defer-candidate-import-20260913.patch"
CANDIDATE_IMPORT_PATCH_SHA256="5d869b21bb531bc2f6b95f2f6f47b7e7bb3cb228b53e4d18f8302a55a61f45cd"
if [[ ! -f "$CANDIDATE_IMPORT_PATCH" || -L "$CANDIDATE_IMPORT_PATCH" ]] || \
   [[ "$(sha256sum "$CANDIDATE_IMPORT_PATCH" | awk '{print $1}')" != "$CANDIDATE_IMPORT_PATCH_SHA256" ]]; then
  echo "trusted candidate import patch unavailable or hash mismatch" >&2
  exit 68
fi

OPERATOR_TIMEOUT_SECONDS="${MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS:-1200}"
[[ "$OPERATOR_TIMEOUT_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 64
mkdir -p "$REPORT_DIR/final" "$REPORT_DIR/harness-default-reports" "$MEMRL_CANN_TMP_ROOT"
LOCK_WAIT_SECONDS="${MEMRL_CANN_EVALUATOR_LOCK_WAIT_SECONDS:-7200}"
[[ "$LOCK_WAIT_SECONDS" =~ ^[1-9][0-9]*$ ]] || exit 64
if [[ -n "${LANE_DIR:-}" ]]; then
  LOCK_FILE="${MEMRL_CANN_EVALUATOR_LOCK_FILE:-$LANE_DIR/.memrl-evaluator.lock}"
else
  LOCK_FILE="${MEMRL_CANN_EVALUATOR_LOCK_FILE:-$MEMRL_CANN_TMP_ROOT/modelarts-evaluator-venv.lock}"
fi
if [[ "${MEMRL_CANN_EVALUATOR_SHARED_PROCESS_GROUP:-}" == 1 ]]; then
  : "${LANE_ROOT:?pool requires device lanes}"
  LOCK_HELPER="$SCRIPT_DIR/evaluator-locks.sh"
  [[ -f "$LOCK_HELPER" && ! -L "$LOCK_HELPER" ]] || exit 68
  [[ "$(sha256sum "$LOCK_HELPER" | awk '{print $1}')" == "6cce82bbbb74af4e52a91edb36806c19b72a49d20036592b877ab299178661e0" ]] || exit 68
  source "$LOCK_HELPER"
  memrl_acquire_evaluator_locks "$MODE" "$DEVICE_ID" "$LANE_ROOT/.pool-locks" \
    "$LOCK_WAIT_SECONDS" "${MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS:-4}"
  if [[ "$MODE" == correctness ]]; then
    LANE_DIR="$LANE_ROOT/device-$DEVICE_ID/slot-$MEMRL_CORRECTNESS_SLOT"
    EVALUATOR_PYTHON="$LANE_DIR/bin/python"
    [[ -x "$EVALUATOR_PYTHON" ]] || exit 68
  fi
  export PATH="$(dirname "$EVALUATOR_PYTHON"):$PATH"
  python3 - "$REPORT_DIR/evaluator-lane.json" "$DEVICE_ID" "$MODE" \
    "${MEMRL_CORRECTNESS_SLOT:-}" "$EVALUATOR_PYTHON" <<'PY_LANE'
import json,sys,time
from pathlib import Path
path,device,mode,slot,python=sys.argv[1:]
Path(path).write_text(json.dumps({"device_id":int(device),"mode":mode,
    "correctness_slot":int(slot) if mode=="correctness" else None,
    "python":python,"lane_acquired_at":time.time()}))
PY_LANE
else
  exec 9>"$LOCK_FILE"
  if ! flock -w "$LOCK_WAIT_SECONDS" 9; then
    echo "ModelArts evaluator venv lock timed out" >&2
    exit 75
  fi
fi
LANE_RESET_HELPER="$SCRIPT_DIR/evaluator-lane-reset.py"
LANE_RESET_HELPER_SHA256="5dae9211a604191a96dda130c6fc2463e7e5291e69ce97ae20da89c43770da03"
if [[ ! -f "$LANE_RESET_HELPER" || -L "$LANE_RESET_HELPER" ]] || \
   [[ "$(sha256sum "$LANE_RESET_HELPER" | awk '{print $1}')" != "$LANE_RESET_HELPER_SHA256" ]]; then
  echo "trusted evaluator lane reset helper unavailable or hash mismatch" >&2
  exit 68
fi
RESET_LANE_DIR="${LANE_DIR:-}"
if [[ -z "$RESET_LANE_DIR" ]]; then
  RESET_LANE_DIR="$(cd -- "$(dirname -- "$EVALUATOR_PYTHON")/.." && pwd -P)"
fi
"$EVALUATOR_PYTHON" "$LANE_RESET_HELPER" \
  --lane-dir "$RESET_LANE_DIR" --report "$REPORT_DIR/evaluator-lane-reset.json"
TMP_ROOT="$(mktemp -d "$MEMRL_CANN_TMP_ROOT/memrl-eval-XXXXXX")"
# Torch-NPU's timeline parser fails on deeply nested Episode report paths.
# Generate profiler data under the short invocation-local tree, then archive it.
cleanup() {
  if [[ -d "$TMP_ROOT/reports" ]]; then
    cp -a "$TMP_ROOT/reports/." "$REPORT_DIR/final/"
  fi
  if [[ -d "$TMP_ROOT/source/reports" ]]; then
    cp -a "$TMP_ROOT/source/reports/." "$REPORT_DIR/harness-default-reports/"
  fi
  for profiler_log in "$TMP_ROOT"/kernel_eval_profiler_*.log; do
    if [[ -f "$profiler_log" ]]; then
      mkdir -p "$REPORT_DIR/profiler-logs"
      cp -a "$profiler_log" "$REPORT_DIR/profiler-logs/"
    fi
  done
  rm -rf -- "$TMP_ROOT"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cp -a "$SNAPSHOT_ROOT/source" "$TMP_ROOT/source"
chmod -R u+w "$TMP_ROOT/source"
patch -p1 -d "$TMP_ROOT/source" < "$EVALUATOR_PATCH" >/dev/null
patch -p1 -d "$TMP_ROOT/source" < "$CANDIDATE_IMPORT_PATCH" >/dev/null
# Pool mode owns one process group including profiler forks. Fixed lanes retain
# the upstream per-operator session boundary.
if [[ "${MEMRL_CANN_EVALUATOR_SHARED_PROCESS_GROUP:-}" == 1 ]]; then
  if [[ "$SNAPSHOT_COMMIT" == "$LEGACY_SNAPSHOT_COMMIT" ]]; then
    PROCESS_GROUP_PATCH="$SCRIPT_DIR/evaluator-patches/memrl-modelarts-pool-process-group-20260914.patch"
    [[ -f "$PROCESS_GROUP_PATCH" && ! -L "$PROCESS_GROUP_PATCH" ]] || exit 68
    [[ "$(sha256sum "$PROCESS_GROUP_PATCH" | awk '{print $1}')" == "7c4b25500efd1b03736a80f38ec0e1e886d3bf6d82c68b73d2af615fc3ebc32c" ]] || exit 68
    patch -p1 -d "$TMP_ROOT/source" < "$PROCESS_GROUP_PATCH" >/dev/null
  fi
fi
cp -a "$SUBMISSION" "$TMP_ROOT/submission"
export ASCEND_VISIBLE_DEVICES="$DEVICE_ID"
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE_ID"
export HOME="$TMP_ROOT/home"
export XDG_CACHE_HOME="$TMP_ROOT/cache"
export TMPDIR="$TMP_ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CACHE_HOME"
if [[ -n "${MEMRL_CANN_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$MEMRL_CANN_EXTRA_LD_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
set +u
# shellcheck disable=SC1090
source "$MEMRL_CANN_SET_ENV_SCRIPT" >/dev/null
set -u

if [[ "$MODE" == "performance" && "$SNAPSHOT_COMMIT" == "$OFFICIAL_TASKS_V112_COMMIT" ]]; then
  CANN_BENCH_UTILS_ENSURE="$TMP_ROOT/source/scripts/ensure_cann_bench_utils.sh"
  CANN_BENCH_UTILS_ENSURE_SHA256="fc94af08619276f81fe795ffb29178f3915a51d701d8eb36b6dc21c47c636213"
  if [[ ! -f "$CANN_BENCH_UTILS_ENSURE" || -L "$CANN_BENCH_UTILS_ENSURE" ]] || \
     [[ "$(sha256sum "$CANN_BENCH_UTILS_ENSURE" | awk '{print $1}')" != "$CANN_BENCH_UTILS_ENSURE_SHA256" ]]; then
    echo "trusted cann_bench_utils installer unavailable or hash mismatch" >&2
    exit 68
  fi
  export PROJECT_ROOT="$TMP_ROOT/source"
  export PYTHON="$EVALUATOR_PYTHON"
  # shellcheck disable=SC1090
  source "$CANN_BENCH_UTILS_ENSURE"
  ensure_cann_bench_utils
  PYTHONPATH="$TMP_ROOT/source/src" "$EVALUATOR_PYTHON" - \
    "$REPORT_DIR/evaluator-cann-bench-utils.json" "$RESET_LANE_DIR" <<'PY_CANN_BENCH_UTILS'
import hashlib
import json
import sys
import sysconfig
from pathlib import Path

import cann_bench_utils
from cann_bench_utils import cann_bench_cache_clean, cann_bench_warmup

report_path = Path(sys.argv[1])
lane_dir = Path(sys.argv[2]).resolve()
purelib = Path(sysconfig.get_paths()["purelib"]).resolve()
module_path = Path(cann_bench_utils.__file__).resolve()
try:
    purelib.relative_to(lane_dir)
except ValueError as exc:
    raise RuntimeError(
        "cann_bench_utils purelib escapes the acquired evaluator lane"
    ) from exc
if not module_path.is_relative_to(purelib):
    raise RuntimeError("cann_bench_utils did not load from the acquired evaluator lane")
files = []
for path in sorted(module_path.parent.glob("*")):
    if path.is_file():
        files.append(
            {
                "name": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
report_path.write_text(
    json.dumps(
        {
            "module_path": str(module_path),
            "purelib": str(purelib),
            "warmup_callable": callable(cann_bench_warmup),
            "cache_clean_callable": callable(cann_bench_cache_clean),
            "files": files,
        },
        sort_keys=True,
    ),
    encoding="utf-8",
)
PY_CANN_BENCH_UTILS
fi

NO_PERF=()
[[ "$MODE" == "correctness" ]] && NO_PERF=(--no-perf)
cd "$TMP_ROOT/source"
set +e
PYTHONPATH=src "$EVALUATOR_PYTHON" -m kernel_eval.cli eval \
  --bench-name cann \
  --reports-dir "$TMP_ROOT/reports" \
  --source-dir "$TMP_ROOT/submission" \
  --task-dir "$TASK_PATH" \
  --device npu \
  --device-id 0 \
  --op-timeout-sec "$OPERATOR_TIMEOUT_SECONDS" \
  "${NO_PERF[@]}" -v
status=$?
set -e
exit "$status"
