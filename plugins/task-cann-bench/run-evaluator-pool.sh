#!/usr/bin/env bash
# Global-pool variant of the trusted evaluator launcher (policy
# cann_evaluator_global_pool_v1). The caller passes the eligible NPU pool
# instead of a fixed device; the shared queue assigns the physical NPU at
# admission time and the assignment is echoed in evaluator-queue.json.
# Correctness still runs in a private namespace with an OverlayFS candidate
# venv; performance retains the trusted host path and stays exclusive per
# NPU. The v4 launcher, queue helper and their digests are untouched.
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: run-evaluator-pool.sh SNAPSHOT_ROOT SUBMISSION REPORT_DIR TASK DEVICE_POOL [correctness|performance]" >&2
  exit 64
fi
SNAPSHOT_ROOT="$(realpath -e -- "$1")"
SUBMISSION="$(realpath -e -- "$2")"
REPORT_DIR="$(realpath -m -- "$3")"
TASK_SPEC="$4"
DEVICE_POOL="$5"
MODE="${6:-correctness}"
case "$SNAPSHOT_ROOT" in /data/evoagent/memrl-services/cann-bench-*) ;; *) exit 65 ;; esac
case "$SUBMISSION" in /data/evoagent/memrl-workspaces/*/submission) ;; *) exit 66 ;; esac
if [[ "$TASK_SPEC" =~ ^[a-z0-9_]+$ ]]; then
  # Historical sealed L1 configs pass the bare operator name.
  TASK_PATH="tasks/level1/$TASK_SPEC"
elif [[ "$TASK_SPEC" =~ ^tasks/level[1-4]/[a-z0-9_]+$ ]]; then
  TASK_PATH="$TASK_SPEC"
else
  exit 64
fi
[[ "$DEVICE_POOL" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 64
case "$MODE" in correctness|performance) ;; *) exit 67 ;; esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOCK_HELPER="$SCRIPT_DIR/evaluator-locks.sh"
LOCK_HELPER_SHA256="6cce82bbbb74af4e52a91edb36806c19b72a49d20036592b877ab299178661e0"
QUEUE_HELPER="$SCRIPT_DIR/evaluator-queue-pool.py"
QUEUE_HELPER_SHA256="2ac7c5c04b32acb0403877c14e904f4655563e4bc514dd4a59b797b0dd1bdb79"
CORRECTNESS_SLOTS_PER_NPU="${MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS:-4}"
[[ "$CORRECTNESS_SLOTS_PER_NPU" =~ ^[1-9][0-9]*$ && "$CORRECTNESS_SLOTS_PER_NPU" -le 32 ]] || exit 64
if [[ ! -f "$LOCK_HELPER" || -L "$LOCK_HELPER" ]]; then
  echo "trusted evaluator lock helper is unavailable" >&2
  exit 68
fi
if [[ "$(sha256sum "$LOCK_HELPER" | awk '{print $1}')" != "$LOCK_HELPER_SHA256" ]]; then
  echo "trusted evaluator lock helper hash mismatch" >&2
  exit 68
fi
if [[ ! -f "$QUEUE_HELPER" || -L "$QUEUE_HELPER" ]]; then
  echo "global-pool evaluator queue helper is unavailable" >&2
  exit 68
fi
if [[ "$(sha256sum "$QUEUE_HELPER" | awk '{print $1}')" != "$QUEUE_HELPER_SHA256" ]]; then
  echo "global-pool evaluator queue helper hash mismatch" >&2
  exit 68
fi

mkdir -p "$REPORT_DIR"
QUEUE_DB="${MEMRL_CANN_EVALUATOR_QUEUE_DB:-/data/evoagent/memrl-services/cann-evaluator-pool.sqlite}"
QUEUE_WAIT_SECONDS="${MEMRL_CANN_EVALUATOR_QUEUE_MAX_WAIT_SECONDS:-7200}"
EVALUATOR_EXECUTION_TIMEOUT_SECONDS="${MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS:-1800}"
[[ "$EVALUATOR_EXECUTION_TIMEOUT_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 64
awk -v value="$EVALUATOR_EXECUTION_TIMEOUT_SECONDS" 'BEGIN { exit !(value > 0) }' || exit 64
OPERATOR_TIMEOUT_SECONDS="${MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS:-1200}"
[[ "$OPERATOR_TIMEOUT_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 64
awk -v value="$OPERATOR_TIMEOUT_SECONDS" 'BEGIN { exit !(value > 0) }' || exit 64
LOCK_WAIT_SECONDS="${MEMRL_CANN_EVALUATOR_LOCK_WAIT_SECONDS:-1200}"
[[ "$LOCK_WAIT_SECONDS" =~ ^[0-9]+$ ]] || exit 64
[[ "$LOCK_WAIT_SECONDS" -ge 1 ]] || exit 64
QUEUE_REQUEST_ID="${MEMRL_CANN_EVALUATOR_REQUEST_ID:-evaluator-${PPID}-${RANDOM}}"
QUEUE_LEASE_TOKEN=""
QUEUE_HEARTBEAT_PID=""
TMP_ROOT=""
queue_cleanup() {
  if [[ -n "$QUEUE_HEARTBEAT_PID" ]]; then
    kill "$QUEUE_HEARTBEAT_PID" >/dev/null 2>&1 || true
    wait "$QUEUE_HEARTBEAT_PID" >/dev/null 2>&1 || true
    QUEUE_HEARTBEAT_PID=""
  fi
  local cleanup_record=""
  if [[ -n "$QUEUE_LEASE_TOKEN" ]]; then
    cleanup_record=$(python3 "$QUEUE_HELPER" release \
      --queue-db "$QUEUE_DB" \
      --request-id "$QUEUE_REQUEST_ID" \
      --owner-pid "$$" \
      --lease-token "$QUEUE_LEASE_TOKEN" 2>/dev/null) || true
    QUEUE_LEASE_TOKEN=""
  else
    cleanup_record=$(python3 "$QUEUE_HELPER" cancel \
      --queue-db "$QUEUE_DB" \
      --request-id "$QUEUE_REQUEST_ID" \
      --owner-pid "$$" 2>/dev/null) || true
  fi
  if [[ -n "$cleanup_record" ]]; then
    printf '%s\n' "$cleanup_record" >"$REPORT_DIR/evaluator-queue.json"
  fi
  if [[ -n "$TMP_ROOT" ]]; then
    rm -rf -- "$TMP_ROOT"
    TMP_ROOT=""
  fi
}
trap queue_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
set +e
QUEUE_RECORD=$(python3 "$QUEUE_HELPER" acquire \
  --queue-db "$QUEUE_DB" \
  --mode "$MODE" \
  --eligible-device-ids "$DEVICE_POOL" \
  --correctness-slots "$CORRECTNESS_SLOTS_PER_NPU" \
  --max-wait-seconds "$QUEUE_WAIT_SECONDS" \
  --request-id "$QUEUE_REQUEST_ID" \
  --owner-pid "$$")
QUEUE_STATUS=$?
set -e
printf '%s\n' "$QUEUE_RECORD" >"$REPORT_DIR/evaluator-queue.json"
if [[ "$QUEUE_STATUS" -ne 0 ]]; then
  echo "CANN global-pool evaluator queue admission failed" >&2
  exit "$QUEUE_STATUS"
fi
DEVICE_ID=$(python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["assigned_device_id"])' <<<"$QUEUE_RECORD")
[[ "$DEVICE_ID" =~ ^[0-9]+$ ]] || exit 64
python3 - "$DEVICE_POOL" "$DEVICE_ID" <<'CHECK_POOL' || exit 64
import sys

pool = {int(item) for item in sys.argv[1].split(",") if item != ""}
if int(sys.argv[2]) not in pool:
    raise SystemExit(1)
CHECK_POOL
QUEUE_LEASE_TOKEN=$(python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["lease_token"])' <<<"$QUEUE_RECORD")
queue_heartbeat() {
  while :; do
    sleep 10
    python3 "$QUEUE_HELPER" heartbeat \
      --queue-db "$QUEUE_DB" \
      --request-id "$QUEUE_REQUEST_ID" \
      --owner-pid "$$" \
      --lease-token "$QUEUE_LEASE_TOKEN" >/dev/null 2>&1 || exit 0
  done
}
queue_heartbeat &
QUEUE_HEARTBEAT_PID=$!
# shellcheck source=evaluator-locks.sh
source "$LOCK_HELPER"
memrl_acquire_evaluator_locks \
  "$MODE" "$DEVICE_ID" /run/lock "$LOCK_WAIT_SECONDS" "$CORRECTNESS_SLOTS_PER_NPU"
if [[ "$MODE" == "correctness" ]]; then
  echo "[INFO] acquired correctness slot ${MEMRL_CORRECTNESS_SLOT}/${CORRECTNESS_SLOTS_PER_NPU} on pool-assigned physical NPU ${DEVICE_ID}"
else
  echo "[INFO] performance is exclusive on pool-assigned physical NPU ${DEVICE_ID}"
fi

mkdir -p "$REPORT_DIR/final" "$REPORT_DIR/harness-default-reports"
TMP_ROOT=$(mktemp -d /data/evoagent/memrl-evaluator-XXXXXX)
cp -a "$SNAPSHOT_ROOT/source" "$TMP_ROOT/source"
chmod -R u+w "$TMP_ROOT/source"
# MEMRL evaluator patch (F115/F116, 2026-08-14): propagate --no-perf into
# per-operator child processes so correctness skips the profiler, and
# fast-fail an operator after consecutive NPU device errors instead of
# grinding until the outer timeout. Applied to the disposable copy only; the
# frozen snapshot tree stays pristine. Pin follows the lock/queue helpers.
EVALUATOR_PATCH="$SCRIPT_DIR/evaluator-patches/memrl-f115-f116-20260814.patch"
EVALUATOR_PATCH_SHA256="4415a8733732ede8be7f7580cbb55c29a44be13e316ee23afc74417a81aa2336"
if [[ ! -f "$EVALUATOR_PATCH" || -L "$EVALUATOR_PATCH" ]]; then
  echo "trusted evaluator patch is unavailable" >&2
  exit 68
fi
if [[ "$(sha256sum "$EVALUATOR_PATCH" | awk '{print $1}')" != "$EVALUATOR_PATCH_SHA256" ]]; then
  echo "trusted evaluator patch hash mismatch" >&2
  exit 68
fi
patch -p1 -d "$TMP_ROOT/source" < "$EVALUATOR_PATCH" >/dev/null
cp -a "$SUBMISSION" "$TMP_ROOT/submission"

CANN_ROOT=/data/cann_bench/ascend/cann-9.0.0
VENV_ROOT=/data/evoagent/venvs/cann-bench-dev
[[ -d "$CANN_ROOT" && -d "$VENV_ROOT" ]]

run_correctness_sandbox() {
  mkdir -p "$TMP_ROOT/venv-upper" "$TMP_ROOT/venv-work"
  timeout --signal=TERM --kill-after=30s "$EVALUATOR_EXECUTION_TIMEOUT_SECONDS" \
    env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LANG=C.UTF-8 unshare --user --map-root-user --mount --pid --fork --net \
    bash -s -- "$TMP_ROOT" "$REPORT_DIR" "$CANN_ROOT" "$VENV_ROOT" "$TASK_PATH" "$DEVICE_ID" "$OPERATOR_TIMEOUT_SECONDS" <<'SANDBOX'
set -euo pipefail
TMP_ROOT=$1
REPORT_DIR=$2
CANN_ROOT=$3
VENV_ROOT=$4
TASK_PATH=$5
PHYSICAL_DEVICE_ID=$6
OPERATOR_TIMEOUT_SECONDS=$7
mount --make-rprivate /

# Build a minimal root, then discard the old root completely. CANN needs a full
# capability set, but those capabilities are scoped to this user namespace and
# cannot be used to recover host paths after pivot_root.
ROOTFS="$TMP_ROOT/rootfs"
VENV_LOWER="$TMP_ROOT/venv-lower"
mkdir -p "$ROOTFS" "$VENV_LOWER"
mount --rbind "$VENV_ROOT" "$VENV_LOWER"
mount --make-rslave "$VENV_LOWER"
mount -o remount,bind,ro "$VENV_LOWER"
mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs "$ROOTFS"

for system_path in /usr /bin /sbin /lib /lib64; do
  if [[ -e "$system_path" ]]; then
    mkdir -p "$ROOTFS$system_path"
    mount --rbind "$system_path" "$ROOTFS$system_path"
    mount -o remount,bind,ro "$ROOTFS$system_path"
  fi
done
mkdir -p \
  "$ROOTFS/etc" "$ROOTFS/proc" "$ROOTFS/sys" "$ROOTFS/dev" \
  "$ROOTFS/run" "$ROOTFS/tmp" "$ROOTFS/root" "$ROOTFS/home" \
  "$ROOTFS/var" "$ROOTFS/data"
safe_etc=(
  /etc/ld.so.cache /etc/ld.so.conf /etc/ld.so.conf.d
  /etc/nsswitch.conf /etc/passwd /etc/group /etc/localtime
  /etc/Ascend /etc/ascend_driver.conf /etc/ascend_filelist.info
  /etc/ascend_install.info /etc/hccn.conf /etc/hccn_weak_dict.conf
  /etc/hdcBasic.cfg
)
for safe_path in "${safe_etc[@]}"; do
  if [[ -e "$safe_path" ]]; then
    mkdir -p "$ROOTFS$(dirname "$safe_path")"
    if [[ -d "$safe_path" ]]; then
      mkdir -p "$ROOTFS$safe_path"
    else
      touch "$ROOTFS$safe_path"
    fi
    mount --rbind "$safe_path" "$ROOTFS$safe_path"
    mount -o remount,bind,ro "$ROOTFS$safe_path"
  fi
done
mount --rbind /sys "$ROOTFS/sys"
mount -o remount,bind,ro "$ROOTFS/sys"

# Construct a minimal /dev containing common streams and only the selected NPU.
mount -t tmpfs -o mode=0755,nosuid tmpfs "$ROOTFS/dev"
for common_device in null zero random urandom davinci_manager devmm_svm hisi_hdc; do
  touch "$ROOTFS/dev/$common_device"
  mount --bind "/dev/$common_device" "$ROOTFS/dev/$common_device"
done
touch "$ROOTFS/dev/davinci0" "$ROOTFS/dev/davinci${PHYSICAL_DEVICE_ID}"
mount --bind "/dev/davinci${PHYSICAL_DEVICE_ID}" "$ROOTFS/dev/davinci0"
mount --bind "/dev/davinci${PHYSICAL_DEVICE_ID}" \
  "$ROOTFS/dev/davinci${PHYSICAL_DEVICE_ID}"
mkdir -p "$ROOTFS/dev/shm"
mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs "$ROOTFS/dev/shm"
ln -s /proc/self/fd "$ROOTFS/dev/fd"
ln -s /proc/self/fd/0 "$ROOTFS/dev/stdin"
ln -s /proc/self/fd/1 "$ROOTFS/dev/stdout"
ln -s /proc/self/fd/2 "$ROOTFS/dev/stderr"

# Bind only the approved data trees at their original absolute paths.
for private_path in "$TMP_ROOT/source" "$TMP_ROOT/submission" "$REPORT_DIR"; do
  mkdir -p "$ROOTFS$private_path"
  mount --rbind "$private_path" "$ROOTFS$private_path"
  mount --make-rslave "$ROOTFS$private_path"
done
mkdir -p "$ROOTFS$CANN_ROOT" "$ROOTFS$VENV_ROOT"
mount --rbind "$CANN_ROOT" "$ROOTFS$CANN_ROOT"
mount -o remount,bind,ro "$ROOTFS$CANN_ROOT"
mount -t overlay overlay \
  -o "lowerdir=$VENV_LOWER,upperdir=$TMP_ROOT/venv-upper,workdir=$TMP_ROOT/venv-work" \
  "$ROOTFS$VENV_ROOT"
mount -t proc proc "$ROOTFS/proc"
mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs "$ROOTFS/tmp"
mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs "$ROOTFS/var"

mkdir -p "$ROOTFS/.oldroot"
cd "$ROOTFS"
pivot_root . .oldroot
cd /
umount -l /.oldroot
rmdir /.oldroot

export ASCEND_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"
export HOME=/tmp/empty-home
export TMPDIR=/tmp
export XDG_CACHE_HOME=/tmp/cache
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CACHE_HOME"

set +u
source "$CANN_ROOT/set_env.sh" >/dev/null
source "$VENV_ROOT/bin/activate"
set -u

# Remove any stale candidate inherited from the read-only lower venv by writing
# whiteouts only to this invocation's OverlayFS upper layer.
echo "[INFO] resetting CANN candidate in private correctness venv"
python -m pip uninstall cann-bench -y >/dev/null
cd "$TMP_ROOT/source"
export PYTHONPATH=src
exec setpriv --no-new-privs \
  python -m kernel_eval.cli eval \
    --bench-name cann \
    --reports-dir "$REPORT_DIR/final" \
    --source-dir "$TMP_ROOT/submission" \
    --task-dir "$TASK_PATH" \
    --device npu \
    --device-id 0 \
    --op-timeout-sec "$OPERATOR_TIMEOUT_SECONDS" \
    --no-perf -v
SANDBOX
}

run_performance_trusted() {
  # Performance is exclusive per NPU, so several NPUs may profile in
  # parallel. The upstream evaluator installs/uninstalls the candidate into
  # the active venv; to keep that mutation race-free across concurrent
  # invocations, performance runs in a private mount namespace with the same
  # OverlayFS venv pattern as correctness — writes land in this invocation's
  # disposable upper layer. Unlike correctness there is no pivot_root, PID or
  # network isolation: host paths and all NPU device nodes stay visible so
  # the trusted host profiling path is preserved. Visibility variables still
  # expose only the queue-selected physical NPU as logical device zero. This
  # is required because the frozen evaluator's profiling child does not
  # inherit the parent's --device-id argument and otherwise defaults to
  # physical NPU0.
  mkdir -p "$TMP_ROOT/venv-upper" "$TMP_ROOT/venv-work" "$TMP_ROOT/venv-lower"
  timeout --signal=TERM --kill-after=30s "$EVALUATOR_EXECUTION_TIMEOUT_SECONDS" \
    unshare --user --map-root-user --mount --fork \
    bash -s -- "$TMP_ROOT" "$REPORT_DIR" "$CANN_ROOT" "$VENV_ROOT" "$TASK_PATH" "$DEVICE_ID" "$OPERATOR_TIMEOUT_SECONDS" <<'PERFSANDBOX'
set -euo pipefail
TMP_ROOT=$1
REPORT_DIR=$2
CANN_ROOT=$3
VENV_ROOT=$4
TASK_PATH=$5
PHYSICAL_DEVICE_ID=$6
OPERATOR_TIMEOUT_SECONDS=$7
mount --make-rprivate /

VENV_LOWER="$TMP_ROOT/venv-lower"
mount --rbind "$VENV_ROOT" "$VENV_LOWER"
mount --make-rslave "$VENV_LOWER"
mount -o remount,bind,ro "$VENV_LOWER"
mount -t overlay overlay \
  -o "lowerdir=$VENV_LOWER,upperdir=$TMP_ROOT/venv-upper,workdir=$TMP_ROOT/venv-work" \
  "$VENV_ROOT"

# Per-invocation pip/CANN caches avoid races between concurrent profilers.
export ASCEND_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_DEVICE_ID"
export HOME="$TMP_ROOT/perf-home"
export XDG_CACHE_HOME="$TMP_ROOT/perf-cache"
export TMPDIR="$TMP_ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CACHE_HOME"

set +u
source "$CANN_ROOT/set_env.sh" >/dev/null
source "$VENV_ROOT/bin/activate"
set -u

echo "[INFO] resetting CANN candidate in private performance venv"
echo "[INFO] mapping performance logical NPU 0 to physical NPU ${PHYSICAL_DEVICE_ID}"
python -m pip uninstall cann-bench -y >/dev/null
cd "$TMP_ROOT/source"
PYTHONPATH=src exec python -m kernel_eval.cli eval \
  --bench-name cann \
  --reports-dir "$REPORT_DIR/final" \
  --source-dir "$TMP_ROOT/submission" \
  --task-dir "$TASK_PATH" \
  --device npu \
  --device-id 0 \
  --op-timeout-sec "$OPERATOR_TIMEOUT_SECONDS" \
  -v
PERFSANDBOX
}

set +e
if [[ "$MODE" == "correctness" ]]; then
  run_correctness_sandbox
else
  run_performance_trusted
fi
status=$?
set -e

# Frozen evaluator subprocesses may ignore the explicit reports directory.
if [[ -d "$TMP_ROOT/source/reports" ]]; then
  cp -a "$TMP_ROOT/source/reports/." "$REPORT_DIR/harness-default-reports/"
fi
# Bash waits for asynchronous jobs before running an EXIT trap.  The evaluator
# queue heartbeat is intentionally infinite, so relying on the trap alone
# deadlocks after a complete report: the shell waits for the heartbeat, while
# the heartbeat is stopped only by the not-yet-entered trap.  Finalize it
# explicitly on the normal path; retain the trap only as an early-error
# backstop.  Clear the trap after the idempotent cleanup so the evaluator's
# original status remains the sole command result.
queue_cleanup
trap - EXIT
exit "$status"
