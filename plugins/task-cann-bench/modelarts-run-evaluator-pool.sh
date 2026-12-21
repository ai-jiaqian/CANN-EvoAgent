#!/usr/bin/env bash
# ModelArts pool admission; the existing device-lane launcher owns evaluation.
set -euo pipefail
[[ $# -ge 5 && $# -le 6 ]] || exit 64
SNAPSHOT_ROOT="$(realpath -e -- "$1")"
SUBMISSION="$(realpath -e -- "$2")"
REPORT_DIR="$(realpath -m -- "$3")"
TASK_SPEC="$4"
DEVICE_POOL="$5"
MODE="${6:-correctness}"
[[ "$DEVICE_POOL" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 64
case "$MODE" in correctness|performance) ;; *) exit 67 ;; esac
: "${MEMRL_CANN_EVALUATOR_LANE_ROOT:?pool requires independent device lanes}"
: "${MEMRL_CANN_EVALUATOR_QUEUE_DB:?pool requires an explicit shared queue database}"
: "${MEMRL_CANN_WORKSPACE_PARENT:?missing workspace parent}"
case "$SUBMISSION" in "$(realpath -e "$MEMRL_CANN_WORKSPACE_PARENT")"/*/submission) ;; *) exit 65 ;; esac
CORRECTNESS_SLOTS="${MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS:-4}"
[[ "$CORRECTNESS_SLOTS" =~ ^[1-4]$ ]] || exit 64
export MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS="$CORRECTNESS_SLOTS"
IFS=, read -r -a DEVICES <<<"$DEVICE_POOL"
for device in "${DEVICES[@]}"; do
  [[ -x "$MEMRL_CANN_EVALUATOR_LANE_ROOT/device-$device/bin/python" ]] || exit 68
  for ((slot=0; slot<CORRECTNESS_SLOTS; slot++)); do
    [[ -x "$MEMRL_CANN_EVALUATOR_LANE_ROOT/device-$device/slot-$slot/bin/python" ]] || exit 68
  done
done
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
QUEUE_HELPER="$SCRIPT_DIR/evaluator-queue-pool.py"
QUEUE_HELPER_SHA256="2ac7c5c04b32acb0403877c14e904f4655563e4bc514dd4a59b797b0dd1bdb79"
LANE_LAUNCHER="$SCRIPT_DIR/modelarts-run-evaluator.sh"
LANE_LAUNCHER_SHA256="53d07ac5faaafcfd23e6388bcad8e79fc64a8c66157f027aac3d6b42e4d11ef8"
for pair in "$QUEUE_HELPER:$QUEUE_HELPER_SHA256" "$LANE_LAUNCHER:$LANE_LAUNCHER_SHA256"; do
  file="${pair%:*}"
  [[ -f "$file" && ! -L "$file" ]] || exit 68
  [[ "$(sha256sum "$file" | awk '{print $1}')" == "${pair##*:}" ]] || exit 68
done
QUEUE_DB="$MEMRL_CANN_EVALUATOR_QUEUE_DB"
QUEUE_WAIT_SECONDS="${MEMRL_CANN_EVALUATOR_QUEUE_MAX_WAIT_SECONDS:-7200}"
EXECUTION_SECONDS="${MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS:-1800}"
[[ "$EXECUTION_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 64
awk -v value="$EXECUTION_SECONDS" 'BEGIN { exit !(value > 0) }' || exit 64
QUEUE_REQUEST_ID="${MEMRL_CANN_EVALUATOR_REQUEST_ID:-evaluator-${PPID}-${RANDOM}}"
LEASE_TOKEN=""
HEARTBEAT_PID=""
EVALUATOR_PID=""
ACQUIRE_PID=""
mkdir -p "$REPORT_DIR"
ACQUIRE_FILE="$(mktemp "$REPORT_DIR/.queue-acquire-XXXXXX")"
cleanup() {
  if [[ -n "$ACQUIRE_PID" ]]; then
    kill "$ACQUIRE_PID" 2>/dev/null || true
    wait "$ACQUIRE_PID" 2>/dev/null || true
  fi
  # Admission may have completed just before cancellation reached the wrapper.
  if [[ -z "$LEASE_TOKEN" && -s "$ACQUIRE_FILE" ]]; then
    LEASE_TOKEN=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("lease_token", ""))' <"$ACQUIRE_FILE") || true
  fi
  # The owned timeout process bounds TERM cleanup, including a stubborn child.
  # Keep the lease until the execution process group has stopped.
  if [[ -n "$EVALUATOR_PID" ]]; then
    kill -TERM -- "-$EVALUATOR_PID" 2>/dev/null || true
    wait "$EVALUATOR_PID" 2>/dev/null || true
    kill -KILL -- "-$EVALUATOR_PID" 2>/dev/null || true
    EVALUATOR_PID=""
  fi
  if [[ -n "$HEARTBEAT_PID" ]]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
    wait "$HEARTBEAT_PID" 2>/dev/null || true
  fi
  local record=""
  if [[ -n "$LEASE_TOKEN" ]]; then
    record=$(python3 "$QUEUE_HELPER" release --queue-db "$QUEUE_DB" \
      --request-id "$QUEUE_REQUEST_ID" --owner-pid "$$" --lease-token "$LEASE_TOKEN") || true
  else
    record=$(python3 "$QUEUE_HELPER" cancel --queue-db "$QUEUE_DB" \
      --request-id "$QUEUE_REQUEST_ID" --owner-pid "$$") || true
  fi
  [[ -z "$record" ]] || printf '%s\n' "$record" >"$REPORT_DIR/evaluator-queue.json"
  rm -f "$ACQUIRE_FILE"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 "$QUEUE_HELPER" acquire --queue-db "$QUEUE_DB" --mode "$MODE" \
  --eligible-device-ids "$DEVICE_POOL" --correctness-slots "$CORRECTNESS_SLOTS" \
  --max-wait-seconds "$QUEUE_WAIT_SECONDS" --request-id "$QUEUE_REQUEST_ID" --owner-pid "$$" >"$ACQUIRE_FILE" &
ACQUIRE_PID=$!
set +e
wait "$ACQUIRE_PID"
status=$?
set -e
ACQUIRE_PID=""
RECORD="$(cat "$ACQUIRE_FILE")"
printf '%s\n' "$RECORD" >"$REPORT_DIR/evaluator-queue.json"
if [[ "$status" != 0 ]]; then
  echo "CANN global-pool evaluator queue admission failed" >&2
  exit "$status"
fi
DEVICE_ID=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["assigned_device_id"])' <<<"$RECORD")
LEASE_TOKEN=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["lease_token"])' <<<"$RECORD")
heartbeat() {
  local sleeper=""
  trap '[[ -z "$sleeper" ]] || kill "$sleeper" 2>/dev/null || true' EXIT
  trap 'exit 0' TERM INT
  while kill -0 "$$" 2>/dev/null; do
    sleep 10 &
    sleeper=$!
    wait "$sleeper" || return
    sleeper=""
    kill -0 "$$" 2>/dev/null || return
    python3 "$QUEUE_HELPER" heartbeat --queue-db "$QUEUE_DB" \
      --request-id "$QUEUE_REQUEST_ID" --owner-pid "$$" --lease-token "$LEASE_TOKEN" >/dev/null || return
  done
}
heartbeat >/dev/null 2>&1 &
HEARTBEAT_PID=$!
# Separate owned group: cancellation must not signal the experiment or other jobs.
MEMRL_CANN_EVALUATOR_SHARED_PROCESS_GROUP=1 setsid timeout --signal=TERM --kill-after=30s "$EXECUTION_SECONDS" \
  "$LANE_LAUNCHER" "$SNAPSHOT_ROOT" "$SUBMISSION" "$REPORT_DIR" "$TASK_SPEC" "$DEVICE_ID" "$MODE" &
EVALUATOR_PID=$!
set +e
wait "$EVALUATOR_PID"
status=$?
set -e
exit "$status"
