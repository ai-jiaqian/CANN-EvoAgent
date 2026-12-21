#!/usr/bin/env bash
# Per-NPU shared/exclusive evaluator lock policy. Correctness invocations
# take the shared side of one per-device lock plus one of a bounded number of
# per-NPU slots. Performance takes the exclusive side of its own per-device
# lock only: it waits for same-NPU correctness to drain and blocks new
# same-NPU work, but never serializes against other NPUs.
set -euo pipefail

memrl_acquire_evaluator_locks() {
  if [[ $# -ne 5 ]]; then
    echo "usage: memrl_acquire_evaluator_locks MODE DEVICE_ID LOCK_ROOT TIMEOUT_SECONDS CORRECTNESS_SLOTS" >&2
    return 64
  fi
  local mode=$1
  local device_id=$2
  local lock_root=$3
  local timeout_seconds=$4
  local correctness_slots=$5
  [[ "$device_id" =~ ^[0-9]+$ && "$timeout_seconds" =~ ^[0-9]+$ ]] || return 64
  [[ "$correctness_slots" =~ ^[1-9][0-9]*$ && "$correctness_slots" -le 32 ]] || return 64
  case "$mode" in correctness|performance) ;; *) return 64 ;; esac

  mkdir -p "$lock_root"
  exec 9>"$lock_root/memrl-cann-evaluator-npu-${device_id}.lock"
  if [[ "$mode" == "correctness" ]]; then
    if ! flock -s -w "$timeout_seconds" 9; then
      echo "timed out waiting for the shared CANN evaluator lock on NPU ${device_id}" >&2
      return 75
    fi
    local deadline=$((SECONDS + timeout_seconds))
    local slot
    while :; do
      for ((slot = 0; slot < correctness_slots; slot++)); do
        exec 8>"$lock_root/memrl-cann-evaluator-npu-${device_id}-slot-${slot}.lock"
        if flock -x -n 8; then
          MEMRL_CORRECTNESS_SLOT=$slot
          export MEMRL_CORRECTNESS_SLOT
          return 0
        fi
        exec 8>&-
      done
      if ((SECONDS >= deadline)); then
        echo "timed out waiting for one of ${correctness_slots} CANN correctness slots on NPU ${device_id}" >&2
        return 75
      fi
      sleep 0.05
    done
  elif ! flock -x -w "$timeout_seconds" 9; then
    echo "timed out waiting for the exclusive CANN performance evaluator lock on NPU ${device_id}" >&2
    return 75
  fi
}
