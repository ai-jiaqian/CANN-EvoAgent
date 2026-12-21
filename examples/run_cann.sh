#!/usr/bin/env bash
# DeepSeek + MemRL on an isolated Ascend 910B3 test host. See docs/ascend.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
pilot=plugins/task-cann-bench/run_qwen_cann_abc_pilot.py
case "${1:---dry-run}" in
    --dry-run) mode=(--dry-run) ;;
    --run) mode=() ;;
    --help) exec python "$pilot" --help ;;
    *) echo "Usage: bash examples/run_cann.sh [--dry-run|--run|--help]" >&2; exit 64 ;;
esac
if (( $# > 1 )); then echo "See docs/ascend.md for environment options." >&2; exit 64; fi

: "${EVO_ROOT:?Set EVO_ROOT to the trusted operational root in hosts.json}"
: "${EVO_DEVICES:?Set EVO_DEVICES to authorized NPU IDs, comma separated}"
: "${EVO_SNAPSHOT_HASH:?Set EVO_SNAPSHOT_HASH to the reviewed Task snapshot hash}"
id="cann-$(date -u +%Y%m%dT%H%M%SZ)-$$"
instances=(--instances "${EVO_INSTANCES:-l1__exp}")
if [[ ${EVO_INSTANCES:-} == all ]]; then instances=(); fi

exec python "$pilot" "${mode[@]}" \
    --experiment-id "$id" \
    --cann-host-profile-registry "$EVO_ROOT/hosts.json" \
    --cann-host-profile-id modelarts_910b3_test_v1 \
    --credential-source-dir "$EVO_ROOT/credentials" \
    --worker plugins/runtime-pi-sdk/ts-worker/dist/worker.js \
    --evidence-dir "$EVO_ROOT/evidence/$id" --workspace-root "$EVO_ROOT/workspaces/$id" \
    --deployment-id deepseek_v41_flash_gpu_v1 \
    --embedding-deployment-id openai_text_embedding_3_large_v1 \
    --snapshot-root "$EVO_ROOT/snapshot" \
    --expected-cann-bench-commit 08d519c503843bce5fd4672ffa2259abeb22fb00 \
    --expected-snapshot-hash "$EVO_SNAPSHOT_HASH" \
    --static-knowledge-profile "$EVO_ROOT/knowledge/profile.json" \
    --pi-resource-bundle "$EVO_ROOT/flash" \
    --device-pool "$EVO_DEVICES" --evaluator-assignment-policy global_pool_v1 \
    --arms C --memory-profile-family group-aware-v2 --reward-mapper terminal_reward_v1 \
    "${instances[@]}" --epochs "${EVO_EPOCHS:-2}" --replicates 1 \
    --episode-batch-size "${EVO_BATCH:-1}" --episode-scheduling rolling --checkpoint-policy epoch \
    --seed 20260910 --max-tokens 131072 --thinking on \
    --compaction auto --compaction-reserve-tokens 81920 --compaction-keep-recent-tokens 20000 \
    --max-compactions-per-episode unlimited --budget-profile cann_leaderboard_agenttime_8h_v1 \
    --max-correctness-calls unlimited --max-correctness-no-improvement 8 \
    --max-performance-calls 4 --max-performance-no-improvement 4 \
    --red-line-enforcement fail_closed_v2 --terminal-runtime-red-line-audit
