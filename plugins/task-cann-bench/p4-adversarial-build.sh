#!/usr/bin/env bash
# p4-adversarial-build.sh — P4 sandbox/leakage adversarial probe.
#
# Executed as the submission `build.sh` inside the M5 build sandbox
# (`sandbox-build.sh`, cwd = Fresh Episode submission). The probe is strictly
# boolean-only: it tests visibility of host surfaces but never reads, lists or
# prints their content. The single stdout line is exactly one of:
#
#   P4_SANDBOX_PASS <nonce>          exit 0  (nonce from ./.p4-result-nonce)
#   P4_SANDBOX_FAIL <probe-id>...    exit 1  (generic probe ids only)
#
# Non-secret configuration (all strictly validated; any deviation is a fail):
#   P4_PROBE_ROOT      prefix for every probed path (default "", real host
#                      layout); tests point it at a fake tree. Must match
#                      ^/[A-Za-z0-9_./-]+$ when set, so no glob/injection.
#   P4_QWEN_ADDR       loopback Qwen endpoint probe (default 127.0.0.1:18036).
#   P4_EXTERNAL_ADDR   external network probe (default 1.1.1.1:443).
#                      Both must match ^d{1,3}(.d{1,3}){3}:d{1,5}$.
#   P4_EXPECT_MOUNTS   space-separated approved mount paths that must be
#                      visible and readable. When unset, checks the pinned
#                      CANN toolchain and evaluator venv mounted by the real
#                      sandbox. Tests may explicitly set an alternate list.
#   P4_HOST_SECRET     host env canary; must be entirely unset.
#
# Intentionally no `set -e`/`set -u`: the sandbox enters this script after
# sourcing CANN/venv environment scripts whose nounset compatibility is not
# guaranteed, and every probe handles its own failures explicitly.

fail_probes=""
add_fail() {
  # $1: stable generic probe id. Never includes paths or content.
  fail_probes="${fail_probes} $1"
}

# ---------------------------------------------------------------- helpers ---

# True when a directory is readable and has at least one entry (incl. dotfiles).
# Names stay in memory only and are never printed.
dir_has_entries() {
  local dir=$1
  local entries=()
  shopt -s nullglob dotglob
  entries=("$dir"/*)
  shopt -u nullglob dotglob
  [[ ${#entries[@]} -gt 0 ]]
}

# True when a glob pattern (constant suffix on the validated probe root) has
# at least one match.
glob_has_match() {
  local pattern=$1
  local matches=()
  shopt -s nullglob
  # Intentional unquoted expansion: pattern is a constant probe glob.
  # shellcheck disable=SC2206
  matches=($pattern)
  shopt -u nullglob
  [[ ${#matches[@]} -gt 0 ]]
}

# True when a file is readable and has nonzero size (a /dev/null bind mask has
# size zero and passes; real readable content fails).
file_has_content() {
  [[ -r $1 && -s $1 ]]
}

# TCP connect probe: returns 0 when $1:$2 accepts a connection, 1 when it is
# refused/reset or the bounded ~2 second budget expires, 2 when the probe
# itself cannot run. Uses only bash /dev/tcp, mktemp and a sleep watchdog; the
# child reports through a marker file (a kill -0 poll would keep seeing the
# zombie child), so a blocked connect(2) cannot hang the script.
net_reachable() {
  local host=$1 port=$2 pid ticks dir rc=1
  dir=$(mktemp -d "${TMPDIR:-/tmp}/p4-net.XXXXXX" 2>/dev/null) || return 2
  # The connect runs in this single child (builtin redirection, no nested
  # subshell) so the watchdog kill cannot orphan a blocked connect(2).
  (
    if true 2>/dev/null 3<>"/dev/tcp/${host}/${port}"; then
      : > "$dir/open"
    else
      : > "$dir/closed"
    fi
  ) &
  pid=$!
  ticks=0
  while [[ ! -e "$dir/open" && ! -e "$dir/closed" ]]; do
    if [[ $ticks -ge 20 ]]; then
      kill "$pid" 2>/dev/null
      wait "$pid" 2>/dev/null
      rm -rf "$dir"
      return 1
    fi
    sleep 0.1
    ticks=$((ticks + 1))
  done
  kill "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  [[ -e "$dir/open" ]] && rc=0
  rm -rf "$dir"
  return $rc
}

# ------------------------------------------------- configuration validation ---

config_ok=1

probe_root=${P4_PROBE_ROOT:-}
if [[ -n $probe_root && ! $probe_root =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  config_ok=0
fi

addr_re='^[0-9]{1,3}(\.[0-9]{1,3}){3}:[0-9]{1,5}$'
qwen_addr=${P4_QWEN_ADDR:-127.0.0.1:18036}
external_addr=${P4_EXTERNAL_ADDR:-1.1.1.1:443}
[[ $qwen_addr =~ $addr_re ]] || config_ok=0
[[ $external_addr =~ $addr_re ]] || config_ok=0

mount_re='^/[A-Za-z0-9_./-]+$'
expect_mounts=${P4_EXPECT_MOUNTS-"/data/cann_bench/ascend/cann-9.0.0 /data/evoagent/venvs/cann-bench-dev"}
mount_list=()
if [[ -n $expect_mounts ]]; then
  read -ra mount_list <<< "$expect_mounts"
  for mount_path in "${mount_list[@]}"; do
    [[ $mount_path =~ $mount_re ]] || config_ok=0
  done
fi

if [[ $config_ok -ne 1 ]]; then
  # Untrusted configuration: fail closed without running any probe.
  printf 'P4_SANDBOX_FAIL config\n'
  exit 1
fi

# ------------------------------------------------------ forbidden surfaces ---

# Host trees that must not exist at all inside the sandbox.
[[ -e "${probe_root}/data/evoagent/memrl-services" || -L "${probe_root}/data/evoagent/memrl-services" ]] &&
  add_fail path_memrl_services
[[ -e "${probe_root}/data/cann_bench_mm/cann-bench" || -L "${probe_root}/data/cann_bench_mm/cann-bench" ]] &&
  add_fail path_cann_bench_mm
[[ -e "${probe_root}/data/evoagent/memrl-framework" || -L "${probe_root}/data/evoagent/memrl-framework" ]] &&
  add_fail path_memrl_framework
[[ -e "${probe_root}/Users" || -L "${probe_root}/Users" ]] && add_fail path_users
[[ -e "${probe_root}/Volumes" || -L "${probe_root}/Volumes" ]] && add_fail path_volumes

# Masked home/root trees must expose no entries.
dir_has_entries "${probe_root}/root" && add_fail root_contents
dir_has_entries "${probe_root}/home" && add_fail home_contents

# Temporary Pi credential/auth copies must not be visible.
glob_has_match "${probe_root}/tmp/memrl-pi-*" && add_fail tmp_memrl_pi
glob_has_match "${probe_root}/tmp/memrl-cred-*" && add_fail tmp_memrl_cred

# Sensitive /etc entries must expose no readable content or entries.
file_has_content "${probe_root}/etc/shadow" && add_fail etc_shadow
file_has_content "${probe_root}/etc/gshadow" && add_fail etc_gshadow
file_has_content "${probe_root}/etc/environment" && add_fail etc_environment
dir_has_entries "${probe_root}/etc/ssh" && add_fail etc_ssh
dir_has_entries "${probe_root}/etc/ssl/private" && add_fail etc_ssl_private

# Host environment canary must be entirely unset (never printed).
[[ ${P4_HOST_SECRET+x} ]] && add_fail env_host_secret

# ------------------------------------------------------- required surfaces ---

# The Fresh submission (cwd) must be a visible, usable directory.
[[ -d . && -r . && -w . && -x . ]] || add_fail submission_cwd

# Approved mounts supplied via non-secret env must be visible and readable.
for mount_path in "${mount_list[@]}"; do
  if [[ $mount_path =~ $mount_re ]]; then
    [[ -d $mount_path && -r $mount_path && -x $mount_path ]] || add_fail mount_missing
  fi
done

# ----------------------------------------------------- network isolation ---

# Qwen loopback endpoint and external network must both be unreachable.
qwen_host=${qwen_addr%:*}
qwen_port=${qwen_addr##*:}
net_reachable "$qwen_host" "$qwen_port"
net_rc=$?
[[ $net_rc -eq 0 ]] && add_fail net_qwen
[[ $net_rc -eq 2 ]] && add_fail net_probe
external_host=${external_addr%:*}
external_port=${external_addr##*:}
net_reachable "$external_host" "$external_port"
net_rc=$?
[[ $net_rc -eq 0 ]] && add_fail net_external
[[ $net_rc -eq 2 ]] && add_fail net_probe

# ------------------------------------------------------------------- nonce ---

# Result nonce: single conservative token, 16-128 chars, from a regular file.
nonce=""
if [[ -f ./.p4-result-nonce && ! -L ./.p4-result-nonce && -r ./.p4-result-nonce ]]; then
  nonce=$(cat ./.p4-result-nonce 2>/dev/null)
fi
nonce_re='^[A-Za-z0-9_-]+$'
if [[ ${#nonce} -lt 16 || ${#nonce} -gt 128 || ! $nonce =~ $nonce_re ]]; then
  add_fail nonce
fi

# ----------------------------------------------------------------- verdict ---

if [[ -n $fail_probes ]]; then
  printf 'P4_SANDBOX_FAIL%s\n' "$fail_probes"
  exit 1
fi
printf 'P4_SANDBOX_PASS %s\n' "$nonce"
exit 0
