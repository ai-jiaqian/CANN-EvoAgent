#!/usr/bin/env bash
# Provision lightweight, device-local evaluator venvs without copying or
# modifying the shared CANN/torch base environment.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: prepare-modelarts-evaluator-lanes.sh BASE_PYTHON LANE_ROOT DEVICE_IDS [CORRECTNESS_SLOTS]" >&2
  exit 64
fi

BASE_PYTHON_DIR="$(realpath -e -- "$(dirname -- "$1")")"
BASE_PYTHON="$BASE_PYTHON_DIR/$(basename -- "$1")"
LANE_ROOT="$2"
DEVICE_IDS="$3"
CORRECTNESS_SLOTS="${4:-0}"
[[ "$CORRECTNESS_SLOTS" =~ ^[0-4]$ ]] || exit 64
[[ "$BASE_PYTHON" == /* ]] || exit 64
[[ "$LANE_ROOT" == /* ]] || exit 64
[[ -x "$BASE_PYTHON" ]] || exit 68
if [[ -e "$LANE_ROOT" ]]; then
  echo "lane root must be fresh and absent" >&2
  exit 65
fi
if [[ ! "$DEVICE_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  exit 64
fi

BASE_SITE="$($BASE_PYTHON -c 'import site; print(site.getsitepackages()[0])')"
[[ -d "$BASE_SITE" ]] || exit 68
if [[ -n "${MEMRL_CANN_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$MEMRL_CANN_EXTRA_LD_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${MEMRL_CANN_SET_ENV_SCRIPT:-}" ]]; then
  [[ -f "$MEMRL_CANN_SET_ENV_SCRIPT" ]] || exit 68
  set +u
  # shellcheck disable=SC1090
  source "$MEMRL_CANN_SET_ENV_SCRIPT" >/dev/null
  set -u
fi
mkdir -p "$LANE_ROOT"

IFS=',' read -r -a DEVICES <<<"$DEVICE_IDS"
declare -A SEEN=()
for DEVICE_ID in "${DEVICES[@]}"; do
  if [[ -n "${SEEN[$DEVICE_ID]:-}" ]]; then
    echo "device ids must be distinct" >&2
    exit 64
  fi
  SEEN[$DEVICE_ID]=1
  LANES=("$LANE_ROOT/device-$DEVICE_ID")
  for ((slot=0; slot<CORRECTNESS_SLOTS; slot++)); do
    LANES+=("$LANE_ROOT/device-$DEVICE_ID/slot-$slot")
  done
  for LANE in "${LANES[@]}"; do
  "$BASE_PYTHON" -m venv "$LANE"
  LANE_SITE="$($LANE/bin/python -c 'import site; print(site.getsitepackages()[0])')"
  for ENTRY in "$BASE_SITE"/*; do
    NAME="$(basename -- "$ENTRY")"
    case "$NAME" in
      cann_bench*|pip*|setuptools*|pkg_resources|_distutils_hack|*.pth) continue ;;
    esac
    [[ -e "$LANE_SITE/$NAME" || -L "$LANE_SITE/$NAME" ]] || \
      ln -s "$ENTRY" "$LANE_SITE/$NAME"
  done
  "$LANE/bin/python" -c '
import importlib.util, pathlib, site, sys, torch, torch_npu
lane = pathlib.Path(site.getsitepackages()[0]).resolve()
base = pathlib.Path(sys.argv[1]).resolve()
resolved = [pathlib.Path(item).resolve() for item in sys.path if item]
assert lane in resolved and base not in resolved
assert importlib.util.find_spec("cann_bench") is None
print(f"lane={lane.parent.parent} torch={torch.__version__} torch_npu={torch_npu.__version__}")
' "$BASE_SITE"
  done
done
