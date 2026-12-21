#!/usr/bin/env bash
# TEST-ONLY ModelArts build launcher. The notebook container cannot create the
# namespace sandbox required by formal 910B2 evidence.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: modelarts-sandbox-build.sh SUBMISSION" >&2
  exit 64
fi
: "${MEMRL_CANN_WORKSPACE_PARENT:?missing host-profile workspace parent}"
: "${MEMRL_CANN_SET_ENV_SCRIPT:?missing host-profile CANN environment script}"
: "${MEMRL_CANN_EVALUATOR_PYTHON:?missing host-profile evaluator Python}"
: "${MEMRL_CANN_TMP_ROOT:?missing host-profile temporary root}"

SUBMISSION="$(realpath -e -- "$1")"
WORKSPACE_PARENT="$(realpath -e -- "$MEMRL_CANN_WORKSPACE_PARENT")"
case "$SUBMISSION" in "$WORKSPACE_PARENT"/*/submission) ;; *) exit 65 ;; esac
[[ ! -L "$SUBMISSION" && -d "$SUBMISSION" ]] || exit 66
[[ -f "$MEMRL_CANN_SET_ENV_SCRIPT" && -x "$MEMRL_CANN_EVALUATOR_PYTHON" ]] || exit 68
mkdir -p "$MEMRL_CANN_TMP_ROOT"
BUILD_HOME="$(mktemp -d "$MEMRL_CANN_TMP_ROOT/memrl-build-XXXXXX")"
cleanup() { rm -rf -- "$BUILD_HOME"; }
trap cleanup EXIT

export HOME="$BUILD_HOME"
export TMPDIR="$BUILD_HOME"
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${MEMRL_CANN_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$MEMRL_CANN_EXTRA_LD_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
set +u
# shellcheck disable=SC1090
source "$MEMRL_CANN_SET_ENV_SCRIPT" >/dev/null
set -u
export PATH="$(dirname -- "$MEMRL_CANN_EVALUATOR_PYTHON"):$PATH"
cd "$SUBMISSION"
exec bash ./build.sh
