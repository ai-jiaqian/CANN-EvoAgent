#!/usr/bin/env bash
# Run an Agent-authored CANN submission build in an isolated mount/network/PID
# namespace. The process can see only its writable submission, the pinned CANN
# toolchain, the disposable evaluator venv, and the ordinary OS runtime under
# /usr,/lib. In particular, host /data, /root, /home and /tmp are hidden.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: sandbox-build.sh SUBMISSION" >&2
  exit 64
fi

SUBMISSION="$(realpath -e -- "$1")"
case "$SUBMISSION" in
  /data/evoagent/memrl-workspaces/*/submission) ;;
  *)
    echo "submission is outside the approved workspace root" >&2
    exit 65
    ;;
esac
if [[ -L "$SUBMISSION" || ! -d "$SUBMISSION" ]]; then
  echo "submission must be a real directory" >&2
  exit 66
fi

CANN_ROOT=/data/cann_bench/ascend/cann-9.0.0
VENV_ROOT=/data/evoagent/venvs/cann-bench-dev
[[ -d "$CANN_ROOT" && -d "$VENV_ROOT" ]]

exec env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  LANG=C.UTF-8 unshare --mount --pid --fork --mount-proc --net \
  bash -s -- "$SUBMISSION" "$CANN_ROOT" "$VENV_ROOT" <<'SANDBOX'
set -euo pipefail
SUBMISSION=$1
CANN_ROOT=$2
VENV_ROOT=$3
mount --make-rprivate /

# Preserve references to the three approved trees before replacing host /data.
ALIAS="/run/memrl-cann-build-$$"
mkdir -p "$ALIAS/submission" "$ALIAS/cann" "$ALIAS/venv"
mount --rbind "$SUBMISSION" "$ALIAS/submission"
mount --make-rslave "$ALIAS/submission"
mount --rbind "$CANN_ROOT" "$ALIAS/cann"
mount --make-rslave "$ALIAS/cann"
mount --rbind "$VENV_ROOT" "$ALIAS/venv"
mount --make-rslave "$ALIAS/venv"

# Hide host data, credentials, user homes and temporary Pi auth copies.
mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs /data
mount -t tmpfs -o mode=0700,nosuid,nodev,noexec tmpfs /root
mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs /home
mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs /tmp
for secret_file in /etc/shadow /etc/gshadow /etc/environment; do
  if [[ -e "$secret_file" ]]; then
    mount --bind /dev/null "$secret_file"
  fi
done
for secret_dir in /etc/ssh /etc/ssl/private; do
  if [[ -d "$secret_dir" ]]; then
    mount -t tmpfs -o mode=000,nosuid,nodev,noexec tmpfs "$secret_dir"
  fi
done
for optional in /Users /Volumes; do
  if [[ -d "$optional" ]]; then
    mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs "$optional"
  fi
done

mkdir -p "$(dirname "$SUBMISSION")" "$SUBMISSION" "$CANN_ROOT" "$VENV_ROOT"
mount --rbind "$ALIAS/submission" "$SUBMISSION"
mount --rbind "$ALIAS/cann" "$CANN_ROOT"
mount --rbind "$ALIAS/venv" "$VENV_ROOT"
# Toolchain and venv are immutable inputs; only submission stays writable.
mount -o remount,bind,ro "$CANN_ROOT"
mount -o remount,bind,ro "$VENV_ROOT"

export HOME=/tmp/empty-home
mkdir -p "$HOME"
export PYTHONDONTWRITEBYTECODE=1
set +u
source "$CANN_ROOT/set_env.sh" >/dev/null
source "$VENV_ROOT/bin/activate"
set -u
cd "$SUBMISSION"

# Drop every capability before entering Agent-authored build.sh. no-new-privs
# prevents reacquisition; the isolated network namespace has no host interface.
exec setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all \
  --clear-groups bash ./build.sh
SANDBOX
