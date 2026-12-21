# CANN Bench build sandbox

`sandbox-build.sh` is the mandatory build command for formal CANN Episodes. It
runs Agent-authored `submission/build.sh` inside new mount, PID and network
namespaces, replaces host `/data`, `/root`, `/home` and `/tmp` with empty
filesystems, then bind-mounts back only:

- the writable Fresh Episode `submission/`;
- pinned CANN 9.0.0, read-only;
- the disposable CANN Bench Python environment, read-only.

Before entering Agent-authored code it drops every capability and sets
`no-new-privs`. The Task configuration pins the exact script SHA-256 and rejects
an unsandboxed build command unless the explicit test-only escape hatch is set.

The sandbox protects the **interactive Agent build channel**. Final CANN Bench
evaluation occurs only after the Pi Session has terminated. The evaluator must
access hidden Golden code and execute the built submission, so it remains a
trusted harness process; its post-evaluation workspace/report artifacts are
captured and leakage-checked before accepting the Episode.

Server acceptance must include both:

1. an adversarial probe proving host forbidden paths, temporary Pi auth and the
   network are unavailable from `build.sh`;
2. a real generic direct-launch template build producing the aarch64 wheel.

This launcher targets Linux; POSIX namespaces and `setpriv` are required.

`run-evaluator.sh` is the separately pinned trusted-harness launcher. Before
acquiring its final compatibility `flock` fence, it enters a durable SQLite
per-NPU FIFO queue (policy `cann_evaluator_per_npu_v4`): correctness retains
a configurable number of private slots per NPU (default 4), while performance
is exclusive per NPU and becomes a barrier that later same-NPU jobs cannot
overtake. Jobs on different NPUs never block each other. The launcher writes
`evaluator-queue.json` beside every report, so a queue timeout is
distinguishable from a malformed evaluator report. Queued jobs retain their
launcher PID, install cancellation before blocking, and are expired when that
launcher exits; legacy v2 ownerless rows require an explicit operational
cleanup rather than unsafe automatic guessing. Stable Engine evaluator
operation IDs may start a new, auditable attempt
generation only after their prior queue attempt is terminal (`released` or
`expired`). The queue archives that prior admission and atomically permits one
new owner; mode or device drift and concurrent duplicate owners remain
rejected. The configured evaluator
execution timeout starts only after FIFO admission, while the outer Harness
watchdog covers the bounded queue, compatibility-lock, execution and cleanup
phases. The upstream evaluator's distinct per-operator subprocess fence is
also pinned by `MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS` (formal default
1,200 seconds, clamped to the outer execution timeout). This replaces the
hidden 240-second upstream default, which cannot complete the official Cummin
golden over its frozen 20-case catalog. It copies the frozen
evaluator source to a disposable directory after the Agent Session has ended,
runs correctness there, and copies both explicit reports and any
legacy/default `source/reports` profiler output into the Episode report tree
before deleting the copy. This prevents root-run evaluator caches/reports
from mutating the frozen source and ensures auxiliary logs enter CAS
completeness.

Correctness now runs in a private mount/PID/network namespace. Each invocation
uses an OverlayFS view of the shared read-only evaluator venv, so the upstream
candidate install/uninstall changes only that invocation's disposable upper
layer. Host data, homes, credentials, network interfaces and non-selected NPU
device nodes are hidden. `ASCEND_VISIBLE_DEVICES` exposes the requested
physical NPU as logical device zero to the frozen evaluator.

Performance keeps the trusted host path (no `pivot_root`, PID or network
isolation) but runs in a private mount namespace with the same OverlayFS venv
pattern, so concurrent cross-NPU candidate install/uninstall and pip/CANN
caches stay race-free. The selected physical NPU is exposed as logical device
zero through both Ascend visibility variables. This also routes frozen
profiler children that omit the parent's explicit device argument.

The lock policy matches the remaining shared hardware boundary: one
reader/writer lock per physical NPU. Correctness takes the shared side plus
one bounded slot per NPU; performance takes the exclusive side of its own
NPU only, draining same-NPU correctness first. Performance jobs on distinct
NPUs profile in parallel. Lock timeout is an infrastructure failure, never
a negative task reward.
