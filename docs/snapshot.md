# Prepare a CANN Bench snapshot

Use a local checkout of [CANN Bench](https://gitcode.com/cann/cann-bench) that you
are authorized to use. The [Ascend example](ascend.md) uses the public v1.1.2
task commit. If you already have that commit locally, skip the clone.

```sh
git clone https://gitcode.com/cann/cann-bench.git "$EVO_ROOT/cann-bench"
python scripts/prepare_cann_snapshot.py \
  --checkout "$EVO_ROOT/cann-bench" \
  --commit 08d519c503843bce5fd4672ffa2259abeb22fb00 \
  --destination "$EVO_ROOT/snapshot"
```

Run this once from the project root with the Python dependencies installed and
`EVO_ROOT` set as in the Ascend guide. The destination must be new. The command
uses a local Git archive, so it leaves your checkout and any local edits intact.
It works offline after the clone.

The builder retains the committed source for the evaluator. It copies the
`examples/direct_launch_example` project into the agent's template and excludes
`csrc/ops/sqrt` and `tests/sqrt`. The generic Add implementation remains. Each
public task directory contains `desc.md`, `proto.yaml`, `cases.yaml` and a
`reference.py` copied from that task's PyTorch reference.

The command freezes the catalog and validates its manifest and three SHA-256
ledgers through `CANNBenchSuite.snapshot()`. It prints a JSON receipt and does
not launch a model, compile kernels or run NPU evaluation. The default build at
the commit above contains 53 tasks, 1,496 evaluator files, 212 public files and
23 template files. Its `snapshot_hash` should match the following value.

```text
18b307b5da534c3bec7a5f5c2336fee2ed3886b1f38c6f158b3e3076e78b2630
```

Set `EVO_SNAPSHOT_HASH` to the reviewed value before using the Ascend example.
To use your own scaffold, pass `--template /path/to/generic-project`. Its
contents are visible to the agent. Include `build.sh` and the supporting source
files, and exclude credentials, build outputs and solved benchmark tasks. Review
the new hash separately. The evaluator launchers support specific upstream
revisions, so a successful snapshot check alone does not qualify a new commit
for hardware evaluation.
