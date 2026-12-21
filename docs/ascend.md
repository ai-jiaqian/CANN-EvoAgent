# DeepSeek and MemRL on Ascend 910B3

[run_cann.sh](../examples/run_cann.sh) uses the A2 Flash Skill with the
**test-only** 910B3 host profile. The default plan runs one operator twice,
so the second episode can retrieve the first episode's experience. The pilot
starts with empty memory. For a CPU example without external resources, use
`python examples/run_memrl_offline.py`.

## Prepare an isolated host

Use a dedicated Linux aarch64 environment with an authorized Ascend device
pool, CANN 9.0.0, compatible drivers, a working Ascend C build toolchain,
`npu-smi`, the Torch NPU profiler, Bash 4.4+, GNU coreutils, `flock`, `patch`, ripgrep (`rg`),
Python 3.10+ and Node.js 22.19+ with npm. Install the benchmark's Python
dependencies, including matching `torch` and `torch_npu`, in a dedicated
evaluator virtual environment.

**The B3 launcher executes generated build scripts without a namespace
sandbox.** Separate the host from unrelated workloads and sensitive storage.
Use scoped, disposable service credentials. On shared hardware coordinate the
same queue, locks and evaluator environments with all users of those devices.
The launcher allows four simultaneous correctness slots per card and exclusive
performance evaluation. Exclude cards serving models or other workloads.

From a checkout under the trusted root, activate your project virtual
environment and run the following once. Replace the sample root and device
list with your assigned values.

```bash
export EVO_ROOT=/opt/evoagent
export EVO_DEVICES=0
python -m pip install -e .
(cd plugins/runtime-pi-sdk/ts-worker && npm ci && npm run build)
mkdir -p "$EVO_ROOT"/{workspaces,tmp,memrl-services}
cp configs/cann-host-profiles.v1.json "$EVO_ROOT/hosts.json"
```

Follow [service bindings and credential permissions](resources.md). The wrapper
uses `deepseek_v41_flash_gpu_v1`, hosted `openai_text_embedding_3_large_v1`
and `$EVO_ROOT/credentials`. In `hosts.json`, edit `modelarts_910b3_test_v1`.
Use absolute paths. Set the trusted root to `$EVO_ROOT`, with `workspaces`,
`snapshot`, `knowledge/content`, `tmp` and `lanes` below it for the corresponding
host fields. Set the actual CANN environment script, evaluator Python and Node
executable. Prepare the lanes once per pool using the same paths as the host
profile. The lane directory must be new. Reuse existing shared lanes when
already provisioned.

```bash
MEMRL_CANN_SET_ENV_SCRIPT=/path/to/cann/set_env.sh \
  bash plugins/task-cann-bench/prepare-modelarts-evaluator-lanes.sh \
  /path/to/evaluator/bin/python "$EVO_ROOT/lanes" "$EVO_DEVICES" 4
```

## Freeze the benchmark

Follow [snapshot preparation](snapshot.md) to obtain the upstream CANNBench
checkout. The builder extracts the template from that checkout. The wrapper
pins the official v1.1.2 task commit. Prepare the complete catalog even when
scheduling one operator. The original catalog had 53 operators and 1,060
public cases.

```bash
python scripts/prepare_cann_snapshot.py \
  --checkout /path/to/cann-bench \
  --commit 08d519c503843bce5fd4672ffa2259abeb22fb00 \
  --destination "$EVO_ROOT/snapshot"
# Check the output's snapshot_hash against this value for the default template.
export EVO_SNAPSHOT_HASH=18b307b5da534c3bec7a5f5c2336fee2ed3886b1f38c6f158b3e3076e78b2630
```

Use the hash of your reviewed snapshot if you supply a different template.
The agent sees public task files with a Torch reference. The evaluator applies
its pinned patches to a temporary source copy.

## Prepare the Skill and static knowledge

Supply clean Git checkouts of [cannbot-skills](https://gitcode.com/cann/cannbot-skills)
and [asc-devkit](https://gitcode.com/cann/asc-devkit) at the exact commits in
[the Flash A2 profile](../configs/cannbot-pi-flash-a2-v2.json).
The materializer checks the HTTPS Git remote and commit for both.
Use [cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge) at
`da6d4e6c21336cc2428b88c9b96e0e344d9b5939`. The corpus builder copies selected
API documentation, guides and runbooks and excludes the operator library.
Keep the generated resource directories read-only for the experiment.

```bash
python plugins/runtime-pi-sdk/scripts/materialize_cannbot_resources.py \
  --profile configs/cannbot-pi-flash-a2-v2.json \
  --cannbot-checkout /path/to/cannbot-skills --asc-devkit-checkout /path/to/asc-devkit \
  --destination "$EVO_ROOT/flash"
python plugins/task-cann-bench/build_cann_okf_corpus.py \
  --source /path/to/cannbot-knowledge --source-commit da6d4e6c21336cc2428b88c9b96e0e344d9b5939 \
  --output "$EVO_ROOT/knowledge"
```

## Inspect the plan, then run

```bash
bash examples/run_cann.sh --help
bash examples/run_cann.sh
```

The default dry run checks local resources and credential file metadata.
It creates fresh evidence and workspace directories under `$EVO_ROOT` and
writes `plan.json` and `provenance.json` in the evidence directory. It makes
no inference requests and runs no NPU evaluations. Inspect the plan before
using `--run`, which calls both services and executes generated code.

```bash
# One operator, two epochs, one active episode
bash examples/run_cann.sh --run

# Full catalog, six epochs, up to 16 active episodes. Inspect this plan first.
EVO_INSTANCES=all EVO_EPOCHS=6 EVO_BATCH=16 bash examples/run_cann.sh
EVO_INSTANCES=all EVO_EPOCHS=6 EVO_BATCH=16 bash examples/run_cann.sh --run
```

Use `EVO_INSTANCES=l1__exp,l1__sigmoid` for a subset in catalog order.
The full example schedules 318 episodes on the historical catalog. Each has
an eight-hour agent-time budget, unlimited correctness attempts, up to four
agent performance evaluations and an independent final evaluation with a
runtime audit. Token and request costs can be substantial.

The September 23 experiment started logical epoch 2 from an epoch 1 memory
and Q checkpoint and stopped after logical epoch 5. This example applies the
later four-measurement policy from the start and uses the public embedding
configuration. It cannot reproduce those exact scores. For checkpoint import,
see the three memory seed arguments in `--help`. Check `summary.json`,
`acceptance.json` and individual verifier reports separately. The pilot
performs local evaluation only and never submits to the leaderboard.
