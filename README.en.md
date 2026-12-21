# CANN-EvoAgent

[简体中文](README.md) · [Ascend setup](docs/ascend.md) · [Selected operator sources](https://github.com/ai-jiaqian/cannbench-operator-solutions)

CANN-EvoAgent uses [MemRL](https://github.com/ai-jiaqian/MemRL) to help a coding agent reuse experience across Ascend C operator tasks. It learns which memories to retrieve while keeping the language model fixed. The repository contains the experiment engine, CANNBench plugin, Pi worker and evaluator launchers.

## Run the memory loop on CPU

Use Python 3.11. Once the Python dependencies are installed, this example runs offline without a model key, Node.js or Ascend hardware.

```bash
git clone https://github.com/ai-jiaqian/CANN-EvoAgent.git
cd CANN-EvoAgent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/run_memrl_offline.py
```

With uv, run `uv run --locked --python 3.11 python examples/run_memrl_offline.py` from the repository root to install the locked dependencies and run the same example.

The example uses six operator descriptors and two epochs. Model replies, embeddings and verdicts are deterministic fixtures. The actual engine forms memories, selects and renders them, updates their utilities, and stores events in a temporary SQLite database. No kernels are executed.

The first task creates a memory labeled `exp@0`. The second task retrieves it. A positive result raises its value from 0.5 to 0.55. In the second epoch the fixture returns wrong answers so you can see negative feedback on injected memories. The [regression test](tests/test_memrl_offline.py) reads the rendered context and checks the updates.

For a persistent synthetic A/B/C experiment, run `python examples/run_synthetic_abc.py --root runs/abc` twice. Completed episodes are reused on the second invocation.

## How it works

1. Each episode starts in a fresh workspace with public task files and a generic template. Read-only documentation and skills are separate from episodic memory.
2. The [retriever](python/memrl/memory/recall.py) embeds the operator name, signature and formula. It retrieves up to five groups with positive cosine similarity and expands their active members. The [selector](python/memrl/memory/selection.py) ranks individual memories by `0.5 × z(group similarity) + 0.5 × z(Q)` and injects up to three. Several can come from the same operator.
3. On hardware the [agent](plugins/runtime-pi-sdk) builds code and uses per-case feedback to repair failures. After correctness passes, the first timing becomes the baseline. Each edit requires another correctness check. The highest-scoring valid measured candidate goes to the independent evaluator.
4. The [memory former](python/memrl/memory/formers.py) separates measured facts, failure cases and code changes from the model's hypotheses. Committed memories become available to later admissions in a rolling run.
5. The [learner](python/memrl/memory/learner.py) starts each memory at Q = 0.5. It applies `Q ← 0.9Q + 0.1r` to every prior memory actually injected into the episode. Success earns +1, an effective failure or rule violation earns −1, and infrastructure errors give no credit. New memories receive no self-credit.

This configuration uses binary feedback for retrieval and measured scores for candidate selection. Shared credit cannot isolate the contribution of any single memory.

## Run on Ascend

Follow the [host guide](docs/ascend.md), [snapshot instructions](docs/snapshot.md) and [service configuration](docs/resources.md). Supply an isolated Linux Ascend environment, compatible CANN and Torch NPU installations, model and embedding endpoints, and the pinned upstream resources. The B3 test profile executes generated build scripts without a namespace sandbox.

```bash
bash examples/run_cann.sh --help
# After setup, verify the plan for one operator over two epochs
bash examples/run_cann.sh
# Start model calls and hardware evaluation, which may incur costs
bash examples/run_cann.sh --run
```

The wrapper selects group-aware Arm C with up to four agent performance probes per episode plus independent evaluation. It starts with an empty bank. Historical checkpoints, server credentials, private runs and externally supplied task data are excluded. The wrapper does not submit to a leaderboard.

## Test the checkout

Use Node.js 22.19+ for the worker. Install ripgrep for the workspace search tests with `sudo apt-get install ripgrep` on Ubuntu or `brew install ripgrep` on macOS. Linux runs additional queue and process-isolation tests.

```bash
python -m pip install -e '.[dev]'
npm --prefix plugins/runtime-pi-sdk/ts-worker ci
PI_OFFLINE=1 npm --prefix plugins/runtime-pi-sdk/ts-worker test
npm --prefix plugins/runtime-pi-sdk/scripts/fake-openai-server test
python -m pytest -ra
```

The project code is licensed under [Apache-2.0](LICENSE). External models, benchmark resources, toolchains and dependencies retain their own terms.
