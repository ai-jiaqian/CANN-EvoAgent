# Model, embedding and host configuration

The CANN pilot resolves IDs from [experiment-resources.v1.json](../configs/experiment-resources.v1.json)
and [cann-host-profiles.v1.json](../configs/cann-host-profiles.v1.json).
These are example service bindings. The repository does not provision the model servers,
credentials, CANN installation or benchmark snapshot.

## Select the services

Use these options with `plugins/task-cann-bench/run_qwen_cann_abc_pilot.py` to select the
local DeepSeek example, value-based memory retrieval and an eight-hour per-episode budget.
The pilot also requires the experiment, host, worker and output arguments.

```text
--deployment-id deepseek_v41_flash_gpu_v1
--embedding-deployment-id openai_text_embedding_3_large_v1
--budget-profile cann_leaderboard_agenttime_8h_v1
--arms C
--memory-profile-family group-aware-v2
```

| ID | Example service | Credential filename |
| --- | --- | --- |
| `deepseek_v41_flash_gpu_v1` | Local OpenAI-compatible DeepSeek-V4.1-Flash at `http://127.0.0.1:8000/v1` | `deepseek-v41flash-vllm.key` |
| `deepseek_v4_flash_v1` | Hosted DeepSeek `deepseek-v4-flash` | `deepseek-api.key` |
| `qwen36_tp8_legacy_v1` | Local Qwen, the pilot's default when the model option is omitted | `qwen-vllm.key` |
| `openai_text_embedding_3_large_v1` | Hosted `text-embedding-3-large`, 3,072 dimensions | `openai-embedding.key` |

A local chat model still uses the hosted embedding service in this example. To keep both
services local, add an embedding entry with a loopback base URL ending in `/v1`, the
served model ID and the actual dimension. Pass its ID with `--embedding-deployment-id`.
The client appends `embeddings_path` to the base URL and normalizes the vectors.

For a different service, copy the closest entry under a new lowercase ID ending in `_v1`.
Set the endpoint, model ID, token limits, parser and credential filename before starting
the pilot. Registry digests are part of the experiment record. Keep the same registry
when resuming a run.

- Local chat servers must provide `/health` and return exactly one model from
  `/v1/models`. Its ID and `max_model_len` must match the entry. The local DeepSeek
  example assumes a 512,000-token context and accepts `chat_template_kwargs`.
- Hosted chat entries use HTTPS, `external_authenticated_models` and a null
  `health_path`. The configured model listing must include the selected ID.
- The default budget is `full_l1_calibration_v1`. A null limit leaves that dimension
  uncapped. The eight-hour example leaves token, turn and tool-call limits uncapped.

## Credentials

Pass the directory containing the selected chat and embedding credential files with
`--credential-source-dir`. Store it outside the checkout. The pilot expects a root-owned
directory with mode `0700` or stricter and root-owned regular files with mode `0600`.
Symlinks are rejected. Each file contains the corresponding token. Keep secrets out of
the registry and command line.

## Host layout

| `--cann-host-profile-id` | Trusted root | Workspace parent | Isolation |
| --- | --- | --- | --- |
| `910b2_formal_v1` (default) | `/data/evoagent` | `/data/evoagent/memrl-workspaces` | Namespace sandbox and per-operator subprocess |
| `modelarts_910b3_test_v1` | `/home/ma-user/work/evoagent` | `/home/ma-user/work/evoagent/workspaces` | Per-operator subprocess only, for testing |

Place the checkout, worker and launchers under the trusted root for a live run. The
910B2 shell launchers also pin the workspace, snapshot and evaluator paths. Keep those
paths consistent with the host registry. The ModelArts launchers receive paths from
the selected profile. Prepare the device-specific evaluator environments with
[`prepare-modelarts-evaluator-lanes.sh`](../plugins/task-cann-bench/prepare-modelarts-evaluator-lanes.sh)
before using that profile.

Use `--cann-host-profile-registry` to select a separate host file. The profile's snapshot,
static knowledge, workspace parent and temporary directories must exist. Point the CANN
environment script, evaluator Python and any configured Node executable at installed
files. Both bundled profiles connect directly without a worker proxy.

For each new run choose a fresh `--workspace-root` below the workspace parent and a
separate fresh `--evidence-dir` outside the checkout. Even `--dry-run` checks the
installed files, snapshot and credential file ownership and creates output directories.
It skips the live model and embedding calls.

To check just the bundled registries and launcher contracts offline, run the following
from the repository root in the development environment.

```sh
python -m pytest tests/test_experiment_resources.py tests/test_cann_host_profiles.py
```
