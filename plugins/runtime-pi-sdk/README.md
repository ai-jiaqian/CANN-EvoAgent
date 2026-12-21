# Pi runtime for CANN-EvoAgent

The Python runner starts `ts-worker/dist/worker.js` and exchanges newline-delimited
JSON over stdin and stdout. The [wire schema](../../protocol/agent-runtime-v1.schema.json)
defines episode, tool and event frames. Diagnostic messages go to stderr.

The worker injects the supplied memory context into the prompt and exposes the
tools selected by the Python runner. Python executes the tools and returns their
results by call ID. The worker supports OpenAI-compatible Chat Completions
(including the DeepSeek profiles) and a separate Kimi Coding provider. Each
episode uses an isolated Pi session. An interrupted session can be reopened
using the saved session files and matching identity.

## Build and test locally

Use Node.js 22.19.0 or later and npm. The lockfile pins
`@earendil-works/pi-ai` and `@earendil-works/pi-coding-agent` to 0.83.0 and
`pi-provider-kimi-code` to 0.6.9. Run these commands from the repository root.

```sh
npm --prefix plugins/runtime-pi-sdk/ts-worker ci
npm --prefix plugins/runtime-pi-sdk/ts-worker run build
npm --prefix plugins/runtime-pi-sdk/ts-worker test
npm --prefix plugins/runtime-pi-sdk/scripts/fake-openai-server test
```

The worker tests build the TypeScript sources and exercise the compiled process
against a [local test server](scripts/fake-openai-server/README.md). These tests
need loopback sockets and run without model credentials or NPU hardware.
Use `npm --prefix plugins/runtime-pi-sdk/ts-worker run typecheck` for a
standalone compiler check.

## Hardware runs

Pass `--worker plugins/runtime-pi-sdk/ts-worker/dist/worker.js` to the
[Python pilot](../task-cann-bench/run_qwen_cann_abc_pilot.py). The runtime
profile selects the model and endpoint. The Python harness supplies the
credential file for a bearer-authenticated endpoint. OpenAI-compatible sessions
use an in-memory Pi credential store, keeping the user's default Pi
`auth.json` separate. Kimi sessions load the dedicated episode auth file.

The worker records
request and response bodies, which can include task input, source code and
model output. Keep credentials, session files and run evidence outside the
checkout.

The Pi packages come from npm. CANN development tools, benchmark tasks and
optional CANNBot resources are separate inputs. The
[resource materializer](scripts/materialize_cannbot_resources.py) reads local
CANNBot and Ascend DevKit checkouts and a pinned resource profile.

## Dependency pin

The historical Pi 0.83.0 release ships its own shrinkwrap. Its nested
`minimatch@10.2.5` still resolves to `brace-expansion@5.0.7` in this lockfile,
even with the top-level minimatch override. The original project flagged
that nested version in its dependency audit. Review `npm audit` on your
installation before deploying the worker.
