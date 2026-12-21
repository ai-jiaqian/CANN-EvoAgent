# fake-openai-server

A deterministic local OpenAI Chat Completions server. The
[worker integration tests](../../ts-worker/tests/worker-openai-process.test.ts)
point the real Pi client at this server to exercise streaming and tool calls.

Zero dependencies, plain ESM JavaScript, Node >= 22, `node:test` self-tests.

## Guarantees

- **Deterministic**: fixed `created` timestamp (1700000000), fixed token
  counts, fixed delta splits; request IDs derive from a per-server monotonic
  sequence. Identical requests on a fresh server produce identical bytes.
- **Loopback-only**: binds `127.0.0.1` by default; any non-loopback host
  (`0.0.0.0`, LAN addresses) is refused at construction.
- **Ephemeral port**: `--port 0` (default); bound URL exposed via `server.url`
  or the CLI's first stdout JSON line.
- **Bounded bodies**: requests over `maxBodyBytes` (default 1 MiB) get a
  deterministic `413` and are never captured.
- **Concurrency-safe scenario selection**: the per-request
  `x-fake-openai-scenario` header is stateless; parallel tests never interfere.
- **Secret-safe capture**: request capture stores exact entity bytes (base64)
  plus method/path/scenario/sequence and **never any headers**, so
  `Authorization`/`Cookie` values cannot enter evidence.
- **Clean shutdown**: `close()` clears timers, destroys sockets and closes the
  listener; it is prompt during in-flight streams and idempotent.

## Scenarios

| Scenario | Behavior |
| --- | --- |
| `text` | Normal completion; honors `stream` (SSE content deltas + `[DONE]`) and non-stream JSON. Usage chunk only when `stream_options.include_usage`. |
| `reasoning` | Structured `reasoning_content` deltas separated from `content`; `completion_tokens_details.reasoning_tokens`. |
| `tool-args` | Without a `tool` message: one function call (declared tool name echoed) with arguments split across multiple chunks, finish `tool_calls`. With a `tool` role message: continuation final text. |
| `usage-cached` | Usage with `prompt_tokens_details.cached_tokens` (512). |
| `error-429` | HTTP 429, `rate_limit_error`, `retry-after: 1`. |
| `error-500` / `error-503` | HTTP 500 / 503 `server_error` JSON. |
| `slow-stream` | Text stream with a fixed delay (`slowStreamDelayMs`) before each content delta. |
| `disconnect` | Valid stream prefix, one content delta, then the socket resets; no `[DONE]`. |
| `malformed-sse` | Exactly one non-JSON `data:` line between valid chunks. |
| `missing-usage` | Finish reason + `[DONE]` but never a usage chunk, even when requested. |
| `duplicate-terminal` | The terminal `finish_reason: "stop"` chunk is emitted twice before `[DONE]`. |

## Protocol

```text
POST /v1/chat/completions
  headers: x-fake-openai-scenario: <scenario>   (optional; server default "text")
  body:    standard OpenAI chat completion request JSON
GET  /v1/models                                  pinned fake model list
```

SSE chunks follow the OpenAI `chat.completion.chunk` schema:
`data: {"id":"chatcmpl-fake-0001","object":"chat.completion.chunk","created":1700000000,"model":...,"choices":[{"index":0,"delta":{...},"finish_reason":null}]}\n\n`
… optional `{"choices":[],"usage":{...}}` chunk … `data: [DONE]\n\n`.

## Control API (loopback, never captured)

| Route | Effect |
| --- | --- |
| `GET /__control/health` | `{ok, scenarios}` |
| `GET /__control/requests` | Captured requests: `{sequence, method, path, scenario, body_bytes, body_base64}` (no headers) |
| `POST /__control/reset` | Clear captures, reset sequence and default scenario |
| `POST /__control/default-scenario` | `{"scenario": NAME}` sets the headerless default (not concurrency-safe; prefer the header) |
| `POST /__control/shutdown` | Respond, then close the server |

## Usage

```js
import { startFakeOpenAIServer } from "./src/server.js";
const server = await startFakeOpenAIServer(); // ephemeral loopback port
// ... run client against server.url ...
await server.close();
```

CLI: `node src/cli.js --port 0` prints `{"url","port","pid"}` on stdout and
shuts down cleanly on SIGINT/SIGTERM.

## Tests

```sh
node --test        # or: npm test
```

31 self-tests cover every scenario, the two-turn tool continuation, exact-byte
request capture, the no-Authorization/Cookie invariant, body bounds, concurrent
scenario isolation, the control API, and shutdown (including mid-stream).
