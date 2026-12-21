import assert from "node:assert/strict";
import http from "node:http";
import { test } from "node:test";
import {
  REASONING_ANSWER_FULL,
  REASONING_FULL,
  TEXT_FULL,
  TEXT_PIECES,
  TOOL_ARGUMENTS_FULL,
  TOOL_CALL_ID,
  TOOL_RESULT_ACK,
} from "../src/scenarios.js";
import {
  basePayload,
  chat,
  contentOf,
  reasoningOf,
  readSSE,
  streamPayload,
  toolCallsOf,
  withServer,
} from "./helpers.js";

test("text: normal non-stream completion with usage", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "text" });
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /application\/json/);
    const body = await res.json();
    assert.equal(body.object, "chat.completion");
    assert.equal(body.id, "chatcmpl-fake-0001");
    assert.equal(body.model, "fake-openai-model");
    assert.equal(body.created, 1700000000);
    assert.equal(body.choices[0].message.role, "assistant");
    assert.equal(body.choices[0].message.content, TEXT_FULL);
    assert.equal(body.choices[0].finish_reason, "stop");
    assert.deepEqual(body.usage, { prompt_tokens: 11, completion_tokens: 6, total_tokens: 17 });
  }));

test("text: SSE stream with content deltas, usage chunk and [DONE]", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "text", payload: streamPayload() });
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /text\/event-stream/);
    const { raw, events } = await readSSE(res);
    assert.equal(contentOf(events), TEXT_FULL);
    const finish = events.filter((e) => e.choices?.[0]?.finish_reason === "stop");
    assert.equal(finish.length, 1);
    const usage = events.find((e) => e.usage !== undefined);
    assert.deepEqual(usage.usage, { prompt_tokens: 11, completion_tokens: 6, total_tokens: 17 });
    assert.equal(events.at(-1), "[DONE]");
    assert.ok(raw.endsWith("data: [DONE]\n\n"));
  }));

test("text: stream without include_usage emits no usage chunk", () =>
  withServer({}, async (server) => {
    const res = await chat(server, {
      scenario: "text",
      payload: basePayload({ stream: true }),
    });
    const { events } = await readSSE(res);
    assert.equal(events.find((e) => e.usage !== undefined), undefined);
    assert.equal(events.at(-1), "[DONE]");
  }));

test("reasoning: structured reasoning_content separated from content (stream)", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "reasoning", payload: streamPayload() });
    const { events } = await readSSE(res);
    assert.equal(reasoningOf(events), REASONING_FULL);
    assert.equal(contentOf(events), REASONING_ANSWER_FULL);
    const usage = events.find((e) => e.usage !== undefined);
    assert.deepEqual(usage.usage.completion_tokens_details, { reasoning_tokens: 3 });
  }));

test("reasoning: non-stream message carries reasoning_content", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "reasoning" });
    const body = await res.json();
    assert.equal(body.choices[0].message.reasoning_content, REASONING_FULL);
    assert.equal(body.choices[0].message.content, REASONING_ANSWER_FULL);
  }));

test("tool-args: arguments split across chunks reassemble to exact JSON", () =>
  withServer({}, async (server) => {
    const payload = streamPayload({
      tools: [
        {
          type: "function",
          function: { name: "run_tests", parameters: { type: "object", properties: {} } },
        },
      ],
    });
    const res = await chat(server, { scenario: "tool-args", payload });
    const { events } = await readSSE(res);
    const calls = toolCallsOf(events);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].id, TOOL_CALL_ID);
    assert.equal(calls[0].name, "run_tests");
    assert.equal(calls[0].arguments, TOOL_ARGUMENTS_FULL);
    assert.deepEqual(JSON.parse(calls[0].arguments), { command: "echo hello world" });
    // Arguments really were split: more than one chunk carried an arguments delta.
    const argChunks = events.filter((e) =>
      e.choices?.some((c) => c.delta?.tool_calls?.some((t) => t.function?.arguments)),
    );
    assert.ok(argChunks.length > 1, "arguments must span multiple chunks");
    const finish = events.filter((e) => e.choices?.[0]?.finish_reason === "tool_calls");
    assert.equal(finish.length, 1);
  }));

test("tool-args: non-stream tool call echoes declared tool name", () =>
  withServer({}, async (server) => {
    const res = await chat(server, {
      scenario: "tool-args",
      payload: basePayload({
        tools: [{ type: "function", function: { name: "read_file", parameters: {} } }],
      }),
    });
    const body = await res.json();
    assert.equal(body.choices[0].finish_reason, "tool_calls");
    const call = body.choices[0].message.tool_calls[0];
    assert.equal(call.function.name, "read_file");
    assert.equal(call.function.arguments, TOOL_ARGUMENTS_FULL);
  }));

test("tool continuation: tool result message yields final assistant text", () =>
  withServer({}, async (server) => {
    const first = await chat(server, { scenario: "tool-args" });
    const firstBody = await first.json();
    const toolCall = firstBody.choices[0].message.tool_calls[0];
    const continued = basePayload({
      messages: [
        { role: "user", content: "Run the command." },
        { role: "assistant", content: null, tool_calls: [toolCall] },
        { role: "tool", tool_call_id: toolCall.id, content: "hello world" },
      ],
    });
    const second = await chat(server, { scenario: "tool-args", payload: continued });
    const secondBody = await second.json();
    assert.equal(secondBody.choices[0].message.content, TOOL_RESULT_ACK);
    assert.equal(secondBody.choices[0].finish_reason, "stop");
    assert.deepEqual(secondBody.usage, { prompt_tokens: 34, completion_tokens: 5, total_tokens: 39 });
  }));

test("usage-cached: usage includes cached-token details (stream and non-stream)", () =>
  withServer({}, async (server) => {
    const plain = await chat(server, { scenario: "usage-cached" });
    const plainBody = await plain.json();
    assert.deepEqual(plainBody.usage, {
      prompt_tokens: 1024,
      completion_tokens: 9,
      total_tokens: 1033,
      prompt_tokens_details: { cached_tokens: 512 },
    });
    const streamed = await chat(server, { scenario: "usage-cached", payload: streamPayload() });
    const { events } = await readSSE(streamed);
    const usage = events.find((e) => e.usage !== undefined);
    assert.equal(usage.usage.prompt_tokens_details.cached_tokens, 512);
  }));

test("error-429: deterministic rate-limit response with retry-after", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "error-429" });
    assert.equal(res.status, 429);
    assert.equal(res.headers.get("retry-after"), "1");
    const body = await res.json();
    assert.equal(body.error.type, "rate_limit_error");
    assert.equal(body.error.code, "rate_limit_exceeded");
  }));

test("error-500 and error-503: deterministic 5xx responses", () =>
  withServer({}, async (server) => {
    const res500 = await chat(server, { scenario: "error-500" });
    assert.equal(res500.status, 500);
    assert.equal((await res500.json()).error.type, "server_error");
    const res503 = await chat(server, { scenario: "error-503" });
    assert.equal(res503.status, 503);
    assert.equal((await res503.json()).error.code, "service_unavailable");
  }));

test("slow-stream: fixed delay between content deltas", () =>
  withServer({ slowStreamDelayMs: 40 }, async (server) => {
    const started = performance.now();
    const res = await chat(server, { scenario: "slow-stream", payload: streamPayload() });
    const { events } = await readSSE(res);
    const elapsed = performance.now() - started;
    assert.equal(contentOf(events), TEXT_FULL);
    // 6 content deltas x 40ms = 240ms nominal; allow generous scheduler slack.
    assert.ok(elapsed >= 120, `expected delayed stream, finished in ${elapsed}ms`);
  }));

test("disconnect: stream resets mid-flight without [DONE]", () =>
  withServer({}, async (server) => {
    const raw = await new Promise((resolve, reject) => {
      let data = "";
      let settled = false;
      const done = (error) => {
        if (settled) return;
        settled = true;
        if (error) reject(error);
        else resolve(data);
      };
      const req = http.request(
        `${server.url}/v1/chat/completions`,
        {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-fake-openai-scenario": "disconnect",
          },
        },
        (res) => {
          res.on("data", (chunk) => {
            data += chunk.toString("utf8");
          });
          res.on("end", () => done(new Error("stream ended cleanly; expected reset")));
          res.on("close", () => done());
        },
      );
      req.on("error", () => done());
      req.setTimeout(5000, () => done(new Error("timed out waiting for disconnect")));
      req.end(JSON.stringify(streamPayload()));
    });
    assert.ok(raw.includes('"content":"Hello"'), "expected one content delta before reset");
    assert.ok(!raw.includes("[DONE]"), "reset must happen before [DONE]");
  }));

test("malformed-sse: exactly one invalid data line between valid chunks", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "malformed-sse", payload: streamPayload() });
    assert.equal(res.status, 200);
    const { raw, events } = await readSSE(res);
    const malformed = events.filter((e) => e.malformed !== undefined);
    assert.equal(malformed.length, 1);
    assert.equal(malformed[0].malformed, "{this is not valid JSON");
    assert.equal(contentOf(events), TEXT_FULL);
    assert.ok(raw.endsWith("data: [DONE]\n\n"));
  }));

test("missing-usage: finish reason and [DONE] but never a usage chunk", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "missing-usage", payload: streamPayload() });
    const { events } = await readSSE(res);
    assert.equal(contentOf(events), TEXT_FULL);
    assert.equal(events.filter((e) => e.choices?.[0]?.finish_reason === "stop").length, 1);
    assert.equal(events.find((e) => e.usage !== undefined), undefined);
    assert.equal(events.at(-1), "[DONE]");
  }));

test("duplicate-terminal: terminal finish chunk emitted twice before [DONE]", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "duplicate-terminal", payload: streamPayload() });
    const { events } = await readSSE(res);
    const terminals = events.filter((e) => e.choices?.[0]?.finish_reason === "stop");
    assert.equal(terminals.length, 2);
    assert.deepEqual(terminals[0], terminals[1]);
    assert.equal(events.filter((e) => e === "[DONE]").length, 1);
  }));

test("determinism: identical requests produce identical response bytes", () =>
  withServer({}, async (server) => {
    const payloads = [streamPayload(), streamPayload()];
    const bodies = [];
    for (const payload of payloads) {
      const res = await chat(server, { scenario: "text", payload });
      bodies.push(await res.text());
    }
    // Only the per-request id differs; normalise it before comparing.
    const normalised = bodies.map((b) => b.replace(/chatcmpl-fake-\d+/g, "chatcmpl-fake-X"));
    assert.equal(normalised[0], normalised[1]);
    assert.ok(TEXT_PIECES.every((piece) => bodies[0].includes(piece)));
  }));
