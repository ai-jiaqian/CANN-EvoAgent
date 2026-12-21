import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { test } from "node:test";
import { FakeOpenAIServer, startFakeOpenAIServer } from "../src/server.js";
import { basePayload, chat, streamPayload, withServer } from "./helpers.js";

const CLI = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "src", "cli.js");

test("binds loopback on an ephemeral port and refuses non-loopback hosts", async () => {
  const server = await startFakeOpenAIServer();
  try {
    assert.equal(server.host, "127.0.0.1");
    assert.ok(server.port > 0);
    assert.match(server.url, /^http:\/\/127\.0\.0\.1:\d+$/);
  } finally {
    await server.close();
  }
  assert.throws(() => new FakeOpenAIServer({ host: "0.0.0.0" }), /loopback only/);
  assert.throws(() => new FakeOpenAIServer({ host: "192.168.1.10" }), /loopback only/);
});

test("GET /v1/models returns the pinned fake model", () =>
  withServer({}, async (server) => {
    const res = await fetch(`${server.url}/v1/models`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.data[0].id, "fake-openai-model");
  }));

test("request capture records exact entity bytes with a monotonic sequence", () =>
  withServer({}, async (server) => {
    const payload = basePayload({ temperature: 0, seed: 7 });
    const rawBody = JSON.stringify(payload);
    await chat(server, { scenario: "text", rawBody });
    await chat(server, { scenario: "error-500", rawBody });
    const captures = server.captures();
    assert.equal(captures.length, 2);
    assert.deepEqual(
      captures.map((c) => c.sequence),
      [1, 2],
    );
    assert.equal(captures[0].method, "POST");
    assert.equal(captures[0].path, "/v1/chat/completions");
    assert.equal(captures[0].scenario, "text");
    assert.equal(captures[1].scenario, "error-500");
    assert.equal(captures[0].body_bytes, Buffer.byteLength(rawBody));
    // Exact entity bytes round-trip through base64.
    assert.equal(Buffer.from(captures[0].body_base64, "base64").toString("utf8"), rawBody);
  }));

test("request capture never records Authorization or Cookie headers", () =>
  withServer({}, async (server) => {
    await chat(server, {
      scenario: "text",
      headers: {
        authorization: "Bearer sk-test-secret-123",
        cookie: "session=super-secret-cookie",
      },
    });
    const captures = server.captures();
    assert.equal(captures.length, 1);
    const serialised = JSON.stringify(captures);
    assert.ok(!("headers" in captures[0]), "capture must not carry a headers field");
    assert.ok(!serialised.includes("sk-test-secret-123"));
    assert.ok(!serialised.includes("super-secret-cookie"));
    assert.ok(!serialised.toLowerCase().includes("authorization"));
    assert.ok(!serialised.toLowerCase().includes("cookie"));
  }));

test("bounded bodies: over-limit request gets 413 and is not captured", () =>
  withServer({ maxBodyBytes: 64 }, async (server) => {
    const res = await chat(server, { scenario: "text" }); // default payload > 64 bytes
    assert.equal(res.status, 413);
    const body = await res.json();
    assert.equal(body.error.type, "request_too_large");
    assert.equal(server.captures().length, 0);
  }));

test("invalid JSON body gets a deterministic 400", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "text", rawBody: "{not json" });
    assert.equal(res.status, 400);
    assert.match((await res.json()).error.message, /not valid JSON/);
  }));

test("unknown scenario header gets 400 with the available scenario list", () =>
  withServer({}, async (server) => {
    const res = await chat(server, { scenario: "no-such-scenario" });
    assert.equal(res.status, 400);
    const body = await res.json();
    assert.ok(body.error.available_scenarios.includes("text"));
    assert.ok(body.error.available_scenarios.includes("disconnect"));
  }));

test("unknown routes and wrong methods fail deterministically", () =>
  withServer({}, async (server) => {
    const missing = await fetch(`${server.url}/v1/unknown`);
    assert.equal(missing.status, 404);
    const wrongMethod = await fetch(`${server.url}/v1/chat/completions`);
    assert.equal(wrongMethod.status, 405);
  }));

test("per-request scenario selector is safe under concurrency", () =>
  withServer({}, async (server) => {
    const jobs = [
      { scenario: "text", expect: 200 },
      { scenario: "reasoning", expect: 200 },
      { scenario: "error-429", expect: 429 },
      { scenario: "error-500", expect: 500 },
      { scenario: "tool-args", expect: 200 },
      { scenario: "usage-cached", expect: 200 },
      { scenario: "missing-usage", expect: 200 },
      { scenario: "duplicate-terminal", expect: 200 },
    ];
    const responses = await Promise.all(
      jobs.map(async (job) => ({ job, res: await chat(server, { scenario: job.scenario }) })),
    );
    for (const { job, res } of responses) {
      assert.equal(res.status, job.expect, `scenario ${job.scenario}`);
      await res.arrayBuffer(); // drain
    }
    const captures = server.captures();
    assert.equal(captures.length, jobs.length);
    assert.deepEqual(
      captures.map((c) => c.scenario).sort(),
      jobs.map((j) => j.scenario).sort(),
    );
    assert.equal(new Set(captures.map((c) => c.sequence)).size, jobs.length);
  }));

test("control API: health, requests, default scenario and reset", () =>
  withServer({}, async (server) => {
    const health = await (await fetch(`${server.url}/__control/health`)).json();
    assert.equal(health.ok, true);
    assert.ok(health.scenarios.includes("slow-stream"));

    // Switch the default scenario, then a headerless request uses it.
    const set = await fetch(`${server.url}/__control/default-scenario`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ scenario: "error-503" }),
    });
    assert.equal(set.status, 200);
    const defaulted = await chat(server, {});
    assert.equal(defaulted.status, 503);

    // Captures are visible through the control API.
    const listed = await (await fetch(`${server.url}/__control/requests`)).json();
    assert.equal(listed.requests.length, 1);
    assert.equal(listed.requests[0].scenario, "error-503");

    // Reset restores captures, sequence and the initial default scenario.
    const reset = await fetch(`${server.url}/__control/reset`, { method: "POST" });
    assert.equal(reset.status, 200);
    assert.equal(server.captures().length, 0);
    const afterReset = await chat(server, {});
    assert.equal(afterReset.status, 200);
    assert.equal(server.captures()[0].sequence, 1);

    // Invalid default scenario and unknown control routes fail closed.
    const bad = await fetch(`${server.url}/__control/default-scenario`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ scenario: "nope" }),
    });
    assert.equal(bad.status, 400);
    const unknown = await fetch(`${server.url}/__control/nope`);
    assert.equal(unknown.status, 404);
  }));

test("control requests are never captured as provider traffic", () =>
  withServer({}, async (server) => {
    await fetch(`${server.url}/__control/health`);
    await fetch(`${server.url}/__control/requests`);
    assert.equal(server.captures().length, 0);
  }));

test("clean shutdown during an in-flight slow stream; close is idempotent", async () => {
  const server = await startFakeOpenAIServer({ slowStreamDelayMs: 200 });
  const pending = chat(server, { scenario: "slow-stream", payload: streamPayload() })
    .then((res) => res.text())
    .then(
      () => "completed",
      () => "aborted",
    );
  await new Promise((resolve) => setTimeout(resolve, 100)); // let the stream start
  const started = performance.now();
  await server.close();
  assert.ok(performance.now() - started < 2000, "shutdown must be prompt");
  assert.equal(await pending, "aborted");
  await server.close(); // idempotent
});

test("control shutdown endpoint closes the server", async () => {
  const server = await startFakeOpenAIServer();
  const res = await fetch(`${server.url}/__control/shutdown`, { method: "POST" });
  assert.equal(res.status, 200);
  await new Promise((resolve) => setTimeout(resolve, 100));
  await assert.rejects(fetch(`${server.url}/__control/health`));
});

test("CLI starts on an ephemeral port, prints its URL and exits on SIGTERM", async () => {
  const child = spawn(process.execPath, [CLI, "--port", "0"], { stdio: ["ignore", "pipe", "pipe"] });
  try {
    const line = await new Promise((resolve, reject) => {
      let buffer = "";
      const timer = setTimeout(() => reject(new Error("CLI did not print its URL")), 10000);
      child.stdout.on("data", (chunk) => {
        buffer += chunk.toString("utf8");
        const newline = buffer.indexOf("\n");
        if (newline >= 0) {
          clearTimeout(timer);
          resolve(buffer.slice(0, newline));
        }
      });
      child.on("exit", () => {
        clearTimeout(timer);
        reject(new Error(`CLI exited early: ${buffer}`));
      });
    });
    const { url, port } = JSON.parse(line);
    assert.ok(port > 0);
    const health = await (await fetch(`${url}/__control/health`)).json();
    assert.equal(health.ok, true);
    child.kill("SIGTERM");
    const code = await new Promise((resolve) => child.on("exit", (exitCode) => resolve(exitCode)));
    assert.equal(code, 0);
  } finally {
    if (!child.killed) child.kill("SIGKILL");
  }
});
