import { describe, expect, it } from "vitest";
import {
  hasOpenAiSseError,
  lastRawAttempt,
  lastReportedUsage,
  openAiResponseUsage,
  openAiSseUsageMissing,
  reconcileOpenAiUsage,
  responseUsage,
  usageLedgerFields,
} from "../src/sse-usage.js";

describe("responseUsage", () => {
  it("parses Kimi SSE with and without a space after data:", () => {
    const sse = [
      'data:{"type":"message_start","usage":{"input_tokens":17,"output_tokens":0}}',
      'data: {"type":"message_delta","usage":{"output_tokens":9}}',
      "data:[DONE]",
      "",
    ].join("\n");
    expect(responseUsage(Buffer.from(sse).toString("base64"))).toEqual({
      input_tokens: 17,
      output_tokens: 9,
    });
  });

  it("parses OpenAI usage line-wise without requiring [DONE], mirroring the engine", () => {
    const sse = [
      'data: {"choices":[{"delta":{"reasoning_content":"private"}}]}',
      "",
      'data: {"choices":[{"delta":{"content":"final"}}]}',
      "",
      'data: {"choices":[],"usage":{"prompt_tokens":17,"completion_tokens":9}}',
      "",
      "data: [DONE]",
      "",
    ].join("\r\n");
    expect(openAiResponseUsage(Buffer.from(sse).toString("base64"))).toEqual({
      input_tokens: 17,
      output_tokens: 9,
    });
    expect(() =>
      openAiResponseUsage(Buffer.from("data: [DONE]\n\n").toString("base64")),
    ).toThrow("usage_missing: OpenAI SSE has no usage chunk");
    // No usage anywhere (with or without [DONE]) is the retryable gap.
    expect(() =>
      openAiResponseUsage(Buffer.from("data: {}\n\n").toString("base64")),
    ).toThrow("usage_missing: OpenAI SSE has no usage chunk");
    // Production framing damage on a stream that DOES carry usage: the relay
    // dropped [DONE] and glued data events with single newlines. The
    // line-based parse still bills it, exactly like the Engine.
    const damaged =
      'data: {"choices":[{"delta":{"content":"ok"}}]}\n' +
      'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n';
    expect(
      openAiResponseUsage(Buffer.from(damaged).toString("base64")),
    ).toEqual({
      input_tokens: 5,
      output_tokens: 2,
    });
  });

  it("treats only present-but-malformed usage as fatal", () => {
    const encode = (body: string) => Buffer.from(body).toString("base64");
    // Malformed data-line JSON: fatal on both ends (Engine: ValueError from
    // json.loads, wrapped as "usage_missing: malformed usage ...").
    expect(() =>
      openAiResponseUsage(encode("data: {not valid json\n\ndata: [DONE]\n\n")),
    ).toThrow("usage_missing: malformed JSON in OpenAI data line");
    // An empty data payload is malformed, matching json.loads("").
    expect(() => openAiResponseUsage(encode("data:\n\n"))).toThrow(
      "usage_missing: malformed JSON in OpenAI data line",
    );
    // Usage present but structurally invalid stays fatal.
    expect(() =>
      openAiResponseUsage(encode('data: {"usage":{}}\n\ndata: [DONE]\n\n')),
    ).toThrow("usage_missing: OpenAI usage totals are invalid");
    expect(() =>
      openAiResponseUsage(encode('data: {"usage":"oops"}\n\ndata: [DONE]\n\n')),
    ).toThrow("usage_missing: OpenAI usage is not an object");
    expect(() =>
      openAiResponseUsage(
        encode(
          'data: {"usage":{"prompt_tokens":-1,"completion_tokens":2}}\n\ndata: [DONE]\n\n',
        ),
      ),
    ).toThrow("usage_missing: OpenAI usage totals are invalid");
    // A non-SSE JSON document body falls back to whole-document parsing.
    expect(
      openAiResponseUsage(
        encode(
          '{"id":"c1","usage":{"prompt_tokens":21,"completion_tokens":8}}',
        ),
      ),
    ).toEqual({ input_tokens: 21, output_tokens: 8 });
    expect(() => openAiResponseUsage(encode("not json at all"))).toThrow(
      "usage_missing: response body is neither SSE nor JSON",
    );
    expect(() => openAiResponseUsage(encode('{"id":"c1"}'))).toThrow(
      "usage_missing: OpenAI SSE has no usage chunk",
    );
    // Non-object chunks are skipped, exactly like the Engine's dict check.
    expect(() =>
      openAiResponseUsage(encode("data: [1,2]\n\ndata: [DONE]\n\n")),
    ).toThrow("usage_missing: OpenAI SSE has no usage chunk");
  });

  it("reconciles cache-aware Pi usage without failing the episode", () => {
    const matched = reconcileOpenAiUsage(
      { input_tokens: 12, output_tokens: 4 },
      { input: 7, cacheRead: 3, cacheWrite: 2, output: 4 },
    );
    expect(matched.ok).toBe(true);
    expect(usageLedgerFields(matched)).toEqual({
      input_tokens: 12,
      output_tokens: 4,
    });

    // Relay-reported totals disagree with the counted delivery (upstream
    // switch / cache reset): the ledger keeps the counted values, marks the
    // provider numbers, and the caller continues the episode.
    const mismatched = reconcileOpenAiUsage(
      { input_tokens: 12, output_tokens: 4 },
      { input: 7, cacheRead: 3, cacheWrite: 1, output: 4 },
    );
    expect(mismatched.ok).toBe(false);
    expect(usageLedgerFields(mismatched)).toEqual({
      input_tokens: 11,
      output_tokens: 4,
      reconciliation: {
        status: "mismatch",
        provider_reported: { input_tokens: 12, output_tokens: 4 },
      },
    });
  });

  it("returns zero for invalid/non-SSE evidence", () => {
    expect(responseUsage(null)).toEqual({ input_tokens: 0, output_tokens: 0 });
    expect(responseUsage(Buffer.from("not-sse").toString("base64"))).toEqual({
      input_tokens: 0,
      output_tokens: 0,
    });
  });
});

describe("lastReportedUsage", () => {
  it("mirrors the engine raw parse: last usage chunk wins", () => {
    // A relay upstream switch can leave a stale segment usage chunk before
    // the real one; both the Engine's raw parse and the worker's billing
    // parser charge the LAST chunk.
    const sse = [
      'data: {"choices":[],"usage":{"prompt_tokens":13745,"completion_tokens":42966}}',
      'data: {"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":5}}',
      "data: [DONE]",
      "",
    ].join("\r\n\r\n");
    expect(lastReportedUsage(Buffer.from(sse).toString("base64"))).toEqual({
      input_tokens: 31,
      output_tokens: 5,
    });
    expect(openAiResponseUsage(Buffer.from(sse).toString("base64"))).toEqual({
      input_tokens: 31,
      output_tokens: 5,
    });
  });

  it("falls back to non-streamed JSON bodies like the engine", () => {
    const body = JSON.stringify({
      id: "c1",
      choices: [{ message: { role: "assistant", content: "ok" } }],
      usage: { prompt_tokens: 21, completion_tokens: 8 },
    });
    expect(lastReportedUsage(Buffer.from(body).toString("base64"))).toEqual({
      input_tokens: 21,
      output_tokens: 8,
    });
  });

  it("returns undefined when nothing accountable is present", () => {
    const sse = 'data: {"choices":[]}\n\ndata: [DONE]\n\n';
    expect(
      lastReportedUsage(Buffer.from(sse).toString("base64")),
    ).toBeUndefined();
    expect(lastReportedUsage(undefined)).toBeUndefined();
    expect(
      lastReportedUsage(Buffer.from("not json").toString("base64")),
    ).toBeUndefined();
  });
});

describe("openAiSseUsageMissing", () => {
  const encode = (body: string) => Buffer.from(body).toString("base64");

  it("flags a normally terminated 2xx stream without any usage chunk", () => {
    // The DeepInfra-via-OpenRouter failure mode: content chunks, finish
    // reason, [DONE] — but the requested usage chunk never arrives.
    const sse = [
      'data: {"id":"c1","choices":[{"delta":{"role":"assistant","content":""}}]}',
      "",
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}',
      "",
      'data: {"id":"c1","choices":[{"delta":{},"finish_reason":"stop"}]}',
      "",
      "data: [DONE]",
      "",
    ].join("\r\n");
    expect(openAiSseUsageMissing(encode(sse))).toBe(true);
    expect(() => openAiResponseUsage(encode(sse))).toThrow(
      "usage_missing: OpenAI SSE has no usage chunk",
    );
  });

  it("flags a usage-less stream that omits [DONE] entirely", () => {
    // The production-observed shape: the HTTP body ends cleanly after the
    // finish chunk without a [DONE] record, and the Engine's line-based
    // parse still classifies it as a usage-less response.
    const sse = [
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}',
      "",
      'data: {"id":"c1","choices":[{"delta":{},"finish_reason":"stop"}]}',
      "",
    ].join("\n");
    expect(openAiSseUsageMissing(encode(sse))).toBe(true);
  });

  it("parses line-wise when upstream glues data events with a single newline", () => {
    // A record-based (\n\n) parser joins the glued lines and fails JSON.parse
    // while the Engine's line-based parse classifies each line on its own;
    // the detector must mirror the Engine, including a glued trailing [DONE].
    const sse =
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}\n' +
      'data: {"id":"c1","choices":[{"delta":{},"finish_reason":"stop"}]}\n' +
      "data: [DONE]\n";
    expect(openAiSseUsageMissing(encode(sse))).toBe(true);
  });

  it("accepts a complete stream that carries usage", () => {
    const sse = [
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}',
      "",
      'data: {"id":"c1","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}',
      "",
      "data: [DONE]",
      "",
    ].join("\n");
    expect(openAiSseUsageMissing(encode(sse))).toBe(false);
  });

  it("stays out of classifications owned by other paths", () => {
    // SSE error chunk: hasOpenAiSseError / the embedded-error path owns it.
    const errorSse = [
      'data: {"error":{"code":"upstream_stream_read_error","message":"Upstream response stream was interrupted"}}',
      "",
      "data: [DONE]",
      "",
    ].join("\n");
    expect(openAiSseUsageMissing(encode(errorSse))).toBe(false);
    // Malformed SSE data line: fatal provider_schema on both ends.
    const malformed = "data: {not valid json\n\ndata: [DONE]\n\n";
    expect(openAiSseUsageMissing(encode(malformed))).toBe(false);
    // An incomplete usage object counts as present: the Engine's
    // malformed-usage fatal path owns it, never the retryable gap.
    const incompleteUsage =
      'data: {"id":"c1","choices":[],"usage":{}}\n\ndata: [DONE]\n\n';
    expect(openAiSseUsageMissing(encode(incompleteUsage))).toBe(false);
    // Non-SSE bodies and absent input are never flagged.
    expect(openAiSseUsageMissing(encode('{"id":"c1","choices":[]}'))).toBe(
      false,
    );
    expect(openAiSseUsageMissing(encode("not json at all"))).toBe(false);
    expect(openAiSseUsageMissing(undefined)).toBe(false);
  });
});

describe("lastRawAttempt", () => {
  it("picks the highest attempt under one call prefix", () => {
    // Machine-2 production shape: pi auto-retry left attempt 1 abandoned
    // and completed the turn on attempt 2; the completed turn must bill
    // attempt 2 deterministically instead of failing on ambiguity.
    const map = new Map<string, { n: number }>([
      ["ep:provider:6:attempt:1", { n: 1 }],
      ["ep:provider:6:attempt:2", { n: 2 }],
      ["ep:provider:7:attempt:1", { n: 3 }],
    ]);
    expect(lastRawAttempt(map, "ep:provider:6:attempt:")).toEqual({
      requestId: "ep:provider:6:attempt:2",
      payload: { n: 2 },
    });
    expect(lastRawAttempt(map, "ep:provider:7:attempt:")).toEqual({
      requestId: "ep:provider:7:attempt:1",
      payload: { n: 3 },
    });
    expect(lastRawAttempt(map, "ep:provider:8:attempt:")).toBeUndefined();
  });

  it("does not match a longer turn number sharing the prefix", () => {
    const map = new Map<string, unknown>([
      ["ep:provider:11:attempt:1", "eleven"],
    ]);
    expect(lastRawAttempt(map, "ep:provider:1:attempt:")).toBeUndefined();
  });
});

describe("hasOpenAiSseError", () => {
  const encode = (body: string) => Buffer.from(body).toString("base64");

  it("detects a plain non-SSE JSON error document (OpenRouter overload shape)", () => {
    expect(
      hasOpenAiSseError(
        encode('{"error":{"message":"Provider returned error","code":429}}'),
      ),
    ).toBe(true);
  });

  it("detects an SSE-embedded error chunk (relay upstream-switch shape)", () => {
    const sse = [
      'data: {"id":"c1","choices":[]}',
      "",
      'data: {"id":"c1","error":{"message":"switched"}}',
      "",
      "data: [DONE]",
      "",
    ].join("\r\n");
    expect(hasOpenAiSseError(encode(sse))).toBe(true);
  });

  it("scans line-wise so a glued error chunk stays an embedded error", () => {
    // Production relays can glue data events with a single newline. A
    // record-based (\n\n) scan joins the lines, fails JSON.parse, and
    // misreads the failed attempt as a clean usage-less stream; the
    // Engine's openai_sse_has_embedded_error reads lines, so this must
    // mirror it — including a glued trailing [DONE] and \r\n framing.
    const gluedLf =
      'data: {"id":"c1","choices":[]}\n' +
      'data: {"id":"c1","error":{"message":"switched"}}\n' +
      "data: [DONE]\n";
    expect(hasOpenAiSseError(encode(gluedLf))).toBe(true);
    const gluedCrLf =
      'data: {"id":"c1","error":{"code":"upstream_stream_read_error","message":"Upstream response stream was interrupted"}}\r\n' +
      "data: [DONE]\r\n";
    expect(hasOpenAiSseError(encode(gluedCrLf))).toBe(true);
  });

  it("routes an array-shaped error chunk to usage_missing, not a void", () => {
    // hasOpenAiSseError owns only object errors (isinstance(dict) on the
    // Engine side). An array error must not be treated as one here either:
    // otherwise no classifier owns the attempt, it enters the billing map
    // unbilled, and the end-of-episode sweep kills a recovered episode.
    // It stays retryable usage-missing — the same zero-usage bucket the
    // Engine's error_responses routing gives it.
    const sse = 'data: {"error": []}\n\ndata: [DONE]\n\n';
    expect(hasOpenAiSseError(encode(sse))).toBe(false);
    expect(openAiSseUsageMissing(encode(sse))).toBe(true);
  });

  it("does not flag successful streamed or non-streamed completions", () => {
    const sse = [
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}',
      "",
      "data: [DONE]",
      "",
    ].join("\r\n");
    expect(hasOpenAiSseError(encode(sse))).toBe(false);
    expect(
      hasOpenAiSseError(
        encode(
          '{"id":"c1","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}',
        ),
      ),
    ).toBe(false);
    expect(hasOpenAiSseError(encode("not json at all"))).toBe(false);
    expect(hasOpenAiSseError(undefined)).toBe(false);
  });
});
