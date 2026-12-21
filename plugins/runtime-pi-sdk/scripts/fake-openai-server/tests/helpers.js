import { startFakeOpenAIServer } from "../src/server.js";

export async function withServer(options, fn) {
  const server = await startFakeOpenAIServer(options);
  try {
    return await fn(server);
  } finally {
    await server.close();
  }
}

export function basePayload(overrides = {}) {
  return {
    model: "fake-openai-model",
    messages: [{ role: "user", content: "Say hi." }],
    ...overrides,
  };
}

export function streamPayload(overrides = {}) {
  return basePayload({ stream: true, stream_options: { include_usage: true }, ...overrides });
}

/** POST a chat completion; returns the raw fetch Response. */
export async function chat(server, { scenario, payload, headers = {}, rawBody } = {}) {
  const requestHeaders = { "content-type": "application/json", ...headers };
  if (scenario !== undefined) requestHeaders["x-fake-openai-scenario"] = scenario;
  return fetch(`${server.url}/v1/chat/completions`, {
    method: "POST",
    headers: requestHeaders,
    body: rawBody ?? JSON.stringify(payload ?? basePayload()),
  });
}

/**
 * Read an SSE response body into { raw, events } where events are the parsed
 * JSON objects, the string "[DONE]", or the raw payload of malformed lines.
 */
export async function readSSE(response) {
  const raw = await response.text();
  const events = [];
  for (const block of raw.split("\n\n")) {
    const trimmed = block.trim();
    if (!trimmed.startsWith("data:")) continue;
    const payload = trimmed.slice(5).trimStart();
    if (payload === "[DONE]") {
      events.push("[DONE]");
      continue;
    }
    try {
      events.push(JSON.parse(payload));
    } catch {
      events.push({ malformed: payload });
    }
  }
  return { raw, events };
}

/** Concatenate all delta.content pieces from parsed chunk events. */
export function contentOf(events) {
  return events
    .filter((e) => typeof e === "object" && e !== null && Array.isArray(e.choices))
    .flatMap((e) => e.choices.map((c) => c.delta?.content ?? ""))
    .join("");
}

/** Concatenate all delta.reasoning_content pieces from parsed chunk events. */
export function reasoningOf(events) {
  return events
    .filter((e) => typeof e === "object" && e !== null && Array.isArray(e.choices))
    .flatMap((e) => e.choices.map((c) => c.delta?.reasoning_content ?? ""))
    .join("");
}

/** Reassemble streamed tool-call arguments keyed by tool_calls index. */
export function toolCallsOf(events) {
  const calls = new Map();
  for (const e of events) {
    if (typeof e !== "object" || e === null || !Array.isArray(e.choices)) continue;
    for (const choice of e.choices) {
      for (const call of choice.delta?.tool_calls ?? []) {
        const index = call.index ?? 0;
        const entry = calls.get(index) ?? { id: undefined, name: undefined, arguments: "" };
        if (call.id !== undefined) entry.id = call.id;
        if (call.function?.name !== undefined) entry.name = call.function.name;
        if (call.function?.arguments !== undefined) entry.arguments += call.function.arguments;
        calls.set(index, entry);
      }
    }
  }
  return [...calls.values()];
}
