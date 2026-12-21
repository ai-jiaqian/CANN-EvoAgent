export const PROTOCOL_VERSION = 1 as const;

export type Json =
  | null
  | boolean
  | number
  | string
  | Json[]
  | { [key: string]: Json };
type Envelope = { protocol_version: 1; type: string; episode_id: string };
export type StartEpisode = Envelope & {
  type: "start_episode";
  request: Record<string, Json>;
};
export type ToolResult = Envelope & {
  type: "tool_result";
  call_id: string;
  output_text: string;
};
export type Cancel = Envelope & { type: "cancel" };
export type RuntimeEvent = Envelope & {
  type: "runtime_event";
  event: Record<string, Json>;
};
export type ToolRequest = Envelope & {
  type: "tool_request";
  call_id: string;
  tool_name: string;
  arguments: Record<string, Json>;
};
export type EndEpisode = Envelope & {
  type: "end_episode";
  result: Record<string, Json>;
};
export type WorkerError = Envelope & {
  type: "worker_error";
  stage: string;
  message: string;
};
export type Inbound = StartEpisode | ToolResult | Cancel;
export type Outbound = RuntimeEvent | ToolRequest | EndEpisode | WorkerError;

export class WireError extends Error {}

function record(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value))
    throw new WireError("message must be an object");
  return value as Record<string, unknown>;
}
function text(value: unknown, field: string): string {
  if (typeof value !== "string" || value.length === 0)
    throw new WireError(`${field} must be a non-empty string`);
  return value;
}
function exactKeys(
  value: Record<string, unknown>,
  allowed: readonly string[],
): void {
  for (const key of Object.keys(value))
    if (!allowed.includes(key)) throw new WireError(`unknown field ${key}`);
}
function base(value: Record<string, unknown>, type: string): void {
  if (value.protocol_version !== PROTOCOL_VERSION)
    throw new WireError("unsupported protocol_version");
  if (value.type !== type) throw new WireError(`expected ${type}`);
  text(value.episode_id, "episode_id");
}

/** Strictly validate inbound NDJSON. Unknown fields/types fail closed. */
export function parseInbound(line: string): Inbound {
  let decoded: unknown;
  try {
    decoded = JSON.parse(line);
  } catch {
    throw new WireError("malformed JSON");
  }
  const value = record(decoded);
  switch (value.type) {
    case "start_episode":
      exactKeys(value, ["protocol_version", "type", "episode_id", "request"]);
      base(value, "start_episode");
      if (
        typeof value.request !== "object" ||
        value.request === null ||
        Array.isArray(value.request)
      )
        throw new WireError("request must be an object");
      return value as StartEpisode;
    case "tool_result":
      exactKeys(value, [
        "protocol_version",
        "type",
        "episode_id",
        "call_id",
        "output_text",
      ]);
      base(value, "tool_result");
      text(value.call_id, "call_id");
      if (typeof value.output_text !== "string")
        throw new WireError("output_text must be a string");
      return value as ToolResult;
    case "cancel":
      exactKeys(value, ["protocol_version", "type", "episode_id"]);
      base(value, "cancel");
      return value as Cancel;
    default:
      throw new WireError("unknown message type");
  }
}

export function serialize(message: Outbound): string {
  if (message.protocol_version !== PROTOCOL_VERSION || !message.episode_id)
    throw new WireError("invalid outbound envelope");
  return `${JSON.stringify(message)}\n`;
}
