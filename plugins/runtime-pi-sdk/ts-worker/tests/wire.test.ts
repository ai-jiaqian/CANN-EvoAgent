import { describe, expect, it } from "vitest";
import {
  parseInbound,
  PROTOCOL_VERSION,
  serialize,
  WireError,
} from "../src/wire.js";

describe("wire", () => {
  it("accepts a versioned start frame", () => {
    expect(
      parseInbound(
        '{"protocol_version":1,"type":"start_episode","episode_id":"e","request":{}}',
      ).type,
    ).toBe("start_episode");
  });
  it.each([
    "not json",
    '{"protocol_version":2,"type":"cancel","episode_id":"e"}',
    '{"protocol_version":1,"type":"unknown","episode_id":"e"}',
    '{"protocol_version":1,"type":"cancel","episode_id":"e","extra":true}',
  ])("rejects %s", (line) => {
    expect(() => parseInbound(line)).toThrow(WireError);
  });
  it("serializes only valid versioned outbound frames", () => {
    expect(
      serialize({
        protocol_version: PROTOCOL_VERSION,
        type: "worker_error",
        episode_id: "e",
        stage: "x",
        message: "y",
      }),
    ).toContain("worker_error");
  });
});
