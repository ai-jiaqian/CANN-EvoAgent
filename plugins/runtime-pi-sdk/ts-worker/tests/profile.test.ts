import { describe, expect, it } from "vitest";
import {
  assertOpenAiProfileModel,
  parseOpenAiCompatibleProfile,
} from "../src/profile.js";

// Exact canonical shape emitted by Python OpenAiCompatibleProfile.model_dump(mode="json").
const profile = {
  schema_version: 1,
  profile_id: "vllm-test-v1",
  provider: {
    schema_version: 1,
    id: "vllm-openai",
    api: "openai-completions",
    base_url: "http://127.0.0.1:18036/v1",
    auth_mode: "bearer",
    credential_id: "test-only",
    auth_header: true,
    allowed_nonsecret_headers: { "x-deployment": "test" },
    request_body_extension: null,
  },
  model: {
    schema_version: 1,
    id: "Qwen-Test",
    input: ["text"],
    context_window: 262144,
    max_tokens: 48000,
    reasoning: true,
    thinking_level: "minimal",
    compat: {
      schema_version: 1,
      supports_developer_role: false,
      supports_reasoning_effort: false,
      supports_usage_in_streaming: true,
      max_tokens_field: "max_tokens",
      thinking_format: "qwen-chat-template",
      requires_reasoning_content_on_assistant_messages: true,
      supports_strict_mode: false,
    },
    cost: {
      schema_version: 1,
      input: 0,
      output: 0,
      cache_read: 0,
      cache_write: 0,
    },
  },
  transport: {
    schema_version: 1,
    raw_transport_logging: "required",
    capture_semantics: "decoded_entity",
    request_timeout_seconds: 1800,
    max_retries: 0,
    max_request_bytes: 16,
    max_response_bytes: 32,
    redirect_policy: "same-origin-only",
  },
  session: {
    schema_version: 1,
    fresh_session: "required",
    compaction: "disabled",
    compaction_reserve_tokens: 49152,
    compaction_keep_recent_tokens: 20000,
    max_compactions_per_episode: 2,
    pi_auto_retry: "disabled",
    builtins: "disabled",
    extensions: "disabled",
  },
  generation: {
    schema_version: 1,
    temperature: 0,
    seed_mode: "payload-hook",
    thinking_enabled: true,
    thinking_level: null,
  },
};

describe("OpenAI-compatible runtime profile", () => {
  it("accepts the complete canonical Python wire profile without dropping fields", () => {
    const parsed = parseOpenAiCompatibleProfile(profile);
    expect(parsed).toEqual(profile);
    expect(() =>
      parseOpenAiCompatibleProfile({ ...profile, api_key: "secret" }),
    ).toThrow("unknown profile.api_key");
    expect(() =>
      parseOpenAiCompatibleProfile({
        ...profile,
        provider: {
          ...profile.provider,
          allowed_nonsecret_headers: { Authorization: "Bearer x" },
        },
      }),
    ).toThrow("forbidden");
    expect(
      parseOpenAiCompatibleProfile({
        ...profile,
        transport: { ...profile.transport, max_retries: 10 },
      }).transport.max_retries,
    ).toBe(10);
    for (const max_retries of [-1, 11, 1.5])
      expect(() =>
        parseOpenAiCompatibleProfile({
          ...profile,
          transport: { ...profile.transport, max_retries },
        }),
      ).toThrow("max_retries");
  });

  it("supports keyless auth as canonical none with null credential_id", () => {
    expect(
      parseOpenAiCompatibleProfile({
        ...profile,
        provider: {
          ...profile.provider,
          auth_mode: "none",
          credential_id: null,
          auth_header: false,
        },
      }).provider.auth_mode,
    ).toBe("none");
    expect(() =>
      parseOpenAiCompatibleProfile({
        ...profile,
        provider: { ...profile.provider, auth_mode: "keyless" },
      }),
    ).toThrow("auth_mode");
  });

  it("accepts bounded auto compaction and rejects unsafe reserves", () => {
    const session = { ...profile.session, compaction: "auto" };
    expect(
      parseOpenAiCompatibleProfile({ ...profile, session }).session.compaction,
    ).toBe("auto");
    expect(() =>
      parseOpenAiCompatibleProfile({
        ...profile,
        session: { ...session, compaction_reserve_tokens: 4095 },
      }),
    ).toThrow("leave at least 4096");
    expect(() =>
      parseOpenAiCompatibleProfile({
        ...profile,
        session: { ...session, max_compactions_per_episode: 9 },
      }),
    ).toThrow("at most 8");
  });

  it("accepts audited unlimited auto compaction", () => {
    const parsed = parseOpenAiCompatibleProfile({
      ...profile,
      session: {
        ...profile.session,
        compaction: "auto",
        max_compactions_per_episode: null,
      },
    });
    expect(parsed.session.max_compactions_per_episode).toBeNull();
  });

  it("accepts explicit Pi Session auto retry while preserving disabled frozen profiles", () => {
    expect(
      parseOpenAiCompatibleProfile({
        ...profile,
        session: { ...profile.session, pi_auto_retry: "enabled" },
      }).session.pi_auto_retry,
    ).toBe("enabled");
    expect(parseOpenAiCompatibleProfile(profile).session.pi_auto_retry).toBe(
      "disabled",
    );
  });

  it("accepts the DeepSeek thinking wire format", () => {
    const parsed = parseOpenAiCompatibleProfile({
      ...profile,
      model: {
        ...profile.model,
        compat: { ...profile.model.compat, thinking_format: "deepseek" },
      },
    });
    expect(parsed.model.compat.thinking_format).toBe("deepseek");
  });

  it("preserves OpenAI max reasoning as an explicit profile contract", () => {
    const parsed = parseOpenAiCompatibleProfile({
      ...profile,
      model: {
        ...profile.model,
        thinking_level: "max",
        compat: {
          ...profile.model.compat,
          supports_reasoning_effort: true,
          max_tokens_field: "max_completion_tokens",
          thinking_format: "openai",
        },
      },
    });
    expect(parsed.model.thinking_level).toBe("max");
    expect(parsed.model.compat.thinking_format).toBe("openai");
    expect(parsed.model.compat.max_tokens_field).toBe("max_completion_tokens");
  });

  it("fails closed if Pi resolves a different registered model", () => {
    const parsed = parseOpenAiCompatibleProfile(profile);
    const model = {
      id: "other",
      provider: "vllm-openai",
      api: "openai-completions",
      baseUrl: profile.provider.base_url,
      contextWindow: 262144,
      maxTokens: 48000,
    };
    expect(() => assertOpenAiProfileModel(parsed, model as never)).toThrow(
      "model_registry",
    );
  });

  it("validates the provider request-body extension contract", () => {
    const extension = {
      provider: { order: ["DeepInfra"], allow_fallbacks: false },
      usage: { include: true },
    };
    const parsed = parseOpenAiCompatibleProfile({
      ...profile,
      provider: { ...profile.provider, request_body_extension: extension },
    });
    expect(parsed.provider.request_body_extension).toEqual(extension);
    expect(
      parseOpenAiCompatibleProfile(profile).provider.request_body_extension,
    ).toBeNull();
    for (const bad of [
      { "X-Provider": {} },
      { api_key: "sk-test" },
      { session_id: "x" },
    ])
      expect(() =>
        parseOpenAiCompatibleProfile({
          ...profile,
          provider: { ...profile.provider, request_body_extension: bad },
        }),
      ).toThrow("request_body_extension");
    expect(() =>
      parseOpenAiCompatibleProfile({
        ...profile,
        provider: {
          ...profile.provider,
          request_body_extension: { usage: { include: Number.NaN } },
        },
      }),
    ).toThrow("finite");
  });
});
