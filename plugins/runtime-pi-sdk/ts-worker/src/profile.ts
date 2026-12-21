import type { Model } from "@earendil-works/pi-ai";

/**
 * Canonical Python-to-Worker profile wire shape.
 *
 * This is deliberately the complete JSON shape emitted by
 * ``OpenAiCompatibleProfile.model_dump(mode="json")``.  Every stable
 * deployment identity and behavior field is parsed and returned; no accepted
 * field is silently ignored.  ``auth_mode: "none"`` is the canonical keyless
 * spelling and requires a null credential_id.
 */
export type OpenAiCompatibleProfile = {
  schema_version: 1;
  profile_id: string;
  provider: {
    schema_version: 1;
    id: string;
    api: "openai-completions";
    base_url: string;
    auth_mode: "bearer" | "none";
    credential_id: string | null;
    auth_header: boolean;
    allowed_nonsecret_headers: Record<string, string>;
    /** Non-secret request-body merge fields (for example OpenRouter routing). */
    request_body_extension: Record<string, unknown> | null;
  };
  model: {
    schema_version: 1;
    id: string;
    input: ["text"];
    context_window: number;
    max_tokens: number;
    reasoning: boolean;
    thinking_level: "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
    compat: {
      schema_version: 1;
      supports_developer_role: boolean;
      supports_reasoning_effort: boolean;
      supports_usage_in_streaming: boolean;
      max_tokens_field: "max_tokens" | "max_completion_tokens";
      thinking_format: "openai" | "qwen-chat-template" | "qwen" | "deepseek";
      requires_reasoning_content_on_assistant_messages: boolean;
      supports_strict_mode: boolean;
    };
    cost: {
      schema_version: 1;
      input: number;
      output: number;
      cache_read: number;
      cache_write: number;
    };
  };
  transport: {
    schema_version: 1;
    raw_transport_logging: "required";
    capture_semantics: "decoded_entity";
    request_timeout_seconds: number;
    max_retries: number;
    max_request_bytes: number;
    max_response_bytes: number;
    redirect_policy: "same-origin-only" | "none";
  };
  session: {
    schema_version: 1;
    fresh_session: "required";
    compaction: "disabled" | "auto";
    compaction_reserve_tokens: number;
    compaction_keep_recent_tokens: number;
    max_compactions_per_episode: number | null;
    pi_auto_retry: "disabled" | "enabled";
    builtins: "disabled";
    extensions: "disabled";
  };
  generation: {
    schema_version: 1;
    temperature: number;
    seed_mode: "payload-hook" | "unsupported";
    thinking_enabled: boolean;
    thinking_level: "low" | "high" | "max" | null;
  };
};

/**
 * Credential-like substrings disqualifying a header name (case-insensitive),
 * kept exactly symmetric with the Python profile validator: any name
 * suggesting auth, cookie, token, key, secret, session or security material
 * is rejected, while explicitly non-secret scenario/user-agent style names
 * stay allowed.
 */
const CREDENTIAL_LIKE_HEADER_MARKERS = [
  "auth",
  "cookie",
  "token",
  "key",
  "secret",
  "session",
  "security",
];
/** RFC 9110 token characters; anything else is not a valid header name. */
const HEADER_NAME_PATTERN = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
/** Lower-snake non-secret extension key names, symmetric with Python. */
const EXTENSION_KEY_PATTERN = /^[a-z][a-z0-9_]{0,63}$/;

/** Deep JSON-only check: the extension must survive exact serialization. */
function jsonValue(value: unknown, field: string): void {
  if (value === null) return;
  switch (typeof value) {
    case "boolean":
    case "string":
      return;
    case "number":
      if (!Number.isFinite(value))
        throw new Error(`config: ${field} must be a finite number`);
      return;
    case "object": {
      if (Array.isArray(value)) {
        for (const [index, item] of value.entries())
          jsonValue(item, `${field}[${index}]`);
        return;
      }
      for (const [key, item] of Object.entries(value as object))
        jsonValue(item, `${field}.${key}`);
      return;
    }
    default:
      throw new Error(`config: ${field} must be JSON-serializable`);
  }
}

function requestBodyExtension(value: unknown): Record<string, unknown> | null {
  if (value === null) return null;
  const result = object(value, "provider.request_body_extension");
  for (const [name, content] of Object.entries(result)) {
    if (!EXTENSION_KEY_PATTERN.test(name))
      throw new Error(
        `config: provider.request_body_extension.${name} is not a safe name`,
      );
    const lowered = name.toLowerCase();
    if (
      CREDENTIAL_LIKE_HEADER_MARKERS.some((marker) => lowered.includes(marker))
    )
      throw new Error(
        `config: provider.request_body_extension.${name} is forbidden`,
      );
    jsonValue(content, `provider.request_body_extension.${name}`);
  }
  return result;
}

function object(value: unknown, field: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value))
    throw new Error(`config: ${field} must be an object`);
  return value as Record<string, unknown>;
}
function string(value: unknown, field: string): string {
  if (typeof value !== "string" || value.length === 0)
    throw new Error(`config: ${field} must be a non-empty string`);
  return value;
}
function positive(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value <= 0)
    throw new Error(`config: ${field} must be a positive integer`);
  return value;
}
function finite(
  value: unknown,
  field: string,
  minimum?: number,
  maximum?: number,
): number {
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    (minimum !== undefined && value < minimum) ||
    (maximum !== undefined && value > maximum)
  )
    throw new Error(`config: ${field} is invalid`);
  return value;
}
function nonnegative(value: unknown, field: string): number {
  return finite(value, field, 0);
}
function bool(value: unknown, field: string): boolean {
  if (typeof value !== "boolean")
    throw new Error(`config: ${field} must be boolean`);
  return value;
}
function literal<T extends string | number>(
  value: unknown,
  accepted: readonly T[],
  field: string,
): T {
  if (!accepted.includes(value as T))
    throw new Error(`config: ${field} is invalid`);
  return value as T;
}
function exact(
  value: Record<string, unknown>,
  keys: readonly string[],
  field: string,
): void {
  for (const key of Object.keys(value))
    if (!keys.includes(key)) throw new Error(`config: unknown ${field}.${key}`);
  for (const key of keys)
    if (!(key in value)) throw new Error(`config: missing ${field}.${key}`);
}
function version(value: unknown, field: string): 1 {
  if (value !== 1)
    throw new Error(`config: unsupported ${field}.schema_version`);
  return 1;
}
function headers(value: unknown): Record<string, string> {
  const result = object(value, "provider.allowed_nonsecret_headers");
  for (const [name, content] of Object.entries(result)) {
    if (!HEADER_NAME_PATTERN.test(name))
      throw new Error(
        `config: provider.allowed_nonsecret_headers.${name} is not a valid HTTP token`,
      );
    const lowered = name.toLowerCase();
    if (
      CREDENTIAL_LIKE_HEADER_MARKERS.some((marker) => lowered.includes(marker))
    )
      throw new Error(
        `config: provider.allowed_nonsecret_headers.${name} is forbidden`,
      );
    string(content, `provider.allowed_nonsecret_headers.${name}`);
  }
  return result as Record<string, string>;
}

/** Validates the non-secret v1 profile without dropping any wire semantics. */
export function parseOpenAiCompatibleProfile(
  value: unknown,
): OpenAiCompatibleProfile {
  const root = object(value, "profile");
  exact(
    root,
    [
      "schema_version",
      "profile_id",
      "provider",
      "model",
      "transport",
      "session",
      "generation",
    ],
    "profile",
  );
  const provider = object(root.provider, "provider");
  exact(
    provider,
    [
      "schema_version",
      "id",
      "api",
      "base_url",
      "auth_mode",
      "credential_id",
      "auth_header",
      "allowed_nonsecret_headers",
      "request_body_extension",
    ],
    "provider",
  );
  const baseUrl = string(provider.base_url, "provider.base_url");
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(baseUrl);
  } catch {
    throw new Error("config: provider.base_url must be an absolute URL");
  }
  if (
    !["http:", "https:"].includes(parsedUrl.protocol) ||
    parsedUrl.username ||
    parsedUrl.password ||
    parsedUrl.search ||
    parsedUrl.hash
  )
    throw new Error(
      "config: provider.base_url must not contain credentials, query, or fragment",
    );
  const authMode = literal(
    provider.auth_mode,
    ["bearer", "none"] as const,
    "provider.auth_mode",
  );
  const credentialId = provider.credential_id;
  if (credentialId !== null && typeof credentialId !== "string")
    throw new Error("config: provider.credential_id must be a string or null");
  if (
    (authMode === "bearer" &&
      (!credentialId || !bool(provider.auth_header, "provider.auth_header"))) ||
    (authMode === "none" &&
      (credentialId !== null ||
        bool(provider.auth_header, "provider.auth_header")))
  )
    throw new Error("config: provider auth fields are inconsistent");

  const model = object(root.model, "model");
  exact(
    model,
    [
      "schema_version",
      "id",
      "input",
      "context_window",
      "max_tokens",
      "reasoning",
      "thinking_level",
      "compat",
      "cost",
    ],
    "model",
  );
  if (
    !Array.isArray(model.input) ||
    model.input.length !== 1 ||
    model.input[0] !== "text"
  )
    throw new Error("config: model.input must be [text]");
  const contextWindow = positive(model.context_window, "model.context_window");
  const maxTokens = positive(model.max_tokens, "model.max_tokens");
  if (maxTokens > contextWindow)
    throw new Error("config: model.max_tokens must not exceed context_window");
  const compat = object(model.compat, "model.compat");
  exact(
    compat,
    [
      "schema_version",
      "supports_developer_role",
      "supports_reasoning_effort",
      "supports_usage_in_streaming",
      "max_tokens_field",
      "thinking_format",
      "requires_reasoning_content_on_assistant_messages",
      "supports_strict_mode",
    ],
    "model.compat",
  );
  const cost = object(model.cost, "model.cost");
  exact(
    cost,
    ["schema_version", "input", "output", "cache_read", "cache_write"],
    "model.cost",
  );

  const transport = object(root.transport, "transport");
  exact(
    transport,
    [
      "schema_version",
      "raw_transport_logging",
      "capture_semantics",
      "request_timeout_seconds",
      "max_retries",
      "max_request_bytes",
      "max_response_bytes",
      "redirect_policy",
    ],
    "transport",
  );
  const maxRetries = finite(
    transport.max_retries,
    "transport.max_retries",
    0,
    10,
  );
  if (!Number.isSafeInteger(maxRetries))
    throw new Error(
      "config: transport.max_retries must be an integer from 0 to 10",
    );
  const session = object(root.session, "session");
  exact(
    session,
    [
      "schema_version",
      "fresh_session",
      "compaction",
      "compaction_reserve_tokens",
      "compaction_keep_recent_tokens",
      "max_compactions_per_episode",
      "pi_auto_retry",
      "builtins",
      "extensions",
    ],
    "session",
  );
  const generation = object(root.generation, "generation");
  exact(
    generation,
    [
      "schema_version",
      "temperature",
      "seed_mode",
      "thinking_enabled",
      "thinking_level",
    ],
    "generation",
  );
  const compaction = literal(
    session.compaction,
    ["disabled", "auto"] as const,
    "session.compaction",
  );
  const compactionReserveTokens = positive(
    session.compaction_reserve_tokens,
    "session.compaction_reserve_tokens",
  );
  const compactionKeepRecentTokens = positive(
    session.compaction_keep_recent_tokens,
    "session.compaction_keep_recent_tokens",
  );
  const maxCompactionsPerEpisode =
    session.max_compactions_per_episode === null
      ? null
      : positive(
          session.max_compactions_per_episode,
          "session.max_compactions_per_episode",
        );
  if (maxCompactionsPerEpisode !== null && maxCompactionsPerEpisode > 8)
    throw new Error(
      "config: session.max_compactions_per_episode must be at most 8",
    );
  if (compaction === "auto") {
    if (compactionReserveTokens < Math.min(maxTokens, 4096))
      throw new Error(
        "config: auto compaction reserve must leave at least 4096 useful output tokens",
      );
    if (compactionReserveTokens >= contextWindow)
      throw new Error(
        "config: auto compaction reserve must be smaller than context_window",
      );
    if (compactionKeepRecentTokens >= contextWindow - compactionReserveTokens)
      throw new Error(
        "config: auto compaction keep_recent must fit below the compaction threshold",
      );
  }

  return {
    schema_version: version(root.schema_version, "profile"),
    profile_id: string(root.profile_id, "profile_id"),
    provider: {
      schema_version: version(provider.schema_version, "provider"),
      id: string(provider.id, "provider.id"),
      api: literal(
        provider.api,
        ["openai-completions"] as const,
        "provider.api",
      ),
      base_url: baseUrl,
      auth_mode: authMode,
      credential_id: credentialId,
      auth_header: bool(provider.auth_header, "provider.auth_header"),
      allowed_nonsecret_headers: headers(provider.allowed_nonsecret_headers),
      request_body_extension: requestBodyExtension(
        provider.request_body_extension,
      ),
    },
    model: {
      schema_version: version(model.schema_version, "model"),
      id: string(model.id, "model.id"),
      input: ["text"],
      context_window: contextWindow,
      max_tokens: maxTokens,
      reasoning: bool(model.reasoning, "model.reasoning"),
      thinking_level: literal(
        model.thinking_level,
        ["minimal", "low", "medium", "high", "xhigh", "max"] as const,
        "model.thinking_level",
      ),
      compat: {
        schema_version: version(compat.schema_version, "model.compat"),
        supports_developer_role: bool(
          compat.supports_developer_role,
          "model.compat.supports_developer_role",
        ),
        supports_reasoning_effort: bool(
          compat.supports_reasoning_effort,
          "model.compat.supports_reasoning_effort",
        ),
        supports_usage_in_streaming: bool(
          compat.supports_usage_in_streaming,
          "model.compat.supports_usage_in_streaming",
        ),
        max_tokens_field: literal(
          compat.max_tokens_field,
          ["max_tokens", "max_completion_tokens"] as const,
          "model.compat.max_tokens_field",
        ),
        thinking_format: literal(
          compat.thinking_format,
          ["openai", "qwen-chat-template", "qwen", "deepseek"] as const,
          "model.compat.thinking_format",
        ),
        requires_reasoning_content_on_assistant_messages: bool(
          compat.requires_reasoning_content_on_assistant_messages,
          "model.compat.requires_reasoning_content_on_assistant_messages",
        ),
        supports_strict_mode: bool(
          compat.supports_strict_mode,
          "model.compat.supports_strict_mode",
        ),
      },
      cost: {
        schema_version: version(cost.schema_version, "model.cost"),
        input: nonnegative(cost.input, "model.cost.input"),
        output: nonnegative(cost.output, "model.cost.output"),
        cache_read: nonnegative(cost.cache_read, "model.cost.cache_read"),
        cache_write: nonnegative(cost.cache_write, "model.cost.cache_write"),
      },
    },
    transport: {
      schema_version: version(transport.schema_version, "transport"),
      raw_transport_logging: literal(
        transport.raw_transport_logging,
        ["required"] as const,
        "transport.raw_transport_logging",
      ),
      capture_semantics: literal(
        transport.capture_semantics,
        ["decoded_entity"] as const,
        "transport.capture_semantics",
      ),
      request_timeout_seconds: finite(
        transport.request_timeout_seconds,
        "transport.request_timeout_seconds",
        Number.MIN_VALUE,
      ),
      max_retries: maxRetries,
      max_request_bytes: positive(
        transport.max_request_bytes,
        "transport.max_request_bytes",
      ),
      max_response_bytes: positive(
        transport.max_response_bytes,
        "transport.max_response_bytes",
      ),
      redirect_policy: literal(
        transport.redirect_policy,
        ["same-origin-only", "none"] as const,
        "transport.redirect_policy",
      ),
    },
    session: {
      schema_version: version(session.schema_version, "session"),
      fresh_session: literal(
        session.fresh_session,
        ["required"] as const,
        "session.fresh_session",
      ),
      compaction,
      compaction_reserve_tokens: compactionReserveTokens,
      compaction_keep_recent_tokens: compactionKeepRecentTokens,
      max_compactions_per_episode: maxCompactionsPerEpisode,
      pi_auto_retry: literal(
        session.pi_auto_retry,
        ["disabled", "enabled"] as const,
        "session.pi_auto_retry",
      ),
      builtins: literal(
        session.builtins,
        ["disabled"] as const,
        "session.builtins",
      ),
      extensions: literal(
        session.extensions,
        ["disabled"] as const,
        "session.extensions",
      ),
    },
    generation: {
      schema_version: version(generation.schema_version, "generation"),
      temperature: finite(
        generation.temperature,
        "generation.temperature",
        0,
        2,
      ),
      seed_mode: literal(
        generation.seed_mode,
        ["payload-hook", "unsupported"] as const,
        "generation.seed_mode",
      ),
      thinking_enabled: bool(
        generation.thinking_enabled,
        "generation.thinking_enabled",
      ),
      thinking_level:
        generation.thinking_level === null
          ? null
          : literal(
              generation.thinking_level,
              ["low", "high", "max"] as const,
              "generation.thinking_level",
            ),
    },
  };
}

export function assertOpenAiProfileModel(
  profile: OpenAiCompatibleProfile,
  model: Model<"openai-completions">,
): void {
  if (
    model.provider !== profile.provider.id ||
    model.id !== profile.model.id ||
    model.api !== "openai-completions" ||
    model.baseUrl !== profile.provider.base_url ||
    model.contextWindow !== profile.model.context_window ||
    model.maxTokens !== profile.model.max_tokens
  )
    throw new Error("model_registry: resolved model does not match profile");
}
