import type {
  Api,
  AssistantMessage,
  Context,
  Model,
  SimpleStreamOptions,
  StreamFunction,
} from "@earendil-works/pi-ai";
import {
  TapFetch,
  type EmitRawEvent,
  type TapLimits,
  type TapTransport,
} from "./tap-fetch.js";

/**
 * Wrap the provider's existing Kimi `streamSimple` implementation rather than
 * constructing a generic Anthropic provider. Thus payload mutation, OAuth,
 * endpoint selection and retry policy remain owned by pi-provider-kimi-code.
 */
export function withKimiTapFetch(
  delegate: StreamFunction<"anthropic-messages", SimpleStreamOptions>,
  emit: EmitRawEvent,
  realFetch: typeof fetch = globalThis.fetch,
): {
  streamSimple: StreamFunction<"anthropic-messages", SimpleStreamOptions>;
  tap: TapFetch;
} {
  const tap = new TapFetch(realFetch, emit);
  return {
    tap,
    streamSimple: (model, context, options?: SimpleStreamOptions) =>
      delegate(model, context, { ...options, fetch: tap.fetch }),
  };
}

export type OpenAiTapOptions = {
  /** Python-validated stable identity prefix: <episode_id>:provider. */
  requestIdPrefix: string;
  /** Omitted means the Engine intentionally configured no Episode turn cap. */
  maxTurns?: number;
  /** Durable turns from a prior invocation of this still-open Episode. */
  initialTurns?: number;
  maxCompactions: number | null;
  maxOutputTokens: number;
  modelMaxTokens: number;
  /** Preserve the profile-pinned summary cap when agent reserve grows. */
  maxCompactionOutputTokens?: number;
  /** Frozen model context capacity. Required for dynamic caps on new profiles. */
  contextWindow?: number;
  /** Reserved room for chat-template variance and the next control message. */
  contextSafetyTokens?: number;
  /** Historical frozen profiles may retain their fixed-output behavior. */
  dynamicOutputCap?: boolean;
  /** Ignore usage from history retained across compaction. */
  lastCompactionAt?: () => number;
  onContextPressure?: () => void;
  /** One dispatch after Pi found no history to compact. */
  allowReducedOutputCap?: () => boolean;
  maxTokensField: "max_tokens" | "max_completion_tokens";
  thinkingFormat: "openai" | "qwen-chat-template" | "qwen" | "deepseek";
  seed?: number;
  thinkingEnabled: boolean;
  /** Worker cancellation/deadline signal, composed with Pi's per-turn signal. */
  abortSignal: AbortSignal;
  limits: TapLimits;
  /** Profile transport enforcement: request timeout and redirect policy. */
  transport?: TapTransport;
  onTurnStart: (turn: number) => void;
  /** Pi emits compaction_start before invoking the summarization stream. */
  callKind: () => "agent" | "compaction";
  /**
   * The worker-owned logical compaction index from Pi's compaction_start
   * event. One logical compaction can drive several summarization streams
   * (split-turn prefix summaries, in-call retries), so this — not a local
   * stream counter — is the compaction identity and budget unit.
   */
  activeCompactionIndex: () => number | undefined;
  /**
   * Observes each compaction summarization stream's finalized assistant
   * message so the worker can reconcile Usage per stream. A stream that
   * failed (rejection, or an error/aborted stopReason — Pi retries it as a
   * new attempt of the same logical stream) is not reconciled; Pi's
   * compaction then fails, or its retry succeeds and the failed stream's
   * captured response is billed explicit zero by the usage sweep.
   */
  onCompactionStreamResult?: (
    compaction: number,
    stream: number,
    message: Promise<AssistantMessage>,
  ) => void;
  /** Active Pi Session; orthogonal to the globally monotonic call index. */
  providerSession: () => {
    id: string;
    kind: "main" | "subagent";
  };
  onCompactionCallStart?: (compaction: number) => void;
  /** Overflow recovery retries the same logical Agent turn after compaction. */
  reuseAgentTurn?: () => boolean;
  onAgentRecoveryStart?: (turn: number) => void;
  /** A successful terminal Task tool can stop before another provider turn. */
  shouldStop?: () => boolean;
  /** The hard turn limit is a stable between-turn stop, not transport failure. */
  onTurnLimit?: () => void;
  /**
   * Profile-pinned non-secret fields merged into every request body (for
   * example OpenRouter provider routing and usage accounting). A key that
   * collides with a Pi-owned payload field fails closed.
   */
  requestBodyExtension?: Record<string, unknown>;
};

/**
 * Return the provider-reported total context after the latest assistant turn,
 * plus a safe upper bound for messages appended since then.
 *
 * `usage.totalTokens` is the provider's own token accounting, not a character
 * estimate.  The trailing messages do not yet have provider accounting, so we
 * charge their UTF-8 byte length (one byte can always be represented by at
 * most one byte-level tokenizer token) and leave an explicit safety reserve
 * for the server chat template.  This intentionally biases toward compaction
 * rather than risking a context-window rejection.
 */
function contextTokenUpperBound(
  context: Context,
  compactedAt: number,
): number | undefined {
  for (let index = context.messages.length - 1; index >= 0; index -= 1) {
    const message = context.messages[index];
    if (message.role !== "assistant" || !("usage" in message)) continue;
    if (message.timestamp <= compactedAt) return undefined;
    const usage = message.usage;
    if (
      !usage ||
      !Number.isSafeInteger(usage.totalTokens) ||
      usage.totalTokens <= 0
    )
      continue;
    const trailing = JSON.stringify(context.messages.slice(index + 1));
    return usage.totalTokens + Buffer.byteLength(trailing, "utf8");
  }
  return undefined;
}

function resolveAgentMaxTokens(
  context: Context,
  config: OpenAiTapOptions,
): number {
  const configured = Math.min(config.maxOutputTokens, config.modelMaxTokens);
  if (!config.dynamicOutputCap || !config.contextWindow) return configured;
  const inputUpperBound = contextTokenUpperBound(
    context,
    config.providerSession().kind === "main"
      ? (config.lastCompactionAt?.() ?? 0)
      : 0,
  );
  if (inputUpperBound === undefined) return configured;
  const safety = config.contextSafetyTokens ?? 0;
  const available = config.contextWindow - inputUpperBound - safety;
  // Child sessions retain their historical cap; the main Session owns compaction.
  if (config.providerSession().kind === "subagent")
    return Math.max(1, Math.min(configured, available));
  if (available < configured && config.allowReducedOutputCap?.()) {
    if (available <= 1)
      throw new Error(
        "budget: no usable output space after compaction preflight",
      );
    return Math.min(configured, available);
  }
  if (available < configured) {
    config.onContextPressure?.();
    throw new Error(
      "context_preflight: compact before the next provider request",
    );
  }
  return configured;
}

/**
 * Preserves Pi's complete generated payload and augments only approved fields.
 * `onPayload` replacement is merged, never reconstructed, so messages, tools,
 * max tokens, and Pi compatibility metadata cannot be dropped.
 */
export function withOpenAiTapFetch(
  delegate: StreamFunction<"openai-completions", SimpleStreamOptions>,
  emit: EmitRawEvent,
  config: OpenAiTapOptions,
  realFetch: typeof fetch = globalThis.fetch,
): {
  streamSimple: StreamFunction<"openai-completions", SimpleStreamOptions>;
  tap: TapFetch;
  turns: () => number;
  compactions: () => number;
} {
  const tap = new TapFetch(
    realFetch,
    emit,
    undefined,
    config.limits,
    config.transport ?? {},
    true,
  );
  let turns = config.initialTurns ?? 0;
  /** Compaction summarization streams, counted for diagnostics only. */
  let compactions = 0;
  /** Logical compaction owning the current stream sequence. */
  let compactionIndex: number | undefined;
  /** 1-based summarization stream sequence within the logical compaction. */
  let compactionStream = 0;
  let nextSummaryStream = 0;
  let summaryStreams = new WeakMap<Context, number>();
  return {
    tap,
    turns: () => turns,
    compactions: () => compactions,
    streamSimple: (model, context, options?: SimpleStreamOptions) => {
      const callKind = config.callKind();
      const providerSession = config.providerSession();
      let callIndex: number;
      let callMaxTokens: number;
      if (callKind === "agent") {
        if (config.shouldStop?.())
          throw new Error("submit: accepted terminal tool result");
        const reuseTurn = config.reuseAgentTurn?.() ?? false;
        if (
          !reuseTurn &&
          config.maxTurns !== undefined &&
          turns >= config.maxTurns
        ) {
          config.onTurnLimit?.();
          throw new Error("budget: max_agent_turns exhausted");
        }
        callMaxTokens = resolveAgentMaxTokens(context, config);
        if (reuseTurn) {
          if (turns < 1)
            throw new Error(
              "protocol: compaction recovery has no Agent turn to resume",
            );
          callIndex = turns;
        } else {
          callIndex = ++turns;
        }
        tap.beginTurn(`${config.requestIdPrefix}:${callIndex}`, {
          callKind,
          callIndex,
          providerSessionId: providerSession.id,
          providerSessionKind: providerSession.kind,
        });
        if (reuseTurn) config.onAgentRecoveryStart?.(callIndex);
        else config.onTurnStart(callIndex);
      } else {
        callMaxTokens = Math.min(
          options?.maxTokens ?? config.maxOutputTokens,
          config.modelMaxTokens,
          config.maxCompactionOutputTokens ?? config.modelMaxTokens,
        );
        const active = config.activeCompactionIndex();
        if (active === undefined)
          throw new Error(
            "protocol: compaction stream without compaction_start",
          );
        if (config.maxCompactions !== null && active > config.maxCompactions)
          throw new Error("budget: max_compactions_per_episode exhausted");
        // One logical Pi compaction may invoke several summarization streams
        // (split-turn prefix summaries, in-call retries). Every stream shares
        // the worker-owned logical compaction index — the budget unit — and
        // gets its own :stream:<n> request namespace so wire request ids stay
        // unique and per-stream raw/Usage evidence stays attributable.
        if (active !== compactionIndex) {
          compactionIndex = active;
          compactionStream = 0;
          summaryStreams = new WeakMap();
          nextSummaryStream = 0;
        }
        // Pi completeSummarization closes over one Context for all retries.
        // Split summaries use separate Context objects even with equal text.
        let streamIndex = summaryStreams.get(context);
        if (streamIndex === undefined) {
          streamIndex = ++nextSummaryStream;
          summaryStreams.set(context, streamIndex);
          compactions += 1;
        }
        compactionStream = streamIndex;
        callIndex = active;
        tap.beginTurn(
          `${config.requestIdPrefix}:compaction:${callIndex}:stream:${compactionStream}`,
          {
            callKind,
            callIndex,
            providerSessionId: providerSession.id,
            providerSessionKind: providerSession.kind,
          },
        );
        config.onCompactionCallStart?.(callIndex);
      }
      const inheritedPayload = options?.onPayload;
      const signals = [options?.signal, config.abortSignal].filter(
        (signal): signal is AbortSignal => signal !== undefined,
      );
      const signal =
        signals.length === 1 ? signals[0] : AbortSignal.any(signals);
      const stream = delegate(model, context, {
        ...options,
        signal,
        fetch: tap.fetch,
        // Session-level retry owns the one Profile budget. Passing zero here
        // prevents an N x N retry multiplication while TapFetch still records
        // every Session-created attempt.
        maxRetries: 0,
        maxTokens: callMaxTokens,
        onPayload: async (payload, payloadModel) => {
          const inherited = await inheritedPayload?.(payload, payloadModel);
          const complete = inherited === undefined ? payload : inherited;
          if (
            typeof complete !== "object" ||
            complete === null ||
            Array.isArray(complete)
          )
            throw new Error(
              "provider_schema: Pi OpenAI payload must be an object",
            );
          const current = complete as Record<string, unknown>;
          const extension = config.requestBodyExtension ?? {};
          for (const key of Object.keys(extension)) {
            if (key in current)
              throw new Error(
                `provider_schema: request body extension collides with Pi payload field ${JSON.stringify(key)}`,
              );
          }
          const result: Record<string, unknown> = {
            ...current,
            ...extension,
            ...(config.seed === undefined ? {} : { seed: config.seed }),
            [config.maxTokensField]: callMaxTokens,
          };
          if (config.thinkingFormat === "qwen-chat-template") {
            const kwargs = current.chat_template_kwargs;
            if (
              kwargs !== undefined &&
              (typeof kwargs !== "object" ||
                kwargs === null ||
                Array.isArray(kwargs))
            )
              throw new Error(
                "provider_schema: chat_template_kwargs must be an object",
              );
            result.chat_template_kwargs = {
              ...(kwargs as Record<string, unknown> | undefined),
              enable_thinking: config.thinkingEnabled,
            };
          }
          return result;
        },
      });
      if (callKind === "compaction")
        config.onCompactionStreamResult?.(
          callIndex,
          compactionStream,
          stream.result(),
        );
      return stream;
    },
  };
}

/** K3 must never silently fall back to the provider's OpenAI wire protocol. */
export function assertKimiAnthropicModel(model: Model<Api>): void {
  if (
    model.provider !== "kimi-coding" ||
    model.id !== "k3" ||
    model.api !== "anthropic-messages"
  ) {
    throw new Error("M4 requires kimi-coding/k3 over anthropic-messages");
  }
}
