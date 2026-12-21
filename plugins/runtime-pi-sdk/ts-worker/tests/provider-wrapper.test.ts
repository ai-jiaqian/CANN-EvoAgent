import { describe, expect, it } from "vitest";
import { withOpenAiTapFetch } from "../src/provider-wrapper.js";

describe("OpenAI provider wrapper", () => {
  it("composes Pi payload fields while injecting seed and thinking controls", async () => {
    let observed: unknown;
    const delegate = ((
      _: unknown,
      __: unknown,
      options: {
        onPayload?: (payload: unknown, model: unknown) => Promise<unknown>;
      },
    ) => {
      void options
        .onPayload?.(
          {
            messages: [{ role: "user", content: "keep" }],
            tools: [{ type: "function" }],
            max_tokens: 9,
            chat_template_kwargs: { preserve_thinking: true },
          },
          {},
        )
        .then((payload) => {
          observed = payload;
        });
      return {};
    }) as never;
    const wrapped = withOpenAiTapFetch(delegate, () => {}, {
      requestIdPrefix: "ep:provider",
      maxTurns: 1,
      maxCompactions: 2,
      maxOutputTokens: 7,
      modelMaxTokens: 11,
      maxTokensField: "max_tokens",
      thinkingFormat: "qwen-chat-template",
      seed: 42,
      thinkingEnabled: false,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      onTurnStart: () => {},
      activeCompactionIndex: () => undefined,
      callKind: () => "agent",
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
    });
    wrapped.streamSimple({} as never, {} as never);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(observed).toEqual({
      messages: [{ role: "user", content: "keep" }],
      tools: [{ type: "function" }],
      max_tokens: 7,
      seed: 42,
      chat_template_kwargs: { preserve_thinking: true, enable_thinking: false },
    });
  });

  it("leaves DeepSeek thinking controls to pi-ai while preserving the payload", async () => {
    let observed: unknown;
    const delegate = ((
      _m: unknown,
      _c: unknown,
      options: {
        onPayload?: (payload: unknown, model: unknown) => Promise<unknown>;
      },
    ) => {
      void options
        .onPayload?.(
          {
            messages: [{ role: "user", content: "keep" }],
            tools: [{ type: "function" }],
            thinking: { type: "enabled" },
            reasoning_effort: "high",
          },
          {},
        )
        .then((payload) => {
          observed = payload;
        });
      return {};
    }) as never;
    const wrapped = withOpenAiTapFetch(delegate, () => {}, {
      requestIdPrefix: "ep:provider",
      maxTurns: 1,
      maxCompactions: 2,
      maxOutputTokens: 8192,
      modelMaxTokens: 32768,
      maxTokensField: "max_tokens",
      thinkingFormat: "deepseek",
      thinkingEnabled: true,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      onTurnStart: () => {},
      activeCompactionIndex: () => undefined,
      callKind: () => "agent",
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
    });
    wrapped.streamSimple({} as never, {} as never);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(observed).toEqual({
      messages: [{ role: "user", content: "keep" }],
      tools: [{ type: "function" }],
      thinking: { type: "enabled" },
      reasoning_effort: "high",
      max_tokens: 8192,
    });
  });

  it("compacts before dispatch instead of reducing the output cap", async () => {
    let observed: unknown;
    let compactedAt = 0;
    const delegate = ((
      _: unknown,
      __: unknown,
      options: {
        onPayload?: (payload: unknown, model: unknown) => Promise<unknown>;
      },
    ) => {
      void options
        .onPayload?.({ messages: [{ role: "user", content: "continue" }] }, {})
        .then((payload) => {
          observed = payload;
        });
      return {};
    }) as never;
    const wrapped = withOpenAiTapFetch(delegate, () => {}, {
      requestIdPrefix: "ep:provider",
      maxTurns: 1,
      maxCompactions: 2,
      maxOutputTokens: 100,
      modelMaxTokens: 100,
      contextWindow: 300,
      contextSafetyTokens: 10,
      dynamicOutputCap: true,
      lastCompactionAt: () => compactedAt,
      maxTokensField: "max_tokens",
      thinkingFormat: "openai",
      thinkingEnabled: true,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      onTurnStart: () => {},
      activeCompactionIndex: () => undefined,
      callKind: () => "agent",
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
    });
    const context = {
      messages: [
        { role: "assistant", timestamp: 10, usage: { totalTokens: 230 } },
        { role: "toolResult", content: "ok" },
      ],
    };
    expect(() => wrapped.streamSimple({} as never, context as never)).toThrow(
      "context_preflight:",
    );
    expect(wrapped.turns()).toBe(0);
    expect(observed).toBeUndefined();
    // The retained assistant usage belongs to the old, larger context.
    compactedAt = 10;
    wrapped.streamSimple({} as never, context as never);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(observed).toEqual({
      messages: [{ role: "user", content: "continue" }],
      max_tokens: 100,
    });
  });

  it("allows a bounded cap after empty preflight but never fabricates one token", () => {
    let available = 50;
    let reduced = false;
    let observed: number | undefined;
    const wrapped = withOpenAiTapFetch(
      ((_model: unknown, _context: unknown, options: { maxTokens: number }) => {
        observed = options.maxTokens;
        return {};
      }) as never,
      () => {},
      {
        requestIdPrefix: "ep:provider",
        maxCompactions: null,
        maxOutputTokens: 100,
        modelMaxTokens: 100,
        contextWindow: 1000,
        dynamicOutputCap: true,
        allowReducedOutputCap: () => reduced,
        maxTokensField: "max_tokens",
        thinkingFormat: "openai",
        thinkingEnabled: true,
        abortSignal: new AbortController().signal,
        limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
        onTurnStart: () => {},
        callKind: () => "agent",
        activeCompactionIndex: () => undefined,
        providerSession: () => ({ id: "main", kind: "main" }),
      },
    );
    const context = () => ({
      messages: [
        {
          role: "assistant",
          timestamp: 1,
          usage: { totalTokens: 1000 - available - 2 },
        },
      ],
    });
    expect(() => wrapped.streamSimple({} as never, context() as never)).toThrow(
      "context_preflight",
    );
    reduced = true;
    wrapped.streamSimple({} as never, context() as never);
    expect(observed).toBe(50);
    for (available of [1, 0, -10]) {
      expect(() =>
        wrapped.streamSimple({} as never, context() as never),
      ).toThrow("no usable output space");
    }
    expect(wrapped.turns()).toBe(1);
  });

  it("enforces the agent-turn budget before a second provider delegate", () => {
    const wrapped = withOpenAiTapFetch((() => ({})) as never, () => {}, {
      requestIdPrefix: "ep:provider",
      maxTurns: 1,
      maxCompactions: 2,
      maxOutputTokens: 7,
      modelMaxTokens: 11,
      maxTokensField: "max_tokens",
      thinkingFormat: "qwen-chat-template",
      thinkingEnabled: true,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      onTurnStart: () => {},
      activeCompactionIndex: () => undefined,
      callKind: () => "agent",
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
    });
    wrapped.streamSimple({} as never, {} as never);
    expect(() => wrapped.streamSimple({} as never, {} as never)).toThrow(
      "max_agent_turns",
    );
  });

  it("terminates before a new logical turn after unrecovered raw capture failure", async () => {
    let delegateCalls = 0;
    let providerAttempt: Promise<Response> | undefined;
    const delegate = ((
      _model: unknown,
      _context: unknown,
      options: { fetch: typeof fetch },
    ) => {
      delegateCalls += 1;
      providerAttempt = options.fetch("https://example.invalid");
      return {};
    }) as never;
    const wrapped = withOpenAiTapFetch(
      delegate,
      () => {},
      {
        requestIdPrefix: "ep:provider",
        maxTurns: 5,
        maxCompactions: 2,
        maxOutputTokens: 7,
        modelMaxTokens: 11,
        maxTokensField: "max_tokens",
        thinkingFormat: "openai",
        thinkingEnabled: true,
        abortSignal: new AbortController().signal,
        limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
        onTurnStart: () => {},
        activeCompactionIndex: () => undefined,
        callKind: () => "agent",
        providerSession: () => ({
          id: "ep:provider-session:main",
          kind: "main",
        }),
      },
      async () =>
        new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(new TextEncoder().encode("partial"));
              controller.error(new Error("socket reset"));
            },
          }),
          { status: 200 },
        ),
    );
    wrapped.streamSimple({} as never, {} as never);
    await expect(providerAttempt).rejects.toThrow("request-only evidence");

    expect(() => wrapped.streamSimple({} as never, {} as never)).toThrow(
      "request-only evidence",
    );
    expect(delegateCalls).toBe(1);
  });

  it("accounts compaction separately and reuses the Agent turn for overflow recovery", () => {
    let kind: "agent" | "compaction" = "agent";
    let recovery = false;
    let activeCompaction: number | undefined;
    const starts: string[] = [];
    const caps: number[] = [];
    const wrapped = withOpenAiTapFetch(
      ((_m: unknown, _c: unknown, options: { maxTokens: number }) => {
        caps.push(options.maxTokens);
        return {};
      }) as never,
      () => {},
      {
        requestIdPrefix: "ep:provider",
        maxTurns: 1,
        maxCompactions: 1,
        maxOutputTokens: 7,
        modelMaxTokens: 11,
        maxCompactionOutputTokens: 5,
        maxTokensField: "max_tokens",
        thinkingFormat: "qwen-chat-template",
        thinkingEnabled: true,
        abortSignal: new AbortController().signal,
        limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
        callKind: () => kind,
        providerSession: () => ({
          id: "ep:provider-session:main",
          kind: "main",
        }),
        activeCompactionIndex: () => activeCompaction,
        onTurnStart: (turn) => starts.push(`agent:${turn}`),
        onCompactionCallStart: (index) => starts.push(`compaction:${index}`),
        reuseAgentTurn: () => recovery,
        onAgentRecoveryStart: (turn) => {
          starts.push(`recovery:${turn}`);
          recovery = false;
        },
      },
    );
    wrapped.streamSimple({} as never, {} as never);
    kind = "compaction";
    activeCompaction = 1;
    wrapped.streamSimple({} as never, {} as never, { maxTokens: 8 });
    activeCompaction = undefined;
    kind = "agent";
    recovery = true;
    wrapped.streamSimple({} as never, {} as never);
    expect(caps).toEqual([7, 5, 7]);
    expect(wrapped.turns()).toBe(1);
    expect(wrapped.compactions()).toBe(1);
    expect(starts).toEqual(["agent:1", "compaction:1", "recovery:1"]);
    kind = "compaction";
    activeCompaction = 2;
    expect(() => wrapped.streamSimple({} as never, {} as never)).toThrow(
      "max_compactions_per_episode",
    );
  });

  it("namespaces multiple summarization streams under one logical compaction", () => {
    let activeCompaction: number | undefined = 1;
    const ids: string[] = [];
    const streams: Array<{ compaction: number; stream: number }> = [];
    const wrapped = withOpenAiTapFetch(
      (() => ({ result: () => new Promise(() => {}) })) as never,
      () => {},
      {
        requestIdPrefix: "ep:provider",
        maxCompactions: 1,
        maxOutputTokens: 7,
        modelMaxTokens: 11,
        maxTokensField: "max_tokens",
        thinkingFormat: "openai",
        thinkingEnabled: true,
        abortSignal: new AbortController().signal,
        limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
        onTurnStart: () => {},
        callKind: () => "compaction",
        providerSession: () => ({
          id: "ep:provider-session:main",
          kind: "main",
        }),
        activeCompactionIndex: () => activeCompaction,
        onCompactionStreamResult: (compaction, stream) => {
          streams.push({ compaction, stream });
        },
      },
    );
    const beginTurn = wrapped.tap.beginTurn.bind(wrapped.tap);
    wrapped.tap.beginTurn = (requestIdPrefix, classification) => {
      ids.push(requestIdPrefix);
      beginTurn(requestIdPrefix, classification);
    };
    const summary = {} as never;
    wrapped.streamSimple({} as never, summary);
    wrapped.streamSimple({} as never, summary);
    wrapped.streamSimple({} as never, {} as never);
    // Split-turn prefix summaries share the logical compaction index (the
    // budget unit) but get their own unique request-id namespace.
    expect(ids).toEqual([
      "ep:provider:compaction:1:stream:1",
      "ep:provider:compaction:1:stream:1",
      "ep:provider:compaction:1:stream:2",
    ]);
    expect(streams).toEqual([
      { compaction: 1, stream: 1 },
      { compaction: 1, stream: 1 },
      { compaction: 1, stream: 2 },
    ]);
    expect(wrapped.compactions()).toBe(2);
    activeCompaction = undefined;
    expect(() => wrapped.streamSimple({} as never, {} as never)).toThrow(
      "protocol: compaction stream without compaction_start",
    );
    activeCompaction = 2;
    expect(() => wrapped.streamSimple({} as never, {} as never)).toThrow(
      "max_compactions_per_episode",
    );
  });

  it("does not impose a compaction count when the profile records null", () => {
    let kind: "agent" | "compaction" = "compaction";
    let activeCompaction = 0;
    const wrapped = withOpenAiTapFetch((() => ({})) as never, () => {}, {
      requestIdPrefix: "ep:provider",
      maxCompactions: null,
      maxOutputTokens: 7,
      modelMaxTokens: 11,
      maxTokensField: "max_tokens",
      thinkingFormat: "qwen-chat-template",
      thinkingEnabled: true,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      callKind: () => kind,
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
      activeCompactionIndex: () => activeCompaction,
      onTurnStart: () => {},
    });
    for (let index = 0; index < 12; index += 1) {
      activeCompaction += 1;
      wrapped.streamSimple({} as never, {} as never);
    }
    expect(wrapped.compactions()).toBe(12);
    kind = "agent";
    wrapped.streamSimple({} as never, {} as never);
    expect(wrapped.turns()).toBe(1);
  });

  it("merges profile request-body extension fields into every payload", async () => {
    let observed: unknown;
    const delegate = ((
      _: unknown,
      __: unknown,
      options: {
        onPayload?: (payload: unknown, model: unknown) => Promise<unknown>;
      },
    ) => {
      void options
        .onPayload?.({ messages: [{ role: "user", content: "keep" }] }, {})
        .then((payload) => {
          observed = payload;
        });
      return {};
    }) as never;
    const wrapped = withOpenAiTapFetch(delegate, () => {}, {
      requestIdPrefix: "ep:provider",
      maxTurns: 1,
      maxCompactions: 2,
      maxOutputTokens: 7,
      modelMaxTokens: 11,
      maxTokensField: "max_tokens",
      thinkingFormat: "deepseek",
      thinkingEnabled: true,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      onTurnStart: () => {},
      activeCompactionIndex: () => undefined,
      callKind: () => "agent",
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
      requestBodyExtension: {
        provider: { order: ["DeepInfra"], allow_fallbacks: false },
        usage: { include: true },
      },
    });
    wrapped.streamSimple({} as never, {} as never);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(observed).toEqual({
      messages: [{ role: "user", content: "keep" }],
      provider: { order: ["DeepInfra"], allow_fallbacks: false },
      usage: { include: true },
      max_tokens: 7,
    });
  });

  it("fails closed when an extension key collides with a Pi payload field", async () => {
    let observed: Promise<unknown> | undefined;
    const delegate = ((
      _: unknown,
      __: unknown,
      options: {
        onPayload?: (payload: unknown, model: unknown) => Promise<unknown>;
      },
    ) => {
      observed = options.onPayload?.(
        { messages: [{ role: "user", content: "keep" }] },
        {},
      );
      return {};
    }) as never;
    const wrapped = withOpenAiTapFetch(delegate, () => {}, {
      requestIdPrefix: "ep:provider",
      maxTurns: 1,
      maxCompactions: 2,
      maxOutputTokens: 7,
      modelMaxTokens: 11,
      maxTokensField: "max_tokens",
      thinkingFormat: "deepseek",
      thinkingEnabled: true,
      abortSignal: new AbortController().signal,
      limits: { maxRequestBytes: 100, maxResponseBytes: 100 },
      onTurnStart: () => {},
      activeCompactionIndex: () => undefined,
      callKind: () => "agent",
      providerSession: () => ({ id: "ep:provider-session:main", kind: "main" }),
      requestBodyExtension: { messages: [] },
    });
    wrapped.streamSimple({} as never, {} as never);
    await expect(observed).rejects.toThrow(
      /request body extension collides.*"messages"/,
    );
  });
});
