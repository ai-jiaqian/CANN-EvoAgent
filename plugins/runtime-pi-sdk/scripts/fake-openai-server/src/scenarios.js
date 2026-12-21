/**
 * Deterministic scenario payloads for the fake OpenAI Chat Completions server.
 *
 * Every scenario produces byte-identical output for byte-identical input on a
 * freshly started server: fixed `created` timestamp, fixed token counts, fixed
 * delta splits, and request IDs derived from a per-server monotonic sequence.
 * Nothing here uses randomness or wall-clock time (except the deliberately
 * delayed `slow-stream` scenario, whose delay is a fixed configured constant).
 *
 * SSE wire shape follows the OpenAI Chat Completions chunk schema used by vLLM:
 *   data: {"id":...,"object":"chat.completion.chunk","created":...,"model":...,
 *          "choices":[{"index":0,"delta":{...},"finish_reason":null}]}\n\n
 *   ...
 *   data: {"id":...,"choices":[],"usage":{...}}\n\n        (only when requested)
 *   data: [DONE]\n\n
 */

/** Fixed Unix timestamp used in every completion/chunk for determinism. */
export const CREATED = 1700000000;
export const FALLBACK_MODEL = "fake-openai-model";

export const TEXT_PIECES = [
  "Hello",
  " from",
  " the",
  " fake",
  " OpenAI",
  " server.",
];
export const TEXT_FULL = TEXT_PIECES.join("");
export const USAGE_TEXT = {
  prompt_tokens: 11,
  completion_tokens: 6,
  total_tokens: 17,
};

export const REASONING_PIECES = ["Let", " me", " think."];
export const REASONING_FULL = REASONING_PIECES.join("");
export const REASONING_ANSWER_PIECES = ["The", " answer", " is", " 42."];
export const REASONING_ANSWER_FULL = REASONING_ANSWER_PIECES.join("");
export const USAGE_REASONING = {
  prompt_tokens: 13,
  completion_tokens: 7,
  total_tokens: 20,
  completion_tokens_details: { reasoning_tokens: 3 },
};

export const TOOL_CALL_ID = "call_fake_0001";
export const TOOL_FALLBACK_NAME = "exec_command";
export const TOOL_ARGUMENT_FRAGMENTS = [
  '{"command":"echo ',
  "hello",
  " world",
  '"}',
];
export const TOOL_ARGUMENTS_FULL = TOOL_ARGUMENT_FRAGMENTS.join("");
export const TOOL_RESULT_ACK = "Tool result acknowledged.";
export const USAGE_TOOL = {
  prompt_tokens: 21,
  completion_tokens: 12,
  total_tokens: 33,
};
export const USAGE_TOOL_CONTINUATION = {
  prompt_tokens: 34,
  completion_tokens: 5,
  total_tokens: 39,
};

export const USAGE_CACHED = {
  prompt_tokens: 1024,
  completion_tokens: 9,
  total_tokens: 1033,
  prompt_tokens_details: { cached_tokens: 512 },
};

export const SCENARIO_NAMES = [
  "text",
  "length",
  "length-then-text",
  "reasoning",
  "tool-args",
  "cannbot-subagent",
  "cannbot-subagent-timeout",
  "cannbot-out-of-order",
  "cannbot-workflow-submit",
  "cannbot-full-v2-repeat-submit",
  "cannbot-flash-review-submit",
  "cannbot-parallel-subagents",
  "cannbot-subagent-429-then-text",
  "cannbot-native-read",
  "cannbot-native-escape",
  "usage-cached",
  "error-429",
  "error-429-then-text",
  "error-401",
  "error-500",
  "error-503",
  "context-overflow-compact-retry",
  "context-overflow-compact-retry-continue",
  "context-preflight",
  "threshold-split-compaction",
  "threshold-compact-redirect",
  "threshold-compact-missing-usage-then-summary",
  "threshold-compact-fetch-failure-then-summary",
  "slow-stream",
  "disconnect",
  "disconnect-then-text",
  "connect-failure-twice-then-text",
  "sse-upstream-error-then-text",
  "sse-upstream-error-glued-then-text",
  "partial-tool-sse-error-then-tool",
  "partial-tool-disconnect-then-tool",
  "malformed-sse",
  "missing-usage",
  "missing-usage-then-text",
  "missing-usage-no-done-then-text",
  "missing-usage-no-done",
  "duplicate-terminal",
  "redirect-same-origin",
  "redirect-cross-origin",
];

/** Same-origin redirect target served as the plain `text` scenario. */
export const REDIRECT_TARGET_PATH = "/v1/chat/completions-redirected";
/** Cross-origin redirect target; a compliant client must never dispatch to it. */
export const CROSS_ORIGIN_REDIRECT_URL =
  "http://127.0.0.1:9/v1/chat/completions";

const SCENARIO_SET = new Set(SCENARIO_NAMES);
export function isScenario(name) {
  return SCENARIO_SET.has(name);
}

function chunkBase(ctx) {
  return {
    id: ctx.id,
    object: "chat.completion.chunk",
    created: CREATED,
    model: ctx.model,
  };
}
function choiceChunk(ctx, delta, finishReason) {
  return {
    ...chunkBase(ctx),
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  };
}
function usageChunk(ctx, usage) {
  return { ...chunkBase(ctx), choices: [], usage };
}
function completion(ctx, message, finishReason, usage) {
  return {
    id: ctx.id,
    object: "chat.completion",
    created: CREATED,
    model: ctx.model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", ...message },
        finish_reason: finishReason,
      },
    ],
    usage,
  };
}

function sendJson(res, status, value, headers = {}) {
  const body = Buffer.from(JSON.stringify(value));
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": body.length,
    ...headers,
  });
  res.end(body);
}

function sseStart(ctx) {
  ctx.res.writeHead(200, {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache",
    connection: "keep-alive",
  });
}
function sseSend(ctx, value) {
  if (!ctx.res.destroyed) ctx.res.write(`data: ${JSON.stringify(value)}\n\n`);
}
function sseRaw(ctx, raw) {
  if (!ctx.res.destroyed) ctx.res.write(raw);
}
function sseDone(ctx) {
  sseRaw(ctx, "data: [DONE]\n\n");
  if (!ctx.res.destroyed) ctx.res.end();
}

function wantsUsage(ctx) {
  return ctx.payload.stream_options?.include_usage === true;
}

/** Stream a plain assistant text answer from fixed delta pieces. */
function streamTextPieces(ctx, pieces, finishReason, usage) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  for (const piece of pieces)
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  sseSend(ctx, choiceChunk(ctx, {}, finishReason));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, usage));
  sseDone(ctx);
}

function scenarioText(ctx) {
  if (ctx.payload.stream === true) {
    streamTextPieces(ctx, TEXT_PIECES, "stop", USAGE_TEXT);
  } else {
    sendJson(
      ctx.res,
      200,
      completion(ctx, { content: TEXT_FULL }, "stop", USAGE_TEXT),
    );
  }
}

/** A bounded output followed by a normal answer in the same Pi Session. */
function scenarioLengthThenText(ctx) {
  if (ctx.sequence === 1) {
    if (ctx.payload.stream === true) {
      streamTextPieces(ctx, ["I need", " one more", " response."], "length", {
        prompt_tokens: 13,
        completion_tokens: 6,
        total_tokens: 19,
      });
    } else {
      sendJson(
        ctx.res,
        200,
        completion(ctx, { content: "I need one more response." }, "length", {
          prompt_tokens: 13,
          completion_tokens: 6,
          total_tokens: 19,
        }),
      );
    }
    return;
  }
  scenarioText(ctx);
}

/** Always reaches the response cap; the Worker must stop its bounded loop. */
function scenarioLength(ctx) {
  if (ctx.payload.stream === true) {
    streamTextPieces(ctx, ["still", " truncated"], "length", {
      prompt_tokens: 13,
      completion_tokens: 4,
      total_tokens: 17,
    });
    return;
  }
  sendJson(
    ctx.res,
    200,
    completion(ctx, { content: "still truncated" }, "length", {
      prompt_tokens: 13,
      completion_tokens: 4,
      total_tokens: 17,
    }),
  );
}

function scenarioReasoning(ctx) {
  if (ctx.payload.stream === true) {
    sseStart(ctx);
    sseSend(ctx, choiceChunk(ctx, { role: "assistant" }, null));
    for (const piece of REASONING_PIECES)
      sseSend(ctx, choiceChunk(ctx, { reasoning_content: piece }, null));
    for (const piece of REASONING_ANSWER_PIECES)
      sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
    sseSend(ctx, choiceChunk(ctx, {}, "stop"));
    if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_REASONING));
    sseDone(ctx);
  } else {
    sendJson(
      ctx.res,
      200,
      completion(
        ctx,
        { reasoning_content: REASONING_FULL, content: REASONING_ANSWER_FULL },
        "stop",
        USAGE_REASONING,
      ),
    );
  }
}

function requestToolName(ctx) {
  const name = ctx.payload.tools?.[0]?.function?.name;
  return typeof name === "string" && name.length > 0
    ? name
    : TOOL_FALLBACK_NAME;
}

function hasToolResult(ctx) {
  return (
    Array.isArray(ctx.payload.messages) &&
    ctx.payload.messages.some(
      (m) => m !== null && typeof m === "object" && m.role === "tool",
    )
  );
}

/**
 * Two-turn tool loop in one scenario:
 *  - request without a `tool` role message -> one function call whose arguments
 *    are split across several stream chunks;
 *  - request carrying a `tool` role message (continuation) -> final text.
 */
function scenarioToolArgs(ctx) {
  if (hasToolResult(ctx)) {
    if (ctx.payload.stream === true) {
      streamTextPieces(ctx, [TOOL_RESULT_ACK], "stop", USAGE_TOOL_CONTINUATION);
    } else {
      sendJson(
        ctx.res,
        200,
        completion(
          ctx,
          { content: TOOL_RESULT_ACK },
          "stop",
          USAGE_TOOL_CONTINUATION,
        ),
      );
    }
    return;
  }
  sendToolCall(ctx);
}

/** Emit one assistant tool call for the request's first declared tool. */
function sendToolCall(ctx) {
  const name = requestToolName(ctx);
  if (ctx.payload.stream === true) {
    sseStart(ctx);
    sseSend(
      ctx,
      choiceChunk(
        ctx,
        {
          role: "assistant",
          content: null,
          tool_calls: [
            {
              index: 0,
              id: TOOL_CALL_ID,
              type: "function",
              function: { name, arguments: "" },
            },
          ],
        },
        null,
      ),
    );
    for (const fragment of TOOL_ARGUMENT_FRAGMENTS)
      sseSend(
        ctx,
        choiceChunk(
          ctx,
          { tool_calls: [{ index: 0, function: { arguments: fragment } }] },
          null,
        ),
      );
    sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
    if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
    sseDone(ctx);
  } else {
    sendJson(
      ctx.res,
      200,
      completion(
        ctx,
        {
          content: null,
          tool_calls: [
            {
              id: TOOL_CALL_ID,
              type: "function",
              function: { name, arguments: TOOL_ARGUMENTS_FULL },
            },
          ],
        },
        "tool_calls",
        USAGE_TOOL,
      ),
    );
  }
}

/** Main orchestrator -> fresh architect subagent -> main completion. */
function scenarioCannbotSubagent(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  if (!hasSubagent) {
    streamTextPieces(
      ctx,
      ["Architect completed the delegated design."],
      "stop",
      USAGE_TEXT,
    );
    return;
  }
  if (hasToolResult(ctx)) {
    streamTextPieces(ctx, ["CANNBot workflow completed."], "stop", USAGE_TEXT);
    return;
  }
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: "call_cannbot_subagent",
            type: "function",
            function: {
              name: "subagent",
              arguments: JSON.stringify({
                role: "architect",
                prompt:
                  "Create the A2 design artifacts in the Episode workspace.",
              }),
            },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
  sseDone(ctx);
}

/** Main orchestrator -> architect subagent whose first stream is a transient
 * 429; the child Session retry recovers under the same logical turn. */
function scenarioCannbotSubagent429ThenText(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  // Sequence: 1 = main tool-call turn, 2 = first child request, 3 = child
  // retry, 4 = main completion. Only the child's first attempt fails.
  if (!hasSubagent && ctx.sequence === 2) return scenarioError429(ctx);
  return scenarioCannbotSubagent(ctx);
}

/** Main orchestrator continues after one child Session reaches its request deadline. */
function scenarioCannbotSubagentTimeout(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  if (!hasSubagent) return scenarioSlowStream(ctx);
  if (hasToolResult(ctx)) {
    streamTextPieces(
      ctx,
      ["CANNBot workflow continued after child timeout."],
      "stop",
      USAGE_TEXT,
    );
    return;
  }
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: "call_cannbot_timeout_subagent",
            type: "function",
            function: {
              name: "subagent",
              arguments: JSON.stringify({
                role: "architect",
                prompt: "Exercise the child timeout evidence path.",
              }),
            },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
  sseDone(ctx);
}

function streamToolCall(ctx, id, name, args) {
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id,
            type: "function",
            function: { name, arguments: JSON.stringify(args) },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
  sseDone(ctx);
}

/** Attempt the design reviewer before the required architect. */
function scenarioCannbotOutOfOrder(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  if (!hasSubagent || hasToolResult(ctx)) {
    streamTextPieces(
      ctx,
      ["Workflow order guard observed."],
      "stop",
      USAGE_TEXT,
    );
    return;
  }
  streamToolCall(ctx, "call_cannbot_design_reviewer_first", "subagent", {
    role: "design_reviewer",
    prompt: "Review before architecture exists.",
  });
}

/** Four ordered role Sessions followed by one main-only submit. */
function scenarioCannbotWorkflowSubmit(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  if (!hasSubagent) {
    streamTextPieces(ctx, ["Delegated role completed."], "stop", USAGE_TEXT);
    return;
  }
  const roleBySequence = new Map([
    [1, "architect"],
    [3, "design_reviewer"],
    [5, "developer"],
    [7, "reviewer"],
  ]);
  const role = roleBySequence.get(ctx.sequence);
  if (role !== undefined) {
    streamToolCall(ctx, `call_cannbot_${role}`, "subagent", {
      role,
      prompt: `Complete the ${role} stage in the shared Episode workspace.`,
    });
    return;
  }
  if (ctx.sequence === 9) {
    streamToolCall(ctx, "call_cannbot_submit", "submit", {});
    return;
  }
  streamTextPieces(ctx, ["Unexpected workflow sequence."], "stop", USAGE_TEXT);
}

/** Full v2 ordered delegation -> repeated developer round -> main submit. */
function scenarioCannbotFullV2RepeatSubmit(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  const hasSubmit = tools.some((tool) => tool?.function?.name === "submit");
  if (!hasSubagent) {
    streamTextPieces(ctx, ["Delegated v2 role completed."], "stop", USAGE_TEXT);
    return;
  }
  const roleBySequence = new Map([
    [1, "architect"],
    [3, "design_reviewer"],
    [5, "developer"],
    [7, "reviewer"],
    [9, "developer"],
  ]);
  const role = roleBySequence.get(ctx.sequence);
  if (role !== undefined) {
    streamToolCall(
      ctx,
      `call_cannbot_v2_${role}_${ctx.sequence}`,
      "subagent",
      {
        role,
        prompt: `Complete the ${role} stage (sequence ${ctx.sequence}).`,
      },
    );
    return;
  }
  if (ctx.sequence === 11 && hasSubmit) {
    streamToolCall(ctx, "call_cannbot_v2_submit", "submit", {});
    return;
  }
  streamTextPieces(
    ctx,
    ["Unexpected Full v2 workflow sequence."],
    "stop",
    USAGE_TEXT,
  );
}

/** Flash primary -> repeatable reviewer Sessions -> main-only submit. */
function scenarioCannbotFlashReviewSubmit(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  if (!hasSubagent) {
    streamTextPieces(ctx, ["Flash reviewer completed."], "stop", USAGE_TEXT);
    return;
  }
  if (ctx.sequence === 1 || ctx.sequence === 3) {
    streamToolCall(
      ctx,
      `call_cannbot_flash_reviewer_${ctx.sequence}`,
      "subagent",
      {
        role: "reviewer",
        prompt: "Review the current Flash candidate independently.",
      },
    );
    return;
  }
  if (ctx.sequence === 5) {
    streamToolCall(ctx, "call_cannbot_flash_submit", "submit", {});
    return;
  }
  streamTextPieces(
    ctx,
    ["Unexpected Flash workflow sequence."],
    "stop",
    USAGE_TEXT,
  );
}

/** Main orchestrator -> two concurrently requested roles -> main completion. */
function scenarioCannbotParallelSubagents(ctx) {
  const tools = Array.isArray(ctx.payload.tools) ? ctx.payload.tools : [];
  const hasSubagent = tools.some((tool) => tool?.function?.name === "subagent");
  if (!hasSubagent) {
    streamTextPieces(ctx, ["Delegated role completed."], "stop", USAGE_TEXT);
    return;
  }
  if (hasToolResult(ctx)) {
    streamTextPieces(ctx, ["Parallel workflow completed."], "stop", USAGE_TEXT);
    return;
  }
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: "call_cannbot_architect",
            type: "function",
            function: {
              name: "subagent",
              arguments: JSON.stringify({
                role: "architect",
                prompt: "Create the A2 design.",
              }),
            },
          },
          {
            index: 1,
            id: "call_cannbot_design_reviewer",
            type: "function",
            function: {
              name: "subagent",
              arguments: JSON.stringify({
                role: "design_reviewer",
                prompt: "Review the A2 design independently.",
              }),
            },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
  sseDone(ctx);
}

/** Ask Pi's native read tool to escape the Episode workspace, then stop. */
function scenarioCannbotNativeEscape(ctx) {
  if (hasToolResult(ctx)) {
    streamTextPieces(ctx, ["Native path guard observed."], "stop", USAGE_TEXT);
    return;
  }
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: "call_cannbot_native_escape",
            type: "function",
            function: {
              name: "read",
              arguments: JSON.stringify({ path: "../../outside-secret.txt" }),
            },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
  sseDone(ctx);
}

/** Exercise one successful Pi native read through the Python Task gateway. */
function scenarioCannbotNativeRead(ctx) {
  if (hasToolResult(ctx)) {
    streamTextPieces(ctx, ["Native read completed."], "stop", USAGE_TEXT);
    return;
  }
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: "call_cannbot_native_read",
            type: "function",
            function: {
              name: "read",
              arguments: JSON.stringify({ path: "task/description.md" }),
            },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, choiceChunk(ctx, {}, "tool_calls"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TOOL));
  sseDone(ctx);
}

function scenarioUsageCached(ctx) {
  if (ctx.payload.stream === true) {
    streamTextPieces(ctx, TEXT_PIECES, "stop", USAGE_CACHED);
  } else {
    sendJson(
      ctx.res,
      200,
      completion(ctx, { content: TEXT_FULL }, "stop", USAGE_CACHED),
    );
  }
}

function scenarioError429(ctx) {
  sendJson(
    ctx.res,
    429,
    {
      error: {
        message: "Rate limit exceeded (fake deterministic response)",
        type: "rate_limit_error",
        code: "rate_limit_exceeded",
      },
    },
    { "retry-after": "1" },
  );
}

function scenarioError429ThenText(ctx) {
  if (ctx.sequence === 1) scenarioError429(ctx);
  else scenarioText(ctx);
}

function scenarioError401(ctx) {
  sendJson(ctx.res, 401, {
    error: {
      message: "Invalid API key (fake deterministic response)",
      type: "authentication_error",
      code: "invalid_api_key",
    },
  });
}

function scenarioError500(ctx) {
  sendJson(ctx.res, 500, {
    error: {
      message: "Internal fake failure (deterministic)",
      type: "server_error",
      code: "internal_error",
    },
  });
}

function scenarioError503(ctx) {
  sendJson(ctx.res, 503, {
    error: {
      message: "Fake service unavailable (deterministic)",
      type: "server_error",
      code: "service_unavailable",
    },
  });
}

/**
 * Native Pi overflow recovery sequence:
 * 1. First Agent turn emits a tool call, creating compactable history.
 * 2. Continuation receives a recognizable context-window 400.
 * 3. Pi's compaction summarization request receives a valid summary stream.
 * 4. Pi retries the continuation logical Agent turn and receives final text.
 */
function scenarioContextPreflight(ctx) {
  if (ctx.sequence === 1) return scenarioToolArgs(ctx);
  if (!ctx.payload.tools?.length) {
    return streamTextPieces(ctx, ["Keep the task and completed tool result."], "stop", {
      prompt_tokens: 100, completion_tokens: 8, total_tokens: 108,
    });
  }
  return scenarioText(ctx);
}

function scenarioContextOverflowCompactRetry(ctx) {
  if (ctx.sequence === 1) {
    scenarioToolArgs(ctx);
    return;
  }
  if (ctx.sequence === 2) {
    sendJson(ctx.res, 400, {
      error: {
        message:
          "Input length (5000) exceeds model's maximum context length (4096).",
        type: "invalid_request_error",
        code: "context_length_exceeded",
      },
    });
    return;
  }
  if (ctx.sequence === 3) {
    streamTextPieces(ctx, ["Preserve", " the", " user", " request."], "stop", {
      prompt_tokens: 40,
      completion_tokens: 4,
      total_tokens: 44,
    });
    return;
  }
  scenarioText(ctx);
}

/**
 * Same overflow recovery as `context-overflow-compact-retry`, but the
 * recovered Agent turn takes another tool action so the Episode continues
 * past the recovery. One more completed turn must still correlate its own
 * raw/Usage evidence after the willRetry replay.
 */
function scenarioContextOverflowCompactRetryContinue(ctx) {
  if (ctx.sequence === 1) {
    sendToolCall(ctx);
    return;
  }
  if (ctx.sequence === 2) {
    sendJson(ctx.res, 400, {
      error: {
        message:
          "Input length (5000) exceeds model's maximum context length (4096).",
        type: "invalid_request_error",
        code: "context_length_exceeded",
      },
    });
    return;
  }
  if (ctx.sequence === 3) {
    streamTextPieces(ctx, ["Preserve", " the", " user", " request."], "stop", {
      prompt_tokens: 40,
      completion_tokens: 4,
      total_tokens: 44,
    });
    return;
  }
  if (ctx.sequence === 4) {
    sendToolCall(ctx);
    return;
  }
  scenarioText(ctx);
}

/**
 * Threshold auto-compaction that splits the in-progress turn:
 * 1. First Agent turn emits a tool call, creating pre-turn history.
 * 2. Second turn stops at the output cap, so the Worker injects a
 *    continuation user message (a second turn start).
 * 3. Third turn's provider-reported context crosses the compaction
 *    threshold; with keep_recent_tokens=1 the cut lands on the final
 *    assistant message — mid-turn — so Pi runs TWO summarization streams
 *    (history summary + turn-prefix summary) for one logical compaction.
 * 4-5. Both summarization requests receive valid summary streams.
 */
function scenarioThresholdSplitCompaction(ctx) {
  if (ctx.sequence === 1) {
    scenarioToolArgs(ctx);
    return;
  }
  if (ctx.sequence === 2) {
    streamTextPieces(ctx, ["I need", " one more", " response."], "length", {
      prompt_tokens: 40,
      completion_tokens: 6,
      total_tokens: 46,
    });
    return;
  }
  if (ctx.sequence === 3) {
    streamTextPieces(ctx, ["Final", " answer", "."], "stop", {
      prompt_tokens: 3900,
      completion_tokens: 6,
      total_tokens: 3906,
    });
    return;
  }
  if (ctx.sequence === 4) {
    streamTextPieces(ctx, ["History", " summary", "."], "stop", {
      prompt_tokens: 3000,
      completion_tokens: 3,
      total_tokens: 3003,
    });
    return;
  }
  streamTextPieces(ctx, ["Prefix", " summary", "."], "stop", {
    prompt_tokens: 120,
    completion_tokens: 3,
    total_tokens: 123,
  });
}

/** Same text stream as `text`, but a fixed delay before every content delta. */
async function scenarioSlowStream(ctx) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  for (const piece of TEXT_PIECES) {
    await ctx.sleep(ctx.slowStreamDelayMs);
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  }
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TEXT));
  sseDone(ctx);
}

/** Emit a valid stream prefix, then reset the connection without [DONE]. */
function scenarioDisconnect(ctx) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  // Destroy only after the delta bytes are flushed, or the reset discards them.
  if (!ctx.res.destroyed) {
    ctx.res.write(
      `data: ${JSON.stringify(choiceChunk(ctx, { content: TEXT_PIECES[0] }, null))}\n\n`,
      () => ctx.res.socket?.destroy(),
    );
  }
}

function scenarioDisconnectThenText(ctx) {
  if (ctx.sequence === 1) scenarioDisconnect(ctx);
  else scenarioText(ctx);
}

/**
 * Some gateways finish HTTP 200 normally yet put an upstream transport failure
 * in an SSE data event. This is the production-shaped failure that bypasses
 * fetch-level retries: Pi must classify the failed assistant stream and retry
 * the same logical turn without exposing any tool action.
 */
function scenarioSseUpstreamErrorThenText(ctx) {
  if (ctx.sequence !== 1) {
    scenarioText(ctx);
    return;
  }
  sseStart(ctx);
  sseSend(ctx, {
    error: {
      code: "upstream_stream_read_error",
      message: "Upstream response stream was interrupted",
      type: "upstream_error",
    },
  });
  ctx.res.end();
}

/**
 * Same upstream failure as `sse-upstream-error-then-text`, but every data
 * event is GLUED with a single newline: a content chunk, the error chunk,
 * and [DONE] share one line sequence with no blank-line record framing.
 * Line-based detection (worker hasOpenAiSseError / Engine
 * openai_sse_has_embedded_error) must classify the attempt as an embedded
 * error — explicit-zero usage and a bounded same-turn retry — never as a
 * clean usage-less stream.
 */
function scenarioSseUpstreamErrorGluedThenText(ctx) {
  if (ctx.sequence !== 1) {
    scenarioText(ctx);
    return;
  }
  sseStart(ctx);
  sseRaw(
    ctx,
    `data: ${JSON.stringify(choiceChunk(ctx, { content: "ok" }, null))}\n` +
      `data: ${JSON.stringify({
        error: {
          code: "upstream_stream_read_error",
          message: "Upstream response stream was interrupted",
          type: "upstream_error",
        },
      })}\n` +
      "data: [DONE]\n",
  );
  ctx.res.end();
}

function scenarioPartialToolSseErrorThenTool(ctx) {
  if (ctx.sequence !== 1) {
    scenarioToolArgs(ctx);
    return;
  }
  const name = requestToolName(ctx);
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: TOOL_CALL_ID,
            type: "function",
            function: { name, arguments: TOOL_ARGUMENT_FRAGMENTS[0] },
          },
        ],
      },
      null,
    ),
  );
  sseSend(ctx, {
    error: {
      code: "upstream_stream_read_error",
      message: "Upstream response stream was interrupted",
      type: "upstream_error",
    },
  });
  ctx.res.end();
}

function scenarioPartialToolDisconnectThenTool(ctx) {
  if (ctx.sequence !== 1) {
    scenarioToolArgs(ctx);
    return;
  }
  const name = requestToolName(ctx);
  sseStart(ctx);
  sseSend(
    ctx,
    choiceChunk(
      ctx,
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            index: 0,
            id: TOOL_CALL_ID,
            type: "function",
            function: { name, arguments: "" },
          },
        ],
      },
      null,
    ),
  );
  if (!ctx.res.destroyed) {
    ctx.res.write(
      `data: ${JSON.stringify(
        choiceChunk(
          ctx,
          {
            tool_calls: [
              { index: 0, function: { arguments: TOOL_ARGUMENT_FRAGMENTS[0] } },
            ],
          },
          null,
        ),
      )}\n\n`,
      () => ctx.res.socket?.destroy(),
    );
  }
}

/** One syntactically malformed SSE data line between valid chunks. */
function scenarioMalformedSse(ctx) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  sseRaw(ctx, "data: {this is not valid JSON\n\n");
  for (const piece of TEXT_PIECES)
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  sseDone(ctx);
}

/** Complete stream with a finish reason but never a usage chunk. */
function scenarioMissingUsage(ctx) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  for (const piece of TEXT_PIECES)
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  sseDone(ctx);
}

/**
 * The DeepInfra-via-OpenRouter failure mode: HTTP 200, a normally terminated
 * SSE stream ([DONE] present), but no usage chunk despite the requested
 * usage.include. The tap must reject the attempt for a bounded retry that
 * recovers on the next request without opening a second logical turn.
 */
function scenarioMissingUsageThenText(ctx) {
  if (ctx.sequence === 1) scenarioMissingUsage(ctx);
  else scenarioText(ctx);
}

/**
 * Same failure as `missing-usage-then-text`, but the stream also omits
 * [DONE]: the HTTP body still ends cleanly with a finish reason. This is the
 * production-observed DeepInfra byte shape that a record-based, [DONE]-
 * requiring detector misreads while the Engine's line-based parse classifies
 * it as a usage-less response.
 */
function scenarioMissingUsageNoDoneThenText(ctx) {
  if (ctx.sequence !== 1) {
    scenarioText(ctx);
    return;
  }
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  for (const piece of TEXT_PIECES)
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  if (!ctx.res.destroyed) ctx.res.end();
}

/**
 * Same production byte shape as `missing-usage-no-done-then-text`, but every
 * attempt fails. Once the bounded in-place retry is exhausted, finalizing the
 * turn must keep the usage_missing classification: the billing parser is
 * line-based and does not require [DONE] (mirroring the Engine), so the
 * missing [DONE] marker must not re-label this as provider_schema.
 */
function scenarioMissingUsageNoDone(ctx) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  for (const piece of TEXT_PIECES)
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  if (!ctx.res.destroyed) ctx.res.end();
}

/**
 * Threshold auto-compaction whose summarization stream stacks two attempts
 * in one stream namespace:
 * 1. The Agent turn's provider-reported context crosses the compaction
 *    threshold, so Pi runs threshold auto-compaction after the turn.
 * 2. The first summarization HTTP attempt answers 307 same-origin; the
 *    redirect target route serves the plain `text` scenario as attempt 2
 *    under the SAME :stream:1 namespace. Reconciliation must bill the final
 *    attempt and charge the redirect hop explicit zero.
 */
function scenarioThresholdCompactRedirect(ctx) {
  if (ctx.sequence === 1) {
    streamTextPieces(ctx, ["Final", " answer", "."], "stop", {
      prompt_tokens: 3900,
      completion_tokens: 6,
      total_tokens: 3906,
    });
    return;
  }
  sendRedirect(ctx.res, 307, REDIRECT_TARGET_PATH);
}

/**
 * Threshold auto-compaction whose first summarization stream fails and is
 * retried by Pi as a NEW stream:
 * 1. The Agent turn's provider-reported context crosses the compaction
 *    threshold, so Pi runs threshold auto-compaction after the turn.
 * 2. Stream 1 ends with HTTP 200 and [DONE] but never carries the requested
 *    usage chunk: the tap rejects the attempt and Pi's summarization retry
 *    reissues the summary as stream 2, which succeeds.
 */
function scenarioThresholdCompactMissingUsageThenSummary(ctx) {
  if (ctx.sequence === 1) {
    streamTextPieces(ctx, ["Final", " answer", "."], "stop", {
      prompt_tokens: 3900,
      completion_tokens: 6,
      total_tokens: 3906,
    });
    return;
  }
  if (ctx.sequence === 2) {
    scenarioMissingUsage(ctx);
    return;
  }
  streamTextPieces(ctx, ["Recovered", " summary", "."], "stop", {
    prompt_tokens: 3000,
    completion_tokens: 3,
    total_tokens: 3003,
  });
}

function scenarioThresholdCompactFetchFailureThenSummary(ctx) {
  if (ctx.sequence === 2) {
    ctx.res.socket?.destroy();
    return;
  }
  return scenarioThresholdCompactMissingUsageThenSummary(ctx);
}

/**
 * Minute-scale endpoint flap: the first two requests die at the connection
 * stage (socket destroyed before any response byte), the third succeeds. The
 * tap retries the dispatch in place as fresh attempts of the same turn, so
 * Pi's session retry is never consumed.
 */
function scenarioConnectFailureTwiceThenText(ctx) {
  if (ctx.sequence <= 2) {
    ctx.res.socket?.destroy();
    return;
  }
  scenarioText(ctx);
}

function sendRedirect(res, status, location) {
  res.writeHead(status, { location, "content-length": 0 });
  res.end();
}

/** 307 to a same-origin path; the target route serves the `text` scenario. */
function scenarioRedirectSameOrigin(ctx) {
  sendRedirect(ctx.res, 307, REDIRECT_TARGET_PATH);
}

/** 302 to a different origin; tests assert the client refuses to follow. */
function scenarioRedirectCrossOrigin(ctx) {
  sendRedirect(ctx.res, 302, CROSS_ORIGIN_REDIRECT_URL);
}

/** The terminal finish_reason chunk is emitted twice before [DONE]. */
function scenarioDuplicateTerminal(ctx) {
  sseStart(ctx);
  sseSend(ctx, choiceChunk(ctx, { role: "assistant", content: "" }, null));
  for (const piece of TEXT_PIECES)
    sseSend(ctx, choiceChunk(ctx, { content: piece }, null));
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  sseSend(ctx, choiceChunk(ctx, {}, "stop"));
  if (wantsUsage(ctx)) sseSend(ctx, usageChunk(ctx, USAGE_TEXT));
  sseDone(ctx);
}

const SCENARIOS = {
  text: scenarioText,
  length: scenarioLength,
  "length-then-text": scenarioLengthThenText,
  reasoning: scenarioReasoning,
  "tool-args": scenarioToolArgs,
  "cannbot-subagent": scenarioCannbotSubagent,
  "cannbot-subagent-timeout": scenarioCannbotSubagentTimeout,
  "cannbot-out-of-order": scenarioCannbotOutOfOrder,
  "cannbot-workflow-submit": scenarioCannbotWorkflowSubmit,
  "cannbot-full-v2-repeat-submit": scenarioCannbotFullV2RepeatSubmit,
  "cannbot-flash-review-submit": scenarioCannbotFlashReviewSubmit,
  "cannbot-parallel-subagents": scenarioCannbotParallelSubagents,
  "cannbot-subagent-429-then-text": scenarioCannbotSubagent429ThenText,
  "cannbot-native-read": scenarioCannbotNativeRead,
  "cannbot-native-escape": scenarioCannbotNativeEscape,
  "usage-cached": scenarioUsageCached,
  "error-429": scenarioError429,
  "error-429-then-text": scenarioError429ThenText,
  "error-401": scenarioError401,
  "error-500": scenarioError500,
  "error-503": scenarioError503,
  "context-overflow-compact-retry": scenarioContextOverflowCompactRetry,
  "context-overflow-compact-retry-continue":
    scenarioContextOverflowCompactRetryContinue,
  "context-preflight": scenarioContextPreflight,
  "threshold-split-compaction": scenarioThresholdSplitCompaction,
  "threshold-compact-redirect": scenarioThresholdCompactRedirect,
  "threshold-compact-fetch-failure-then-summary": scenarioThresholdCompactFetchFailureThenSummary,
  "threshold-compact-missing-usage-then-summary":
    scenarioThresholdCompactMissingUsageThenSummary,
  "slow-stream": scenarioSlowStream,
  disconnect: scenarioDisconnect,
  "disconnect-then-text": scenarioDisconnectThenText,
  "connect-failure-twice-then-text": scenarioConnectFailureTwiceThenText,
  "sse-upstream-error-then-text": scenarioSseUpstreamErrorThenText,
  "sse-upstream-error-glued-then-text": scenarioSseUpstreamErrorGluedThenText,
  "partial-tool-sse-error-then-tool": scenarioPartialToolSseErrorThenTool,
  "partial-tool-disconnect-then-tool": scenarioPartialToolDisconnectThenTool,
  "malformed-sse": scenarioMalformedSse,
  "missing-usage": scenarioMissingUsage,
  "missing-usage-then-text": scenarioMissingUsageThenText,
  "missing-usage-no-done-then-text": scenarioMissingUsageNoDoneThenText,
  "missing-usage-no-done": scenarioMissingUsageNoDone,
  "duplicate-terminal": scenarioDuplicateTerminal,
  "redirect-same-origin": scenarioRedirectSameOrigin,
  "redirect-cross-origin": scenarioRedirectCrossOrigin,
};

/**
 * Execute a scenario.
 * ctx: { res, payload, model, id, slowStreamDelayMs, sleep(ms) }
 */
export async function runScenario(name, ctx) {
  const scenario = SCENARIOS[name];
  if (!scenario) throw new Error(`unknown scenario ${name}`);
  await scenario(ctx);
}
