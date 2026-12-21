import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { createHash } from "node:crypto";
import { isAbsolute, join, relative, resolve } from "node:path";
import readline from "node:readline";
import {
  createProvider,
  hasApi,
  InMemoryCredentialStore,
  type Model,
} from "@earendil-works/pi-ai";
import { streamSimple as streamSimpleAnthropic } from "@earendil-works/pi-ai/api/anthropic-messages";
import { streamSimple as streamSimpleOpenAi } from "@earendil-works/pi-ai/api/openai-completions";
import { kimiCodingProvider } from "@earendil-works/pi-ai/providers/kimi-coding";
import { Type } from "typebox";
import {
  createAgentSession,
  createEditToolDefinition,
  createExtensionRuntime,
  createReadToolDefinition,
  createWriteToolDefinition,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type ResourceLoader,
  type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import {
  assertKimiAnthropicModel,
  withKimiTapFetch,
  withOpenAiTapFetch,
} from "./provider-wrapper.js";
import {
  assertOpenAiProfileModel,
  parseOpenAiCompatibleProfile,
  type OpenAiCompatibleProfile,
} from "./profile.js";
import {
  hasOpenAiSseError,
  lastRawAttempt,
  lastReportedUsage,
  openAiResponseUsage,
  openAiSseUsageMissing,
  reconcileOpenAiUsage,
  responseUsage,
  usageLedgerFields,
  type PiUsage,
} from "./sse-usage.js";
import {
  parseInbound,
  PROTOCOL_VERSION,
  serialize,
  type Inbound,
  type Outbound,
  type StartEpisode,
} from "./wire.js";

type CANNBotRoleSpec = {
  name: string;
  promptPath: string;
  nativeFileAccess: "read_only" | "read_write";
  taskTools: string[];
  repeatable: boolean;
};
type CANNBotRuntimeSpec = {
  manifestDriven: boolean;
  orchestrationMode: "ordered_delegation" | "primary_with_review";
  pluginRoot: string;
  rootPromptPath: string;
  entrySkillPath?: string;
  skillRoots: string[];
  mainNativeFileAccess: "read_only" | "read_write";
  mainTaskTools: string[];
  roles: CANNBotRoleSpec[];
  requiredRoleSequence: string[];
};

type Active = {
  episodeId: string;
  abort: AbortController;
  abortSession?: () => Promise<void>;
  deadlineTimer?: NodeJS.Timeout;
  deadlineAt?: number;
  cancelled: boolean;
  budgetExpired: boolean;
  toolResults: Map<
    string,
    { resolve: (output: string) => void; reject: (error: Error) => void }
  >;
  toolOrdinals: Map<number, number>;
  logicalTurn: number;
  maxAgentTurns?: number;
  currentCallKind: "agent" | "compaction";
  providerSessionId: string;
  providerSessionKind: "main" | "subagent";
  compactionCount: number;
  activeCompactionIndex?: number;
  activeCompactionReason?: "threshold" | "overflow";
  /**
   * Finalized assistant message of each summarization stream of the active
   * logical compaction, keyed by the wrapper's 1-based stream sequence. One
   * logical compaction (split-turn prefix summaries, in-call retries) can
   * drive several streams; each is reconciled and billed separately at
   * compaction_end.
   */
  activeCompactionStreams?: Map<number, unknown>;
  recoveringAgentTurn: boolean;
  maxToolCalls?: number;
  toolCalls: number;
  submitted: boolean;
  submissionText?: string;
  taskTermination?: {
    finishReason: string;
    outputText: string;
  };
  cannbotCompletedRoles?: string[];
  cannbotWorkflow?: CANNBotRuntimeSpec;
  turnLimitReached: boolean;
};
type CompletedAssistantTurn = {
  turn: number;
  text: string;
  finishReason: string;
  visible: boolean;
  usage?: PiUsage;
};
type EpisodeSession = {
  manager: SessionManager;
  resumed: boolean;
};

// Capture is asynchronous because Response.clone() must not consume Pi's body.
// Never let a terminal frame wait unboundedly for a peer that ignored abort.
const TERMINAL_FLUSH_TIMEOUT_MS = 1_000;
const CONVERGENCE_TURN_WINDOW = 12;
// Length is recoverable within the existing Episode budget.
const LENGTH_CONTINUATION_PROMPT =
  "Your preceding response reached the configured output limit. Do not repeat prior analysis. Continue from the current workspace and latest tool results. Take the next verifiable action; if a candidate is ready, evaluate and submit it.";
let active: Active | undefined;
// Once a terminal frame (end_episode/worker_error) is written, every later
// frame is dropped: the Python adapter treats worker_error as terminal and
// rejects anything after a terminal frame, so a second terminal can never
// escape even while an aborted run is still unwinding.
let terminalSent = false;
const input = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

function emit(message: Outbound): void {
  if (terminalSent) return;
  process.stdout.write(serialize(message));
}
function emitTerminal(message: Outbound): void {
  if (terminalSent) return;
  terminalSent = true;
  process.stdout.write(serialize(message));
}
function finishProcess(): void {
  input.close();
  process.stdin.pause();
  process.stdout.end();
}
function fail(episodeId: string, stage: string, error: unknown): void {
  emitTerminal({
    protocol_version: PROTOCOL_VERSION,
    type: "worker_error",
    episode_id: episodeId,
    stage,
    message: error instanceof Error ? error.message : String(error),
  });
}
function rejectPendingTools(state: Active, reason: string): void {
  for (const pending of state.toolResults.values())
    pending.reject(new Error(reason));
  state.toolResults.clear();
}
function abortActiveSession(): void {
  if (!active) return;
  active.abort.abort();
  // Reject in-flight neutral tool promises so the Pi session can settle and
  // the process actually finishes instead of hanging on a pending tool.
  rejectPendingTools(active, "episode cancelled");
  void active.abortSession?.();
}
/** Protocol violations are terminal: abort, one worker_error, finish. */
function protocolFailure(episodeId: string, error: unknown): void {
  abortActiveSession();
  fail(episodeId, "protocol", error);
  finishProcess();
}
function object(value: unknown, field: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value))
    throw new Error(`${field} must be an object`);
  return value as Record<string, unknown>;
}
function number(value: unknown, field: string): number | undefined {
  // Python's Pydantic JSON dump represents an unset optional budget as null.
  // On this wire, null and omission both mean "use the profile default".
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0)
    throw new Error(`config: ${field} must be a non-negative integer`);
  return value;
}
function piUsage(message: unknown): PiUsage {
  const value = object(message, "finalized assistant message");
  let usage: Record<string, unknown>;
  try {
    usage = object(value.usage, "finalized assistant message.usage");
  } catch {
    throw new Error("usage_missing: Pi finalized assistant usage is absent");
  }
  const fields = ["input", "output", "cacheRead", "cacheWrite"] as const;
  const parsed = {} as PiUsage;
  for (const field of fields) {
    const tokenCount = usage[field];
    if (
      typeof tokenCount !== "number" ||
      !Number.isSafeInteger(tokenCount) ||
      tokenCount < 0
    )
      throw new Error(
        "usage_missing: Pi finalized assistant usage is incomplete",
      );
    parsed[field] = tokenCount;
  }
  return parsed;
}
function assistantFinishReason(message: unknown): string {
  const value = object(message, "finalized assistant message");
  if (typeof value.stopReason !== "string")
    throw new Error(
      "provider_schema: Pi finalized assistant stop reason is absent",
    );
  return value.stopReason;
}
function assistantText(message: unknown): string {
  const value = object(message, "finalized assistant message");
  if (!Array.isArray(value.content))
    throw new Error(
      "provider_schema: Pi finalized assistant content is absent",
    );
  let text = "";
  for (const block of value.content) {
    const content = object(block, "finalized assistant content block");
    if (content.type === "text") {
      if (typeof content.text !== "string")
        throw new Error(
          "provider_schema: Pi finalized assistant text block is invalid",
        );
      text += content.text;
    }
  }
  return text;
}
function stableErrorStage(error: unknown, state?: Active): string {
  const message = error instanceof Error ? error.message : String(error);
  if (message.startsWith("paused:")) return "paused";
  if (state?.budgetExpired || message.startsWith("budget:")) return "budget";
  if (state?.cancelled || state?.abort.signal.aborted) return "cancel";
  for (const stage of [
    "config",
    "model_registry",
    "credential",
    "provider_transport",
    "provider_schema",
    "usage_missing",
    "usage_mismatch",
    "raw_capture",
    "compaction",
    "tool_protocol",
    "tool",
    "protocol",
  ])
    if (message.startsWith(`${stage}:`)) return stage;
  // Provider libraries do not consistently prefix network failures. Do not
  // collapse them to the historical opaque `run` stage.
  return "provider_transport";
}

function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const objectValue = value as Record<string, unknown>;
    return `{${Object.keys(objectValue)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonicalJson(objectValue[key])}`)
      .join(",")}}`;
  }
  return JSON.stringify(value);
}

function episodeSessionFingerprint(
  request: Record<string, unknown>,
  episodeId: string,
  cwd: string,
): string {
  // Inputs already appear as canonical Runtime evidence; only a SHA-256 binds
  // the private Pi JSONL to that identity, so this sidecar never stores prompt
  // text, Memory, Tool output or credentials.
  const identity = {
    episode_id: episodeId,
    cwd,
    runtime_profile: request.runtime_profile,
    identity: request.identity,
    seed: request.seed,
    messages: request.messages,
    memory_context: request.memory_context,
    tools: request.tools,
    budget: request.budget,
    runtime_instruction: request.runtime_instruction,
    resource_refs: request.resource_refs,
    resource_bundle: request.resource_bundle,
  };
  return createHash("sha256").update(canonicalJson(identity)).digest("hex");
}

function episodeSession(
  request: Record<string, unknown>,
  episodeId: string,
  cwd: string,
  agentDir: string,
  resumeTurnOffset: number,
): EpisodeSession {
  const policy = object(request.session_policy ?? {}, "session_policy");
  const resumable = policy.resume_interrupted_session !== false;
  const resumeMode = request.session_resume_mode ?? "persisted";
  if (resumeMode !== "persisted" && resumeMode !== "continuation")
    throw new Error("config: invalid session_resume_mode");
  if (!resumable) {
    if (resumeTurnOffset !== 0)
      throw new Error(
        "config: resume turn offset requires resumable Session policy",
      );
    return { manager: SessionManager.inMemory(cwd), resumed: false };
  }
  if (!agentDir)
    throw new Error("config: resumable Session requires agent_dir");
  const sessionDir = join(agentDir, "pi-session");
  const manifestPath = join(sessionDir, "memrl-session.json");
  const fingerprint = episodeSessionFingerprint(request, episodeId, cwd);
  mkdirSync(sessionDir, { recursive: true, mode: 0o700 });
  if (existsSync(manifestPath)) {
    let manifest: unknown;
    try {
      manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
    } catch {
      throw new Error("config: persisted Pi Session manifest is invalid");
    }
    const value = object(manifest, "persisted Pi Session manifest");
    if (
      value.schema_version !== 1 ||
      value.episode_id !== episodeId ||
      value.cwd !== cwd ||
      value.fingerprint !== fingerprint ||
      typeof value.session_file !== "string" ||
      !existsSync(value.session_file)
    )
      throw new Error(
        "config: persisted Pi Session does not match this Episode identity",
      );
    if (resumeTurnOffset === 0)
      throw new Error(
        "config: persisted Pi Session requires a nonzero resume turn offset",
      );
    return {
      manager: SessionManager.open(value.session_file, sessionDir, cwd),
      resumed: true,
    };
  }
  if (resumeMode === "continuation") {
    if (resumeTurnOffset === 0)
      throw new Error(
        "config: continuation Session requires a nonzero resume turn offset",
      );
    const manager = SessionManager.create(cwd, sessionDir);
    const sessionFile = manager.getSessionFile();
    if (!sessionFile)
      throw new Error("config: Pi did not create a continuation Session file");
    const temporary = `${manifestPath}.tmp`;
    writeFileSync(
      temporary,
      `${JSON.stringify({
        schema_version: 1,
        episode_id: episodeId,
        cwd,
        fingerprint,
        session_file: sessionFile,
        continuation: true,
      })}\n`,
      { encoding: "utf8", mode: 0o600 },
    );
    renameSync(temporary, manifestPath);
    return { manager, resumed: false };
  }
  if (resumeTurnOffset !== 0)
    throw new Error("config: resume turn offset has no persisted Pi Session");
  const manager = SessionManager.create(cwd, sessionDir);
  const sessionFile = manager.getSessionFile();
  if (!sessionFile)
    throw new Error("config: Pi did not create a persistent Session file");
  const temporary = `${manifestPath}.tmp`;
  writeFileSync(
    temporary,
    `${JSON.stringify({
      schema_version: 1,
      episode_id: episodeId,
      cwd,
      fingerprint,
      session_file: sessionFile,
    })}\n`,
    { encoding: "utf8", mode: 0o600 },
  );
  renameSync(temporary, manifestPath);
  return { manager, resumed: false };
}
async function boundedFlush(
  tap: { flush(): Promise<void> } | undefined,
): Promise<void> {
  if (!tap) return;
  let timer: NodeJS.Timeout | undefined;
  try {
    await Promise.race([
      tap.flush(),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, TERMINAL_FLUSH_TIMEOUT_MS);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/** System messages and injected Memory are system context; users retain ordered user turns. */
function assembleContext(request: Record<string, unknown>): {
  system: string;
  prompt: string;
} {
  const messages = Array.isArray(request.messages) ? request.messages : [];
  const systems: string[] = [];
  const users: string[] = [];
  for (const raw of messages) {
    const message = object(raw, "message");
    const role = String(message.role ?? "user");
    const content = message.content;
    if (typeof content !== "string")
      throw new Error("message.content must be a string");
    if (role === "system") systems.push(content);
    else if (role === "user") users.push(content);
    else
      throw new Error("config: initial assistant/tool history is unsupported");
  }
  const memory =
    request.memory_context === undefined || request.memory_context === null
      ? undefined
      : object(request.memory_context, "memory_context");
  if (typeof memory?.injected_text === "string" && memory.injected_text.length)
    systems.push(
      `<memory_context>\n${memory.injected_text}\n</memory_context>`,
    );
  return {
    system: systems.join("\n\n"),
    // Pi's public one-shot session API has one user prompt. Delimiters retain
    // order while refusing role-changing initial history until preload is tested.
    prompt: users
      .map(
        (content, index) =>
          `<user_turn index="${index + 1}">\n${content}\n</user_turn>`,
      )
      .join("\n\n"),
  };
}

function neutralTools(start: StartEpisode, state: Active): ToolDefinition[] {
  const request = object(start.request, "request");
  const tools = Array.isArray(request.tools) ? request.tools : [];
  return tools.map((raw) => {
    const spec = object(raw, "tool");
    const name = String(spec.name);
    const description = String(spec.description ?? "");
    const schema = object(spec.input_schema, "tool.input_schema");
    if (!name || !description)
      throw new Error("config: tool must have name and description");
    return {
      name,
      label: name,
      description,
      parameters: Type.Unsafe<Record<string, unknown>>(schema),
      execute: async (_providerCallId, params) => {
        const missingRoles = (
          state.cannbotWorkflow?.requiredRoleSequence ?? []
        ).filter((role) => !state.cannbotCompletedRoles?.includes(role));
        const output =
          name === "submit" &&
          state.cannbotCompletedRoles !== undefined &&
          missingRoles.length
            ? `submit rejected: CANNBot Workflow is incomplete; successfully complete these roles in order first: ${missingRoles.join(", ")}`
            : await proxyTaskTool(start, state, name, params);
        const remainingTurns =
          state.maxAgentTurns === undefined
            ? undefined
            : Math.max(0, state.maxAgentTurns - state.logicalTurn);
        const convergence =
          remainingTurns === undefined
            ? state.cannbotWorkflow
              ? " No Episode turn cap is configured. Continue optimization while a concrete, measurement-supported hypothesis remains; otherwise preserve the best measured candidate, complete the required Workflow, and submit."
              : " No Episode turn cap is configured."
            : state.providerSessionKind === "subagent"
              ? remainingTurns <= CONVERGENCE_TURN_WINDOW
                ? " Convergence window is active: finish the assigned role and return its result to the main orchestrator."
                : " Reserve the final 12 turns for completing the assigned role and returning its result."
              : remainingTurns <= CONVERGENCE_TURN_WINDOW
                ? " Convergence window is active: finish the required CANNBot roles, submit the accepted candidate, then return a final response without more tools."
                : " Reserve the final 12 turns for Workflow completion, submit, and a tool-free final response.";
        try {
          const parsed = JSON.parse(output) as Record<string, unknown>;
          if (name === "submit") {
            if (parsed.submitted === true) {
              state.submitted = true;
              state.submissionText = output;
            }
          }
          const termination = parsed.runtime_termination;
          if (
            termination !== null &&
            typeof termination === "object" &&
            !Array.isArray(termination)
          ) {
            const reason = (termination as Record<string, unknown>)[
              "finish_reason"
            ];
            const supportedTermination =
              (reason === "correctness_no_improvement" &&
                name === "run_correctness") ||
              (reason === "performance_no_improvement" &&
                (name === "run_correctness" || name === "run_performance"));
            if (!supportedTermination)
              throw new Error(
                "protocol: unsupported Task runtime termination directive",
              );
            state.taskTermination = {
              finishReason: String(reason),
              outputText: output,
            };
          }
        } catch (error) {
          if (error instanceof Error && error.message.startsWith("protocol:"))
            throw error;
          // Ordinary non-JSON tool output carries no terminal directive.
        }
        return {
          content: [
            {
              type: "text",
              text:
                output +
                `\n<runtime_budget turn="${state.logicalTurn}" max_agent_turns="${state.maxAgentTurns ?? "unbounded"}" remaining_turns="${remainingTurns ?? "unbounded"}" remaining_seconds="${state.deadlineAt === undefined ? "unbounded" : Math.max(0, Math.ceil((state.deadlineAt - Date.now()) / 1000))}">${convergence}</runtime_budget>`,
            },
          ],
          details: {},
        };
      },
    };
  });
}

function proxyTaskTool(
  start: StartEpisode,
  state: Active,
  name: string,
  params: unknown,
): Promise<string> {
  return new Promise((resolveTool, rejectTool) => {
    if (state.abort.signal.aborted)
      return rejectTool(new Error("episode cancelled"));
    if (typeof params !== "object" || params === null || Array.isArray(params))
      return rejectTool(
        new Error("tool_protocol: tool arguments must be an object"),
      );
    if (
      state.maxToolCalls !== undefined &&
      state.toolCalls >= state.maxToolCalls
    )
      return rejectTool(new Error("budget: max_tool_calls exhausted"));
    state.toolCalls += 1;
    const turn = state.logicalTurn;
    const ordinal = (state.toolOrdinals.get(turn) ?? 0) + 1;
    state.toolOrdinals.set(turn, ordinal);
    const callId = `${start.episode_id}:turn:${turn}:tool:${ordinal}`;
    if (state.toolResults.has(callId))
      return rejectTool(
        new Error(`tool_protocol: duplicate tool call ${callId}`),
      );
    state.toolResults.set(callId, {
      resolve: resolveTool,
      reject: rejectTool,
    });
    emit({
      protocol_version: PROTOCOL_VERSION,
      type: "tool_request",
      episode_id: start.episode_id,
      call_id: callId,
      tool_name: name,
      arguments: params as Record<string, import("./wire.js").Json>,
    });
  });
}

function relativeWorkspacePath(cwd: string, absolutePath: string): string {
  const result = relative(cwd, absolutePath);
  if (
    !result ||
    result === ".." ||
    result.startsWith("../") ||
    isAbsolute(result)
  )
    throw new Error("tool: Pi native file path escapes the Episode workspace");
  return result.replaceAll("\\", "/");
}

function nativeFileTools(
  start: StartEpisode,
  state: Active,
  cwd: string,
  options: { readOnly?: boolean } = {},
): ToolDefinition[] {
  const cache = new Map<string, Buffer>();
  const read = async (absolutePath: string): Promise<Buffer> => {
    const path = relativeWorkspacePath(cwd, absolutePath);
    const cached = cache.get(path);
    if (cached) return cached;
    const output = await proxyTaskTool(start, state, "read_text_file", {
      path,
    });
    if (output.startsWith("tool rejected:") || output.startsWith("not a file:"))
      throw new Error(output);
    const value = Buffer.from(output, "utf8");
    cache.set(path, value);
    return value;
  };
  const write = async (
    absolutePath: string,
    content: string,
  ): Promise<void> => {
    const path = relativeWorkspacePath(cwd, absolutePath);
    const output = await proxyTaskTool(start, state, "write_text_file", {
      path,
      content,
    });
    if (output.startsWith("tool rejected:")) throw new Error(output);
    cache.clear();
  };
  const readTool = createReadToolDefinition(cwd, {
    autoResizeImages: false,
    operations: {
      access: async (path) => void (await read(path)),
      readFile: read,
    },
  }) as unknown as ToolDefinition;
  if (options.readOnly) return [readTool];
  return [
    readTool,
    createWriteToolDefinition(cwd, {
      operations: {
        mkdir: async (path) => void relativeWorkspacePath(cwd, path),
        writeFile: write,
      },
    }) as unknown as ToolDefinition,
    createEditToolDefinition(cwd, {
      operations: {
        access: async (path) => void (await read(path)),
        readFile: read,
        writeFile: write,
      },
    }) as unknown as ToolDefinition,
  ];
}

function cannbotHarnessAdapter(
  runtime: CANNBotRuntimeSpec,
  role?: CANNBotRoleSpec,
): string {
  const writer =
    runtime.orchestrationMode === "primary_with_review"
      ? "Only the main Flash Session may modify `submission/`; reviewer children are read-only."
      : "Only the developer may modify `submission/`.";
  const shared = `Upstream \`operators/{op}\` source/build paths map to \`submission/\` in this single-Episode workspace. Do not create upstream DESIGN.md, PLAN.md, WALKTHROUGH.md, or REVIEW.md files: return that role artifact in your final response so the main orchestrator can pass it to the next role without changing the candidate hash. ${writer} Do not run upstream setup or shell commands; use the declared Harness tools instead.`;
  if (role === undefined) {
    const sequence = runtime.requiredRoleSequence.join(", ");
    const modeRule =
      runtime.orchestrationMode === "ordered_delegation"
        ? `As the main orchestrator, do not implement, edit operator files, build, test, or review directly. Delegate exactly one successful role at a time in this order: ${sequence}. Give each role the operator name plus the relevant prior role result returned by the subagent tool. Enforce the Task request's evidence-driven stopping rule: ask a role for another optimization cycle while a concrete, measurement-supported hypothesis remains; finish review and submit the best measured candidate when measured candidates stop improving or no such hypothesis remains.`
        : `You are the primary Flash implementer: analyze, design, edit submission files, build, and test directly with the declared Harness tools. Obey the Task request's evidence-driven stopping rule: continue optimization while a concrete, measurement-supported hypothesis remains; preserve the best measured candidate and finish review when measured candidates stop improving or no such hypothesis remains. Call the reviewer subagent for at least this required sequence before submit: ${sequence}. Repeat a role only when its manifest marks it repeatable. Do not use upstream Git commits, TaskCreate, hooks, native shell, or operator-project paths.`;
    const requestRule =
      runtime.orchestrationMode === "primary_with_review"
        ? "The generic user request is the operator Task you implement directly."
        : "The generic user request describes the team outcome.";
    return `<cannbot_harness_adapter>\nThis adapter resolves conflicts between the generic CANN Task request and the upstream CANNBot contract. ${requestRule} ${modeRule} Only after the required role sequence completes may you call \`submit\`.\n${shared}\n</cannbot_harness_adapter>`;
  }
  const roleRule =
    role.nativeFileAccess === "read_write"
      ? "You own operator source changes plus build, correctness, and performance iteration."
      : role.taskTools.some((name) =>
            ["run_build", "run_correctness", "run_performance"].includes(name),
          )
        ? "Inspect the developer result independently and run the available validation tools, but do not modify operator source."
        : "Perform only your assigned design role; do not modify operator source or run implementation validation.";
  return `<cannbot_harness_adapter>\nYou are the delegated CANNBot ${role.name} role in one shared Episode workspace. ${roleRule} Only the main orchestrator may call \`submit\`; return your result to it when this role is complete.\n${shared}\n</cannbot_harness_adapter>`;
}

function roleTaskTools(
  role: CANNBotRoleSpec,
  tools: ToolDefinition[],
): ToolDefinition[] {
  const allowed = new Set(role.taskTools);
  return tools.filter((tool) => allowed.has(tool.name));
}

function roleNativeFileTools(
  role: CANNBotRoleSpec,
  start: StartEpisode,
  state: Active,
  cwd: string,
): ToolDefinition[] {
  return nativeFileTools(
    start,
    state,
    cwd,
    role.nativeFileAccess === "read_write" ? {} : { readOnly: true },
  );
}

type ResourceBundle = {
  profileId: string;
  resourceRef: string;
  root: string;
  treeSha256: string;
  runtime: CANNBotRuntimeSpec;
};

function resourceStringArray(value: unknown, field: string): string[] {
  if (
    !Array.isArray(value) ||
    !value.length ||
    value.some((item) => typeof item !== "string" || !item)
  )
    throw new Error(`config: ${field} must be a non-empty string array`);
  const result = value.map(String);
  if (new Set(result).size !== result.length)
    throw new Error(`config: ${field} must not contain duplicates`);
  return result;
}

function confinedResourcePath(
  root: string,
  value: unknown,
  field: string,
): string {
  if (typeof value !== "string" || !value)
    throw new Error(`config: ${field} must be a relative path`);
  const target = resolve(root, value);
  const confined = relative(root, target);
  if (
    !confined ||
    confined === ".." ||
    confined.startsWith("../") ||
    isAbsolute(confined)
  )
    throw new Error(`config: ${field} escapes the resource bundle`);
  return target;
}

function legacyCannbotRuntime(root: string): CANNBotRuntimeSpec {
  const pluginRoot = resolve(root, "plugin/plugins-official/ops-direct-invoke");
  const role = (
    name: string,
    file: string,
    nativeFileAccess: "read_only" | "read_write",
    taskTools: string[],
  ): CANNBotRoleSpec => ({
    name,
    promptPath: resolve(pluginRoot, "agents", file),
    nativeFileAccess,
    taskTools,
    repeatable: false,
  });
  return {
    manifestDriven: false,
    orchestrationMode: "ordered_delegation",
    pluginRoot,
    rootPromptPath: resolve(pluginRoot, "AGENTS.md"),
    skillRoots: [resolve(root, "skills")],
    mainNativeFileAccess: "read_only",
    mainTaskTools: ["list_workspace", "submit"],
    roles: [
      role("architect", "ascendc-kernel-architect.md", "read_only", [
        "list_workspace",
      ]),
      role(
        "design_reviewer",
        "ascendc-kernel-design-reviewer.md",
        "read_only",
        ["list_workspace"],
      ),
      role("developer", "ascendc-kernel-developer.md", "read_write", [
        "list_workspace",
        "append_note",
        "run_build",
        "run_correctness",
        "run_performance",
      ]),
      role("reviewer", "ascendc-kernel-reviewer.md", "read_only", [
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
      ]),
    ],
    requiredRoleSequence: [
      "architect",
      "design_reviewer",
      "developer",
      "reviewer",
    ],
  };
}

function parseCannbotRuntime(root: string, raw: unknown): CANNBotRuntimeSpec {
  if (raw === undefined) return legacyCannbotRuntime(root);
  const value = object(raw, "resource manifest.runtime");
  const allowedKeys = new Set([
    "schema_version",
    "orchestration_mode",
    "plugin_root",
    "root_prompt_path",
    "entry_skill_path",
    "skill_roots",
    "main_native_file_access",
    "main_task_tools",
    "roles",
    "required_role_sequence",
  ]);
  if (Object.keys(value).some((key) => !allowedKeys.has(key)))
    throw new Error("config: resource manifest.runtime has unknown fields");
  if (value.schema_version !== 1)
    throw new Error("config: resource manifest.runtime schema is unsupported");
  const orchestrationMode = value.orchestration_mode;
  if (
    orchestrationMode !== "ordered_delegation" &&
    orchestrationMode !== "primary_with_review"
  )
    throw new Error("config: resource orchestration mode is invalid");
  const access = value.main_native_file_access;
  if (access !== "read_only" && access !== "read_write")
    throw new Error("config: main native file access is invalid");
  const rolesRaw = value.roles;
  if (!Array.isArray(rolesRaw) || !rolesRaw.length)
    throw new Error("config: resource roles must be non-empty");
  const roles = rolesRaw.map((rawRole, index): CANNBotRoleSpec => {
    const role = object(rawRole, `resource role ${index}`);
    const roleAllowed = new Set([
      "schema_version",
      "name",
      "prompt_path",
      "native_file_access",
      "task_tools",
      "repeatable",
    ]);
    if (Object.keys(role).some((key) => !roleAllowed.has(key)))
      throw new Error("config: resource role has unknown fields");
    if (role.schema_version !== 1)
      throw new Error("config: resource role schema is unsupported");
    if (typeof role.name !== "string" || !/^[a-z][a-z0-9_]*$/.test(role.name))
      throw new Error("config: resource role name is invalid");
    if (
      role.native_file_access !== "read_only" &&
      role.native_file_access !== "read_write"
    )
      throw new Error("config: resource role native file access is invalid");
    if (typeof role.repeatable !== "boolean")
      throw new Error("config: resource role repeatable flag is invalid");
    const taskTools = resourceStringArray(role.task_tools, "role task_tools");
    if (taskTools.includes("submit"))
      throw new Error("config: only the main CANNBot Session may submit");
    return {
      name: role.name,
      promptPath: confinedResourcePath(
        root,
        role.prompt_path,
        `role ${role.name} prompt_path`,
      ),
      nativeFileAccess: role.native_file_access,
      taskTools,
      repeatable: role.repeatable,
    };
  });
  const names = roles.map((role) => role.name);
  if (new Set(names).size !== names.length)
    throw new Error("config: resource role names must be unique");
  const requiredRoleSequence = resourceStringArray(
    value.required_role_sequence,
    "required_role_sequence",
  );
  if (requiredRoleSequence.some((name) => !names.includes(name)))
    throw new Error("config: required role sequence contains an unknown role");
  if (
    orchestrationMode === "ordered_delegation" &&
    roles.some(
      (role) => role.repeatable && !requiredRoleSequence.includes(role.name),
    )
  )
    throw new Error(
      "config: repeatable ordered-delegation roles must appear in the required role sequence",
    );
  const mainTaskTools = resourceStringArray(
    value.main_task_tools,
    "main_task_tools",
  );
  if (!mainTaskTools.includes("submit"))
    throw new Error("config: CANNBot main task tools must include submit");
  return {
    manifestDriven: true,
    orchestrationMode,
    pluginRoot: confinedResourcePath(root, value.plugin_root, "plugin_root"),
    rootPromptPath: confinedResourcePath(
      root,
      value.root_prompt_path,
      "root_prompt_path",
    ),
    ...(value.entry_skill_path === undefined || value.entry_skill_path === null
      ? {}
      : {
          entrySkillPath: confinedResourcePath(
            root,
            value.entry_skill_path,
            "entry_skill_path",
          ),
        }),
    skillRoots: resourceStringArray(value.skill_roots, "skill_roots").map(
      (path) => confinedResourcePath(root, path, "skill_root"),
    ),
    mainNativeFileAccess: access,
    mainTaskTools,
    roles,
    requiredRoleSequence,
  };
}

function parseResourceBundle(
  request: Record<string, unknown>,
  cwd: string,
): ResourceBundle | undefined {
  if (request.resource_bundle === undefined) return undefined;
  const value = object(request.resource_bundle, "resource_bundle");
  const keys = ["profile_id", "resource_ref", "root", "tree_sha256"];
  if (
    Object.keys(value).some((key) => !keys.includes(key)) ||
    keys.some((key) => typeof value[key] !== "string" || !value[key])
  )
    throw new Error("config: resource_bundle has invalid fields");
  const profileId = String(value.profile_id);
  const root = realpathSync(String(value.root));
  const expected = resolve(cwd, ".pi-resources", profileId);
  if (root !== realpathSync(expected) || lstatSync(root).isSymbolicLink())
    throw new Error(
      "config: resource_bundle root is outside the Episode workspace",
    );
  const resourceRef = String(value.resource_ref);
  const refs = Array.isArray(request.resource_refs)
    ? request.resource_refs
    : [];
  if (!refs.includes(resourceRef))
    throw new Error(
      "config: resource_bundle ref is absent from request.resource_refs",
    );
  const manifest = object(
    JSON.parse(readFileSync(resolve(root, "manifest.json"), "utf8")),
    "resource manifest",
  );
  const treeSha256 = String(value.tree_sha256);
  if (
    manifest.profile_id !== profileId ||
    manifest.resource_ref !== resourceRef ||
    manifest.tree_sha256 !== treeSha256
  )
    throw new Error("config: resource_bundle manifest identity mismatch");
  const runtime = parseCannbotRuntime(root, manifest.runtime);
  if (
    !existsSync(runtime.pluginRoot) ||
    !existsSync(runtime.rootPromptPath) ||
    (runtime.entrySkillPath !== undefined &&
      !existsSync(runtime.entrySkillPath)) ||
    runtime.skillRoots.some((path) => !existsSync(path)) ||
    runtime.roles.some((role) => !existsSync(role.promptPath))
  )
    throw new Error("config: CANNBot orchestrator resource is missing");
  return { profileId, resourceRef, root, treeSha256, runtime };
}

async function cannbotResourceLoader(
  bundle: ResourceBundle,
  cwd: string,
  agentDir: string,
  settingsManager: SettingsManager,
  system: string,
  agentPrompt?: string,
  role?: CANNBotRoleSpec,
): Promise<ResourceLoader> {
  const runtime = bundle.runtime;
  const workflowPath = resolve(runtime.pluginRoot, "workflows");
  const docsPath = resolve(bundle.root, "asc-devkit/docs/zh/api");
  const pathGuide =
    `CANNBot resource profile ${bundle.profileId} (${bundle.treeSha256}) is mounted read-only at ${bundle.root}.\n` +
    `Skill roots: ${runtime.skillRoots.join(", ")}. ` +
    (existsSync(workflowPath)
      ? `Workflow references resolve under ${workflowPath}. `
      : "Follow the loaded primary Skill as the workflow authority. ") +
    (existsSync(docsPath)
      ? `Ascend API docs resolve under ${docsPath}. `
      : "Use only the references present in the frozen Skill bundle. ") +
    "Use the role-appropriate Pi native and declared Task tools exposed by this Harness. " +
    "The main orchestrator delegates roles through the subagent tool.";
  const loader = new DefaultResourceLoader({
    cwd,
    agentDir,
    settingsManager,
    additionalSkillPaths: runtime.skillRoots,
    noExtensions: true,
    noPromptTemplates: true,
    noThemes: true,
    noContextFiles: true,
    systemPrompt: [
      system,
      pathGuide,
      agentPrompt ?? readFileSync(runtime.rootPromptPath, "utf8"),
      role === undefined && runtime.entrySkillPath !== undefined
        ? readFileSync(runtime.entrySkillPath, "utf8")
        : undefined,
      // Manifest-driven ordered-delegation bundles (Full v2) carry their
      // whole orchestration contract in the materialized overlay prompts;
      // the adapter must not compete as a second workflow author. Legacy
      // v1 bundles and Flash keep the adapter unchanged.
      runtime.manifestDriven &&
      runtime.orchestrationMode === "ordered_delegation"
        ? undefined
        : cannbotHarnessAdapter(runtime, role),
    ]
      .filter(Boolean)
      .join("\n\n"),
    skillsOverride: (base) => ({
      skills: base.skills.filter((skill) =>
        runtime.skillRoots.some(
          (root) =>
            skill.filePath === root ||
            skill.filePath.startsWith(root.endsWith("/") ? root : root + "/"),
        ),
      ),
      diagnostics: base.diagnostics,
    }),
    agentsFilesOverride: () => ({ agentsFiles: [] }),
  });
  await loader.reload();
  const loaded = loader.getSkills();
  if (loaded.diagnostics.length || !loaded.skills.length)
    throw new Error("config: CANNBot skills failed strict Pi discovery");
  return loader;
}

function profileModel(
  profile: OpenAiCompatibleProfile,
): Model<"openai-completions"> {
  return {
    id: profile.model.id,
    name: profile.model.id,
    api: "openai-completions",
    provider: profile.provider.id,
    baseUrl: profile.provider.base_url,
    reasoning: profile.model.reasoning,
    input: ["text"],
    cost: {
      input: profile.model.cost.input,
      output: profile.model.cost.output,
      cacheRead: profile.model.cost.cache_read,
      cacheWrite: profile.model.cost.cache_write,
    },
    contextWindow: profile.model.context_window,
    maxTokens: profile.model.max_tokens,
    // Validated non-secret headers must ride on the model: pi-ai merges
    // model.headers into the request (provider-level headers are inert for
    // dispatch), so without this the profile header contract silently no-ops.
    headers: profile.provider.allowed_nonsecret_headers,
    // Restrict Pi to the profile-selected level; this also carries `minimal`
    // across the registration boundary instead of accepting it as inert data.
    thinkingLevelMap: {
      [profile.model.thinking_level]: profile.model.thinking_level,
    },
    compat: {
      supportsDeveloperRole: profile.model.compat.supports_developer_role,
      supportsReasoningEffort: profile.model.compat.supports_reasoning_effort,
      supportsUsageInStreaming:
        profile.model.compat.supports_usage_in_streaming,
      maxTokensField: profile.model.compat.max_tokens_field,
      thinkingFormat: profile.model.compat.thinking_format,
      requiresReasoningContentOnAssistantMessages:
        profile.model.compat.requires_reasoning_content_on_assistant_messages,
      supportsStrictMode: profile.model.compat.supports_strict_mode,
    },
  };
}

function readRuntimeCredential(request: Record<string, unknown>): string {
  const path =
    typeof request.credential_file === "string" ? request.credential_file : "";
  if (!path)
    throw new Error(
      "credential: credential_file is required for bearer OpenAI profile",
    );
  const key = readFileSync(path, "utf8").trim();
  if (!key) throw new Error("credential: credential file is empty");
  try {
    unlinkSync(path);
  } catch {
    /* Best-effort: parent cleanup owns the directory. */
  }
  return key;
}

/** Consume Python-owned stable identity rather than deriving it incidentally. */
function runtimeIdentity(
  request: Record<string, unknown>,
  episodeId: string,
): {
  episodeId: string;
  requestIdPrefix: string;
} {
  const identity = object(request.identity, "identity");
  const keys = ["episode_id", "request_id_prefix"];
  if (
    Object.keys(identity).some((key) => !keys.includes(key)) ||
    keys.some((key) => !(key in identity))
  )
    throw new Error(
      "config: identity must contain exactly episode_id and request_id_prefix",
    );
  if (identity.episode_id !== episodeId)
    throw new Error(
      "config: identity.episode_id does not match start episode_id",
    );
  const requestIdPrefix = `${episodeId}:provider`;
  if (identity.request_id_prefix !== requestIdPrefix)
    throw new Error("config: identity.request_id_prefix is invalid");
  return { episodeId, requestIdPrefix };
}

async function run(start: StartEpisode): Promise<void> {
  if (active) throw new Error("protocol: worker accepts one active episode");
  const request = object(start.request, "request");
  const agentDir = String(request.agent_dir ?? "");
  const cwd = String(request.cwd ?? process.cwd());
  const profileValue = request.runtime_profile;
  const profile =
    profileValue === undefined
      ? undefined
      : parseOpenAiCompatibleProfile(profileValue);
  if (!profile && (!agentDir || !existsSync(`${agentDir}/auth.json`)))
    throw new Error("config: isolated agent_dir/auth.json is required");
  const identity = profile
    ? runtimeIdentity(request, start.episode_id)
    : undefined;
  if (
    profile?.provider.auth_mode === "none" &&
    request.credential_file !== undefined
  )
    throw new Error("config: credential_file is forbidden for auth_mode none");
  const budget = object(request.budget ?? {}, "budget");
  const maxAgentTurns = number(
    budget.max_agent_turns,
    "budget.max_agent_turns",
  );
  const maxToolCalls = number(budget.max_tool_calls, "budget.max_tool_calls");
  const resumeTurnOffset =
    number(request.resume_turn_offset, "resume_turn_offset") ?? 0;
  const resumeCompactionOffset =
    number(request.resume_compaction_offset, "resume_compaction_offset") ?? 0;
  const pauseFile =
    request.pause_file === undefined
      ? undefined
      : typeof request.pause_file === "string" && request.pause_file
        ? request.pause_file
        : (() => {
            throw new Error("config: pause_file must be a non-empty string");
          })();
  if (maxAgentTurns !== undefined && resumeTurnOffset > maxAgentTurns)
    throw new Error("config: resume turn offset exceeds max_agent_turns");
  if (resumeCompactionOffset > 0 && resumeTurnOffset === 0)
    throw new Error(
      "config: resume compaction offset requires a nonzero resume turn offset",
    );
  if (
    profile?.session.max_compactions_per_episode !== null &&
    profile?.session.max_compactions_per_episode !== undefined &&
    resumeCompactionOffset > profile.session.max_compactions_per_episode
  )
    throw new Error(
      "config: resume compaction offset exceeds max_compactions_per_episode",
    );
  const state: Active = {
    episodeId: start.episode_id,
    abort: new AbortController(),
    cancelled: false,
    budgetExpired: false,
    toolResults: new Map(),
    toolOrdinals: new Map(),
    logicalTurn: resumeTurnOffset,
    ...(maxAgentTurns === undefined ? {} : { maxAgentTurns }),
    currentCallKind: "agent",
    providerSessionId: `${start.episode_id}:provider-session:main`,
    providerSessionKind: "main",
    compactionCount: resumeCompactionOffset,
    recoveringAgentTurn: false,
    ...(maxToolCalls === undefined ? {} : { maxToolCalls }),
    toolCalls: 0,
    submitted: false,
    turnLimitReached: false,
  };
  active = state;
  const maxWallTimeSeconds = number(
    budget.max_wall_time_seconds,
    "budget.max_wall_time_seconds",
  );
  if (maxWallTimeSeconds !== undefined) {
    state.deadlineAt = Date.now() + maxWallTimeSeconds * 1_000;
    state.deadlineTimer = setTimeout(() => {
      state.budgetExpired = true;
      state.abort.abort();
      void state.abortSession?.();
    }, maxWallTimeSeconds * 1_000);
  }
  let providerTurns = resumeTurnOffset;
  let pauseRequested = false;
  const completedTurns: CompletedAssistantTurn[] = [];
  const rawOpenAiResponses = new Map<string, Record<string, unknown>>();
  const emitRuntime = (event: {
    kind: string;
    payload: Record<string, unknown>;
  }): void => {
    if (!profile && event.kind === "provider_raw_request") {
      providerTurns += 1;
      state.logicalTurn = providerTurns;
      emit({
        protocol_version: PROTOCOL_VERSION,
        type: "runtime_event",
        episode_id: start.episode_id,
        event: { kind: "turn_start", payload: { turn_index: providerTurns } },
      });
    }
    emit({
      protocol_version: PROTOCOL_VERSION,
      type: "runtime_event",
      episode_id: start.episode_id,
      event: event as unknown as Record<string, import("./wire.js").Json>,
    });
    if (
      event.kind === "provider_raw_response" &&
      typeof event.payload.request_id === "string"
    ) {
      const status = event.payload.status;
      if (
        profile &&
        typeof status === "number" &&
        status >= 200 &&
        status < 300 &&
        !hasOpenAiSseError(event.payload.body_base64)
      )
        rawOpenAiResponses.set(event.payload.request_id, event.payload);
      else {
        // Non-generation HTTP errors have a complete request/response pair but
        // no provider Usage. Preserve total correlation with explicit zeroes.
        const usage = profile
          ? { input_tokens: 0, output_tokens: 0 }
          : responseUsage(event.payload.body_base64);
        emitRuntime({
          kind: "usage",
          payload: {
            request_id: event.payload.request_id,
            call_kind: event.payload.call_kind ?? "agent",
            call_index: event.payload.call_index,
            provider_session_id: event.payload.provider_session_id,
            provider_session_kind: event.payload.provider_session_kind,
            ...usage,
          },
        });
      }
    }
  };
  const modelRuntime = await ModelRuntime.create({
    // The adapter supplies OpenAI credentials. An omitted authPath alone
    // would still open Pi's default user auth.json.
    ...(profile
      ? { credentials: new InMemoryCredentialStore() }
      : { authPath: `${agentDir}/auth.json` }),
    modelsPath: null,
    allowModelNetwork: false,
  });
  let contextCompactionRequested = false;
  let pressureCompactionCount = 0;
  let lastCompactionAt = 0;
  let preflightCompaction = false;
  let allowReducedOutputCap = false;
  let tap: { flush(): Promise<void> };
  let model: Model<"anthropic-messages" | "openai-completions">;
  if (profile) {
    const wrapped = withOpenAiTapFetch(streamSimpleOpenAi, emitRuntime, {
      requestIdPrefix:
        identity?.requestIdPrefix ?? `${start.episode_id}:provider`,
      ...(maxAgentTurns === undefined ? {} : { maxTurns: maxAgentTurns }),
      initialTurns: resumeTurnOffset,
      maxCompactions: profile.session.max_compactions_per_episode,
      maxOutputTokens:
        number(budget.max_output_tokens, "budget.max_output_tokens") ??
        profile.model.max_tokens,
      modelMaxTokens: profile.model.max_tokens,
      maxCompactionOutputTokens: profile.session.compaction_reserve_tokens,
      contextWindow: profile.model.context_window,
      // The profile reserve contains the configured response cap plus room
      // for chat-template variance. Keep no more than 16K of that excess so
      // an inherited historical 49K reserve does not needlessly shrink a 16K
      // CANN action response.
      contextSafetyTokens: Math.min(
        16_384,
        Math.max(
          0,
          profile.session.compaction_reserve_tokens -
            Math.min(
              number(budget.max_output_tokens, "budget.max_output_tokens") ??
                profile.model.max_tokens,
              profile.model.max_tokens,
            ),
        ),
      ),
      dynamicOutputCap: profile.session.compaction === "auto",
      lastCompactionAt: () => lastCompactionAt,
      allowReducedOutputCap: () => allowReducedOutputCap,
      onContextPressure: () => {
        contextCompactionRequested = true;
        pressureCompactionCount = state.compactionCount;
      },
      maxTokensField: profile.model.compat.max_tokens_field,
      thinkingFormat: profile.model.compat.thinking_format,
      seed:
        profile.generation.seed_mode === "payload-hook"
          ? number(request.seed, "seed")
          : undefined,
      thinkingEnabled: profile.generation.thinking_enabled,
      requestBodyExtension:
        profile.provider.request_body_extension ?? undefined,
      abortSignal: state.abort.signal,
      limits: {
        maxRequestBytes: profile.transport.max_request_bytes,
        maxResponseBytes: profile.transport.max_response_bytes,
      },
      transport: {
        redirectPolicy: profile.transport.redirect_policy,
        timeoutMs: Math.round(
          profile.transport.request_timeout_seconds * 1_000,
        ),
      },
      onTurnStart: (turn) => {
        allowReducedOutputCap = false;
        providerTurns = turn;
        state.logicalTurn = turn;
        emit({
          protocol_version: PROTOCOL_VERSION,
          type: "runtime_event",
          episode_id: start.episode_id,
          event: { kind: "turn_start", payload: { turn_index: turn } },
        });
      },
      callKind: () => state.currentCallKind,
      providerSession: () => ({
        id: state.providerSessionId,
        kind: state.providerSessionKind,
      }),
      activeCompactionIndex: () => state.activeCompactionIndex,
      onCompactionStreamResult: (compaction, stream, message) => {
        const streams = state.activeCompactionStreams;
        if (streams === undefined || compaction !== state.activeCompactionIndex)
          throw new Error(
            "protocol: compaction stream without matching compaction_start",
          );
        void message.then(
          (resolved) => {
            // Pi retries a failed summarization call in the same stream;
            // only the successful attempt reconciles at
            // compaction_end. The failed stream's captured response stays in
            // the raw map and is billed explicit zero by the end-of-episode
            // usage sweep.
            const stopReason = (resolved as { stopReason?: unknown })
              .stopReason;
            if (stopReason === "error" || stopReason === "aborted") return;
            streams.set(stream, resolved);
          },
          () => {
            // A rejected result fails Pi's compaction; the compaction_end
            // handler owns that terminal error path.
          },
        );
      },
      onCompactionCallStart: (compaction) => {
        if (state.activeCompactionIndex !== compaction)
          throw new Error(
            "protocol: Pi compaction stream does not match compaction_start",
          );
      },
      reuseAgentTurn: () => state.recoveringAgentTurn,
      onAgentRecoveryStart: (turn) => {
        if (turn !== state.logicalTurn)
          throw new Error(
            "protocol: overflow recovery attempted to resume the wrong Agent turn",
          );
        state.recoveringAgentTurn = false;
      },
      shouldStop: () => {
        // Submission is already a durable terminal Task outcome.  A pause
        // marker that arrives late must not turn it into an OPEN Episode:
        // reopening a completed Pi Session can otherwise invite the model to
        // continue/repeat work and contaminate the one canonical trajectory.
        if (state.submitted || state.taskTermination !== undefined) return true;
        // A marker is only actionable after at least one durable provider
        // turn.  Pausing before the first request would leave a manifest with
        // no resumable turn offset, which deliberately fails closed.
        if (
          pauseFile &&
          providerTurns > resumeTurnOffset &&
          existsSync(pauseFile)
        ) {
          pauseRequested = true;
          return true;
        }
        return false;
      },
      onTurnLimit: () => {
        state.turnLimitReached = true;
      },
    });
    const registered = profileModel(profile);
    modelRuntime.registerNativeProvider(
      createProvider({
        id: profile.provider.id,
        name: profile.provider.id,
        baseUrl: profile.provider.base_url,
        headers: profile.provider.allowed_nonsecret_headers,
        auth: {
          apiKey: {
            name: profile.provider.id,
            resolve: async ({ credential }) =>
              credential?.key
                ? { auth: { apiKey: credential.key } }
                : undefined,
          },
        },
        models: [registered],
        api: {
          stream: wrapped.streamSimple,
          streamSimple: wrapped.streamSimple,
        },
      }),
    );
    if (profile.provider.auth_mode === "bearer")
      await modelRuntime.setRuntimeApiKey(
        profile.provider.id,
        readRuntimeCredential(request),
      );
    const resolved = modelRuntime.getModel(
      profile.provider.id,
      profile.model.id,
    );
    if (!resolved || !hasApi(resolved, "openai-completions"))
      throw new Error("model_registry: OpenAI profile model is unavailable");
    assertOpenAiProfileModel(profile, resolved);
    model = resolved;
    tap = wrapped.tap;
  } else {
    const wrapped = withKimiTapFetch(streamSimpleAnthropic, emitRuntime);
    const base = kimiCodingProvider();
    modelRuntime.registerNativeProvider(
      createProvider({
        id: base.id,
        name: base.name,
        baseUrl: base.baseUrl,
        headers: base.headers,
        auth: base.auth,
        models: base.getModels(),
        filterModels: base.filterModels,
        api: {
          stream: wrapped.streamSimple,
          streamSimple: wrapped.streamSimple,
        },
      }),
    );
    const resolved = modelRuntime.getModel("kimi-coding", "k3");
    if (!resolved || !hasApi(resolved, "anthropic-messages"))
      throw new Error("model_registry: kimi-coding/k3 is unavailable");
    assertKimiAnthropicModel(resolved);
    model = resolved;
    tap = wrapped.tap;
  }
  const assembled = assembleContext(request);
  const resourceBundle = parseResourceBundle(request, cwd);
  if (resourceBundle) {
    state.cannbotCompletedRoles = [];
    state.cannbotWorkflow = resourceBundle.runtime;
  }
  const runtimeInstruction =
    typeof request.runtime_instruction === "string"
      ? request.runtime_instruction
      : "You are a runtime worker. Use only the declared neutral tools.";
  const budgetInstruction =
    maxAgentTurns === undefined
      ? resourceBundle
        ? "No Episode provider-turn cap is configured. This removes only the resource cap; search depth is governed by the Task request's evidence-driven stopping rule: continue while a concrete, measurement-supported hypothesis remains; otherwise preserve the best measured candidate, complete the required Workflow, submit it, then return a tool-free final response."
        : "No Episode provider-turn cap is configured. Tool results report the turn budget as unbounded. Continue reasoning and trying candidates within the time budget. Stagnation is advisory. Decide when to submit and leave enough time for your submit call. Explicit candidate quotas, if configured, still apply."
      : `You have at most ${maxAgentTurns} provider turns. Every tool result reports the exact remaining turn count. ` +
        `When 12 or fewer turns remain, stop exploring and converge: run the required build and evaluation tools on the best current submission, call submit when it is accepted, then return a final response without another tool call.`;
  const timeInstruction =
    maxWallTimeSeconds === undefined
      ? ""
      : `The remaining runtime time budget at start is ${maxWallTimeSeconds} seconds. Tool results report remaining seconds. You decide when to submit; leave enough time for that call. Context recovery does not reset this budget.`;
  const emptyResources: ResourceLoader = {
    getExtensions: () => ({
      extensions: [],
      errors: [],
      runtime: createExtensionRuntime(),
    }),
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () =>
      [runtimeInstruction, budgetInstruction, timeInstruction, assembled.system]
        .filter(Boolean)
        .join("\n\n"),
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources: () => {},
    reload: async () => {},
  };
  const settingsManager = SettingsManager.inMemory({
    // The SDK default HTTP idle timeout is 300s, which long-prefill or
    // long-thinking turns on self-hosted models legitimately exceed. Move it
    // comfortably past the profile transport deadline (2x) so tap-fetch always
    // fires first with its provider_timeout evidence, while the SDK backstop
    // still aborts a pathologically hung request.
    ...(profile
      ? {
          httpIdleTimeoutMs: Math.round(
            profile.transport.request_timeout_seconds * 2_000,
          ),
        }
      : {}),
    retry: profile
      ? {
          enabled: profile.session.pi_auto_retry === "enabled",
          maxRetries: profile.transport.max_retries,
          baseDelayMs: 100,
          provider: { maxRetries: 0 },
        }
      : { enabled: false },
    compaction: profile
      ? {
          enabled: profile.session.compaction === "auto",
          reserveTokens: Math.max(
            profile.session.compaction_reserve_tokens,
            Math.min(
              number(budget.max_output_tokens, "budget.max_output_tokens") ??
                profile.model.max_tokens,
              profile.model.max_tokens,
            ),
          ),
          keepRecentTokens: profile.session.compaction_keep_recent_tokens,
        }
      : { enabled: false },
  });
  const resourceSystem = [
    runtimeInstruction,
    budgetInstruction,
    timeInstruction,
    assembled.system,
  ]
    .filter(Boolean)
    .join("\n\n");
  const resources = resourceBundle
    ? await cannbotResourceLoader(
        resourceBundle,
        cwd,
        agentDir || cwd,
        settingsManager,
        resourceSystem,
      )
    : emptyResources;
  const taskTools = neutralTools(start, state);
  const hiddenNativeBackends = new Set(["read_text_file", "write_text_file"]);
  if (
    resourceBundle &&
    ![...hiddenNativeBackends].every((name) =>
      taskTools.some((tool) => tool.name === name),
    )
  )
    throw new Error(
      "config: CANNBot Pi native tools require read_text_file and write_text_file Task tools",
    );
  const exposedTaskTools = resourceBundle
    ? taskTools.filter((tool) => !hiddenNativeBackends.has(tool.name))
    : taskTools;
  const nativeTools = resourceBundle
    ? nativeFileTools(
        start,
        state,
        cwd,
        resourceBundle.runtime.mainNativeFileAccess === "read_write"
          ? {}
          : { readOnly: true },
      )
    : [];
  if (resourceBundle?.runtime.manifestDriven) {
    const available = new Set(exposedTaskTools.map((tool) => tool.name));
    const requested = [
      ...resourceBundle.runtime.mainTaskTools,
      ...resourceBundle.runtime.roles.flatMap((role) => role.taskTools),
    ];
    const missing = requested.filter((name) => !available.has(name));
    if (missing.length)
      throw new Error(
        `config: CANNBot runtime requests undeclared Task tools: ${[...new Set(missing)].join(", ")}`,
      );
  }
  let subagentTail: Promise<void> = Promise.resolve();
  const runSubagentSerially = async <T>(job: () => Promise<T>): Promise<T> => {
    const predecessor = subagentTail;
    let release!: () => void;
    subagentTail = new Promise<void>((resolveTail) => {
      release = resolveTail;
    });
    await predecessor;
    try {
      return await job();
    } finally {
      release();
    }
  };
  const subagentTool: ToolDefinition | undefined = resourceBundle
    ? {
        name: "subagent",
        label: "CANNBot subagent",
        description:
          "Run one fresh, isolated Pi subagent session for a CANNBot workflow role. The role shares only the Episode workspace, frozen Skills, declared Task tools, model, and global Episode budgets.",
        parameters: Type.Object({
          role: Type.Union(
            resourceBundle.runtime.roles.map((role) => Type.Literal(role.name)),
          ),
          prompt: Type.String({ minLength: 1 }),
        }),
        execute: async (callId, params) =>
          runSubagentSerially(async () => {
            if (
              state.maxToolCalls !== undefined &&
              state.toolCalls >= state.maxToolCalls
            )
              throw new Error("budget: max_tool_calls exhausted");
            state.toolCalls += 1;
            const input = object(params, "subagent parameters");
            const roleName = String(input.role);
            const role = resourceBundle.runtime.roles.find(
              (candidate) => candidate.name === roleName,
            );
            if (!role) throw new Error("tool: unknown subagent role");
            const prompt = String(input.prompt ?? "");
            if (!prompt) throw new Error("tool: subagent prompt is empty");
            const completedRoles = state.cannbotCompletedRoles ?? [];
            const expectedRole =
              resourceBundle.runtime.requiredRoleSequence[
                completedRoles.length
              ];
            const isAcceptedRepeat =
              expectedRole === undefined &&
              role.repeatable &&
              completedRoles.includes(role.name);
            if (role.name !== expectedRole && !isAcceptedRepeat)
              throw new Error(
                `workflow: expected CANNBot role ${expectedRole ?? "none"}, received ${role.name}`,
              );
            // Child calls share the global turn/tool budget. Compaction stays
            // disabled: the main listener owns the only accepted compaction
            // event stream. Retry mirrors the main session so a transient
            // upstream error on a child call recovers under the same logical
            // turn; the listener below handles auto_retry_start with the same
            // contract as the main one (reuse turn, clear the stale queue).
            const childSettings = SettingsManager.inMemory({
              // Same override as the main session: the 300s SDK default must
              // not preempt the profile transport deadline on slow providers.
              ...(profile
                ? {
                    httpIdleTimeoutMs: Math.round(
                      profile.transport.request_timeout_seconds * 2_000,
                    ),
                  }
                : {}),
              retry: profile
                ? {
                    enabled: profile.session.pi_auto_retry === "enabled",
                    maxRetries: profile.transport.max_retries,
                    baseDelayMs: 100,
                    provider: { maxRetries: 0 },
                  }
                : { enabled: false },
              compaction: { enabled: false },
            });
            const childResources = await cannbotResourceLoader(
              resourceBundle,
              cwd,
              agentDir || cwd,
              childSettings,
              resourceSystem,
              readFileSync(role.promptPath, "utf8"),
              role,
            );
            const childTaskTools = roleTaskTools(
              role,
              neutralTools(start, state).filter(
                (tool) => !hiddenNativeBackends.has(tool.name),
              ),
            );
            const childTools = [
              ...childTaskTools,
              ...roleNativeFileTools(role, start, state, cwd),
            ];
            const { session: child } = await createAgentSession({
              cwd,
              agentDir: agentDir || cwd,
              modelRuntime,
              model,
              thinkingLevel: profile
                ? profile.generation.thinking_enabled
                  ? profile.model.thinking_level
                  : "off"
                : undefined,
              resourceLoader: childResources,
              noTools: "all",
              tools: childTools.map((tool) => tool.name),
              customTools: childTools,
              sessionManager: SessionManager.inMemory(cwd),
              settingsManager: childSettings,
            });
            const local: CompletedAssistantTurn[] = [];
            const childTurnQueue: number[] = [];
            const unsubscribeChild = child.subscribe((event) => {
              if (event.type === "auto_retry_start") {
                // Same recovery contract as the main listener: Pi retries
                // after removing the failed assistant message from private
                // history. The wrapper reuses the logical turn for the
                // retry, and a stale queued index must not shift the
                // successful retry's raw/Usage correlation.
                state.recoveringAgentTurn = true;
                childTurnQueue.length = 0;
                return;
              }
              if (event.type === "message_end") {
                const message = object(event.message, "subagent message_end");
                if (message.role === "assistant")
                  childTurnQueue.push(state.logicalTurn);
                return;
              }
              if (event.type !== "turn_end") return;
              try {
                const message = object(
                  event.message,
                  "finalized subagent assistant message",
                );
                if (
                  typeof message.errorMessage === "string" &&
                  message.errorMessage.includes("context_preflight:")
                )
                  return;
                const finishReason = assistantFinishReason(message);
                const errorMessage =
                  typeof message.errorMessage === "string" &&
                  message.errorMessage
                    ? message.errorMessage
                    : undefined;
                if (
                  errorMessage !== undefined ||
                  finishReason === "error" ||
                  finishReason === "aborted"
                ) {
                  failedTurn = {
                    turn: state.logicalTurn,
                    message:
                      errorMessage ??
                      `provider_transport: Pi subagent turn finished with ${finishReason}`,
                  };
                  return;
                }
                if (failedTurn?.turn === state.logicalTurn)
                  failedTurn = undefined;
                const completed: CompletedAssistantTurn = {
                  turn: childTurnQueue.shift() ?? state.logicalTurn,
                  text: assistantText(message),
                  finishReason,
                  visible: false,
                  ...(profile ? { usage: piUsage(message) } : {}),
                };
                completedTurns.push(completed);
                local.push(completed);
              } catch (error) {
                turnError ??= error;
              }
            });
            const parentSessionId = state.providerSessionId;
            const parentSessionKind = state.providerSessionKind;
            state.providerSessionId = `${start.episode_id}:provider-session:subagent:${callId}`;
            state.providerSessionKind = "subagent";
            try {
              await child.prompt(prompt, {
                preflightResult: (accepted) => {
                  if (!accepted)
                    throw new Error("config: subagent prompt rejected");
                },
              });
              if (turnError) throw turnError;
              if (failedTurn) throw new Error(failedTurn.message);
              const last = local.at(-1);
              if (!last)
                throw new Error(
                  "provider_schema: subagent completed no assistant turn",
                );
              if (role.name === expectedRole)
                state.cannbotCompletedRoles?.push(role.name);
              const nextRole =
                resourceBundle.runtime.requiredRoleSequence[
                  state.cannbotCompletedRoles?.length ?? 0
                ] ?? "submit";
              const workflowState = `\n<cannbot_workflow completed_role="${role.name}" completed_roles="${state.cannbotCompletedRoles?.join(",")}">Continue with ${nextRole}.</cannbot_workflow>`;
              return {
                content: [{ type: "text", text: last.text + workflowState }],
                details: {
                  role: role.name,
                  turns: local.length,
                  completedRoles: state.cannbotCompletedRoles,
                },
              };
            } finally {
              state.providerSessionId = parentSessionId;
              state.providerSessionKind = parentSessionKind;
              unsubscribeChild();
              child.dispose();
            }
          }),
      }
    : undefined;
  const enabledTools = [
    ...(resourceBundle
      ? exposedTaskTools.filter((tool) =>
          new Set(resourceBundle.runtime.mainTaskTools).has(tool.name),
        )
      : exposedTaskTools),
    ...nativeTools,
    ...(subagentTool ? [subagentTool] : []),
  ];
  const persistedSession = episodeSession(
    request,
    start.episode_id,
    cwd,
    agentDir,
    resumeTurnOffset,
  );
  // A resumed Session may retain old assistant usage across its last compaction.
  for (const entry of persistedSession.manager.getBranch()) {
    if (entry.type === "compaction")
      lastCompactionAt = Math.max(
        lastCompactionAt,
        Date.parse(entry.timestamp),
      );
  }
  const { session } = await createAgentSession({
    cwd,
    agentDir: agentDir || cwd,
    modelRuntime,
    model,
    thinkingLevel: profile
      ? profile.generation.thinking_enabled
        ? profile.model.thinking_level
        : "off"
      : undefined,
    resourceLoader: resources,
    noTools: "all",
    tools: enabledTools.map((tool) => tool.name),
    customTools: enabledTools,
    sessionManager: persistedSession.manager,
    // Pi owns retryable streaming failure recovery. We deliberately disable
    // pi-ai's inner provider retry here: otherwise a Session budget of ten and
    // a provider budget of ten could issue 110 HTTP attempts. The wrapper
    // reuses the existing logical Agent turn after each Pi auto-retry, so the
    // recovery neither consumes another turn nor replays a completed tool.
    settingsManager,
  });
  state.abortSession = () => session.abort();
  if (state.abort.signal.aborted) await state.abortSession();
  // Pi swallows provider/stream failures into a terminal assistant message
  // (stopReason error/aborted with EMPTY_USAGE) instead of rejecting
  // session.prompt. Session listeners are invoked synchronously without
  // error isolation, so this handler must never throw: parse failures and
  // failed turns are recorded and re-thrown on the main control flow.
  let turnError: unknown;
  let failedTurn: { turn: number; message: string } | undefined;
  let compactionError: unknown;
  // A turn's successful (2xx) raw response may sit on any attempt: pi
  // auto-retry after an abandoned clean attempt, and followed same-origin
  // redirects, both leave earlier clean attempts under the same call prefix
  // (relay upstream switches make the abandoned-attempt case routine). The
  // call consumed the FINAL attempt, so billing takes it deterministically;
  // the end-of-episode sweep below accounts for the abandoned earlier ones.
  const rawForTurn = (
    turn: number,
  ): { requestId: string; payload: Record<string, unknown> } | undefined =>
    lastRawAttempt(
      rawOpenAiResponses,
      `${identity?.requestIdPrefix}:${turn}:attempt:`,
    );
  const rawForCompactionStream = (
    compaction: number,
    stream: number,
  ): { requestId: string; payload: Record<string, unknown> } | undefined =>
    lastRawAttempt(
      rawOpenAiResponses,
      `${identity?.requestIdPrefix}:compaction:${compaction}:stream:${stream}:attempt:`,
    );
  const mainTurnQueue: number[] = [];
  let lastMainCompleted: CompletedAssistantTurn | undefined;
  const unsubscribe = session.subscribe((event) => {
    if (event.type === "auto_retry_start") {
      // Pi retries after removing the failed assistant message from its
      // private Session history. The next stream invocation is still the same
      // Agent decision and must retain its raw-attempt namespace/turn budget.
      state.recoveringAgentTurn = true;
      // message_end may have exposed a failed/partial assistant attempt before
      // Pi removed it from private history. Do not let that stale turn index
      // shift the successful retry's durable raw/Usage correlation.
      mainTurnQueue.length = 0;
      return;
    }
    if (event.type === "compaction_start") {
      try {
        if (!profile || profile.session.compaction !== "auto")
          throw new Error("protocol: Pi started compaction while disabled");
        if (event.reason === "manual" && !preflightCompaction)
          throw new Error("protocol: manual compaction is not allowed");
        if (state.activeCompactionIndex !== undefined)
          throw new Error("protocol: nested Pi compaction is not allowed");
        const compaction = ++state.compactionCount;
        if (
          profile.session.max_compactions_per_episode !== null &&
          compaction > profile.session.max_compactions_per_episode
        )
          throw new Error("budget: max_compactions_per_episode exhausted");
        state.activeCompactionIndex = compaction;
        state.activeCompactionReason =
          event.reason === "manual" ? "threshold" : event.reason;
        state.activeCompactionStreams = new Map();
        state.currentCallKind = "compaction";
        emitRuntime({
          kind: "compaction_start",
          payload: {
            compaction_index: compaction,
            reason: event.reason === "manual" ? "threshold" : event.reason,
          },
        });
      } catch (error) {
        compactionError ??= error;
      }
      return;
    }
    if (event.type === "compaction_end") {
      try {
        const compaction = state.activeCompactionIndex;
        if (compaction === undefined)
          throw new Error("protocol: compaction_end without compaction_start");
        if (
          (event.reason === "manual" ? "threshold" : event.reason) !==
          state.activeCompactionReason
        )
          throw new Error(
            "protocol: compaction reason changed before completion",
          );
        const successful =
          event.result !== undefined &&
          !event.aborted &&
          event.errorMessage === undefined;
        if (successful) lastCompactionAt = Date.now();
        if (successful && profile) {
          const streams = state.activeCompactionStreams;
          if (streams === undefined || streams.size === 0)
            throw new Error(
              `raw_capture: compaction ${compaction} recorded no summarization stream`,
            );
          // One logical compaction can span several summarization streams.
          // Reconcile and bill each stream's final raw attempt against that
          // stream's own Pi-counted Usage so per-request evidence stays exact.
          for (const stream of [...streams.keys()].sort((a, b) => a - b)) {
            const raw = rawForCompactionStream(compaction, stream);
            if (!raw)
              throw new Error(
                `raw_capture: compaction ${compaction} stream ${stream} has no successful raw response`,
              );
            const rawUsage = openAiResponseUsage(raw.payload.body_base64);
            const streamUsage = piUsage(streams.get(stream));
            emitRuntime({
              kind: "usage",
              payload: {
                request_id: raw.requestId,
                call_kind: "compaction",
                call_index: compaction,
                provider_session_id: raw.payload.provider_session_id,
                provider_session_kind: raw.payload.provider_session_kind,
                ...usageLedgerFields(
                  reconcileOpenAiUsage(rawUsage, streamUsage),
                ),
              },
            });
            rawOpenAiResponses.delete(raw.requestId);
          }
        }
        emitRuntime({
          kind: "compaction_end",
          payload: {
            compaction_index: compaction,
            reason: event.reason === "manual" ? "threshold" : event.reason,
            successful,
            aborted: event.aborted,
            will_retry: successful ? event.willRetry : false,
            summary: successful ? event.result?.summary : null,
            first_kept_entry_id: successful
              ? event.result?.firstKeptEntryId
              : null,
            tokens_before: successful ? event.result?.tokensBefore : null,
            estimated_tokens_after: successful
              ? event.result?.estimatedTokensAfter
              : null,
            error_message: successful
              ? null
              : (event.errorMessage ??
                (event.aborted ? "compaction aborted" : "compaction failed")),
          },
        });
        const nothingToCompact =
          preflightCompaction &&
          !event.aborted &&
          state.activeCompactionStreams?.size === 0 &&
          event.errorMessage ===
            "Compaction failed: Nothing to compact (session too small)";
        if (nothingToCompact) allowReducedOutputCap = true;
        if (!successful && !nothingToCompact)
          throw new Error(
            `compaction: ${event.errorMessage ?? "Pi compaction failed"}`,
          );
        state.recoveringAgentTurn = event.willRetry;
        if (event.willRetry) {
          // Pi's overflow recovery removes the failed assistant message and
          // replays the turn WITHOUT an auto_retry_start event. That failed
          // turn's message_end already queued its index, and its turn_end
          // left the queue untouched, so drop the stale entry exactly like
          // the auto-retry path does; otherwise every later completed turn
          // shifts one index off its raw request id.
          mainTurnQueue.length = 0;
        }
      } catch (error) {
        compactionError ??= error;
      } finally {
        state.currentCallKind = "agent";
        state.activeCompactionIndex = undefined;
        state.activeCompactionReason = undefined;
        state.activeCompactionStreams = undefined;
      }
      return;
    }
    if (event.type === "message_end") {
      const message = object(event.message, "message_end");
      if (
        message.role === "assistant" &&
        !(
          typeof message.errorMessage === "string" &&
          message.errorMessage.includes("context_preflight:")
        )
      )
        mainTurnQueue.push(state.logicalTurn);
      return;
    }
    // turn_end carries Pi's finalized assistant message and is emitted for
    // both tool and text turns, unlike provisional streaming deltas.
    if (event.type !== "turn_end") return;
    try {
      const message = object(event.message, "finalized assistant message");
      if (message.role !== "assistant")
        throw new Error(
          "provider_schema: Pi turn_end message is not an assistant message",
        );
      if (
        typeof message.errorMessage === "string" &&
        message.errorMessage.includes("context_preflight:")
      )
        return;
      const finishReason = assistantFinishReason(message);
      const errorMessage =
        typeof message.errorMessage === "string" && message.errorMessage
          ? message.errorMessage
          : undefined;
      if (
        errorMessage !== undefined ||
        finishReason === "error" ||
        finishReason === "aborted"
      ) {
        failedTurn = {
          turn: state.logicalTurn,
          message:
            errorMessage ??
            `provider_transport: Pi assistant turn finished with ${finishReason}`,
        };
        return;
      }
      if (
        finishReason !== "stop" &&
        finishReason !== "length" &&
        finishReason !== "toolUse"
      )
        throw new Error(
          `provider_schema: Pi finalized assistant stop reason ${finishReason} is not terminal`,
        );
      if (failedTurn?.turn === state.logicalTurn) failedTurn = undefined;
      const text = assistantText(message);
      const completed: CompletedAssistantTurn = {
        turn: mainTurnQueue.shift() ?? state.logicalTurn,
        text,
        finishReason,
        // Main-session turns remain public evidence even when their text is
        // empty (for example, a pure tool-call turn). Only child turns hide.
        visible: true,
        ...(profile ? { usage: piUsage(message) } : {}),
      };
      completedTurns.push(completed);
      lastMainCompleted = completed;
    } catch (error) {
      turnError ??= error;
    }
  });
  try {
    let promptText = persistedSession.resumed
      ? "Resume the interrupted task from this existing session. Continue from the latest durable tool result and do not repeat completed work."
      : resumeTurnOffset > 0
        ? `${assembled.prompt}\n\nThis is an attested continuation after an operator pause. Inspect the existing workspace, preserve completed work, and continue from its latest durable state without repeating successful steps.`
        : assembled.prompt;
    while (true) {
      await session.prompt(promptText, {
        preflightResult: (accepted) => {
          if (!accepted) throw new Error("config: prompt rejected");
        },
      });
      await boundedFlush(tap);
      if (state.abort.signal.aborted) throw new Error("episode cancelled");
      if (compactionError) throw compactionError;
      if (
        contextCompactionRequested &&
        !state.submitted &&
        !pauseRequested &&
        !state.turnLimitReached
      ) {
        if (state.compactionCount === pressureCompactionCount) {
          preflightCompaction = true;
          try {
            await session.compact();
          } catch (error) {
            if (
              !allowReducedOutputCap ||
              !(error instanceof Error) ||
              error.message !== "Nothing to compact (session too small)"
            )
              throw error;
          } finally {
            preflightCompaction = false;
          }
          await boundedFlush(tap);
          if (compactionError) throw compactionError;
        }
        contextCompactionRequested = false;
        promptText =
          "Continue from the latest completed tool result and current workspace after context preflight. Do not repeat completed actions. Continue working within the remaining budget and decide when to submit.";
        continue;
      }
      if (
        turnError &&
        !state.submitted &&
        state.taskTermination === undefined &&
        !state.turnLimitReached
      )
        throw turnError;
      if (
        failedTurn &&
        !pauseRequested &&
        !state.submitted &&
        state.taskTermination === undefined &&
        !state.turnLimitReached
      ) {
        // Classify a failed OpenAI turn from its raw response before falling
        // back to Pi's unprefixed error message: malformed SSE or missing Usage
        // are INVALID_LOG stages, not provider transport failures.
        if (profile) {
          const raw = rawForTurn(failedTurn.turn);
          if (raw) openAiResponseUsage(raw.payload.body_base64);
        }
        throw new Error(failedTurn.message);
      }
      const latestTurn = completedTurns.at(-1);
      if (
        latestTurn?.finishReason !== "length" ||
        state.submitted ||
        state.turnLimitReached ||
        pauseRequested
      )
        break;
      promptText = LENGTH_CONTINUATION_PROMPT;
    }
    if (!completedTurns.length)
      throw new Error("provider_schema: Pi completed no assistant turns");
    for (const completed of completedTurns) {
      if (profile) {
        const raw = rawForTurn(completed.turn);
        if (!raw)
          throw new Error(
            `raw_capture: completed OpenAI turn ${completed.turn} has no raw response`,
          );
        const rawUsage = openAiResponseUsage(raw.payload.body_base64);
        if (!completed.usage)
          throw new Error(
            "usage_missing: Pi finalized assistant usage is absent",
          );
        emitRuntime({
          kind: "usage",
          payload: {
            request_id: raw.requestId,
            call_kind: "agent",
            call_index: completed.turn,
            provider_session_id: raw.payload.provider_session_id,
            provider_session_kind: raw.payload.provider_session_kind,
            ...usageLedgerFields(
              reconcileOpenAiUsage(rawUsage, completed.usage),
            ),
          },
        });
        rawOpenAiResponses.delete(raw.requestId);
      }
      if (completed.visible) {
        emitRuntime({
          kind: "message",
          payload: {
            message: {
              role: "assistant",
              content: completed.text,
              tool_call_id: null,
            },
          },
        });
      }
    }
    // Usage completeness sweep: every captured 2xx response must be billed
    // exactly once before the episode ends. Pi can abandon a clean attempt —
    // auto-retry after a content-level rejection issues a fresh request id,
    // and a turn that failed after submit/task termination never reaches the
    // billing loop — leaving real upstream cost without a completed turn.
    // Charge each leftover attempt's own provider-reported totals (the same
    // last-chunk numbers the Python Engine's raw parse reads), so the
    // end_episode response/usage invariant holds instead of the Engine
    // failing the episode on an unbilled orphan response.
    for (const [requestId, payload] of rawOpenAiResponses) {
      const reported = lastReportedUsage(payload.body_base64);
      // A 2xx stream that ended without its requested usage chunk was
      // rejected by the tap and retried under the same logical turn; the
      // recovered attempt was billed in the turn loop above. Bill the
      // abandoned attempt explicit zero — the same treatment an SSE error
      // chunk receives — instead of failing the recovered Episode.
      const accountable =
        reported ??
        (openAiSseUsageMissing(payload.body_base64)
          ? { input_tokens: 0, output_tokens: 0 }
          : undefined);
      if (!accountable)
        throw new Error(
          `usage_missing: abandoned response ${requestId} has no usage chunk`,
        );
      emitRuntime({
        kind: "usage",
        payload: {
          request_id: requestId,
          call_kind: payload.call_kind ?? "agent",
          call_index: payload.call_index,
          provider_session_id: payload.provider_session_id,
          provider_session_kind: payload.provider_session_kind,
          ...accountable,
        },
      });
    }
    if (pauseRequested) {
      // All completed raw/Usage/message evidence above is now durable on the
      // Python side. The next provider call was deliberately prevented before
      // it began, so this is an OPEN Episode safe point rather than an infra
      // failure or a partially replayable tool execution.
      fail(start.episode_id, "paused", "operator requested safe-point pause");
      finishProcess();
      return;
    }
    const lastVisibleTurn = completedTurns
      .filter((turn) => turn.visible)
      .at(-1);
    const terminalTurn =
      lastVisibleTurn ??
      (state.submitted ||
      state.taskTermination !== undefined ||
      state.turnLimitReached
        ? lastMainCompleted
        : undefined);
    if (!terminalTurn)
      throw new Error(
        "provider_schema: Pi completed no visible assistant turn",
      );
    const finishReason = state.submitted
      ? "submit"
      : state.taskTermination !== undefined
        ? state.taskTermination.finishReason
        : state.turnLimitReached
          ? "max_agent_turns"
          : terminalTurn.finishReason;
    emitTerminal({
      protocol_version: PROTOCOL_VERSION,
      type: "end_episode",
      episode_id: start.episode_id,
      result: {
        episode_id: start.episode_id,
        final_text:
          state.submissionText ??
          state.taskTermination?.outputText ??
          terminalTurn.text,
        num_turns: providerTurns,
        finish_reason: finishReason,
      },
    });
    finishProcess();
  } catch (error) {
    let terminalError: unknown = error;
    try {
      await boundedFlush(tap);
    } catch (flushError) {
      if (!state.budgetExpired && !state.cancelled) terminalError = flushError;
    }
    if (state.budgetExpired)
      terminalError = new Error(
        `budget: max_wall_time_seconds=${maxWallTimeSeconds} exceeded`,
        { cause: error },
      );
    fail(
      start.episode_id,
      stableErrorStage(terminalError, state),
      terminalError,
    );
    finishProcess();
  } finally {
    if (state.deadlineTimer) clearTimeout(state.deadlineTimer);
    unsubscribe();
    session.dispose();
    active = undefined;
  }
}

function dispatch(message: Inbound): void {
  if (message.type === "start_episode") {
    if (active) {
      protocolFailure(
        active.episodeId,
        new Error(
          "protocol: duplicate start_episode while an episode is active",
        ),
      );
      return;
    }
    void run(message).catch((error) => {
      fail(message.episode_id, stableErrorStage(error), error);
      finishProcess();
    });
    return;
  }
  if (!active || active.episodeId !== message.episode_id) {
    protocolFailure(
      active?.episodeId ?? message.episode_id,
      new Error("protocol: message does not match active episode"),
    );
    return;
  }
  if (message.type === "cancel") {
    active.cancelled = true;
    active.abort.abort();
    rejectPendingTools(active, "episode cancelled");
    void active.abortSession?.();
    return;
  }
  const pending = active.toolResults.get(message.call_id);
  if (!pending) {
    protocolFailure(
      active.episodeId,
      new Error("protocol: unknown or duplicate tool result"),
    );
    return;
  }
  active.toolResults.delete(message.call_id);
  pending.resolve(message.output_text);
}
input.on("line", (line) => {
  try {
    dispatch(parseInbound(line));
  } catch (error) {
    abortActiveSession();
    fail(active?.episodeId ?? "protocol", "protocol", error);
    finishProcess();
  }
});
input.on("close", () => {
  abortActiveSession();
});
