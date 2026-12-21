import { readFileSync, writeFileSync } from "node:fs";
import { access, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
// @ts-expect-error The deterministic fixture is plain JavaScript, intentionally package-free.
import { startFakeOpenAIServer } from "../../scripts/fake-openai-server/src/server.js";
// @ts-expect-error The deterministic fixture is plain JavaScript, intentionally package-free.
import { runScenario } from "../../scripts/fake-openai-server/src/scenarios.js";

const worker = fileURLToPath(new URL("../dist/worker.js", import.meta.url));

const SCENARIO_HEADER = "x-fake-openai-scenario";

/**
 * Scenario selection always flows through the profile's validated
 * allowed_nonsecret_headers (the worker attaches them to every request), never
 * through the server's headerless default, so parallel matrix rows cannot
 * interfere and the dispatch path under test is the real Worker header path.
 */
const profile = (
  baseUrl: string,
  scenario?: string,
  maxRetries = 0,
  compaction: "disabled" | "auto" = "disabled",
) => ({
  schema_version: 1,
  profile_id: "python-shaped-v1",
  provider: {
    schema_version: 1,
    id: "fake-openai",
    api: "openai-completions",
    base_url: `${baseUrl}/v1`,
    auth_mode: "bearer",
    credential_id: "test-credential",
    auth_header: true,
    allowed_nonsecret_headers: {
      "x-contract-test": "worker",
      ...(scenario === undefined ? {} : { [SCENARIO_HEADER]: scenario }),
    },
    request_body_extension: null,
  },
  model: {
    schema_version: 1,
    id: "fake-openai-model",
    input: ["text"],
    context_window: 4096,
    max_tokens: 128,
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
    request_timeout_seconds: 10,
    max_retries: maxRetries,
    max_request_bytes: 1024 * 1024,
    max_response_bytes: 1024 * 1024,
    redirect_policy: "same-origin-only",
  },
  session: {
    schema_version: 1,
    fresh_session: "required",
    compaction,
    compaction_reserve_tokens: 512,
    compaction_keep_recent_tokens: compaction === "auto" ? 1 : 256,
    max_compactions_per_episode: 2,
    pi_auto_retry: "enabled",
    builtins: "disabled",
    extensions: "disabled",
  },
  generation: {
    schema_version: 1,
    temperature: 0,
    seed_mode: "payload-hook",
    thinking_enabled: false,
    thinking_level: null,
  },
});

async function invoke(
  request: unknown,
  killTimeoutMs = 15_000,
): Promise<{
  code: number | null;
  frames: Record<string, unknown>[];
  stderr: string;
}> {
  const child = spawn(process.execPath, [worker], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  child.stdout.on("data", (chunk: string) => (stdout += chunk));
  child.stderr.on("data", (chunk: string) => (stderr += chunk));
  // Keep stdin open like the Python adapter does; Worker EOF is cancellation.
  child.stdin.write(`${JSON.stringify(request)}\n`);
  const code = await new Promise<number | null>((resolve, reject) => {
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`worker did not terminate; stderr=${stderr}`));
    }, killTimeoutMs);
    child.once("close", (value) => {
      clearTimeout(timer);
      resolve(value);
    });
  });
  if (!child.stdin.destroyed) child.stdin.end();
  return {
    code,
    frames: stdout
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line) as Record<string, unknown>),
    stderr,
  };
}

type WorkerResult = {
  code: number | null;
  frames: Record<string, unknown>[];
  stderr: string;
};

/** Interactive variant: feeds tool results/cancel frames while streaming. */
async function invokeInteractive(
  request: unknown,
  onFrame?: (
    frame: Record<string, unknown>,
    write: (message: unknown) => void,
  ) => void,
  killTimeoutMs = 15_000,
): Promise<WorkerResult> {
  const child = spawn(process.execPath, [worker], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  let stderr = "";
  let buffered = "";
  const frames: Record<string, unknown>[] = [];
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  const write = (message: unknown) => {
    child.stdin.write(`${JSON.stringify(message)}\n`);
  };
  child.stdout.on("data", (chunk: string) => {
    buffered += chunk;
    const lines = buffered.split("\n");
    buffered = lines.pop() ?? "";
    for (const line of lines) {
      if (!line) continue;
      const frame = JSON.parse(line) as Record<string, unknown>;
      frames.push(frame);
      onFrame?.(frame, write);
    }
  });
  child.stderr.on("data", (chunk: string) => (stderr += chunk));
  write(request);
  const code = await new Promise<number | null>((resolve, reject) => {
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`worker did not terminate; stderr=${stderr}`));
    }, killTimeoutMs);
    child.once("close", (value) => {
      clearTimeout(timer);
      resolve(value);
    });
  });
  if (!child.stdin.destroyed) child.stdin.end();
  return { code, frames, stderr };
}

const eventKind = (frame: Record<string, unknown>): string | undefined =>
  (frame.event as { kind?: string } | undefined)?.kind;
const terminalFrames = (frames: Record<string, unknown>[]) =>
  frames.filter(
    (frame) => frame.type === "worker_error" || frame.type === "end_episode",
  );
const framesOfKind = (frames: Record<string, unknown>[], kind: string) =>
  frames.filter((frame) => eventKind(frame) === kind);

/** Capture records must never persist headers, only exact entity bytes. */
function assertCaptureSecrecy(
  captures: Record<string, unknown>[],
  secret: string,
): void {
  for (const capture of captures) {
    expect(Object.keys(capture).sort()).toEqual([
      "body_base64",
      "body_bytes",
      "method",
      "path",
      "scenario",
      "sequence",
    ]);
    const body = Buffer.from(String(capture.body_base64), "base64").toString(
      "utf8",
    );
    expect(body).not.toContain(secret);
    expect(body.toLowerCase()).not.toContain("cookie");
    expect(body.toLowerCase()).not.toContain("authorization");
  }
}

/**
 * Regenerate the exact response bytes the fake server produced for a captured
 * request by replaying its deterministic scenario against a recording mock.
 * This pins the Worker's raw response capture to the server's exact wire bytes.
 */
async function expectedResponseBytes(
  scenario: string,
  payload: unknown,
  sequence: number,
): Promise<string> {
  const chunks: string[] = [];
  const res = {
    destroyed: false,
    writeHead: () => res,
    write: (chunk: string, callback?: () => void) => {
      chunks.push(chunk);
      callback?.();
      return true;
    },
    end: () => {},
    socket: {
      destroy: () => {
        res.destroyed = true;
      },
    },
  };
  await runScenario(scenario, {
    res,
    payload,
    model: "fake-openai-model",
    id: `chatcmpl-fake-${String(sequence).padStart(4, "0")}`,
    slowStreamDelayMs: 0,
    sleep: () => Promise.resolve(),
  });
  return chunks.join("");
}

async function credentialFixture(): Promise<{
  directory: string;
  credentialFile: string;
}> {
  const directory = await mkdtemp(join(tmpdir(), "memrl-worker-contract-"));
  const credentialFile = join(directory, "credential");
  await writeFile(credentialFile, "test-secret");
  return { directory, credentialFile };
}

async function cannbotFixture(directory: string): Promise<{
  profileId: string;
  resourceRef: string;
  treeSha256: string;
  root: string;
}> {
  const profileId = "cannbot_fixture_v1";
  const resourceRef = "cannbot-skill://fixture/commit";
  const treeSha256 = "a".repeat(64);
  const root = join(directory, ".pi-resources", profileId);
  const pluginRoot = join(
    root,
    "plugin",
    "plugins-official",
    "ops-direct-invoke",
  );
  await mkdir(join(pluginRoot, "agents"), { recursive: true });
  await mkdir(join(pluginRoot, "workflows"), { recursive: true });
  await mkdir(join(root, "skills", "fixture"), { recursive: true });
  await mkdir(join(root, "asc-devkit", "docs", "zh", "api"), {
    recursive: true,
  });
  await writeFile(
    join(root, "manifest.json"),
    JSON.stringify({
      profile_id: profileId,
      resource_ref: resourceRef,
      tree_sha256: treeSha256,
    }),
  );
  await writeFile(
    join(pluginRoot, "AGENTS.md"),
    "---\nname: cannbot\ndescription: fixture\n---\n# CANNBot orchestrator\nDelegate with subagent.\n",
  );
  for (const name of [
    "ascendc-kernel-architect",
    "ascendc-kernel-design-reviewer",
    "ascendc-kernel-developer",
    "ascendc-kernel-reviewer",
  ])
    await writeFile(
      join(pluginRoot, "agents", `${name}.md`),
      `---\nname: ${name}\ndescription: fixture role\n---\n# ${name}\n`,
    );
  await writeFile(
    join(root, "skills", "fixture", "SKILL.md"),
    "---\nname: fixture\ndescription: Frozen A2 fixture skill\n---\n# Fixture\n",
  );
  return { profileId, resourceRef, treeSha256, root };
}

/** Manifest-driven Full v2 fixture: ordered_delegation, repeatable developer
 * and reviewer, overlay-style prompts instead of the harness adapter. */
async function cannbotFullV2Fixture(directory: string): Promise<{
  profileId: string;
  resourceRef: string;
  treeSha256: string;
  root: string;
}> {
  const profileId = "cannbot_full_fixture_v2";
  const resourceRef = "cannbot-skill://full-v2-fixture/commit";
  const treeSha256 = "c".repeat(64);
  const root = join(directory, ".pi-resources", profileId);
  const pluginRoot = join(
    root,
    "plugin",
    "plugins-official",
    "ops-direct-invoke",
  );
  await mkdir(join(pluginRoot, "agents"), { recursive: true });
  await mkdir(join(pluginRoot, "workflows"), { recursive: true });
  await mkdir(join(root, "skills", "fixture"), { recursive: true });
  await mkdir(join(root, "asc-devkit", "docs", "zh", "api"), {
    recursive: true,
  });
  const roleFile = (name: string) =>
    join(pluginRoot, "agents", `ascendc-kernel-${name}.md`);
  const roleSpec = (
    name: string,
    file: string,
    access: "read_only" | "read_write",
    taskTools: string[],
    repeatable: boolean,
  ) => ({
    schema_version: 1,
    name,
    prompt_path: `plugin/plugins-official/ops-direct-invoke/agents/${file}`,
    native_file_access: access,
    task_tools: taskTools,
    repeatable,
  });
  await writeFile(
    join(root, "manifest.json"),
    JSON.stringify({
      profile_id: profileId,
      resource_ref: resourceRef,
      tree_sha256: treeSha256,
      runtime: {
        schema_version: 1,
        orchestration_mode: "ordered_delegation",
        plugin_root: "plugin/plugins-official/ops-direct-invoke",
        root_prompt_path: "plugin/plugins-official/ops-direct-invoke/AGENTS.md",
        skill_roots: ["skills"],
        main_native_file_access: "read_only",
        main_task_tools: ["list_workspace", "submit"],
        roles: [
          roleSpec(
            "architect",
            "ascendc-kernel-architect.md",
            "read_only",
            ["list_workspace"],
            false,
          ),
          roleSpec(
            "design_reviewer",
            "ascendc-kernel-design-reviewer.md",
            "read_only",
            ["list_workspace"],
            false,
          ),
          roleSpec(
            "developer",
            "ascendc-kernel-developer.md",
            "read_write",
            [
              "list_workspace",
              "run_build",
              "run_correctness",
              "run_performance",
            ],
            true,
          ),
          roleSpec(
            "reviewer",
            "ascendc-kernel-reviewer.md",
            "read_only",
            [
              "list_workspace",
              "run_build",
              "run_correctness",
              "run_performance",
            ],
            true,
          ),
        ],
        required_role_sequence: [
          "architect",
          "design_reviewer",
          "developer",
          "reviewer",
        ],
      },
    }),
  );
  await writeFile(
    join(pluginRoot, "AGENTS.md"),
    "---\nname: cannbot\ndescription: fixture\n---\n# CANNBot Full v2 orchestrator overlay\nDelegate roles; the overlay owns the workflow.\n",
  );
  for (const name of ["architect", "design-reviewer", "developer", "reviewer"])
    await writeFile(
      roleFile(name),
      `---\nname: ascendc-kernel-${name}\ndescription: fixture role\n---\n# Full v2 overlay role ${name}\n`,
    );
  await writeFile(
    join(pluginRoot, "workflows", "task-prompts.md"),
    "# Full v2 overlay delegation templates\n",
  );
  await writeFile(
    join(root, "skills", "fixture", "SKILL.md"),
    "---\nname: fixture\ndescription: Frozen A2 fixture skill\n---\n# Fixture\n",
  );
  return { profileId, resourceRef, treeSha256, root };
}

async function cannbotFlashFixture(directory: string): Promise<{
  profileId: string;
  resourceRef: string;
  treeSha256: string;
  root: string;
}> {
  const profileId = "cannbot_flash_fixture_v1";
  const resourceRef = "cannbot-skill://flash-fixture/commit";
  const treeSha256 = "f".repeat(64);
  const root = join(directory, ".pi-resources", profileId);
  const pluginRoot = join(
    root,
    "plugin",
    "plugins-official",
    "ops-direct-invoke-flash",
  );
  const skillRoot = join(pluginRoot, "skills");
  await mkdir(join(pluginRoot, "agents"), { recursive: true });
  await mkdir(join(skillRoot, "ops-direct-invoke-flash"), {
    recursive: true,
  });
  await writeFile(
    join(root, "manifest.json"),
    JSON.stringify({
      profile_id: profileId,
      resource_ref: resourceRef,
      tree_sha256: treeSha256,
      runtime: {
        schema_version: 1,
        orchestration_mode: "primary_with_review",
        plugin_root: "plugin/plugins-official/ops-direct-invoke-flash",
        root_prompt_path:
          "plugin/plugins-official/ops-direct-invoke-flash/AGENTS.md",
        entry_skill_path:
          "plugin/plugins-official/ops-direct-invoke-flash/skills/ops-direct-invoke-flash/SKILL.md",
        skill_roots: ["plugin/plugins-official/ops-direct-invoke-flash/skills"],
        main_native_file_access: "read_write",
        main_task_tools: [
          "list_workspace",
          "run_build",
          "run_correctness",
          "run_performance",
          "submit",
        ],
        roles: [
          {
            schema_version: 1,
            name: "reviewer",
            prompt_path:
              "plugin/plugins-official/ops-direct-invoke-flash/agents/reviewer.md",
            native_file_access: "read_only",
            task_tools: [
              "list_workspace",
              "run_build",
              "run_correctness",
              "run_performance",
            ],
            repeatable: true,
          },
        ],
        required_role_sequence: ["reviewer"],
      },
    }),
  );
  await writeFile(
    join(pluginRoot, "AGENTS.md"),
    "---\nname: cannbot-flash\ndescription: fixture\n---\n# CANNBot Flash primary fixture\n",
  );
  await writeFile(
    join(pluginRoot, "agents", "reviewer.md"),
    "---\nname: reviewer\ndescription: fixture reviewer\n---\n# Flash reviewer fixture\n",
  );
  await writeFile(
    join(skillRoot, "ops-direct-invoke-flash", "SKILL.md"),
    "---\nname: ops-direct-invoke-flash\ndescription: Flash fixture\n---\n# Flash primary fixture skill\n",
  );
  return { profileId, resourceRef, treeSha256, root };
}

function startRequest(
  episodeId: string,
  directory: string,
  credentialFile: string,
  baseUrl: string,
  budget: Record<string, unknown>,
  tools: unknown[] = [],
  scenario?: string,
  maxRetries = 0,
  compaction: "disabled" | "auto" = "disabled",
): unknown {
  return {
    protocol_version: 1,
    type: "start_episode",
    episode_id: episodeId,
    request: {
      schema_version: 1,
      episode_id: episodeId,
      messages: [
        {
          schema_version: 1,
          role: "user",
          content: "Say hi",
          tool_call_id: null,
        },
      ],
      resource_refs: [],
      workspace_path: null,
      memory_context: null,
      tools,
      budget: {
        schema_version: 1,
        max_agent_turns: 1,
        max_input_tokens: null,
        max_output_tokens: null,
        max_tool_calls: null,
        max_wall_time_seconds: null,
        ...budget,
      },
      seed: 7,
      session_policy: {
        schema_version: 1,
        fresh_session: true,
        raw_transport_logging: true,
      },
      agent_dir: directory,
      cwd: directory,
      runtime_instruction: "contract test",
      runtime_profile: profile(baseUrl, scenario, maxRetries, compaction),
      credential_file: credentialFile,
      identity: {
        episode_id: episodeId,
        request_id_prefix: `${episodeId}:provider`,
      },
    },
  };
}

/** Launch one episode against the standalone fake server. */
async function runEpisode(
  episodeId: string,
  options: {
    scenario?: string;
    budget?: Record<string, unknown>;
    tools?: unknown[];
    serverOptions?: Record<string, unknown>;
    maxRetries?: number;
    compaction?: "disabled" | "auto";
  } = {},
) {
  const server = await startFakeOpenAIServer(options.serverOptions ?? {});
  const { directory, credentialFile } = await credentialFixture();
  try {
    const result = await invoke(
      startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        options.budget ?? {},
        options.tools ?? [],
        options.scenario,
        options.maxRetries ?? 0,
        options.compaction ?? "disabled",
      ),
    );
    return { server, result };
  } finally {
    await server.close();
    await rm(directory, { recursive: true, force: true });
  }
}

describe("OpenAI Worker process contract", () => {
  it("loads the frozen CANNBot profile and runs a fresh in-process Pi subagent", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-subagent";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 3 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-subagent",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invoke(start);
      expect(result.code, result.stderr).toBe(0);
      expect(
        terminalFrames(result.frames),
        JSON.stringify(result.frames),
      ).toMatchObject([
        {
          type: "end_episode",
          result: {
            final_text: "CANNBot workflow completed.",
            num_turns: 3,
          },
        },
      ]);
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(3);
      expect(framesOfKind(result.frames, "usage")).toHaveLength(3);
      const rawRequests = framesOfKind(
        result.frames,
        "provider_raw_request",
      ).map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      const rawResponses = framesOfKind(
        result.frames,
        "provider_raw_response",
      ).map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      const usages = framesOfKind(result.frames, "usage").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(
        rawRequests.map((payload) => payload.provider_session_kind),
      ).toEqual(["main", "subagent", "main"]);
      expect(rawRequests[0].provider_session_id).toBe(
        rawRequests[2].provider_session_id,
      );
      expect(rawRequests[1].provider_session_id).not.toBe(
        rawRequests[0].provider_session_id,
      );
      for (const requestPayload of rawRequests) {
        const requestId = requestPayload.request_id;
        const expectedSession = {
          provider_session_id: requestPayload.provider_session_id,
          provider_session_kind: requestPayload.provider_session_kind,
        };
        expect(
          rawResponses.find((payload) => payload.request_id === requestId),
        ).toMatchObject(expectedSession);
        expect(
          usages.find((payload) => payload.request_id === requestId),
        ).toMatchObject(expectedSession);
      }
      expect(framesOfKind(result.frames, "message").at(-1)).toMatchObject({
        event: {
          payload: {
            message: { content: "CANNBot workflow completed." },
          },
        },
      });
      const requestBodies = server
        .captures()
        .map((capture: Record<string, unknown>) =>
          Buffer.from(String(capture.body_base64), "base64").toString("utf8"),
        );
      expect(
        requestBodies.some((body: string) =>
          body.includes("CANNBot orchestrator"),
        ),
      ).toBe(true);
      expect(
        requestBodies.some((body: string) =>
          body.includes("ascendc-kernel-architect"),
        ),
      ).toBe(true);
      expect(
        requestBodies.every((body: string) =>
          body.includes("Frozen A2 fixture skill"),
        ),
      ).toBe(true);
      expect(requestBodies[0]).toContain("<cannbot_harness_adapter>");
      expect(requestBodies[0]).toContain(
        "The generic user request describes the team outcome",
      );
      expect(requestBodies[1]).toContain(
        "Upstream `operators/{op}` source/build paths map to `submission/`",
      );
      expect(requestBodies[1]).toContain(
        "return that role artifact in your final response",
      );
      expect(requestBodies[1]).toContain(
        "Only the main orchestrator may call `submit`",
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("retries a transient 429 inside a CANNBot subagent under the same logical turn", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-subagent-retry";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 3 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-subagent-429-then-text",
        2,
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invoke(start);
      expect(result.code, result.stderr).toBe(0);
      expect(
        terminalFrames(result.frames),
        JSON.stringify(result.frames),
      ).toMatchObject([
        {
          type: "end_episode",
          result: {
            final_text: "CANNBot workflow completed.",
            num_turns: 3,
          },
        },
      ]);
      // The retry reuses the logical turn: three turn_starts for three
      // logical provider turns, never a fourth for the recovered child call.
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(3);
      const rawRequests = framesOfKind(
        result.frames,
        "provider_raw_request",
      ).map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      const rawResponses = framesOfKind(
        result.frames,
        "provider_raw_response",
      ).map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(
        rawRequests.map((payload) => payload.provider_session_kind),
      ).toEqual(["main", "subagent", "subagent", "main"]);
      const childAttempts = rawResponses.filter(
        (payload) => payload.provider_session_kind === "subagent",
      );
      expect(
        childAttempts.map((payload) => [
          payload.request_id,
          payload.status,
          payload.final,
        ]),
      ).toEqual([
        [`${episodeId}:provider:2:attempt:1`, 429, true],
        [`${episodeId}:provider:2:attempt:2`, 200, true],
      ]);
      // Every captured response bills exactly one correlated Usage event; the
      // failed child attempt preserves total correlation with explicit zeroes.
      const usages = framesOfKind(result.frames, "usage").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(usages.map((payload) => payload.request_id).sort()).toEqual(
        rawResponses.map((payload) => payload.request_id).sort(),
      );
      expect(
        usages.find(
          (payload) =>
            payload.request_id === `${episodeId}:provider:2:attempt:1`,
        ),
      ).toMatchObject({
        input_tokens: 0,
        output_tokens: 0,
        provider_session_kind: "subagent",
      });
      expect(
        usages.find(
          (payload) =>
            payload.request_id === `${episodeId}:provider:2:attempt:2`,
        ),
      ).toMatchObject({ provider_session_kind: "subagent" });
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("rejects Skill-on submit before every required role completes", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-incomplete-submit";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read backend",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write backend",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "submit",
            description: "submit",
            input_schema: { type: "object", properties: {} },
          },
        ],
        "tool-args",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invokeInteractive(start, (frame, write) => {
        if (frame.type !== "tool_request") return;
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: JSON.stringify({ submitted: true }),
        });
      });
      expect(result.code, result.stderr).toBe(0);
      expect(
        result.frames.filter((frame) => frame.type === "tool_request"),
      ).toEqual([]);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: {
            finish_reason: "stop",
          },
        },
      ]);
      const bodies = server
        .captures()
        .map((capture: Record<string, unknown>) =>
          Buffer.from(String(capture.body_base64), "base64").toString("utf8"),
        );
      expect(bodies.at(-1)).toContain(
        "submit rejected: CANNBot Workflow is incomplete",
      );
      expect(bodies.at(-1)).toContain(
        "architect, design_reviewer, developer, reviewer",
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("rejects an out-of-order CANNBot role before opening a child Session", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-out-of-order";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read backend",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write backend",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-out-of-order",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invoke(start);
      expect(result.code, result.stderr).toBe(0);
      expect(
        framesOfKind(result.frames, "provider_raw_request").map(
          (frame) =>
            (frame.event as { payload: { provider_session_kind: string } })
              .payload.provider_session_kind,
        ),
      ).toEqual(["main", "main"]);
      expect(
        result.frames.filter((frame) => frame.type === "tool_request"),
      ).toEqual([]);
      const bodies = server
        .captures()
        .map((capture: Record<string, unknown>) =>
          Buffer.from(String(capture.body_base64), "base64").toString("utf8"),
        );
      expect(bodies.at(-1)).toContain(
        "workflow: expected CANNBot role architect, received design_reviewer",
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("runs the four ordered CANNBot roles before main submit reaches the Task gateway", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-complete-workflow";
      const taskTool = (name: string) => ({
        schema_version: 1,
        name,
        description: name,
        input_schema: { type: "object", properties: {} },
      });
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: null, max_tool_calls: 16 },
        [
          taskTool("read_text_file"),
          taskTool("write_text_file"),
          taskTool("list_workspace"),
          taskTool("run_build"),
          taskTool("run_correctness"),
          taskTool("run_performance"),
          taskTool("submit"),
        ],
        "cannbot-workflow-submit",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const injectedMemory =
        "Relevant past experience:\n\n[memory 1]\nmem-episode-1: keep the tiling proof explicit.\n\nEnd of past experience.";
      start.request.memory_context = {
        schema_version: 1,
        injected_text: injectedMemory,
        memory_ids: ["mem-episode-1"],
        token_count: 13,
      };
      const result = await invokeInteractive(start, (frame, write) => {
        if (frame.type !== "tool_request") return;
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: JSON.stringify({
            submitted: true,
            submission_sha256: "b".repeat(64),
          }),
        });
      });
      expect(result.code, result.stderr).toBe(0);
      expect(
        result.frames
          .filter((frame) => frame.type === "tool_request")
          .map((frame) => frame.tool_name),
      ).toEqual(["submit"]);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: {
            finish_reason: "submit",
            num_turns: 9,
          },
        },
      ]);
      const requests = server
        .captures()
        .map((capture: Record<string, unknown>) =>
          JSON.parse(
            Buffer.from(String(capture.body_base64), "base64").toString("utf8"),
          ),
        ) as Array<{
        messages: Array<{ role: string; content?: unknown }>;
        tools: Array<{ function: { name: string } }>;
      }>;
      expect(requests).toHaveLength(9);
      const toolNames = (index: number) =>
        requests[index].tools.map((tool) => tool.function.name);
      expect(toolNames(0)).toEqual([
        "list_workspace",
        "submit",
        "read",
        "subagent",
      ]);
      const mainSystem = requests[0].messages.find(
        (message) => message.role === "system",
      );
      expect(String(mainSystem?.content)).toContain(
        "Enforce the Task request's evidence-driven stopping rule",
      );
      expect(String(mainSystem?.content)).toContain(
        "while a concrete, measurement-supported hypothesis remains",
      );
      expect(String(mainSystem?.content)).not.toContain(
        "finite candidate counts",
      );
      expect(String(mainSystem?.content)).not.toContain(
        "optimize and converge",
      );
      expect(String(mainSystem?.content)).toContain(
        "search depth is governed by the Task request's evidence-driven stopping rule",
      );
      for (const request of requests.slice(1)) {
        expect(JSON.stringify(request.messages)).not.toContain(
          "continue making measurable progress",
        );
      }
      expect(toolNames(1)).toEqual(["list_workspace", "read"]);
      expect(toolNames(5)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "read",
        "write",
        "edit",
      ]);
      expect(toolNames(7)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "read",
      ]);
      const rawKinds = framesOfKind(result.frames, "provider_raw_request").map(
        (frame) =>
          (frame.event as { payload: { provider_session_kind: string } })
            .payload.provider_session_kind,
      );
      expect(rawKinds).toEqual([
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
      ]);
      for (const index of [0, 1, 3, 5, 7]) {
        const system = requests[index].messages.find(
          (message) => message.role === "system",
        );
        expect(String(system?.content)).toContain(
          `<memory_context>\n${injectedMemory}\n</memory_context>`,
        );
      }
      expect(JSON.stringify(requests[8].messages)).toContain(
        'completed_roles=\\"architect,design_reviewer,developer,reviewer\\"',
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 30_000);

  it("runs the manifest-driven Full v2 roles with a repeated developer round and overlay-only authority", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFullV2Fixture(directory);
      const episodeId = "ep-cannbot-full-v2-repeat";
      const taskTool = (name: string) => ({
        schema_version: 1,
        name,
        description: name,
        input_schema: { type: "object", properties: {} },
      });
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: null, max_tool_calls: 16 },
        [
          taskTool("read_text_file"),
          taskTool("write_text_file"),
          taskTool("list_workspace"),
          taskTool("run_build"),
          taskTool("run_correctness"),
          taskTool("run_performance"),
          taskTool("submit"),
        ],
        "cannbot-full-v2-repeat-submit",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invokeInteractive(start, (frame, write) => {
        if (frame.type !== "tool_request") return;
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: JSON.stringify({
            submitted: true,
            submission_sha256: "c".repeat(64),
          }),
        });
      });
      expect(result.code, result.stderr).toBe(0);
      expect(
        result.frames
          .filter((frame) => frame.type === "tool_request")
          .map((frame) => frame.tool_name),
      ).toEqual(["submit"]);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: {
            finish_reason: "submit",
            num_turns: 11,
          },
        },
      ]);
      const requests = server
        .captures()
        .map((capture: Record<string, unknown>) =>
          JSON.parse(
            Buffer.from(String(capture.body_base64), "base64").toString("utf8"),
          ),
        ) as Array<{
        messages: Array<{ role: string; content?: unknown }>;
        tools: Array<{ function: { name: string } }>;
      }>;
      expect(requests).toHaveLength(11);
      const toolNames = (index: number) =>
        requests[index].tools.map((tool) => tool.function.name);
      expect(toolNames(0)).toEqual([
        "list_workspace",
        "submit",
        "read",
        "subagent",
      ]);
      expect(toolNames(1)).toEqual(["list_workspace", "read"]);
      expect(toolNames(5)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "read",
        "write",
        "edit",
      ]);
      expect(toolNames(7)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "read",
      ]);
      // The repeated developer round (request index 9) proves the repeatable
      // role was accepted after the required sequence completed.
      expect(toolNames(9)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "read",
        "write",
        "edit",
      ]);
      const rawKinds = framesOfKind(result.frames, "provider_raw_request").map(
        (frame) =>
          (frame.event as { payload: { provider_session_kind: string } })
            .payload.provider_session_kind,
      );
      expect(rawKinds).toEqual([
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
        "subagent",
        "main",
      ]);
      // Overlay authority: the v2 workflow contract comes from the
      // materialized root/role prompts, never from the harness adapter.
      const mainSystem = requests[0].messages.find(
        (message) => message.role === "system",
      );
      expect(String(mainSystem?.content)).toContain(
        "CANNBot Full v2 orchestrator overlay",
      );
      for (const request of requests) {
        expect(JSON.stringify(request.messages)).not.toContain(
          "<cannbot_harness_adapter>",
        );
      }
      const architectSystem = requests[1].messages.find(
        (message) => message.role === "system",
      );
      expect(String(architectSystem?.content)).toContain(
        "Full v2 overlay role architect",
      );
      const reviewerSystem = requests[7].messages.find(
        (message) => message.role === "system",
      );
      expect(String(reviewerSystem?.content)).toContain(
        "Full v2 overlay role reviewer",
      );
      // The repeated developer round keeps the completed-role ledger
      // idempotent: the repeat is accepted without appending a duplicate.
      expect(JSON.stringify(requests[10].messages)).toContain(
        'completed_roles=\\"architect,design_reviewer,developer,reviewer\\"',
      );
      expect(JSON.stringify(requests[10].messages)).not.toContain(
        'completed_roles=\\"architect,design_reviewer,developer,reviewer,developer\\"',
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 30_000);

  it("loads the manifest-driven Flash profile with a repeatable reviewer and main-owned tools", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFlashFixture(directory);
      const episodeId = "ep-cannbot-flash-review";
      const taskTool = (name: string) => ({
        schema_version: 1,
        name,
        description: name,
        input_schema: { type: "object", properties: {} },
      });
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 5, max_tool_calls: 8 },
        [
          taskTool("read_text_file"),
          taskTool("write_text_file"),
          taskTool("list_workspace"),
          taskTool("run_build"),
          taskTool("run_correctness"),
          taskTool("run_performance"),
          taskTool("submit"),
        ],
        "cannbot-flash-review-submit",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invokeInteractive(start, (frame, write) => {
        if (frame.type !== "tool_request") return;
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: JSON.stringify({
            submitted: true,
            submission_sha256: "c".repeat(64),
          }),
        });
      });
      expect(result.code, result.stderr).toBe(0);
      expect(
        result.frames
          .filter((frame) => frame.type === "tool_request")
          .map((frame) => frame.tool_name),
      ).toEqual(["submit"]);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { finish_reason: "submit", num_turns: 5 },
        },
      ]);
      const requests = server
        .captures()
        .map((capture: Record<string, unknown>) =>
          JSON.parse(
            Buffer.from(String(capture.body_base64), "base64").toString("utf8"),
          ),
        ) as Array<{
        messages: Array<{ role: string; content?: unknown }>;
        tools: Array<{
          function: {
            name: string;
            parameters?: {
              properties?: { role?: { anyOf?: Array<{ const?: string }> } };
            };
          };
        }>;
      }>;
      expect(requests).toHaveLength(5);
      const toolNames = (index: number) =>
        requests[index].tools.map((tool) => tool.function.name);
      expect(toolNames(0)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "submit",
        "read",
        "write",
        "edit",
        "subagent",
      ]);
      expect(toolNames(1)).toEqual([
        "list_workspace",
        "run_build",
        "run_correctness",
        "run_performance",
        "read",
      ]);
      expect(toolNames(2)).toEqual(toolNames(0));
      expect(toolNames(3)).toEqual(toolNames(1));
      const firstSubagent = requests[0].tools.find(
        (tool) => tool.function.name === "subagent",
      );
      expect(
        firstSubagent?.function.parameters?.properties?.role?.anyOf,
      ).toEqual([{ const: "reviewer", type: "string" }]);
      // Pin the real Pi edit-tool schema shape: the CANN acceptance verifier
      // once pinned a flat oldText/newText form that never matched the served
      // tool, failing the real canary's mechanism acceptance.
      const editParameters = requests[0].tools.find(
        (tool) => tool.function.name === "edit",
      )?.function.parameters as
        | {
            type?: string;
            properties?: Record<string, unknown>;
            required?: string[];
          }
        | undefined;
      expect(editParameters?.type).toBe("object");
      expect(Object.keys(editParameters?.properties ?? {}).sort()).toEqual([
        "edits",
        "path",
      ]);
      expect([...(editParameters?.required ?? [])].sort()).toEqual([
        "edits",
        "path",
      ]);
      const bodies = requests.map((request) =>
        JSON.stringify(request.messages),
      );
      expect(bodies[0]).toContain("CANNBot Flash primary fixture");
      expect(bodies[0]).toContain("Flash primary fixture skill");
      expect(bodies[0]).toContain("primary Flash implementer");
      expect(bodies[0]).toContain(
        "The generic user request is the operator Task you implement directly",
      );
      expect(bodies[0]).not.toContain(
        "The generic user request describes the team outcome",
      );
      expect(bodies[1]).toContain("Flash reviewer fixture");
      expect(bodies[4]).toContain('completed_roles=\\"reviewer\\"');
      expect(
        framesOfKind(result.frames, "provider_raw_request").map(
          (frame) =>
            (frame.event as { payload: { provider_session_kind: string } })
              .payload.provider_session_kind,
        ),
      ).toEqual(["main", "subagent", "main", "subagent", "main"]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 30_000);

  it("serializes parallel CANNBot subagent calls so every raw turn has one usage event", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-parallel-subagents";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 4 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-parallel-subagents",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invoke(start);
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: {
            final_text: "Parallel workflow completed.",
            num_turns: 4,
          },
        },
      ]);
      const requests = framesOfKind(result.frames, "provider_raw_request");
      const responses = framesOfKind(result.frames, "provider_raw_response");
      const usages = framesOfKind(result.frames, "usage");
      expect(requests).toHaveLength(4);
      expect(responses).toHaveLength(4);
      expect(usages).toHaveLength(4);
      const requestSessions = requests.map(
        (frame) =>
          (
            frame.event as {
              payload: {
                provider_session_id: string;
                provider_session_kind: "main" | "subagent";
              };
            }
          ).payload,
      );
      expect(
        requestSessions.filter(
          (session) => session.provider_session_kind === "subagent",
        ),
      ).toHaveLength(2);
      expect(
        new Set(
          requestSessions
            .filter((session) => session.provider_session_kind === "subagent")
            .map((session) => session.provider_session_id),
        ).size,
      ).toBe(2);
      const usageIds = usages.map(
        (frame) =>
          (frame.event as { payload: { request_id: string } }).payload
            .request_id,
      );
      expect(new Set(usageIds).size).toBe(4);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("routes a successful Pi native read through the real CANN Task tool name", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-native-read";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-native-read",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const toolRequests: Record<string, unknown>[] = [];
      const result = await invokeInteractive(start, (frame, write) => {
        if (frame.type !== "tool_request") return;
        toolRequests.push(frame);
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: "public task description",
        });
      });
      expect(result.code, result.stderr).toBe(0);
      expect(toolRequests).toMatchObject([
        {
          tool_name: "read_text_file",
          arguments: { path: "task/description.md" },
        },
      ]);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { final_text: "Native read completed.", num_turns: 2 },
        },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("rejects Pi native file paths outside the Episode workspace before the Task gateway", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-native-escape";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-native-escape",
      ) as { request: Record<string, unknown> };
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };
      const result = await invoke(start);
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: {
            final_text: "Native path guard observed.",
            num_turns: 2,
          },
        },
      ]);
      expect(result.frames.some((frame) => frame.type === "tool_request")).toBe(
        false,
      );
      const finalRequest = Buffer.from(
        String(server.captures().at(-1)?.body_base64),
        "base64",
      ).toString("utf8");
      expect(finalRequest).toContain(
        "Pi native file path escapes the Episode workspace",
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("continues a bounded length response in the same Pi Session", async () => {
    const episodeId = "ep-length-continuation";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "length-then-text",
      budget: { max_agent_turns: 3, max_output_tokens: 128 },
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(2);
    expect(framesOfKind(result.frames, "usage")).toHaveLength(2);
    expect(terminalFrames(result.frames)).toMatchObject([
      {
        type: "end_episode",
        result: {
          num_turns: 2,
          final_text: "Hello from the fake OpenAI server.",
          finish_reason: "stop",
        },
      },
    ]);
    const continuationPayload = JSON.parse(
      Buffer.from(
        String((server.captures()[1] as { body_base64: string }).body_base64),
        "base64",
      ).toString("utf8"),
    ) as { messages: Array<{ content?: string }> };
    expect(JSON.stringify(continuationPayload.messages)).toContain(
      "Your preceding response reached the configured output limit.",
    );
  });

  it("records a child Session request deadline and lets the main workflow continue", async () => {
    const server = await startFakeOpenAIServer({ slowStreamDelayMs: 500 });
    const { directory, credentialFile } = await credentialFixture();
    try {
      const { profileId, resourceRef, treeSha256, root } =
        await cannbotFixture(directory);
      const episodeId = "ep-cannbot-subagent-timeout";
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 3 },
        [
          {
            schema_version: 1,
            name: "read_text_file",
            description: "read",
            input_schema: { type: "object" },
          },
          {
            schema_version: 1,
            name: "write_text_file",
            description: "write",
            input_schema: { type: "object" },
          },
        ],
        "cannbot-subagent-timeout",
      ) as {
        request: Record<string, unknown> & {
          runtime_profile: {
            transport: { request_timeout_seconds: number };
          };
        };
      };
      start.request.runtime_profile.transport.request_timeout_seconds = 0.2;
      start.request.resource_refs = [resourceRef];
      start.request.resource_bundle = {
        profile_id: profileId,
        resource_ref: resourceRef,
        root,
        tree_sha256: treeSha256,
      };

      const result = await invoke(start);

      expect(result.code, result.stderr).toBe(0);
      expect(
        terminalFrames(result.frames),
        JSON.stringify(result.frames),
      ).toMatchObject([
        {
          type: "end_episode",
          result: {
            final_text: "CANNBot workflow continued after child timeout.",
          },
        },
      ]);
      const timeout = framesOfKind(result.frames, "provider_timeout");
      expect(timeout).toHaveLength(1);
      const timeoutPayload = (
        timeout[0].event as {
          payload: Record<string, unknown>;
        }
      ).payload;
      expect(timeoutPayload).toMatchObject({
        attempt: 1,
        timeout_seconds: 0.2,
        reason: "request_deadline",
      });
      const timedRequest = framesOfKind(result.frames, "provider_raw_request")
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .find((payload) => payload.request_id === timeoutPayload.request_id);
      expect(timedRequest).toMatchObject({
        provider_session_kind: "subagent",
      });
      expect(
        framesOfKind(result.frames, "provider_raw_response").some(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload
              .request_id === timeoutPayload.request_id,
        ),
      ).toBe(false);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("continues length responses until the configured turn budget", async () => {
    const episodeId = "ep-length-exhausted";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "length",
      budget: { max_agent_turns: 5, max_output_tokens: 128 },
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(5);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(5);
    expect(terminalFrames(result.frames)).toMatchObject([
      {
        type: "end_episode",
        result: {
          num_turns: 5,
          final_text: "still truncated",
          finish_reason: "max_agent_turns",
        },
      },
    ]);
  });

  it("keeps length recovery within the unchanged wall-time budget", async () => {
    const { result, server } = await runEpisode("ep-length-time-budget", {
      scenario: "length",
      budget: {
        max_agent_turns: null,
        max_output_tokens: 128,
        max_wall_time_seconds: 3,
      },
    });
    expect(server.captures().length).toBeGreaterThan(3);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "worker_error", stage: "budget" },
    ]);
  });

  it("pauses after a durable tool boundary then continues the same Pi Session", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    const episodeId = "ep-safe-point-pause";
    const pauseFile = join(directory, "pause.request");
    const tools = [
      {
        name: "exec_command",
        description: "Run a command",
        input_schema: {
          type: "object",
          properties: { command: { type: "string" } },
          required: ["command"],
        },
      },
    ];
    try {
      const request = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
        tools,
        "tool-args",
      ) as { request: Record<string, unknown> };
      request.request.pause_file = pauseFile;
      const paused = await invokeInteractive(request, (frame, write) => {
        if (frame.type !== "tool_request") return;
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: "hello world",
        });
        writeFileSync(pauseFile, "pause\n", "utf8");
      });
      expect(paused.code, paused.stderr).toBe(0);
      expect(paused.frames.at(-1)).toMatchObject({
        type: "worker_error",
        stage: "paused",
        episode_id: episodeId,
      });
      expect(framesOfKind(paused.frames, "usage")).toHaveLength(1);

      await rm(pauseFile);
      await writeFile(credentialFile, "test-secret");
      const resumed = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
        tools,
        "tool-args",
      ) as { request: Record<string, unknown> };
      resumed.request.resume_turn_offset = 1;
      const completed = await invoke(resumed);
      expect(completed.code, completed.stderr).toBe(0);
      expect(framesOfKind(completed.frames, "turn_start")).toMatchObject([
        { event: { payload: { turn_index: 2 } } },
      ]);
      // Reopening a persisted Pi Session must emit only the continuation,
      // never replay its historical provider capture into the new Runtime
      // invocation (the launcher concatenates the two durable transcripts).
      const resumedRequestIds = framesOfKind(
        completed.frames,
        "provider_raw_request",
      ).map(
        (frame) =>
          (frame.event as { payload: { request_id: string } }).payload
            .request_id,
      );
      expect(resumedRequestIds).toEqual([`${episodeId}:provider:2:attempt:1`]);
      expect(
        framesOfKind(completed.frames, "provider_raw_response").map(
          (frame) =>
            (frame.event as { payload: { request_id: string } }).payload
              .request_id,
        ),
      ).toEqual(resumedRequestIds);
      expect(
        framesOfKind(completed.frames, "usage").map(
          (frame) =>
            (frame.event as { payload: { request_id: string } }).payload
              .request_id,
        ),
      ).toEqual(resumedRequestIds);
      expect(terminalFrames(completed.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 2, finish_reason: "stop" },
        },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("reopens the same persisted Pi Session with durable turn numbering", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    const episodeId = "ep-persisted-session";
    try {
      const first = await invoke(
        startRequest(episodeId, directory, credentialFile, server.url, {
          max_agent_turns: 2,
        }),
      );
      expect(first.code, first.stderr).toBe(0);
      await access(join(directory, "pi-session", "memrl-session.json"));

      // The Worker deletes a run-scoped credential after reading it. A resumed
      // Worker obtains a new one, while the session fingerprint intentionally
      // binds only non-secret Episode inputs.
      await writeFile(credentialFile, "test-secret");
      const resumedRequest = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
      ) as {
        request: Record<string, unknown>;
      };
      resumedRequest.request.resume_turn_offset = 1;
      const resumed = await invoke(resumedRequest);
      expect(resumed.code, resumed.stderr).toBe(0);
      expect(framesOfKind(resumed.frames, "turn_start")).toMatchObject([
        { event: { payload: { turn_index: 2 } } },
      ]);
      expect(terminalFrames(resumed.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 2, finish_reason: "stop" },
        },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("reopens an exact persisted Session when an attested continuation resumes it", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    const episodeId = "ep-persisted-then-continuation";
    try {
      const first = await invoke(
        startRequest(episodeId, directory, credentialFile, server.url, {
          max_agent_turns: 2,
        }),
      );
      expect(first.code, first.stderr).toBe(0);
      const manifest = JSON.parse(
        readFileSync(
          join(directory, "pi-session", "memrl-session.json"),
          "utf8",
        ),
      ) as Record<string, unknown>;
      expect(manifest.continuation).toBeUndefined();

      await writeFile(credentialFile, "test-secret");
      const resumedRequest = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
      ) as { request: Record<string, unknown> };
      resumedRequest.request.resume_turn_offset = 1;
      resumedRequest.request.session_resume_mode = "continuation";
      const resumed = await invoke(resumedRequest);
      expect(resumed.code, resumed.stderr).toBe(0);
      expect(framesOfKind(resumed.frames, "turn_start")).toMatchObject([
        { event: { payload: { turn_index: 2 } } },
      ]);

      const providerCalls = server.captures().length;
      await writeFile(credentialFile, "test-secret");
      const changedRequest = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2 },
      ) as { request: Record<string, unknown> };
      changedRequest.request.resume_turn_offset = 1;
      changedRequest.request.session_resume_mode = "continuation";
      changedRequest.request.seed = 123456;
      const rejected = await invoke(changedRequest);
      expect(rejected.frames.at(-1)).toMatchObject({
        type: "worker_error",
        stage: "config",
      });
      expect(server.captures()).toHaveLength(providerCalls);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("starts an attested fresh continuation Session after a torn persisted request", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    const episodeId = "ep-fresh-continuation";
    try {
      const resumedRequest = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 3 },
      ) as { request: Record<string, unknown> };
      resumedRequest.request.resume_turn_offset = 1;
      resumedRequest.request.session_resume_mode = "continuation";

      const resumed = await invoke(resumedRequest);

      expect(resumed.code, resumed.stderr).toBe(0);
      expect(framesOfKind(resumed.frames, "turn_start")).toMatchObject([
        { event: { payload: { turn_index: 2 } } },
      ]);
      expect(terminalFrames(resumed.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 2, finish_reason: "stop" },
        },
      ]);
      const manifest = JSON.parse(
        readFileSync(
          join(directory, "pi-session", "memrl-session.json"),
          "utf8",
        ),
      ) as Record<string, unknown>;
      expect(manifest.continuation).toBe(true);
      const providerBody = JSON.parse(
        Buffer.from(
          String(server.captures()[0]?.body_base64),
          "base64",
        ).toString("utf8"),
      ) as { messages: Array<{ content: unknown }> };
      expect(JSON.stringify(providerBody.messages.at(-1)?.content)).toContain(
        "attested continuation after an operator pause",
      );

      await writeFile(credentialFile, "test-secret");
      const reopenedRequest = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 3 },
      ) as { request: Record<string, unknown> };
      reopenedRequest.request.resume_turn_offset = 2;
      reopenedRequest.request.session_resume_mode = "continuation";
      const reopened = await invoke(reopenedRequest);
      expect(reopened.code, reopened.stderr).toBe(0);
      expect(framesOfKind(reopened.frames, "turn_start")).toMatchObject([
        { event: { payload: { turn_index: 3 } } },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("continues compaction identity and budget in an attested continuation Session", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    const episodeId = "ep-continuation-compaction-offset";
    try {
      const request = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 2, max_output_tokens: 128 },
        [],
        "threshold-compact-redirect",
        0,
        "auto",
      ) as { request: Record<string, unknown> };
      request.request.resume_turn_offset = 1;
      request.request.resume_compaction_offset = 1;
      request.request.session_resume_mode = "continuation";

      const result = await invoke(request);

      expect(result.code, result.stderr).toBe(0);
      expect(framesOfKind(result.frames, "compaction_start")).toMatchObject([
        { event: { payload: { compaction_index: 2 } } },
      ]);
      expect(
        framesOfKind(result.frames, "provider_raw_request")
          .map(
            (frame) =>
              (frame.event as { payload: Record<string, unknown> }).payload,
          )
          .filter((payload) => payload.call_kind === "compaction")
          .map((payload) => [payload.request_id, payload.call_index]),
      ).toEqual([
        [`${episodeId}:provider:compaction:2:stream:1:attempt:1`, 2],
        [`${episodeId}:provider:compaction:2:stream:1:attempt:2`, 2],
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("accepts Python-shaped runtime_profile/credential_file and dispatches to the controlled endpoint", async () => {
    const server = await startFakeOpenAIServer();
    const directory = await mkdtemp(join(tmpdir(), "memrl-worker-contract-"));
    const credentialFile = join(directory, "credential");
    await writeFile(credentialFile, "test-secret");
    try {
      const defaultAgentDir = join(directory, "default-pi-agent");
      vi.stubEnv("PI_CODING_AGENT_DIR", defaultAgentDir);
      const episodeId = "ep-python-wire";
      const result = await invoke({
        protocol_version: 1,
        type: "start_episode",
        episode_id: episodeId,
        request: {
          // Shape intentionally mirrors AgentRunRequest.model_dump(mode="json") plus Python adapter fields.
          schema_version: 1,
          episode_id: episodeId,
          messages: [
            {
              schema_version: 1,
              role: "user",
              content: "Say hi",
              tool_call_id: null,
            },
          ],
          resource_refs: [],
          workspace_path: null,
          memory_context: null,
          tools: [],
          budget: {
            schema_version: 1,
            max_agent_turns: 1,
            max_input_tokens: null,
            max_output_tokens: null,
            max_tool_calls: null,
            max_wall_time_seconds: null,
          },
          seed: 7,
          session_policy: {
            schema_version: 1,
            fresh_session: true,
            raw_transport_logging: true,
          },
          agent_dir: directory,
          cwd: directory,
          runtime_instruction: "contract test",
          runtime_profile: profile(server.url),
          credential_file: credentialFile,
          identity: {
            episode_id: episodeId,
            request_id_prefix: `${episodeId}:provider`,
          },
        },
      });
      expect(result.code, result.stderr).toBe(0);
      expect(
        result.frames.some((frame) => frame.type === "end_episode"),
        JSON.stringify(result.frames),
      ).toBe(true);
      expect(result.frames.some((frame) => frame.type === "worker_error")).toBe(
        false,
      );
      expect(
        result.frames.filter(
          (frame) =>
            (frame.event as { kind?: string } | undefined)?.kind === "message",
        ),
      ).toHaveLength(1);
      expect(
        result.frames.find(
          (frame) =>
            (frame.event as { kind?: string } | undefined)?.kind === "usage",
        ),
      ).toMatchObject({
        event: {
          payload: { input_tokens: 11, output_tokens: 6 },
        },
      });
      expect(server.captures()).toHaveLength(1);
      await expect(
        access(join(defaultAgentDir, "auth.json")),
      ).rejects.toMatchObject({
        code: "ENOENT",
      });
      const payload = JSON.parse(
        Buffer.from(server.captures()[0].body_base64, "base64").toString(
          "utf8",
        ),
      );
      expect(payload).toMatchObject({
        model: "fake-openai-model",
        seed: 7,
        max_tokens: 128,
        chat_template_kwargs: { enable_thinking: false },
      });
    } finally {
      vi.unstubAllEnvs();
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 10_000);

  it("streams text with exact raw request/response bytes, header scenario selection and secret-free capture", async () => {
    const episodeId = "ep-exact-bytes";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "text",
    });
    expect(result.code, result.stderr).toBe(0);
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0].type).toBe("end_episode");

    // Scenario selection flowed through validated allowed_nonsecret_headers.
    const captures = server.captures();
    expect(captures).toHaveLength(1);
    expect(captures[0]).toMatchObject({
      method: "POST",
      path: "/v1/chat/completions",
      scenario: "text",
    });

    // Request/response/turn/usage correlation under one stable request ID.
    const requestId = `${episodeId}:provider:1:attempt:1`;
    const rawRequests = framesOfKind(result.frames, "provider_raw_request");
    const rawResponses = framesOfKind(result.frames, "provider_raw_response");
    expect(rawRequests).toHaveLength(1);
    expect(rawResponses).toHaveLength(1);
    expect(rawRequests[0].event).toMatchObject({
      payload: { request_id: requestId, attempt: 1 },
    });
    expect(rawResponses[0].event).toMatchObject({
      payload: { request_id: requestId, attempt: 1, status: 200, final: true },
    });
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    const usages = framesOfKind(result.frames, "usage");
    expect(usages).toHaveLength(1);
    expect(usages[0].event).toMatchObject({
      payload: { request_id: requestId, input_tokens: 11, output_tokens: 6 },
    });

    // Exact raw request bytes: Worker capture == server capture.
    const workerRequest = rawRequests[0].event as {
      payload: { body_base64: string };
    };
    expect(workerRequest.payload.body_base64).toBe(captures[0].body_base64);

    // Exact raw response bytes: Worker capture == the deterministic bytes the
    // server produced for the captured request payload.
    const workerResponse = rawResponses[0].event as {
      payload: { body_base64: string };
    };
    const payload = JSON.parse(
      Buffer.from(captures[0].body_base64, "base64").toString("utf8"),
    );
    const expected = await expectedResponseBytes(
      "text",
      payload,
      captures[0].sequence,
    );
    expect(
      Buffer.from(workerResponse.payload.body_base64, "base64").toString(
        "utf8",
      ),
    ).toBe(expected);

    // Normal streaming reassembles the full deterministic text.
    const messages = framesOfKind(result.frames, "message");
    expect(messages).toHaveLength(1);
    expect(messages[0].event).toMatchObject({
      payload: {
        message: {
          role: "assistant",
          content: "Hello from the fake OpenAI server.",
        },
      },
    });

    // Capture never persists Authorization/Cookie material.
    assertCaptureSecrecy(captures, "test-secret");
  });

  it("keeps structured reasoning_content separated from the final content", async () => {
    const episodeId = "ep-reasoning";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "reasoning",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["reasoning"]);
    // The raw stream carries reasoning deltas; the finalized assistant message
    // exposes only the answer, never the reasoning trace.
    const rawResponse = framesOfKind(result.frames, "provider_raw_response");
    expect(rawResponse).toHaveLength(1);
    const responseBody = Buffer.from(
      (rawResponse[0].event as { payload: { body_base64: string } }).payload
        .body_base64,
      "base64",
    ).toString("utf8");
    expect(responseBody).toContain('"reasoning_content":"Let"');
    expect(responseBody).toContain('"reasoning_tokens":3');
    const messages = framesOfKind(result.frames, "message");
    expect(messages).toHaveLength(1);
    expect(messages[0].event).toMatchObject({
      payload: {
        message: { role: "assistant", content: "The answer is 42." },
      },
    });
    expect(JSON.stringify(messages[0]).includes("Let me think.")).toBe(false);
    const usages = framesOfKind(result.frames, "usage");
    expect(usages).toHaveLength(1);
    expect(usages[0].event).toMatchObject({
      payload: {
        request_id: `${episodeId}:provider:1:attempt:1`,
        input_tokens: 13,
        output_tokens: 7,
      },
    });
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "end_episode",
      result: { final_text: "The answer is 42.", finish_reason: "stop" },
    });
    assertCaptureSecrecy(server.captures(), "test-secret");
  });

  it("emits per-turn message/usage evidence and last-turn final_text over a two-turn tool loop", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-two-turn-tool";
      const toolRequests: Record<string, unknown>[] = [];
      const toolSchema = {
        type: "object",
        properties: { command: { type: "string" } },
        required: ["command"],
      };
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 3 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: toolSchema,
            },
          ],
          "tool-args",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          toolRequests.push(frame);
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      // Exactly-once tool side effect: one tool_request with the stable ID.
      expect(toolRequests).toHaveLength(1);
      expect(toolRequests[0]).toMatchObject({
        call_id: `${episodeId}:turn:1:tool:1`,
        tool_name: "exec_command",
        arguments: { command: "echo hello world" },
      });
      const secondRequest = server.captures()[1] as {
        body_base64: string;
      };
      const secondPayload = JSON.parse(
        Buffer.from(secondRequest.body_base64, "base64").toString("utf8"),
      ) as { messages: Array<{ content: string }> };
      const visibleToolResult = secondPayload.messages.at(-1)?.content ?? "";
      expect(visibleToolResult).toContain(
        '<runtime_budget turn="1" max_agent_turns="3" remaining_turns="2" remaining_seconds="unbounded">',
      );
      expect(visibleToolResult).toContain("Convergence window is active");
      // One normalized message per completed assistant turn: the tool-call
      // turn carries no text; the continuation turn carries the final answer.
      const messages = result.frames.filter(
        (frame) => eventKind(frame) === "message",
      );
      expect(messages).toHaveLength(2);
      expect(messages[0].event).toMatchObject({
        payload: { message: { role: "assistant", content: "" } },
      });
      expect(messages[1].event).toMatchObject({
        payload: {
          message: { role: "assistant", content: "Tool result acknowledged." },
        },
      });
      // Usage is emitted once per turn under the stable request identity,
      // charged from raw prompt/completion tokens.
      const usages = result.frames.filter(
        (frame) => eventKind(frame) === "usage",
      );
      expect(usages).toHaveLength(2);
      expect(usages[0].event).toMatchObject({
        payload: {
          request_id: `${episodeId}:provider:1:attempt:1`,
          input_tokens: 21,
          output_tokens: 12,
        },
      });
      expect(usages[1].event).toMatchObject({
        payload: {
          request_id: `${episodeId}:provider:2:attempt:1`,
          input_tokens: 34,
          output_tokens: 5,
        },
      });
      const terminal = terminalFrames(result.frames);
      expect(terminal).toHaveLength(1);
      expect(terminal[0]).toMatchObject({
        type: "end_episode",
        result: {
          final_text: "Tool result acknowledged.",
          num_turns: 2,
          finish_reason: "stop",
        },
      });
      // Two turns, two requests, both scenario-selected by the header.
      const captures = server.captures();
      expect(captures).toHaveLength(2);
      expect(
        captures.map((capture: { scenario: string }) => capture.scenario),
      ).toEqual(["tool-args", "tool-args"]);
      // Exact tool schema on the first request; the continuation carries the
      // tool result pinned to the provider's stable call ID.
      const firstPayload = JSON.parse(
        Buffer.from(captures[0].body_base64, "base64").toString("utf8"),
      );
      expect(firstPayload.tools).toEqual([
        {
          type: "function",
          function: {
            name: "exec_command",
            description: "Run a command",
            parameters: toolSchema,
          },
        },
      ]);
      const continuationPayload = JSON.parse(
        Buffer.from(captures[1].body_base64, "base64").toString("utf8"),
      );
      expect(continuationPayload.tools).toEqual(firstPayload.tools);
      const toolMessage = continuationPayload.messages.find(
        (message: { role?: string }) => message.role === "tool",
      );
      expect(toolMessage).toMatchObject({
        role: "tool",
        tool_call_id: "call_fake_0001",
      });
      expect(toolMessage.content).toMatch(/^hello world\n<runtime_budget /);
      const assistantCall = continuationPayload.messages.find(
        (message: { role?: string }) => message.role === "assistant",
      );
      expect(assistantCall.tool_calls).toEqual([
        {
          id: "call_fake_0001",
          type: "function",
          function: {
            name: "exec_command",
            arguments: '{"command":"echo hello world"}',
          },
        },
      ]);
      // Per-turn raw correlation: one request/response pair per attempt ID.
      for (const turn of [1, 2]) {
        const requestId = `${episodeId}:provider:${turn}:attempt:1`;
        expect(
          framesOfKind(result.frames, "provider_raw_request").map(
            (frame) =>
              (frame.event as { payload: { request_id: string } }).payload
                .request_id,
          ),
        ).toContain(requestId);
        expect(
          framesOfKind(result.frames, "provider_raw_response").map(
            (frame) =>
              (frame.event as { payload: { request_id: string } }).payload
                .request_id,
          ),
        ).toContain(requestId);
      }
      assertCaptureSecrecy(captures, "test-secret");
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("preserves a null Engine turn cap as unbounded across a tool loop", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-unbounded-turns";
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: null },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: {
                type: "object",
                properties: { command: { type: "string" } },
                required: ["command"],
              },
            },
          ],
          "tool-args",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      const firstRequest = JSON.parse(
        Buffer.from(
          String(server.captures()[0].body_base64),
          "base64",
        ).toString("utf8"),
      ) as { messages: Array<{ role: string; content?: unknown }> };
      const system = firstRequest.messages.find(
        (message) => message.role === "system",
      );
      expect(String(system?.content)).toContain(
        "Explicit candidate quotas, if configured, still apply.",
      );
      expect(String(system?.content)).toContain("Stagnation is advisory.");
      expect(String(system?.content)).not.toContain(
        "evidence-driven stopping rule",
      );
      expect(server.captures()).toHaveLength(2);
      const firstPayload = JSON.parse(
        Buffer.from(
          (server.captures()[0] as { body_base64: string }).body_base64,
          "base64",
        ).toString("utf8"),
      ) as { messages: Array<{ content: string }> };
      expect(firstPayload.messages[0]?.content).toContain(
        "No Episode provider-turn cap is configured.",
      );
      const secondPayload = JSON.parse(
        Buffer.from(
          (server.captures()[1] as { body_base64: string }).body_base64,
          "base64",
        ).toString("utf8"),
      ) as { messages: Array<{ content: string }> };
      expect(secondPayload.messages.at(-1)?.content).toContain(
        '<runtime_budget turn="1" max_agent_turns="unbounded" remaining_turns="unbounded" remaining_seconds="unbounded">',
      );
      expect(secondPayload.messages.at(-1)?.content).not.toContain(
        "continue making measurable progress",
      );
      expect(terminalFrames(result.frames)).toEqual([
        expect.objectContaining({
          type: "end_episode",
          result: expect.objectContaining({
            num_turns: 2,
            finish_reason: "stop",
          }),
        }),
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("ends immediately after an accepted submit tool result without a redundant provider turn", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-submit-terminal";
      const pauseFile = join(directory, "pause.request");
      writeFileSync(pauseFile, "pause\n", "utf8");
      const request = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 1 },
        [
          {
            name: "submit",
            description: "Submit the current workspace",
            input_schema: { type: "object", properties: {} },
          },
        ],
        "tool-args",
      ) as { request: Record<string, unknown> };
      request.request.pause_file = pauseFile;
      const result = await invokeInteractive(request, (frame, write) => {
        if (frame.type !== "tool_request") return;
        write({
          protocol_version: 1,
          type: "tool_result",
          episode_id: episodeId,
          call_id: frame.call_id,
          output_text: JSON.stringify({
            submitted: true,
            submission_sha256: "a".repeat(64),
          }),
        });
      });
      expect(result.code, result.stderr).toBe(0);
      expect(server.captures()).toHaveLength(1);
      expect(terminalFrames(result.frames)).toEqual([
        expect.objectContaining({
          type: "end_episode",
          result: expect.objectContaining({
            num_turns: 1,
            finish_reason: "submit",
          }),
        }),
      ]);
      expect(
        (terminalFrames(result.frames)[0].result as { final_text: string })
          .final_text,
      ).toContain('"submitted":true');
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("ends normally on a trusted Task progress-termination directive", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-correctness-no-improvement";
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: null },
          [
            {
              name: "run_correctness",
              description: "Run trusted correctness",
              input_schema: { type: "object", properties: {} },
            },
          ],
          "tool-args",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: JSON.stringify({
              all_passed: false,
              passed_cases: 0,
              runtime_termination: {
                finish_reason: "correctness_no_improvement",
                threshold: 12,
              },
            }),
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(server.captures()).toHaveLength(1);
      expect(terminalFrames(result.frames)).toEqual([
        expect.objectContaining({
          type: "end_episode",
          result: expect.objectContaining({
            num_turns: 1,
            finish_reason: "correctness_no_improvement",
          }),
        }),
      ]);
      expect(
        (terminalFrames(result.frames)[0].result as { final_text: string })
          .final_text,
      ).toContain('"runtime_termination"');
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it.each(["run_correctness", "run_performance"])(
    "accepts trusted performance convergence from %s without another Provider turn",
    async (toolName) => {
      const server = await startFakeOpenAIServer();
      const { directory, credentialFile } = await credentialFixture();
      try {
        const episodeId = `ep-performance-no-improvement-${toolName}`;
        const result = await invokeInteractive(
          startRequest(
            episodeId,
            directory,
            credentialFile,
            server.url,
            { max_agent_turns: null },
            [
              {
                name: toolName,
                description: "Run trusted evaluator probe",
                input_schema: { type: "object", properties: {} },
              },
            ],
            "tool-args",
          ),
          (frame, write) => {
            if (frame.type !== "tool_request") return;
            write({
              protocol_version: 1,
              type: "tool_result",
              episode_id: episodeId,
              call_id: frame.call_id,
              output_text: JSON.stringify({
                runtime_termination: {
                  finish_reason: "performance_no_improvement",
                  threshold: 3,
                },
              }),
            });
          },
        );
        expect(result.code, result.stderr).toBe(0);
        expect(server.captures()).toHaveLength(1);
        expect(terminalFrames(result.frames)).toEqual([
          expect.objectContaining({
            type: "end_episode",
            result: expect.objectContaining({
              num_turns: 1,
              finish_reason: "performance_no_improvement",
            }),
          }),
        ]);
      } finally {
        await server.close();
        await rm(directory, { recursive: true, force: true });
      }
    },
  );

  it("freezes the workspace at max_agent_turns without treating the stable boundary as infrastructure failure", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-turn-limit-terminal";
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 1 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: {
                type: "object",
                properties: { command: { type: "string" } },
                required: ["command"],
              },
            },
          ],
          "tool-args",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "workspace mutation completed",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(server.captures()).toHaveLength(1);
      expect(terminalFrames(result.frames)).toEqual([
        expect.objectContaining({
          type: "end_episode",
          result: expect.objectContaining({
            num_turns: 1,
            finish_reason: "max_agent_turns",
          }),
        }),
      ]);
      expect(result.frames.some((frame) => frame.type === "worker_error")).toBe(
        false,
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("accepts cached prompt tokens under the cache-aware raw/Pi usage invariant", async () => {
    const episodeId = "ep-usage-cached";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "usage-cached",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["usage-cached"]);
    // Pi splits prompt_tokens into input + cacheRead; the invariant
    // raw.prompt == pi.input + pi.cacheRead + pi.cacheWrite must hold and
    // the emitted usage stays the conservative raw total.
    const usages = result.frames.filter(
      (frame) => eventKind(frame) === "usage",
    );
    expect(usages).toHaveLength(1);
    expect(usages[0].event).toMatchObject({
      payload: {
        request_id: `${episodeId}:provider:1:attempt:1`,
        input_tokens: 1024,
        output_tokens: 9,
      },
    });
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0].type).toBe("end_episode");
  });

  it("fails closed with usage_missing when a successful stream omits the usage chunk", async () => {
    const episodeId = "ep-missing-usage";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "missing-usage",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["missing-usage"]);
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "usage_missing",
    });
  });

  it("keeps the usage_missing stage when the exhausted retry body also omits [DONE]", async () => {
    // Every attempt returns the production DeepInfra byte shape (finish
    // chunk, no usage chunk, no [DONE]). Once the bounded in-place retry is
    // exhausted, the failed-turn classification parses the final raw body
    // with the line-based billing parser: missing usage must stay
    // usage_missing, never provider_schema over the absent [DONE].
    const episodeId = "ep-missing-usage-no-done";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "missing-usage-no-done",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures().length).toBeGreaterThanOrEqual(1);
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "usage_missing",
    });
  });

  it("tolerates a duplicated terminal chunk with exactly one message, usage and terminal frame", async () => {
    const episodeId = "ep-duplicate-terminal";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "duplicate-terminal",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["duplicate-terminal"]);
    const messages = framesOfKind(result.frames, "message");
    expect(messages).toHaveLength(1);
    expect(messages[0].event).toMatchObject({
      payload: {
        message: {
          role: "assistant",
          content: "Hello from the fake OpenAI server.",
        },
      },
    });
    const usages = framesOfKind(result.frames, "usage");
    expect(usages).toHaveLength(1);
    expect(usages[0].event).toMatchObject({
      payload: {
        request_id: `${episodeId}:provider:1:attempt:1`,
        input_tokens: 11,
        output_tokens: 6,
      },
    });
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "end_episode",
      result: { num_turns: 1, finish_reason: "stop" },
    });
  });

  it("maps a provider 429 to provider_transport with zero usage and one terminal frame", async () => {
    const episodeId = "ep-provider-429";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "error-429",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["error-429"]);
    const usages = framesOfKind(result.frames, "usage");
    expect(usages).toHaveLength(1);
    expect(usages[0].event).toMatchObject({
      payload: {
        request_id: `${episodeId}:provider:1:attempt:1`,
        input_tokens: 0,
        output_tokens: 0,
      },
    });
    const rawResponses = framesOfKind(result.frames, "provider_raw_response");
    expect(rawResponses).toHaveLength(1);
    expect(rawResponses[0].event).toMatchObject({
      payload: { request_id: `${episodeId}:provider:1:attempt:1`, status: 429 },
    });
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "provider_transport",
    });
  });

  it("retries a rate-limited provider turn in place and preserves both attempts", async () => {
    const episodeId = "ep-provider-429-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "error-429-then-text",
      maxRetries: 2,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(2);
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      2,
    );
    expect(framesOfKind(result.frames, "usage")).toMatchObject([
      { event: { payload: { input_tokens: 0, output_tokens: 0 } } },
      { event: { payload: { input_tokens: 11, output_tokens: 6 } } },
    ]);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "end_episode", result: { num_turns: 1, finish_reason: "stop" } },
    ]);
  }, 20_000);

  it("uses Pi Session retry for an HTTP-200 upstream SSE error without opening a second turn", async () => {
    const episodeId = "ep-sse-upstream-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "sse-upstream-error-then-text",
      maxRetries: 10,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(2);
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      2,
    );
    expect(framesOfKind(result.frames, "usage")).toMatchObject([
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:1`,
            input_tokens: 0,
            output_tokens: 0,
          },
        },
      },
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:2`,
            input_tokens: 11,
            output_tokens: 6,
          },
        },
      },
    ]);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "end_episode", result: { num_turns: 1, finish_reason: "stop" } },
    ]);
  }, 20_000);

  it("classifies a glued upstream SSE error as an embedded error, not usage_missing", async () => {
    // Production relay shape: content chunk, error chunk, and [DONE] glued
    // with single newlines (no blank-line record framing). The record-based
    // detector misread this as a clean usage-less stream; the line-based
    // scan must mirror the Engine and keep the embedded-error semantics:
    // attempt 1 billed explicit zero, bounded same-turn retry, one turn.
    const episodeId = "ep-sse-upstream-glued-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "sse-upstream-error-glued-then-text",
      maxRetries: 10,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(2);
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      2,
    );
    expect(framesOfKind(result.frames, "usage")).toMatchObject([
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:1`,
            input_tokens: 0,
            output_tokens: 0,
          },
        },
      },
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:2`,
            input_tokens: 11,
            output_tokens: 6,
          },
        },
      },
    ]);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "end_episode", result: { num_turns: 1, finish_reason: "stop" } },
    ]);
  }, 20_000);

  it("uses Pi Session retry for a usage-less 2xx stream without opening a second turn", async () => {
    const episodeId = "ep-missing-usage-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "missing-usage-then-text",
      maxRetries: 10,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(2);
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      2,
    );
    // The recovered attempt bills its real provider totals in the turn loop;
    // the end-of-episode sweep then bills the abandoned usage-less attempt
    // explicit zero, mirroring the SSE error-chunk treatment.
    expect(framesOfKind(result.frames, "usage")).toMatchObject([
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:2`,
            input_tokens: 11,
            output_tokens: 6,
          },
        },
      },
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:1`,
            input_tokens: 0,
            output_tokens: 0,
          },
        },
      },
    ]);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "end_episode", result: { num_turns: 1, finish_reason: "stop" } },
    ]);
  }, 20_000);

  it("retries a usage-less 2xx stream that omits [DONE] under the same logical turn", async () => {
    // The production-observed DeepInfra byte shape (m1 formal-run deaths):
    // clean HTTP 200, finish reason present, no usage chunk, no [DONE]. The
    // tap must reject it for Pi's bounded retry exactly like the
    // [DONE]-terminated variant.
    const episodeId = "ep-missing-usage-no-done-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "missing-usage-no-done-then-text",
      maxRetries: 10,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(2);
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      2,
    );
    expect(framesOfKind(result.frames, "usage")).toMatchObject([
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:2`,
            input_tokens: 11,
            output_tokens: 6,
          },
        },
      },
      {
        event: {
          payload: {
            request_id: `${episodeId}:provider:1:attempt:1`,
            input_tokens: 0,
            output_tokens: 0,
          },
        },
      },
    ]);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "end_episode", result: { num_turns: 1, finish_reason: "stop" } },
    ]);
  }, 20_000);

  it("does not expose a partial tool call before retrying a semantic SSE error", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-partial-tool-sse-retry";
      const toolRequests: Record<string, unknown>[] = [];
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 2 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: {
                type: "object",
                properties: { command: { type: "string" } },
                required: ["command"],
              },
            },
          ],
          "partial-tool-sse-error-then-tool",
          10,
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          toolRequests.push(frame);
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(toolRequests).toHaveLength(1);
      expect(toolRequests[0]).toMatchObject({
        call_id: `${episodeId}:turn:1:tool:1`,
        tool_name: "exec_command",
        arguments: { command: "echo hello world" },
      });
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(2);
      expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(
        3,
      );
      expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
        3,
      );
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 2, finish_reason: "stop" },
        },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("compacts a large tool result before dispatch and keeps the full response budget", async () => {
    const episodeId = "ep-context-preflight";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 5, max_output_tokens: 128 },
          [
            {
              name: "exec_command",
              description: "Run",
              input_schema: { type: "object" },
            },
          ],
          "context-preflight",
          0,
          "auto",
        ),
        (frame, write) => {
          if (frame.type === "tool_request")
            write({
              protocol_version: 1,
              type: "tool_result",
              episode_id: episodeId,
              call_id: frame.call_id,
              output_text: "large result ".repeat(500),
            });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(
        terminalFrames(result.frames)[0],
        JSON.stringify(result.frames),
      ).toMatchObject({
        type: "end_episode",
        result: { num_turns: 2, finish_reason: "stop" },
      });
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      const requests = framesOfKind(result.frames, "provider_raw_request").map(
        (f) => (f.event as { payload: Record<string, unknown> }).payload,
      );
      const agentRequests = requests.filter((r) => r.call_kind === "agent");
      expect(agentRequests).toHaveLength(2);
      for (const r of agentRequests)
        expect(
          JSON.parse(Buffer.from(String(r.body_base64), "base64").toString())
            .max_tokens,
        ).toBe(128);
      expect(framesOfKind(result.frames, "usage")).toHaveLength(
        requests.length,
      );
      expect(
        result.frames.filter((f) => f.type === "tool_request"),
      ).toHaveLength(1);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("continues with a bounded cap when preflight has nothing to compact", async () => {
    const episodeId = "ep-empty-preflight";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 5, max_output_tokens: 8192 },
        [
          {
            name: "exec_command",
            description: "Run",
            input_schema: { type: "object" },
          },
        ],
        "context-preflight",
        0,
        "auto",
      );
      const runtimeProfile = (
        start as { request: { runtime_profile: ReturnType<typeof profile> } }
      ).request.runtime_profile;
      runtimeProfile.model.context_window = 32768;
      runtimeProfile.model.max_tokens = 8192;
      runtimeProfile.session.compaction_reserve_tokens = 8192;
      runtimeProfile.session.compaction_keep_recent_tokens = 20000;
      const result = await invokeInteractive(start, (frame, write) => {
        if (frame.type === "tool_request")
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "x".repeat(25000),
          });
      });
      expect(
        terminalFrames(result.frames),
        JSON.stringify(result.frames),
      ).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 2, finish_reason: "stop" },
        },
      ]);
      expect(framesOfKind(result.frames, "compaction_end")).toMatchObject([
        {
          event: {
            payload: {
              successful: false,
              error_message:
                "Compaction failed: Nothing to compact (session too small)",
            },
          },
        },
      ]);
      const requests = framesOfKind(result.frames, "provider_raw_request").map(
        (f) => (f.event as { payload: { body_base64: string } }).payload,
      );
      expect(requests).toHaveLength(2);
      const cap = JSON.parse(
        Buffer.from(requests[1].body_base64, "base64").toString(),
      ).max_tokens;
      expect(cap).toBeGreaterThan(1);
      expect(cap).toBeLessThan(8192);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("compacts on context overflow, preserves one Agent turn, and audits the summary call", async () => {
    const episodeId = "ep-context-overflow-compaction";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 2, max_output_tokens: 128 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: { type: "object" },
            },
          ],
          "context-overflow-compact-retry",
          0,
          "auto",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toHaveLength(1);
      expect(
        terminalFrames(result.frames)[0].type,
        JSON.stringify(result.frames, null, 2),
      ).toBe("end_episode");
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(2);
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      expect(framesOfKind(result.frames, "compaction_end")).toHaveLength(1);

      const requests = framesOfKind(result.frames, "provider_raw_request").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(requests).toMatchObject([
        {
          request_id: `${episodeId}:provider:1:attempt:1`,
          call_kind: "agent",
          call_index: 1,
        },
        {
          request_id: `${episodeId}:provider:2:attempt:1`,
          call_kind: "agent",
          call_index: 2,
        },
        {
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:1`,
          call_kind: "compaction",
          call_index: 1,
        },
        {
          request_id: `${episodeId}:provider:2:attempt:2`,
          call_kind: "agent",
          call_index: 2,
        },
      ]);
      const usages = framesOfKind(result.frames, "usage").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(usages).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            request_id: `${episodeId}:provider:2:attempt:1`,
            input_tokens: 0,
            output_tokens: 0,
          }),
          expect.objectContaining({
            call_kind: "compaction",
            call_index: 1,
            input_tokens: 40,
            output_tokens: 4,
          }),
          expect.objectContaining({
            request_id: `${episodeId}:provider:2:attempt:2`,
            call_kind: "agent",
            call_index: 2,
            input_tokens: 11,
            output_tokens: 6,
          }),
        ]),
      );
      const compactionEnd = framesOfKind(result.frames, "compaction_end")[0]
        .event as { payload: Record<string, unknown> };
      expect(compactionEnd.payload).toMatchObject({
        compaction_index: 1,
        reason: "overflow",
        successful: true,
        will_retry: true,
      });
      expect(String(compactionEnd.payload.summary)).toContain(
        "Preserve the user request.",
      );
      const terminal = terminalFrames(result.frames)[0] as {
        result: Record<string, unknown>;
      };
      expect(terminal.result.num_turns).toBe(2);
      expect(server.captures()).toHaveLength(4);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("keeps raw/Usage correlation for completed turns after an overflow willRetry recovery", async () => {
    const episodeId = "ep-overflow-recovery-continues";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 3, max_output_tokens: 128 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: { type: "object" },
            },
          ],
          "context-overflow-compact-retry-continue",
          0,
          "auto",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      // Pi's overflow recovery removes the failed assistant message and
      // replays the turn without auto_retry_start. The stale queued turn
      // index must not shift later turns off their raw request ids; before
      // this was cleared, the Episode died in the final sweep with
      // "raw_capture: completed OpenAI turn 2 has no raw response".
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toHaveLength(1);
      expect(
        terminalFrames(result.frames)[0].type,
        JSON.stringify(result.frames, null, 2),
      ).toBe("end_episode");
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(3);
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      expect(framesOfKind(result.frames, "compaction_end")).toMatchObject([
        {
          event: {
            payload: { reason: "overflow", successful: true, will_retry: true },
          },
        },
      ]);

      const requests = framesOfKind(result.frames, "provider_raw_request").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(requests).toMatchObject([
        {
          request_id: `${episodeId}:provider:1:attempt:1`,
          call_kind: "agent",
          call_index: 1,
        },
        {
          request_id: `${episodeId}:provider:2:attempt:1`,
          call_kind: "agent",
          call_index: 2,
        },
        {
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:1`,
          call_kind: "compaction",
          call_index: 1,
        },
        {
          request_id: `${episodeId}:provider:2:attempt:2`,
          call_kind: "agent",
          call_index: 2,
        },
        {
          request_id: `${episodeId}:provider:3:attempt:1`,
          call_kind: "agent",
          call_index: 3,
        },
      ]);
      const usages = framesOfKind(result.frames, "usage").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      // Every provider attempt is billed exactly once, under its own request
      // id and logical call index.
      expect(usages).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            request_id: `${episodeId}:provider:1:attempt:1`,
            call_kind: "agent",
            call_index: 1,
            input_tokens: 21,
            output_tokens: 12,
          }),
          expect.objectContaining({
            request_id: `${episodeId}:provider:2:attempt:1`,
            input_tokens: 0,
            output_tokens: 0,
          }),
          expect.objectContaining({
            request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:1`,
            call_kind: "compaction",
            call_index: 1,
            input_tokens: 40,
            output_tokens: 4,
          }),
          expect.objectContaining({
            request_id: `${episodeId}:provider:2:attempt:2`,
            call_kind: "agent",
            call_index: 2,
            input_tokens: 21,
            output_tokens: 12,
          }),
          expect.objectContaining({
            request_id: `${episodeId}:provider:3:attempt:1`,
            call_kind: "agent",
            call_index: 3,
            input_tokens: 11,
            output_tokens: 6,
          }),
        ]),
      );
      expect(usages).toHaveLength(5);
      const terminal = terminalFrames(result.frames)[0] as {
        result: Record<string, unknown>;
      };
      expect(terminal.result.num_turns).toBe(3);
      expect(server.captures()).toHaveLength(5);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("audits a split-turn threshold compaction as two streams of one logical compaction", async () => {
    const episodeId = "ep-threshold-split-compaction";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 6, max_output_tokens: 128 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: { type: "object" },
            },
          ],
          "threshold-split-compaction",
          0,
          "auto",
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 3, finish_reason: "stop" },
        },
      ]);
      // One logical compaction, one budget unit, one start/end pair.
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      expect(framesOfKind(result.frames, "compaction_end")).toHaveLength(1);

      const requests = framesOfKind(result.frames, "provider_raw_request").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      const compactionRequests = requests.filter(
        (payload) => payload.call_kind === "compaction",
      );
      // Pi's split turn drives two summarization streams; each keeps a
      // unique request id under the shared logical compaction index.
      expect(
        compactionRequests.map((payload) => [
          payload.request_id,
          payload.call_index,
        ]),
      ).toEqual([
        [`${episodeId}:provider:compaction:1:stream:1:attempt:1`, 1],
        [`${episodeId}:provider:compaction:1:stream:2:attempt:1`, 1],
      ]);
      const usages = framesOfKind(result.frames, "usage").map(
        (frame) =>
          (frame.event as { payload: Record<string, unknown> }).payload,
      );
      expect(
        usages.filter((payload) => payload.call_kind === "compaction"),
      ).toEqual([
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:1`,
          call_index: 1,
          input_tokens: 3000,
          output_tokens: 3,
        }),
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:2:attempt:1`,
          call_index: 1,
          input_tokens: 120,
          output_tokens: 3,
        }),
      ]);
      const compactionEnd = framesOfKind(result.frames, "compaction_end")[0]
        .event as { payload: Record<string, unknown> };
      expect(compactionEnd.payload).toMatchObject({
        compaction_index: 1,
        reason: "threshold",
        successful: true,
        will_retry: false,
      });
      const summary = String(compactionEnd.payload.summary);
      expect(summary).toContain("History summary.");
      expect(summary).toContain("Turn Context (split turn)");
      expect(summary).toContain("Prefix summary.");
      expect(server.captures()).toHaveLength(5);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("stacks a redirected retry inside one compaction stream namespace and bills the final attempt", async () => {
    const episodeId = "ep-threshold-compact-redirect";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 2, max_output_tokens: 128 },
          [],
          "threshold-compact-redirect",
          0,
          "auto",
        ),
        () => {},
      );
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 1, finish_reason: "stop" },
        },
      ]);
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      expect(framesOfKind(result.frames, "compaction_end")).toHaveLength(1);

      const compactionRequests = framesOfKind(
        result.frames,
        "provider_raw_request",
      )
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .filter((payload) => payload.call_kind === "compaction");
      // Both HTTP hops stay inside the :stream:1 namespace; reconciliation
      // must use the final attempt.
      expect(
        compactionRequests.map((payload) => [
          payload.request_id,
          payload.call_index,
        ]),
      ).toEqual([
        [`${episodeId}:provider:compaction:1:stream:1:attempt:1`, 1],
        [`${episodeId}:provider:compaction:1:stream:1:attempt:2`, 1],
      ]);
      const compactionUsages = framesOfKind(result.frames, "usage")
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .filter((payload) => payload.call_kind === "compaction");
      // Hop 1 (307) carries explicit zero; hop 2 carries the real Usage.
      expect(compactionUsages).toEqual([
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:1`,
          input_tokens: 0,
          output_tokens: 0,
        }),
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:2`,
          input_tokens: 11,
          output_tokens: 6,
        }),
      ]);
      const compactionEnd = framesOfKind(result.frames, "compaction_end")[0]
        .event as { payload: Record<string, unknown> };
      expect(compactionEnd.payload).toMatchObject({
        compaction_index: 1,
        reason: "threshold",
        successful: true,
      });
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("retries a usage-less summarization stream within the same stream and reconciles only the successful one", async () => {
    const episodeId = "ep-threshold-compact-retry-stream";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 2, max_output_tokens: 128 },
          [],
          "threshold-compact-missing-usage-then-summary",
          1,
          "auto",
        ),
        () => {},
      );
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 1, finish_reason: "stop" },
        },
      ]);
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      expect(framesOfKind(result.frames, "compaction_end")).toHaveLength(1);

      const compactionRequests = framesOfKind(
        result.frames,
        "provider_raw_request",
      )
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .filter((payload) => payload.call_kind === "compaction");
      // Pi's retry preserves the summary stream and increments its attempt.
      expect(
        compactionRequests.map((payload) => [
          payload.request_id,
          payload.call_index,
        ]),
      ).toEqual([
        [`${episodeId}:provider:compaction:1:stream:1:attempt:1`, 1],
        [`${episodeId}:provider:compaction:1:stream:1:attempt:2`, 1],
      ]);
      const compactionUsages = framesOfKind(result.frames, "usage")
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .filter((payload) => payload.call_kind === "compaction");
      // compaction_end reconciles only the successful stream; the rejected
      // usage-less stream is billed explicit zero by the end-of-episode sweep.
      expect(compactionUsages).toEqual([
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:2`,
          input_tokens: 3000,
          output_tokens: 3,
        }),
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:1`,
          input_tokens: 0,
          output_tokens: 0,
        }),
      ]);
      const compactionEnd = framesOfKind(result.frames, "compaction_end")[0]
        .event as { payload: Record<string, unknown> };
      expect(compactionEnd.payload).toMatchObject({
        compaction_index: 1,
        reason: "threshold",
        successful: true,
      });
      expect(String(compactionEnd.payload.summary)).toContain(
        "Recovered summary.",
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("recovers a compaction fetch failure before Response without an orphan request", async () => {
    const episodeId = "ep-threshold-compact-fetch-retry";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 2, max_output_tokens: 128 },
          [],
          "threshold-compact-fetch-failure-then-summary",
          1,
          "auto",
        ),
        () => {},
        // The tap's in-place connection retry sleeps 10s before re-dispatch.
        30_000,
      );
      expect(result.code, result.stderr).toBe(0);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 1, finish_reason: "stop" },
        },
      ]);
      expect(framesOfKind(result.frames, "compaction_start")).toHaveLength(1);
      expect(framesOfKind(result.frames, "compaction_end")).toHaveLength(1);

      const compactionRequests = framesOfKind(
        result.frames,
        "provider_raw_request",
      )
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .filter((payload) => payload.call_kind === "compaction");
      // The tap's connection-stage retry preserves the summary stream and
      // increments its attempt.
      expect(
        compactionRequests.map((payload) => [
          payload.request_id,
          payload.call_index,
        ]),
      ).toEqual([
        [`${episodeId}:provider:compaction:1:stream:1:attempt:1`, 1],
        [`${episodeId}:provider:compaction:1:stream:1:attempt:2`, 1],
      ]);
      const compactionUsages = framesOfKind(result.frames, "usage")
        .map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload,
        )
        .filter((payload) => payload.call_kind === "compaction");
      // compaction_end reconciles only the successful attempt; the destroyed
      // pre-response attempt has no captured response and bills nothing.
      expect(compactionUsages).toEqual([
        expect.objectContaining({
          request_id: `${episodeId}:provider:compaction:1:stream:1:attempt:2`,
          input_tokens: 3000,
          output_tokens: 3,
        }),
      ]);
      const compactionEnd = framesOfKind(result.frames, "compaction_end")[0]
        .event as { payload: Record<string, unknown> };
      expect(compactionEnd.payload).toMatchObject({
        compaction_index: 1,
        reason: "threshold",
        successful: true,
      });
      expect(String(compactionEnd.payload.summary)).toContain(
        "Recovered summary.",
      );
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 30_000);

  it("does not retry an authentication failure even when the transport bound is two", async () => {
    const episodeId = "ep-provider-auth-no-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "error-401",
      maxRetries: 2,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      1,
    );
    expect(framesOfKind(result.frames, "usage")).toMatchObject([
      { event: { payload: { input_tokens: 0, output_tokens: 0 } } },
    ]);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "worker_error", stage: "provider_transport" },
    ]);
  });

  it.each(["error-500", "error-503"])(
    "maps a provider %s to provider_transport and emits zero usage for the failed attempt",
    async (scenario) => {
      const episodeId = `ep-provider-${scenario}`;
      const { server, result } = await runEpisode(episodeId, { scenario });
      expect(result.code, result.stderr).toBe(0);
      expect(
        server
          .captures()
          .map((capture: { scenario: string }) => capture.scenario),
      ).toEqual([scenario]);
      // Total correlation: the completed non-generation HTTP error still gets
      // an explicit zero-usage event for its request identity.
      const usages = result.frames.filter(
        (frame) => eventKind(frame) === "usage",
      );
      expect(usages).toHaveLength(1);
      expect(usages[0].event).toMatchObject({
        payload: {
          request_id: `${episodeId}:provider:1:attempt:1`,
          input_tokens: 0,
          output_tokens: 0,
        },
      });
      const terminal = terminalFrames(result.frames);
      expect(terminal).toHaveLength(1);
      expect(terminal[0]).toMatchObject({
        type: "worker_error",
        stage: "provider_transport",
      });
    },
  );

  it("fails closed with usage_missing on a malformed SSE data line", async () => {
    // The billing parser is line-based and mirrors the Engine: a data line
    // that fails JSON.parse is fatal usage evidence damage on both ends
    // (Engine: "usage_missing: malformed usage in successful response").
    const episodeId = "ep-malformed-sse";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "malformed-sse",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["malformed-sse"]);
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "usage_missing",
    });
  });

  it("fails closed with raw_capture when the stream disconnects mid-response", async () => {
    const episodeId = "ep-disconnect";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "disconnect",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["disconnect"]);
    // The reset stream has no complete response and no Usage; the request
    // still correlates to its turn and there is exactly one terminal frame.
    const rawRequests = framesOfKind(result.frames, "provider_raw_request");
    expect(rawRequests).toHaveLength(1);
    expect(rawRequests[0].event).toMatchObject({
      payload: { request_id: `${episodeId}:provider:1:attempt:1` },
    });
    // No complete response body exists, so no raw response frame is emitted
    // either: the attempt stays request-only and flush() fails closed.
    expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
      0,
    );
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "raw_capture",
    });
  });

  it("retries a disconnected stream in place without fabricating the failed response", async () => {
    const episodeId = "ep-disconnect-retry";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "disconnect-then-text",
      maxRetries: 2,
    });
    expect(result.code, result.stderr).toBe(0);
    expect(server.captures()).toHaveLength(2);
    expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
    expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(2);
    const rawResponses = framesOfKind(result.frames, "provider_raw_response");
    expect(rawResponses).toHaveLength(1);
    expect(rawResponses[0].event).toMatchObject({
      payload: {
        request_id: `${episodeId}:provider:1:attempt:2`,
        status: 200,
        final: true,
      },
    });
    expect(framesOfKind(result.frames, "usage")).toHaveLength(1);
    expect(terminalFrames(result.frames)).toMatchObject([
      { type: "end_episode", result: { num_turns: 1, finish_reason: "stop" } },
    ]);
  });

  it("retries pre-response connection failures in place without consuming a Session retry", async () => {
    const episodeId = "ep-connect-retry";
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      // Two pre-response socket resets exercise the tap's full backoff
      // schedule (10s + 30s real time) before the third dispatch succeeds.
      // The SDK idle backstop (2x request_timeout_seconds) spans the whole
      // dispatch including in-tap retries, so raise the profile timeout past
      // the backoff total.
      const start = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        { max_agent_turns: 1, max_output_tokens: 128 },
        [],
        "connect-failure-twice-then-text",
      ) as { request: Record<string, unknown> };
      (
        start.request.runtime_profile as {
          transport: { request_timeout_seconds: number };
        }
      ).transport.request_timeout_seconds = 30;
      const result = await invoke(start, 80_000);
      expect(result.code, result.stderr).toBe(0);
      expect(server.captures()).toHaveLength(3);
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(1);
      const rawRequests = framesOfKind(result.frames, "provider_raw_request");
      expect(
        rawRequests.map(
          (frame) =>
            (frame.event as { payload: Record<string, unknown> }).payload
              .request_id,
        ),
      ).toEqual([
        `${episodeId}:provider:1:attempt:1`,
        `${episodeId}:provider:1:attempt:2`,
        `${episodeId}:provider:1:attempt:3`,
      ]);
      const rawResponses = framesOfKind(result.frames, "provider_raw_response");
      expect(rawResponses).toHaveLength(1);
      expect(rawResponses[0].event).toMatchObject({
        payload: {
          request_id: `${episodeId}:provider:1:attempt:3`,
          status: 200,
          final: true,
        },
      });
      expect(framesOfKind(result.frames, "usage")).toHaveLength(1);
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 1, finish_reason: "stop" },
        },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 90_000);

  it("retries a partial tool stream before emitting exactly one tool action", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-partial-tool-retry";
      const toolRequests: Record<string, unknown>[] = [];
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          { max_agent_turns: 3 },
          [
            {
              name: "exec_command",
              description: "Run a command",
              input_schema: {
                type: "object",
                properties: { command: { type: "string" } },
                required: ["command"],
              },
            },
          ],
          "partial-tool-disconnect-then-tool",
          2,
        ),
        (frame, write) => {
          if (frame.type !== "tool_request") return;
          toolRequests.push(frame);
          write({
            protocol_version: 1,
            type: "tool_result",
            episode_id: episodeId,
            call_id: frame.call_id,
            output_text: "hello world",
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      expect(toolRequests).toHaveLength(1);
      expect(toolRequests[0]).toMatchObject({
        call_id: `${episodeId}:turn:1:tool:1`,
        tool_name: "exec_command",
        arguments: { command: "echo hello world" },
      });
      expect(framesOfKind(result.frames, "turn_start")).toHaveLength(2);
      expect(framesOfKind(result.frames, "provider_raw_request")).toHaveLength(
        3,
      );
      expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
        2,
      );
      expect(terminalFrames(result.frames)).toMatchObject([
        {
          type: "end_episode",
          result: { num_turns: 2, finish_reason: "stop" },
        },
      ]);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  }, 20_000);

  it("follows a same-origin redirect as a second captured attempt", async () => {
    const episodeId = "ep-redirect-same-origin";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "redirect-same-origin",
    });
    expect(result.code, result.stderr).toBe(0);
    expect(
      server
        .captures()
        .map(
          (capture: { path: string; scenario: string }) =>
            `${capture.scenario}@${capture.path}`,
        ),
    ).toEqual([
      "redirect-same-origin@/v1/chat/completions",
      "text@/v1/chat/completions-redirected",
    ]);
    // Each hop is its own raw request/response pair with a stable attempt
    // correlation; Usage is attributed to the final (2xx) attempt.
    const rawRequests = framesOfKind(result.frames, "provider_raw_request");
    const rawResponses = framesOfKind(result.frames, "provider_raw_response");
    expect(rawRequests).toHaveLength(2);
    expect(rawResponses).toHaveLength(2);
    expect(rawRequests[1].event).toMatchObject({
      payload: { request_id: `${episodeId}:provider:1:attempt:2` },
    });
    // Hop 1 (302) carries explicit zero Usage for total correlation; hop 2
    // (final 2xx) carries the real provider Usage of the completed turn.
    const usage = framesOfKind(result.frames, "usage");
    expect(usage).toHaveLength(2);
    expect(usage[0].event).toMatchObject({
      payload: {
        request_id: `${episodeId}:provider:1:attempt:1`,
        input_tokens: 0,
        output_tokens: 0,
      },
    });
    expect(usage[1].event).toMatchObject({
      payload: { request_id: `${episodeId}:provider:1:attempt:2` },
    });
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({ type: "end_episode" });
  });

  it("rejects a cross-origin redirect before dispatch so credentials never leak", async () => {
    const episodeId = "ep-redirect-cross-origin";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "redirect-cross-origin",
    });
    expect(result.code, result.stderr).toBe(0);
    // Exactly one request reached the fake server. The 302 target lives on
    // 127.0.0.1:9 (closed): had the Authorization-bearing request been
    // dispatched, the failure would be a connection error, not this rejection.
    expect(
      server
        .captures()
        .map((capture: { scenario: string }) => capture.scenario),
    ).toEqual(["redirect-cross-origin"]);
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    // The OpenAI client wraps the tap's rejection reason into its generic
    // connection error; the precise pre-dispatch guarantee (exactly one
    // dispatch, rejection before any cross-origin byte leaves) is pinned by
    // the TapFetch unit test in tap-fetch.test.ts.
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "provider_transport",
    });
  });

  it("aborts a slow stream at the profile request timeout without fabricating evidence", async () => {
    const server = await startFakeOpenAIServer({ slowStreamDelayMs: 500 });
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-request-timeout";
      const request = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        {},
        [],
        "slow-stream",
      ) as {
        request: {
          runtime_profile: {
            transport: { request_timeout_seconds: number };
          };
        };
      };
      // 200ms timeout against 500ms chunk delays: deterministic abort mid-stream.
      request.request.runtime_profile.transport.request_timeout_seconds = 0.2;
      const result = await invoke(request);
      expect(result.code, result.stderr).toBe(0);
      expect(
        server
          .captures()
          .map((capture: { scenario: string }) => capture.scenario),
      ).toEqual(["slow-stream"]);
      // flush() turns the incomplete evidence into one terminal failure.
      expect(framesOfKind(result.frames, "provider_raw_response")).toHaveLength(
        0,
      );
      expect(framesOfKind(result.frames, "provider_timeout")).toMatchObject([
        {
          event: {
            payload: {
              request_id: `${episodeId}:provider:1:attempt:1`,
              attempt: 1,
              timeout_seconds: 0.2,
              reason: "request_deadline",
            },
          },
        },
      ]);
      const terminal = terminalFrames(result.frames);
      expect(terminal).toHaveLength(1);
      expect(terminal[0]).toMatchObject({
        type: "worker_error",
        stage: "provider_transport",
      });
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("rejects a secret-bearing allowed_nonsecret_headers entry before dispatch", async () => {
    const server = await startFakeOpenAIServer();
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-forbidden-header";
      const request = startRequest(
        episodeId,
        directory,
        credentialFile,
        server.url,
        {},
      ) as {
        request: {
          runtime_profile: {
            provider: { allowed_nonsecret_headers: Record<string, string> };
          };
        };
      };
      request.request.runtime_profile.provider.allowed_nonsecret_headers = {
        authorization: "Bearer smuggled",
      };
      const result = await invoke(request);
      expect(result.code, result.stderr).toBe(0);
      const terminal = terminalFrames(result.frames);
      expect(terminal).toHaveLength(1);
      expect(terminal[0]).toMatchObject({
        type: "worker_error",
        stage: "config",
      });
      // Fail-closed before dispatch: nothing reached the server.
      expect(server.captures()).toHaveLength(0);
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("enforces budget.max_wall_time_seconds with a budget terminal stage", async () => {
    const episodeId = "ep-wall-time";
    const { server, result } = await runEpisode(episodeId, {
      scenario: "slow-stream",
      budget: { max_wall_time_seconds: 1 },
      serverOptions: { slowStreamDelayMs: 400 },
    });
    expect(result.code, result.stderr).toBe(0);
    const captures = server
      .captures()
      .map((capture: { scenario: string }) => capture.scenario);
    // On a loaded host the one-second wall fence may expire during local
    // pre-dispatch setup. Both legal interleavings must produce the same
    // typed budget terminal and must never dispatch more than once.
    expect(captures.length).toBeLessThanOrEqual(1);
    expect(
      captures.every((scenario: string) => scenario === "slow-stream"),
    ).toBe(true);
    const terminal = terminalFrames(result.frames);
    expect(terminal).toHaveLength(1);
    expect(terminal[0]).toMatchObject({
      type: "worker_error",
      stage: "budget",
      message: "budget: max_wall_time_seconds=1 exceeded",
    });
  }, 20_000);

  it("terminates with a cancel stage on explicit cancel", async () => {
    const server = await startFakeOpenAIServer({
      slowStreamDelayMs: 400,
    });
    const { directory, credentialFile } = await credentialFixture();
    try {
      const episodeId = "ep-explicit-cancel";
      const result = await invokeInteractive(
        startRequest(
          episodeId,
          directory,
          credentialFile,
          server.url,
          {},
          [],
          "slow-stream",
        ),
        (frame, write) => {
          if (eventKind(frame) !== "turn_start") return;
          write({
            protocol_version: 1,
            type: "cancel",
            episode_id: episodeId,
          });
        },
      );
      expect(result.code, result.stderr).toBe(0);
      // Cancellation races dispatch: the request may legitimately never reach
      // the server, so no capture-count assertion is made here.
      const terminal = terminalFrames(result.frames);
      expect(terminal).toHaveLength(1);
      expect(terminal[0]).toMatchObject({
        type: "worker_error",
        stage: "cancel",
      });
    } finally {
      await server.close();
      await rm(directory, { recursive: true, force: true });
    }
  });
});
