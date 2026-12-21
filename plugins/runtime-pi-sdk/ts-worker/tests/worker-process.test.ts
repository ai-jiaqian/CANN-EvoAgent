import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const worker = fileURLToPath(new URL("../dist/worker.js", import.meta.url));

async function invoke(
  line: string,
): Promise<{ code: number | null; frames: unknown[] }> {
  const child = spawn(process.execPath, [worker], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  child.stdout.on("data", (chunk: string) => (stdout += chunk));
  child.stderr.on("data", (chunk: string) => (stderr += chunk));
  child.stdin.end(`${line}\n`);
  const code = await new Promise<number | null>((resolve, reject) => {
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`worker did not terminate; stderr=${stderr}`));
    }, 5000);
    child.once("close", (value) => {
      clearTimeout(timer);
      resolve(value);
    });
  });
  const frames = stdout
    .split("\n")
    .filter(Boolean)
    .map((frame) => JSON.parse(frame) as unknown);
  return { code, frames };
}

describe("worker process fail-closed shutdown", () => {
  it("emits one protocol error and terminates on malformed NDJSON", async () => {
    const result = await invoke("not-json");
    expect(result.code).toBe(0);
    expect(result.frames).toHaveLength(1);
    expect(result.frames[0]).toMatchObject({
      protocol_version: 1,
      type: "worker_error",
      episode_id: "protocol",
      stage: "protocol",
    });
  });

  it("emits one config error and terminates when isolated auth is absent", async () => {
    const result = await invoke(
      JSON.stringify({
        protocol_version: 1,
        type: "start_episode",
        episode_id: "ep-worker-error",
        request: {
          agent_dir: "/definitely/missing/memrl-agent-dir",
          messages: [],
        },
      }),
    );
    expect(result.code).toBe(0);
    expect(result.frames).toHaveLength(1);
    expect(result.frames[0]).toMatchObject({
      protocol_version: 1,
      type: "worker_error",
      episode_id: "ep-worker-error",
      stage: "config",
    });
  });
});
