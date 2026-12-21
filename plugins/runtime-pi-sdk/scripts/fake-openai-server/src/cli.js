#!/usr/bin/env node
/**
 * Standalone runner for the fake OpenAI server.
 *
 *   node src/cli.js [--port N] [--host 127.0.0.1] [--max-body-bytes N]
 *                   [--slow-stream-delay-ms N] [--default-scenario NAME]
 *
 * Prints one JSON line with the bound URL, then serves until SIGINT/SIGTERM.
 * Loopback hosts only; anything else exits non-zero.
 */

import { startFakeOpenAIServer } from "./server.js";
import { SCENARIO_NAMES } from "./scenarios.js";

function parseArgs(argv) {
  const options = {};
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i];
    const value = argv[i + 1];
    switch (key) {
      case "--port":
        options.port = Number(value);
        i += 1;
        break;
      case "--host":
        options.host = value;
        i += 1;
        break;
      case "--max-body-bytes":
        options.maxBodyBytes = Number(value);
        i += 1;
        break;
      case "--slow-stream-delay-ms":
        options.slowStreamDelayMs = Number(value);
        i += 1;
        break;
      case "--default-scenario":
        options.defaultScenario = value;
        i += 1;
        break;
      case "--help":
        process.stdout.write(
          `fake-openai-server -- scenarios: ${SCENARIO_NAMES.join(", ")}\n`,
        );
        process.exit(0);
        break;
      default:
        throw new Error(`unknown argument ${key}`);
    }
  }
  return options;
}

const options = parseArgs(process.argv.slice(2));
const server = await startFakeOpenAIServer(options);
process.stdout.write(`${JSON.stringify({ url: server.url, port: server.port, pid: process.pid })}\n`);

let shuttingDown = false;
async function shutdown() {
  if (shuttingDown) return;
  shuttingDown = true;
  await server.close();
  process.exit(0);
}
process.on("SIGINT", () => void shutdown());
process.on("SIGTERM", () => void shutdown());
