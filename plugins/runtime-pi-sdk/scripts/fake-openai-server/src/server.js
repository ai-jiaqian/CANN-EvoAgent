/**
 * Deterministic fake OpenAI Chat Completions server.
 *
 * Standalone fixture. Worker tests point a client at this server explicitly.
 *
 * Guarantees:
 *  - loopback-only binding (127.0.0.1 / ::1 / localhost); anything else throws;
 *  - ephemeral port support (port 0) with the bound port exposed after start();
 *  - bounded request bodies (default 1 MiB) with a deterministic 413;
 *  - per-request scenario selection via the `x-fake-openai-scenario` header,
 *    which is stateless and therefore safe under concurrent tests;
 *  - request capture of exact entity bytes (base64) that NEVER records headers,
 *    so Authorization/Cookie values cannot leak into evidence;
 *  - clean shutdown that clears timers, destroys sockets and closes the server.
 */

import http from "node:http";
import {
  FALLBACK_MODEL,
  REDIRECT_TARGET_PATH,
  SCENARIO_NAMES,
  isScenario,
  runScenario,
} from "./scenarios.js";

export const DEFAULT_MAX_BODY_BYTES = 1024 * 1024;
export const DEFAULT_SLOW_STREAM_DELAY_MS = 25;
const CONTROL_MAX_BODY_BYTES = 16 * 1024;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "::1", "localhost"]);

class HttpError extends Error {
  constructor(status, message, type = "invalid_request_error", extra = {}) {
    super(message);
    this.status = status;
    this.type = type;
    this.extra = extra;
  }
}

class BodyTooLargeError extends Error {}

function sendJson(res, status, value, headers = {}) {
  if (res.destroyed) return;
  const body = Buffer.from(JSON.stringify(value));
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": body.length,
    ...headers,
  });
  res.end(body);
}

function sendHttpError(res, error) {
  sendJson(res, error.status, {
    error: { message: error.message, type: error.type, ...error.extra },
  });
}

/** Read a request body with a hard byte bound; rejects with BodyTooLargeError. */
function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    let settled = false;
    req.on("data", (chunk) => {
      if (settled) return;
      total += chunk.length;
      if (total > limit) {
        settled = true;
        req.removeAllListeners("data");
        req.resume(); // drain and discard the remainder
        reject(new BodyTooLargeError(`request body exceeds ${limit} bytes`));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (!settled) {
        settled = true;
        resolve(Buffer.concat(chunks));
      }
    });
    req.on("error", (error) => {
      if (!settled) {
        settled = true;
        reject(error);
      }
    });
  });
}

export class FakeOpenAIServer {
  #server;
  #sockets = new Set();
  #timers = new Set();
  #captures = [];
  #sequence = 0;
  #defaultScenario;
  #initialDefaultScenario;
  #maxBodyBytes;
  #slowStreamDelayMs;
  #closed = false;
  #closePromise = null;

  constructor(options = {}) {
    const host = options.host ?? "127.0.0.1";
    if (!LOOPBACK_HOSTS.has(host)) {
      throw new Error(`fake OpenAI server binds loopback only; refused host "${host}"`);
    }
    this.host = host;
    this.port = options.port ?? 0;
    this.#maxBodyBytes = options.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;
    this.#slowStreamDelayMs = options.slowStreamDelayMs ?? DEFAULT_SLOW_STREAM_DELAY_MS;
    this.#defaultScenario = options.defaultScenario ?? "text";
    if (!isScenario(this.#defaultScenario)) {
      throw new Error(`unknown default scenario "${this.#defaultScenario}"`);
    }
    this.#initialDefaultScenario = this.#defaultScenario;
    this.#server = http.createServer((req, res) => {
      this.#handle(req, res).catch((error) => {
        if (error instanceof HttpError) {
          sendHttpError(res, error);
        } else if (!res.headersSent && !res.destroyed) {
          sendJson(res, 500, {
            error: { message: "fake server internal error", type: "server_error" },
          });
        } else if (!res.destroyed) {
          res.end();
        }
      });
    });
    this.#server.on("connection", (socket) => {
      this.#sockets.add(socket);
      socket.on("close", () => this.#sockets.delete(socket));
    });
  }

  async start() {
    if (this.#server.listening) return this;
    await new Promise((resolve, reject) => {
      this.#server.once("error", reject);
      this.#server.listen(this.port, this.host, resolve);
    });
    const address = this.#server.address();
    this.port = address.port;
    this.host = address.address;
    return this;
  }

  get url() {
    return `http://${this.host}:${this.port}`;
  }

  /** Deep-copied capture records; contain NO headers (secrecy invariant). */
  captures() {
    return this.#captures.map((record) => ({ ...record }));
  }

  scenarioNames() {
    return [...SCENARIO_NAMES];
  }

  async close() {
    if (this.#closePromise) return this.#closePromise;
    this.#closed = true;
    this.#closePromise = (async () => {
      for (const timer of this.#timers) clearTimeout(timer);
      this.#timers.clear();
      for (const socket of this.#sockets) socket.destroy();
      await new Promise((resolve) => {
        const guard = setTimeout(resolve, 2000);
        guard.unref?.();
        this.#server.close(() => {
          clearTimeout(guard);
          resolve();
        });
      });
    })();
    return this.#closePromise;
  }

  #sleep(ms) {
    if (this.#closed || ms <= 0) return Promise.resolve();
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.#timers.delete(timer);
        resolve();
      }, ms);
      this.#timers.add(timer);
    });
  }

  /**
   * Record exact request entity bytes. Headers are deliberately never stored,
   * so Authorization, Cookie or other secret headers cannot enter evidence.
   */
  #capture(req, path, scenario, body) {
    this.#sequence += 1;
    this.#captures.push({
      sequence: this.#sequence,
      method: req.method,
      path,
      scenario,
      body_bytes: body.length,
      body_base64: body.toString("base64"),
    });
  }

  async #handle(req, res) {
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    if (url.pathname.startsWith("/__control/")) {
      await this.#control(req, res, url.pathname);
      return;
    }
    if (url.pathname === "/v1/models" && req.method === "GET") {
      sendJson(res, 200, {
        object: "list",
        data: [{ id: FALLBACK_MODEL, object: "model", created: 1700000000, owned_by: "fake" }],
      });
      return;
    }
    if (url.pathname === "/v1/chat/completions" || url.pathname === REDIRECT_TARGET_PATH) {
      await this.#chatCompletions(req, res, url.pathname);
      return;
    }
    throw new HttpError(404, `unknown route ${req.method} ${url.pathname}`, "not_found");
  }

  async #chatCompletions(req, res, path = "/v1/chat/completions") {
    if (req.method !== "POST") {
      throw new HttpError(405, "method not allowed", "method_not_allowed");
    }
    const header = req.headers["x-fake-openai-scenario"];
    if (Array.isArray(header)) {
      throw new HttpError(400, "duplicate x-fake-openai-scenario header");
    }
    // The redirect target always serves `text`; the caller's scenario header
    // (e.g. redirect-same-origin) must not re-trigger a redirect loop.
    const scenarioName =
      path === REDIRECT_TARGET_PATH ? "text" : (header ?? this.#defaultScenario);
    if (!isScenario(scenarioName)) {
      throw new HttpError(400, `unknown scenario "${scenarioName}"`, "invalid_request_error", {
        available_scenarios: SCENARIO_NAMES,
      });
    }
    let body;
    try {
      body = await readBody(req, this.#maxBodyBytes);
    } catch (error) {
      if (error instanceof BodyTooLargeError) {
        throw new HttpError(413, error.message, "request_too_large", {
          max_body_bytes: this.#maxBodyBytes,
        });
      }
      throw error;
    }
    this.#capture(req, path, scenarioName, body);
    let payload;
    try {
      payload = JSON.parse(body.toString("utf8"));
    } catch {
      throw new HttpError(400, "request body is not valid JSON");
    }
    if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
      throw new HttpError(400, "request body must be a JSON object");
    }
    const model =
      typeof payload.model === "string" && payload.model.length > 0
        ? payload.model
        : FALLBACK_MODEL;
    const ctx = {
      res,
      payload,
      model,
      id: `chatcmpl-fake-${String(this.#sequence).padStart(4, "0")}`,
      sequence: this.#sequence,
      slowStreamDelayMs: this.#slowStreamDelayMs,
      sleep: (ms) => this.#sleep(ms),
    };
    await runScenario(scenarioName, ctx);
  }

  async #control(req, res, pathname) {
    const route = `${req.method} ${pathname}`;
    switch (route) {
      case "GET /__control/health":
        sendJson(res, 200, { ok: true, scenarios: SCENARIO_NAMES });
        return;
      case "GET /__control/requests":
        sendJson(res, 200, { requests: this.captures() });
        return;
      case "POST /__control/reset":
        this.#captures = [];
        this.#sequence = 0;
        this.#defaultScenario = this.#initialDefaultScenario;
        sendJson(res, 200, { ok: true });
        return;
      case "POST /__control/default-scenario": {
        let body;
        try {
          body = await readBody(req, CONTROL_MAX_BODY_BYTES);
        } catch (error) {
          if (error instanceof BodyTooLargeError) {
            throw new HttpError(413, error.message, "request_too_large");
          }
          throw error;
        }
        let parsed;
        try {
          parsed = JSON.parse(body.toString("utf8"));
        } catch {
          throw new HttpError(400, "control body is not valid JSON");
        }
        const scenario = parsed?.scenario;
        if (!isScenario(scenario)) {
          throw new HttpError(400, `unknown scenario "${scenario}"`, "invalid_request_error", {
            available_scenarios: SCENARIO_NAMES,
          });
        }
        this.#defaultScenario = scenario;
        sendJson(res, 200, { ok: true, scenario });
        return;
      }
      case "POST /__control/shutdown":
        sendJson(res, 200, { ok: true });
        setImmediate(() => {
          void this.close();
        });
        return;
      default:
        throw new HttpError(404, `unknown control route ${route}`, "not_found");
    }
  }
}

/** Convenience: construct and start a server on an ephemeral loopback port. */
export async function startFakeOpenAIServer(options = {}) {
  const server = new FakeOpenAIServer(options);
  await server.start();
  return server;
}
