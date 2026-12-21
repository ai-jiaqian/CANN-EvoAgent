import { randomUUID } from "node:crypto";

import { openAiSseUsageMissing } from "./sse-usage.js";

type ProviderCallClassification = {
  call_kind?: "agent" | "compaction";
  call_index?: number;
  provider_session_id?: string;
  provider_session_kind?: "main" | "subagent";
};
export type RawEvent =
  | {
      kind: "provider_raw_request" | "provider_raw_response";
      payload: ProviderCallClassification & {
        request_id: string;
        attempt: number;
        body_base64: string;
        status?: number;
        final?: boolean;
      };
    }
  | {
      kind: "provider_timeout";
      payload: {
        request_id: string;
        attempt: number;
        timeout_seconds: number;
        reason: "request_deadline";
      };
    }
  | {
      kind: "provider_abort";
      payload: {
        request_id: string;
        attempt: number;
        reason: "caller_abort";
      };
    };
export type EmitRawEvent = (event: RawEvent) => void | Promise<void>;
export type TapLimits = { maxRequestBytes: number; maxResponseBytes: number };

/** Redirect handling enforced by the tap when a profile configures it. */
export type RedirectPolicy = "same-origin-only" | "none";
export type TapTransport = {
  /** When set, redirects are handled manually instead of by the fetch stack. */
  redirectPolicy?: RedirectPolicy;
  /** Per-attempt timeout composed with the caller's abort signal. */
  timeoutMs?: number;
};

type Scope = {
  requestIdPrefix: string;
  attempt: number;
  requestId?: string;
  callKind?: "agent" | "compaction";
  callIndex?: number;
  providerSessionId?: string;
  providerSessionKind?: "main" | "subagent";
};
type CaptureFailure = { requestId: string; attempt: number; error: Error };
type AttemptRequest = {
  request: Request;
  deadline: Promise<never> | undefined;
  deadlineExpired: () => boolean;
  /** True when the caller's abort signal fired (never the tap deadline). */
  callerAborted: () => boolean;
  dispose: () => void;
};
/** Complete raw bytes were captured; this is not a capture failure. */
class CapturedOpenAiSseError extends Error {}
type CompletedResponse = { requestId: string; attempt: number; status: number };
const unlimited: TapLimits = {
  maxRequestBytes: Number.MAX_SAFE_INTEGER,
  maxResponseBytes: Number.MAX_SAFE_INTEGER,
};

const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);
/** Bound on followed same-origin hops; redirect loops fail closed. */
export const MAX_REDIRECT_HOPS = 5;
/**
 * Backoff (ms) before re-dispatching after a raw transport rejection that
 * arrived before any response byte. Minute-scale endpoint flaps outlast Pi
 * Session's bounded retry (~102s), so the tap retries in place; each retry is
 * a fresh captured attempt and this budget never consumes a redirect hop or a
 * Session retry. Capture-stage failures, expired deadlines, and caller aborts
 * are never retried here.
 */
export const CONNECT_RETRY_BACKOFF_MS: readonly number[] = [10_000, 30_000];

/** Sleep that rejects with the caller's abort reason when the signal fires. */
const abortableSleep = (ms: number, signal: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });

/**
 * Fetch decorator for Pi's SimpleStreamOptions.fetch. It captures decoded HTTP
 * entity bytes but never headers. A scope belongs to one logical model turn;
 * attempts within that scope share a deterministic correlation prefix.
 *
 * Transport policy (only active when configured by the OpenAI profile):
 * - `redirectPolicy: "none"` rejects any 3xx; "same-origin-only" re-dispatches
 *   same-origin 3xx with method/body preserved as a new captured attempt and
 *   rejects cross-origin targets BEFORE dispatch, so bearer credentials can
 *   never leak across origins. Each hop is one raw request/response pair.
 * - `timeoutMs` aborts an attempt that exceeds the profile request timeout.
 * - A raw transport rejection before any response byte is retried in place
 *   with abortable backoff (`CONNECT_RETRY_BACKOFF_MS`), so a brief endpoint
 *   flap stays inside one Pi stream call instead of burning Session retries.
 * - A caller-aborted attempt (cancelled or superseded Pi session) emits typed
 *   `provider_abort` terminal evidence for that attempt; the original error
 *   still propagates and no response bytes are ever fabricated.
 * - A response whose bytes cannot be captured (mid-stream disconnect, over
 *   limit) is NEVER fabricated: the attempt keeps request-only evidence and
 *   the next distinct logical turn and final `flush()` both fail the Episode
 *   closed with the original raw_capture error. A same-prefix retry remains
 *   allowed and can close the evidence gap with a later complete 2xx response.
 */
export class TapFetch {
  private readonly captureFailures: CaptureFailure[] = [];
  private readonly completedResponses: CompletedResponse[] = [];
  private attempt = 0;
  private readonly scopedAttempts = new Map<string, number>();
  private scope: Scope | undefined;

  constructor(
    private readonly realFetch: typeof fetch,
    private readonly emit: EmitRawEvent,
    private readonly idFactory: () => string = randomUUID,
    private readonly limits: TapLimits = unlimited,
    private readonly transport: TapTransport = {},
    /**
     * OpenAI gateways can encode a transient stream failure in HTTP 200 SSE:
     * an embedded error chunk, or a normally terminated stream that never
     * carries the requested usage chunk. Both reject after capture so Pi's
     * bounded session retry reissues the request.
     */
    private readonly rejectOpenAiSseErrors = false,
    /**
     * Backoff wait between connection-stage retries; abortable through the
     * caller signal so pause/cancel stays responsive. Tests inject a fast one.
     */
    private readonly connectRetrySleep: (
      ms: number,
      signal: AbortSignal,
    ) => Promise<void> = abortableSleep,
  ) {}

  beginTurn(
    requestIdPrefix: string,
    classification?: {
      callKind: "agent" | "compaction";
      callIndex: number;
      providerSessionId: string;
      providerSessionKind: "main" | "subagent";
    },
  ): void {
    if (!requestIdPrefix)
      throw new Error("raw_capture: empty turn request ID prefix");
    const unresolved = this.firstUnrecoveredFailure();
    if (
      unresolved !== undefined &&
      this.turnPrefix(unresolved.requestId) !== requestIdPrefix
    )
      throw unresolved.error;
    this.scope = {
      requestIdPrefix,
      attempt: this.scopedAttempts.get(requestIdPrefix) ?? 0,
      ...(classification ?? {}),
    };
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const scope = this.scope;
    const enforceRedirects = this.transport.redirectPolicy !== undefined;
    let request = new Request(input, init);
    if (enforceRedirects)
      request = new Request(request, { redirect: "manual" });
    let connectRetries = 0;
    for (let hop = 0; ; ) {
      const attempt = scope ? ++scope.attempt : ++this.attempt;
      if (scope) this.scopedAttempts.set(scope.requestIdPrefix, attempt);
      const requestId = scope
        ? `${scope.requestIdPrefix}:attempt:${attempt}`
        : this.idFactory();
      const timedRequest = this.withTimeout(request);
      const attemptRequest = timedRequest.request;
      const requestBytes = await attemptRequest.clone().arrayBuffer();
      this.assertLimit(
        requestBytes.byteLength,
        this.limits.maxRequestBytes,
        "request",
      );
      await this.emit({
        kind: "provider_raw_request",
        payload: {
          request_id: requestId,
          attempt,
          body_base64: Buffer.from(requestBytes).toString("base64"),
          ...(scope?.callKind === undefined
            ? {}
            : {
                call_kind: scope.callKind,
                call_index: scope.callIndex,
                provider_session_id: scope.providerSessionId,
                provider_session_kind: scope.providerSessionKind,
              }),
        },
      });

      let response: Response;
      let dispatchStage = true;
      try {
        const dispatched = await (timedRequest.deadline === undefined
          ? this.realFetch(attemptRequest)
          : Promise.race([
              this.realFetch(attemptRequest),
              timedRequest.deadline,
            ]));
        dispatchStage = false;
        response = await this.captureResponse(
          dispatched,
          requestId,
          attempt,
          scope,
          timedRequest.deadlineExpired,
          timedRequest.callerAborted,
        );
      } catch (error: unknown) {
        if (!timedRequest.deadlineExpired()) {
          // Close a caller-aborted attempt with typed terminal evidence so the
          // retrospective end-of-episode completeness guard never sees an open
          // attempt; the original transport error still propagates unchanged.
          if (timedRequest.callerAborted()) {
            await this.emit({
              kind: "provider_abort",
              payload: {
                request_id: requestId,
                attempt,
                reason: "caller_abort",
              },
            });
          }
          let failure: CaptureFailure | undefined;
          if (
            !timedRequest.callerAborted() &&
            !this.completedResponses.some(
              (item) => item.requestId === requestId,
            ) &&
            !this.captureFailures.some((item) => item.requestId === requestId)
          ) {
            failure = {
              requestId,
              attempt,
              error: new Error(
                `raw_capture: request ${requestId} failed before a response; cause=${String(error)}`,
                { cause: error },
              ),
            };
            this.captureFailures.push(failure);
          }
          if (
            dispatchStage &&
            !timedRequest.callerAborted() &&
            connectRetries < CONNECT_RETRY_BACKOFF_MS.length
          ) {
            const backoff = CONNECT_RETRY_BACKOFF_MS[connectRetries];
            connectRetries += 1;
            // The per-attempt deadline bounds the dispatch, not the backoff
            // between attempts: disarm it before sleeping (the finally clause
            // disposes it again, harmlessly).
            timedRequest.dispose();
            try {
              await this.connectRetrySleep(backoff, request.signal);
            } catch (abortError: unknown) {
              // The caller cancelled during backoff: close the attempt with
              // abort evidence instead of a recoverable capture failure.
              if (failure !== undefined) {
                const index = this.captureFailures.indexOf(failure);
                if (index >= 0) this.captureFailures.splice(index, 1);
              }
              await this.emit({
                kind: "provider_abort",
                payload: {
                  request_id: requestId,
                  attempt,
                  reason: "caller_abort",
                },
              });
              throw abortError;
            }
            // The failed dispatch disturbed the shared body stream; rebuild a
            // dispatchable request from the captured bytes, exactly like a
            // redirect hop.
            request = new Request(request.url, {
              method: request.method,
              headers: request.headers,
              body: ["GET", "HEAD"].includes(request.method)
                ? undefined
                : requestBytes,
              redirect: request.redirect,
              signal: request.signal,
            });
            continue;
          }
          throw error;
        }
        const timeoutMs = this.transport.timeoutMs;
        if (timeoutMs === undefined)
          throw new Error("protocol: expired request deadline has no timeout", {
            cause: error,
          });
        await this.emit({
          kind: "provider_timeout",
          payload: {
            request_id: requestId,
            attempt,
            timeout_seconds: timeoutMs / 1_000,
            reason: "request_deadline",
          },
        });
        throw new Error(
          `provider_transport: request ${requestId} exceeded the configured ${timeoutMs / 1_000}-second deadline`,
          { cause: error },
        );
      } finally {
        timedRequest.dispose();
      }
      if (!enforceRedirects || !REDIRECT_STATUSES.has(response.status))
        return response;

      const policy = this.transport.redirectPolicy;
      if (policy === "none")
        throw new Error(
          `provider_transport: HTTP ${response.status} redirect forbidden by redirect_policy none`,
        );
      const location = response.headers.get("location");
      if (!location)
        throw new Error(
          `provider_transport: HTTP ${response.status} redirect carries no Location header`,
        );
      const target = new URL(location, request.url);
      if (target.origin !== new URL(request.url).origin)
        throw new Error(
          "provider_transport: cross-origin redirect rejected; credentials never leave the profile origin",
        );
      if (hop + 1 >= MAX_REDIRECT_HOPS)
        throw new Error(
          `provider_transport: redirect hop limit ${MAX_REDIRECT_HOPS} exceeded`,
        );
      // Drain the redirect body so the connection is reusable; the teed clone
      // retains the exact hop bytes for capture. Method and body are
      // preserved on the follow-up: this is an API client, not a browser, and
      // each hop's exact bytes are captured as its own attempt.
      await response.arrayBuffer().catch(() => new ArrayBuffer(0));
      hop += 1;
      request = new Request(target, {
        method: request.method,
        headers: request.headers,
        body: ["GET", "HEAD"].includes(request.method)
          ? undefined
          : requestBytes,
        redirect: "manual",
        signal: request.signal,
      });
    }
  };

  private withTimeout(request: Request): AttemptRequest {
    const timeoutMs = this.transport.timeoutMs;
    if (timeoutMs === undefined)
      return {
        request,
        deadline: undefined,
        deadlineExpired: () => false,
        callerAborted: () => request.signal.aborted,
        dispose: () => {},
      };
    const deadline = new AbortController();
    let abortCause: "caller" | "deadline" | undefined = request.signal.aborted
      ? "caller"
      : undefined;
    let deadlineTimer: ReturnType<typeof setTimeout>;
    const deadlinePromise = new Promise<never>((_resolve, reject) => {
      deadlineTimer = setTimeout(() => {
        abortCause ??= "deadline";
        const reason = new DOMException(
          "provider request deadline exceeded",
          "TimeoutError",
        );
        deadline.abort(reason);
        reject(reason);
      }, timeoutMs);
    });
    request.signal.addEventListener(
      "abort",
      () => {
        abortCause ??= "caller";
      },
      { once: true },
    );
    return {
      request: new Request(request, {
        signal: AbortSignal.any([request.signal, deadline.signal]),
      }),
      deadline: deadlinePromise,
      deadlineExpired: () =>
        deadline.signal.aborted && abortCause === "deadline",
      callerAborted: () => request.signal.aborted,
      dispose: () => clearTimeout(deadlineTimer),
    };
  }

  private async captureResponse(
    response: Response,
    requestId: string,
    attempt: number,
    scope: Scope | undefined,
    deadlineExpired: () => boolean,
    callerAborted: () => boolean,
  ): Promise<Response> {
    try {
      // Buffer before exposing bytes to Pi. A mid-stream reset therefore
      // rejects the provider fetch before Pi can emit a partial message/tool;
      // Pi Session's bounded retry may safely replay only this HTTP turn.
      const bytes = await response.arrayBuffer();
      this.assertLimit(
        bytes.byteLength,
        this.limits.maxResponseBytes,
        "response",
      );
      await this.emit({
        kind: "provider_raw_response",
        payload: {
          request_id: requestId,
          attempt,
          body_base64: Buffer.from(bytes).toString("base64"),
          status: response.status,
          final: true,
          ...(scope?.callKind === undefined
            ? {}
            : {
                call_kind: scope.callKind,
                call_index: scope.callIndex,
                provider_session_id: scope.providerSessionId,
                provider_session_kind: scope.providerSessionKind,
              }),
        },
      });
      this.completedResponses.push({
        requestId,
        attempt,
        status: response.status,
      });
      if (this.rejectOpenAiSseErrors) {
        const message = openAiSseErrorMessage(bytes);
        if (message)
          // Pi's retry classifier recognizes an incomplete stream, whereas
          // several gateways use only the otherwise-unclassified wording
          // "Upstream response stream was interrupted". The raw response has
          // already been persisted above, including its exact original text.
          throw new CapturedOpenAiSseError(
            `provider_transport: ${message}; stream ended without finish_reason`,
          );
        if (
          response.status >= 200 &&
          response.status < 300 &&
          openAiSseUsageMissing(Buffer.from(bytes).toString("base64"))
        )
          // Same capture-first contract as the error-chunk rejection above:
          // the raw response is already persisted, so Pi's bounded session
          // retry reissues the request. The message matches the billing
          // parser's no-usage error exactly, and that parser is line-based
          // and does not require [DONE] (mirroring the Engine), so an
          // attempt that never recovers keeps its usage_missing
          // classification at finalize even when the relay also dropped
          // [DONE] or glued the data events.
          throw new CapturedOpenAiSseError(
            "usage_missing: OpenAI SSE has no usage chunk",
          );
      }
      return new Response(bytes, {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
      });
    } catch (error: unknown) {
      if (error instanceof CapturedOpenAiSseError) throw error;
      // The exact request plus a typed timeout event is complete terminal
      // transport evidence. Let fetch() emit that event; do not also register
      // a raw-capture failure for the same attempt.
      if (deadlineExpired()) throw error;
      // A caller-cancelled read is not a capture failure: fetch() emits typed
      // provider_abort evidence for the attempt instead.
      if (callerAborted()) throw error;
      // Honest evidence: no raw response event is emitted for incomplete
      // bytes. Retrying may recover the logical turn; otherwise flush()
      // preserves the first raw_capture failure as the terminal cause.
      const failure =
        error instanceof Error && error.message.startsWith("raw_capture:")
          ? error
          : new Error(
              `raw_capture: response capture for ${requestId} failed; the attempt has request-only evidence; cause=${
                error instanceof Error
                  ? `${error.name}: ${error.message}`
                  : String(error)
              }`,
              { cause: error },
            );
      this.captureFailures.push({ requestId, attempt, error: failure });
      throw failure;
    }
  }

  private assertLimit(size: number, maximum: number, direction: string): void {
    if (size > maximum)
      throw new Error(
        `raw_capture: ${direction} body exceeds configured limit`,
      );
  }

  /**
   * Must be awaited on success, cancellation, and errors before terminal
   * output. Rejects with the first raw_capture failure (disconnect, byte
   * limit) so incomplete evidence can never pass as complete.
   */
  async flush(): Promise<void> {
    const unresolved = this.firstUnrecoveredFailure();
    if (unresolved !== undefined) throw unresolved.error;
  }

  private turnPrefix(requestId: string): string {
    return requestId.replace(/:attempt:\d+$/, "");
  }

  private firstUnrecoveredFailure(): CaptureFailure | undefined {
    return this.captureFailures.find((failure) => {
      const turnPrefix = this.turnPrefix(failure.requestId);
      return !this.completedResponses.some(
        (response) =>
          this.turnPrefix(response.requestId) === turnPrefix &&
          response.attempt > failure.attempt &&
          response.status >= 200 &&
          response.status < 300,
      );
    });
  }
}

function openAiSseErrorMessage(bytes: ArrayBuffer): string | undefined {
  const source = Buffer.from(bytes).toString("utf8");
  // LINE-based, mirroring hasOpenAiSseError and the Engine's
  // openai_sse_has_embedded_error: relays can glue data events — including
  // the error chunk — with a single newline, and a record-based (\n\n)
  // scan would join those lines, fail JSON.parse, and drop the message.
  for (const line of source.split(/\r\n|\r|\n/)) {
    const stripped = line.trim();
    if (!stripped.startsWith("data:")) continue;
    const data = stripped.slice(5).trim();
    if (!data || data === "[DONE]") continue;
    try {
      const chunk = JSON.parse(data) as {
        error?: { code?: unknown; message?: unknown };
      };
      if (
        typeof chunk?.error === "object" &&
        chunk.error !== null &&
        typeof chunk.error.message === "string" &&
        chunk.error.message
      ) {
        const code =
          typeof chunk.error.code === "string" ? `${chunk.error.code}: ` : "";
        return `${code}${chunk.error.message}`;
      }
    } catch {
      // Malformed SSE remains owned by the strict Pi/OpenAI parser.
    }
  }
  return undefined;
}
