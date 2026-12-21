export type OpenAiUsage = { input_tokens: number; output_tokens: number };

function nonNegative(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

/**
 * Strict OpenAI Usage parser for billing — mirrors the Python Engine's
 * `parse_openai_usage` EXACTLY: a LINE-based scan (CRLF/LF/CR), per-line
 * `data:` extraction, `[DONE]` skipped but never required, the LAST chunk
 * carrying a non-null usage wins, and a whole-body JSON fallback when no
 * data line exists. Line-based framing matters in production: relays can
 * drop `[DONE]` or glue two data events with a single newline on streams
 * that DO carry usage, and a record-based parser would turn that framing
 * damage into a fatal misclassification of an otherwise valid generation.
 * It intentionally never interprets provider text such as <think> markup.
 *
 * Only usage PRESENT but malformed is fatal (malformed data-line JSON,
 * non-object usage, invalid totals) — matching the Engine's
 * `usage_missing: malformed usage in successful response` classification.
 * A body without any usable usage evidence is the `usage_missing` gap the
 * tap rejects for a bounded in-place retry.
 */
export function openAiResponseUsage(encoded: unknown): OpenAiUsage {
  if (typeof encoded !== "string")
    throw new Error("usage_missing: response body is absent");
  const source = Buffer.from(encoded, "base64").toString("utf8");
  let sawData = false;
  let usage: unknown;
  for (const line of source.split(/\r\n|\r|\n/)) {
    const stripped = line.trim();
    if (!stripped.startsWith("data:")) continue;
    sawData = true;
    const data = stripped.slice(5).trim();
    if (data === "[DONE]") continue;
    let chunk: unknown;
    try {
      chunk = JSON.parse(data);
    } catch {
      throw new Error("usage_missing: malformed JSON in OpenAI data line");
    }
    if (typeof chunk !== "object" || chunk === null || Array.isArray(chunk))
      continue;
    const candidate = (chunk as { usage?: unknown }).usage;
    if (candidate !== undefined && candidate !== null) usage = candidate;
  }
  if (!sawData) {
    let document: unknown;
    try {
      document = JSON.parse(source);
    } catch {
      throw new Error("usage_missing: response body is neither SSE nor JSON");
    }
    if (
      typeof document === "object" &&
      document !== null &&
      !Array.isArray(document)
    ) {
      const candidate = (document as { usage?: unknown }).usage;
      if (candidate !== undefined && candidate !== null) usage = candidate;
    }
  }
  if (usage === undefined)
    throw new Error("usage_missing: OpenAI SSE has no usage chunk");
  if (typeof usage !== "object" || Array.isArray(usage))
    throw new Error("usage_missing: OpenAI usage is not an object");
  const values = usage as {
    prompt_tokens?: unknown;
    completion_tokens?: unknown;
  };
  if (
    !nonNegative(values.prompt_tokens) ||
    !nonNegative(values.completion_tokens)
  )
    throw new Error("usage_missing: OpenAI usage totals are invalid");
  return {
    input_tokens: values.prompt_tokens,
    output_tokens: values.completion_tokens,
  };
}

export type PiUsage = {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
};

export type UsageReconciliation =
  | { ok: true; raw: OpenAiUsage; pi: PiUsage }
  | { ok: false; raw: OpenAiUsage; pi: PiUsage };

/**
 * Compare provider-reported usage against the client's counted delivery.
 *
 * A mismatch is a billing-data inconsistency inside one provider response
 * (relay cache resets and upstream switches produce these intermittently);
 * the delivered content itself remains valid, so the caller records the
 * counted values with an explicit marker instead of failing the episode.
 */
export function reconcileOpenAiUsage(
  raw: OpenAiUsage,
  pi: PiUsage,
): UsageReconciliation {
  const inputMatches =
    raw.input_tokens === pi.input + pi.cacheRead + pi.cacheWrite;
  const outputMatches = raw.output_tokens === pi.output;
  return { ok: inputMatches && outputMatches, raw, pi };
}

/** Ledger fields for a usage event: counted totals, marked when untrusted. */
export function usageLedgerFields(reconciliation: UsageReconciliation): {
  input_tokens: number;
  output_tokens: number;
  reconciliation?: {
    status: "mismatch";
    provider_reported: OpenAiUsage;
  };
} {
  const counted = {
    input_tokens:
      reconciliation.pi.input +
      reconciliation.pi.cacheRead +
      reconciliation.pi.cacheWrite,
    output_tokens: reconciliation.pi.output,
  };
  if (reconciliation.ok) return counted;
  return {
    ...counted,
    reconciliation: {
      status: "mismatch",
      provider_reported: reconciliation.raw,
    },
  };
}

/**
 * Last usage chunk in the body, mirroring the Python Engine's raw parse
 * (last chunk wins, non-streamed JSON fallback, no [DONE] requirement).
 * Used only to account for abandoned attempts, where the ledger must equal
 * the Engine-side parse exactly; content validation stays with the strict
 * parser above.
 */
export function lastReportedUsage(encoded: unknown): OpenAiUsage | undefined {
  if (typeof encoded !== "string") return undefined;
  const source = Buffer.from(encoded, "base64").toString("utf8");
  let sawData = false;
  let usage: OpenAiUsage | undefined;
  const read = (candidate: unknown): void => {
    if (
      typeof candidate !== "object" ||
      candidate === null ||
      Array.isArray(candidate)
    )
      return;
    const values = candidate as {
      prompt_tokens?: unknown;
      completion_tokens?: unknown;
    };
    if (
      nonNegative(values.prompt_tokens) &&
      nonNegative(values.completion_tokens)
    )
      usage = {
        input_tokens: values.prompt_tokens,
        output_tokens: values.completion_tokens,
      };
  };
  for (const line of source.split(/\r\n|\r|\n/)) {
    const stripped = line.trim();
    if (!stripped.startsWith("data:")) continue;
    sawData = true;
    const data = stripped.slice(5).trim();
    if (!data || data === "[DONE]") continue;
    try {
      read((JSON.parse(data) as { usage?: unknown }).usage);
    } catch {
      // Malformed lines carry no accountable usage; strict classification
      // of malformed streams stays with openAiResponseUsage.
    }
  }
  if (!sawData) {
    try {
      read((JSON.parse(source) as { usage?: unknown }).usage);
    } catch {
      return undefined;
    }
  }
  return usage;
}

/**
 * Deterministic raw-response pick for one logical call (agent turn or
 * compaction) from the captured clean-2xx map. Pi auto-retry after an
 * abandoned clean attempt, and followed same-origin redirects, can leave
 * several clean attempts under one call prefix; the call consumed the FINAL
 * attempt, so billing takes the highest attempt number (insertion order
 * breaks ties). Earlier abandoned attempts are accounted by the worker's
 * end-of-episode usage sweep.
 */
export function lastRawAttempt<P>(
  map: Map<string, P>,
  prefix: string,
): { requestId: string; payload: P } | undefined {
  let pick: { requestId: string; payload: P } | undefined;
  let pickAttempt = -1;
  for (const [key, payload] of map) {
    if (!key.startsWith(prefix)) continue;
    const attempt = Number(key.slice(prefix.length));
    if (!Number.isInteger(attempt) || attempt < 0) continue;
    if (pick === undefined || attempt >= pickAttempt) {
      pick = { requestId: key, payload };
      pickAttempt = attempt;
    }
  }
  return pick;
}

/**
 * A few OpenAI-compatible gateways put an upstream stream failure inside a
 * completed HTTP 200 SSE entity. That is a complete transport Artifact but not
 * a completed generation, so it must receive explicit zero Usage and be left
 * out of successful-turn raw correlation. Pi itself remains responsible for
 * deciding whether the provider error is retryable.
 */
export function hasOpenAiSseError(encoded: unknown): boolean {
  if (typeof encoded !== "string") return false;
  const source = Buffer.from(encoded, "base64").toString("utf8");
  // Non-SSE error entity: a gateway can answer HTTP 200 with a plain JSON
  // {"error": ...} document (observed on OpenRouter during upstream
  // overload). Mirror the Python Engine's classification exactly.
  const trimmed = source.trim();
  if (trimmed.startsWith("{")) {
    try {
      const document = JSON.parse(trimmed) as { error?: unknown };
      if (
        typeof document === "object" &&
        document !== null &&
        !Array.isArray(document) &&
        typeof document.error === "object" &&
        document.error !== null &&
        !Array.isArray(document.error)
      )
        return true;
    } catch {
      // Not a single JSON document; fall through to the data-line scan.
    }
  }
  // The scan is LINE-based and mirrors the Engine's
  // openai_sse_has_embedded_error for CR/LF framing (per-line ``data:``
  // extraction): the production relay can glue data events — including an
  // upstream error chunk — with a single newline, and a record-based
  // (\n\n) parser would join those lines, fail JSON.parse, and misread a
  // failed attempt as a clean usage-less stream.
  for (const line of source.split(/\r\n|\r|\n/)) {
    const stripped = line.trim();
    if (!stripped.startsWith("data:")) continue;
    const data = stripped.slice(5).trim();
    if (!data || data === "[DONE]") continue;
    try {
      const chunk = JSON.parse(data) as { error?: unknown };
      if (
        typeof chunk === "object" &&
        chunk !== null &&
        !Array.isArray(chunk) &&
        typeof chunk.error === "object" &&
        chunk.error !== null &&
        !Array.isArray(chunk.error)
      )
        return true;
    } catch {
      // The strict usage parser owns malformed-SSE classification.
    }
  }
  return false;
}

/**
 * True when a 2xx OpenAI SSE body carries at least one data chunk, every
 * data line parses, no chunk holds an error object, and no chunk holds a
 * non-null usage — the pinned DeepInfra-via-OpenRouter failure mode that
 * silently drops usage.include on long streams.
 *
 * The scan is LINE-based and mirrors the Engine's parse_openai_usage exactly
 * (splitlines, per-line ``data:`` extraction, no [DONE] requirement): the
 * production stream can omit [DONE] or glue two data events with a single
 * newline, and a record-based parser would misread those bytes and diverge
 * from the Engine's classification. A data line that fails JSON.parse
 * returns false — malformed SSE stays fatal on both ends — and a body
 * without any data line returns false so non-SSE entities keep their
 * existing paths. A null usage counts as missing; an incomplete usage
 * object (for example {}) counts as present and stays with the Engine's
 * malformed-usage fatal path, never this retryable one.
 */
export function openAiSseUsageMissing(encoded: unknown): boolean {
  if (typeof encoded !== "string") return false;
  const source = Buffer.from(encoded, "base64").toString("utf8");
  let sawChunk = false;
  for (const line of source.split(/\r\n|\r|\n/)) {
    const stripped = line.trim();
    if (!stripped.startsWith("data:")) continue;
    const data = stripped.slice(5).trim();
    if (!data || data === "[DONE]") continue;
    let chunk: unknown;
    try {
      chunk = JSON.parse(data);
    } catch {
      // Malformed SSE remains provider_schema/fatal on both ends, never a
      // retryable usage gap.
      return false;
    }
    if (typeof chunk === "object" && chunk !== null && !Array.isArray(chunk)) {
      const error = (chunk as { error?: unknown }).error;
      // Object errors are owned by hasOpenAiSseError; an array-shaped one
      // is not, and must stay in the retryable usage-missing bucket here
      // instead of voiding every classification and killing a recovered
      // episode at the end-of-episode sweep.
      if (typeof error === "object" && error !== null && !Array.isArray(error))
        return false;
      const usage = (chunk as { usage?: unknown }).usage;
      if (usage !== undefined && usage !== null) return false;
    }
    sawChunk = true;
  }
  return sawChunk;
}

/** Legacy Kimi parser retained unchanged for the accepted anthropic profile. */
export function responseUsage(encoded: unknown): OpenAiUsage {
  if (typeof encoded !== "string") return { input_tokens: 0, output_tokens: 0 };
  let input = 0;
  let output = 0;
  for (const line of Buffer.from(encoded, "base64")
    .toString("utf8")
    .split("\n")) {
    if (!line.startsWith("data:")) continue;
    try {
      const value = JSON.parse(line.slice(5).trimStart()) as {
        usage?: { input_tokens?: unknown; output_tokens?: unknown };
      };
      if (typeof value.usage?.input_tokens === "number")
        input = value.usage.input_tokens;
      if (typeof value.usage?.output_tokens === "number")
        output = value.usage.output_tokens;
    } catch {
      // Non-JSON SSE control lines have no usage.
    }
  }
  return { input_tokens: input, output_tokens: output };
}
