import { describe, expect, it } from "vitest";
import { TapFetch } from "../src/tap-fetch.js";

describe("TapFetch", () => {
  it("captures exact request/decoded response bytes without consuming parser response", async () => {
    const events: unknown[] = [];
    const tap = new TapFetch(
      async (input) => {
        expect(await new Request(input).text()).toBe('{"hello":"world"}');
        return new Response("data: hello\n\n", { status: 200 });
      },
      (event) => {
        events.push(event);
      },
      () => "r-1",
    );
    const response = await tap.fetch("https://example.invalid", {
      method: "POST",
      body: '{"hello":"world"}',
    });
    expect(await response.text()).toBe("data: hello\n\n");
    await tap.flush();
    expect(events).toEqual([
      {
        kind: "provider_raw_request",
        payload: {
          request_id: "r-1",
          attempt: 1,
          body_base64: Buffer.from('{"hello":"world"}').toString("base64"),
        },
      },
      {
        kind: "provider_raw_response",
        payload: {
          request_id: "r-1",
          attempt: 1,
          body_base64: Buffer.from("data: hello\n\n").toString("base64"),
          status: 200,
          final: true,
        },
      },
    ]);
  });

  it("correlates retry attempts and emits no headers", async () => {
    const events: unknown[] = [];
    let calls = 0;
    const tap = new TapFetch(
      async () => new Response(`r${++calls}`, { status: 200 }),
      (event) => {
        events.push(event);
      },
      () => `r-${calls + 1}`,
    );
    await (
      await tap.fetch("https://example.invalid", {
        headers: { Authorization: "secret", Cookie: "secret" },
      })
    ).text();
    await (await tap.fetch("https://example.invalid")).text();
    await tap.flush();
    expect(JSON.stringify(events)).not.toContain("secret");
    expect(
      events.map(
        (event) => (event as { payload: { attempt: number } }).payload.attempt,
      ),
    ).toEqual([1, 1, 2, 2]);
  });

  it("uses stable turn-scoped IDs and fail-closes body limits", async () => {
    const events: unknown[] = [];
    const tap = new TapFetch(
      async () => new Response("ok"),
      (event) => void events.push(event),
      () => "random-is-never-used",
      { maxRequestBytes: 8, maxResponseBytes: 8 },
    );
    tap.beginTurn("episode:provider:2");
    await (
      await tap.fetch("https://example.invalid", { method: "POST", body: "x" })
    ).text();
    await tap.flush();
    expect(events).toMatchObject([
      { payload: { request_id: "episode:provider:2:attempt:1", attempt: 1 } },
      { payload: { request_id: "episode:provider:2:attempt:1", attempt: 1 } },
    ]);
    await expect(
      tap.fetch("https://example.invalid", {
        method: "POST",
        body: "too-large",
      }),
    ).rejects.toThrow("raw_capture");
  });

  it("continues attempt numbering when an Agent turn resumes after compaction", async () => {
    const events: unknown[] = [];
    const tap = new TapFetch(
      async () => new Response("ok"),
      (event) => void events.push(event),
    );
    tap.beginTurn("episode:provider:1", {
      callKind: "agent",
      callIndex: 1,
      providerSessionId: "episode:provider-session:main",
      providerSessionKind: "main",
    });
    await tap.fetch("https://example.invalid");
    tap.beginTurn("episode:provider:compaction:1", {
      callKind: "compaction",
      callIndex: 1,
      providerSessionId: "episode:provider-session:main",
      providerSessionKind: "main",
    });
    await tap.fetch("https://example.invalid");
    tap.beginTurn("episode:provider:1", {
      callKind: "agent",
      callIndex: 1,
      providerSessionId: "episode:provider-session:main",
      providerSessionKind: "main",
    });
    await tap.fetch("https://example.invalid");
    expect(
      events
        .filter(
          (event) =>
            (event as { kind: string }).kind === "provider_raw_request",
        )
        .map(
          (event) => (event as { payload: Record<string, unknown> }).payload,
        ),
    ).toMatchObject([
      {
        request_id: "episode:provider:1:attempt:1",
        call_kind: "agent",
        call_index: 1,
        provider_session_id: "episode:provider-session:main",
        provider_session_kind: "main",
      },
      {
        request_id: "episode:provider:compaction:1:attempt:1",
        call_kind: "compaction",
        call_index: 1,
        provider_session_id: "episode:provider-session:main",
        provider_session_kind: "main",
      },
      {
        request_id: "episode:provider:1:attempt:2",
        call_kind: "agent",
        call_index: 1,
        provider_session_id: "episode:provider-session:main",
        provider_session_kind: "main",
      },
    ]);
  });

  it("buffers complete response evidence before fetch resolves", async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const tap = new TapFetch(
      async () =>
        new Response(
          new ReadableStream({
            start(controller) {
              void held.then(() => {
                controller.enqueue(new TextEncoder().encode("late"));
                controller.close();
              });
            },
          }),
        ),
      () => {},
      () => "r",
    );
    let resolved = false;
    const fetching = tap.fetch("https://example.invalid").then((response) => {
      resolved = true;
      return response;
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(resolved).toBe(false);
    release();
    const response = await fetching;
    await tap.flush();
    expect(await response.text()).toBe("late");
  });

  it("accepts a request-only failed attempt only after a later 2xx retry completes", async () => {
    const events: unknown[] = [];
    let calls = 0;
    const tap = new TapFetch(
      async () => {
        calls += 1;
        if (calls === 1)
          return new Response(
            new ReadableStream({
              start(controller) {
                controller.enqueue(new TextEncoder().encode("partial"));
                controller.error(new Error("socket reset"));
              },
            }),
            { status: 200 },
          );
        return new Response("complete", { status: 200 });
      },
      (event) => void events.push(event),
    );
    tap.beginTurn("episode:provider:1");
    await expect(tap.fetch("https://example.invalid")).rejects.toThrow(
      "request-only evidence; cause=Error: socket reset",
    );
    expect(await (await tap.fetch("https://example.invalid")).text()).toBe(
      "complete",
    );
    await tap.flush();
    expect(events).toMatchObject([
      { payload: { request_id: "episode:provider:1:attempt:1", attempt: 1 } },
      { payload: { request_id: "episode:provider:1:attempt:2", attempt: 2 } },
      {
        payload: {
          request_id: "episode:provider:1:attempt:2",
          attempt: 2,
          status: 200,
        },
      },
    ]);
  });

  it("blocks the next distinct turn until a request-only failure is retried in place", async () => {
    let calls = 0;
    const tap = new TapFetch(
      async () => {
        calls += 1;
        if (calls === 1)
          return new Response(
            new ReadableStream({
              start(controller) {
                controller.enqueue(new TextEncoder().encode("partial"));
                controller.error(new Error("socket reset"));
              },
            }),
            { status: 200 },
          );
        return new Response("complete", { status: 200 });
      },
      () => {},
    );
    tap.beginTurn("episode:provider:40");
    await expect(tap.fetch("https://example.invalid")).rejects.toThrow(
      "request-only evidence; cause=Error: socket reset",
    );

    expect(() => tap.beginTurn("episode:provider:41")).toThrow(
      "request-only evidence; cause=Error: socket reset",
    );
    // A bounded transport retry of the same logical turn remains legal.
    expect(() => tap.beginTurn("episode:provider:40")).not.toThrow();
    expect(await (await tap.fetch("https://example.invalid")).text()).toBe(
      "complete",
    );
    expect(() => tap.beginTurn("episode:provider:41")).not.toThrow();
    await tap.flush();
  });

  it("tracks a failure before Response and only accepts a same-stream recovery", async () => {
    const events: Array<{
      kind: string;
      payload: { request_id?: string; attempt?: number };
    }> = [];
    let calls = 0;
    const tap = new TapFetch(
      async () => {
        if (++calls <= 3) throw new TypeError("fetch failed");
        return new Response("complete", { status: 200 });
      },
      (event) => {
        events.push(event);
      },
      undefined,
      undefined,
      undefined,
      undefined,
      () => Promise.resolve(),
    );
    tap.beginTurn("ep:compaction:1:stream:1");
    await expect(tap.fetch("https://example.invalid")).rejects.toThrow(
      "fetch failed",
    );
    expect(calls).toBe(3);
    await expect(tap.flush()).rejects.toThrow("failed before a response");
    expect(() => tap.beginTurn("ep:compaction:1:stream:2")).toThrow(
      "failed before a response",
    );
    tap.beginTurn("ep:compaction:1:stream:1");
    await tap.fetch("https://example.invalid");
    await tap.flush();
    expect(events.map((event) => [event.kind, event.payload.attempt])).toEqual([
      ["provider_raw_request", 1],
      ["provider_raw_request", 2],
      ["provider_raw_request", 3],
      ["provider_raw_request", 4],
      ["provider_raw_response", 4],
    ]);
  });

  it("records a configured request deadline as typed terminal transport evidence", async () => {
    const events: unknown[] = [];
    const realFetch = (async (input: Request | URL | string) => {
      const request = new Request(input);
      return await new Promise<Response>((_, reject) => {
        request.signal.addEventListener(
          "abort",
          () => reject(request.signal.reason),
          { once: true },
        );
      });
    }) as typeof fetch;
    const tap = new TapFetch(
      realFetch,
      (event) => void events.push(event),
      undefined,
      undefined,
      { timeoutMs: 10 },
    );
    tap.beginTurn("episode:provider:1");

    await expect(
      tap.fetch("https://example.invalid/v1/chat/completions"),
    ).rejects.toThrow();
    await expect(tap.flush()).resolves.toBeUndefined();
    expect(events).toMatchObject([
      {
        kind: "provider_raw_request",
        payload: {
          request_id: "episode:provider:1:attempt:1",
          attempt: 1,
        },
      },
      {
        kind: "provider_timeout",
        payload: {
          request_id: "episode:provider:1:attempt:1",
          attempt: 1,
          timeout_seconds: 0.01,
          reason: "request_deadline",
        },
      },
    ]);
  });

  it("emits typed provider_abort evidence when the caller aborts before a response", async () => {
    const events: unknown[] = [];
    const external = new AbortController();
    const realFetch = (async (input: Request | URL | string) => {
      const request = new Request(input);
      return await new Promise<Response>((_, reject) => {
        request.signal.addEventListener(
          "abort",
          () => reject(request.signal.reason),
          { once: true },
        );
        external.abort(new Error("session superseded"));
      });
    }) as typeof fetch;
    const tap = new TapFetch(
      realFetch,
      (event) => void events.push(event),
      undefined,
      undefined,
      { timeoutMs: 1_000 },
    );
    tap.beginTurn("episode:provider:1");
    await expect(
      tap.fetch("https://example.invalid/v1/chat/completions", {
        signal: external.signal,
      }),
    ).rejects.toThrow("session superseded");
    await expect(tap.flush()).resolves.toBeUndefined();
    expect(events).toMatchObject([
      {
        kind: "provider_raw_request",
        payload: { request_id: "episode:provider:1:attempt:1", attempt: 1 },
      },
      {
        kind: "provider_abort",
        payload: {
          request_id: "episode:provider:1:attempt:1",
          attempt: 1,
          reason: "caller_abort",
        },
      },
    ]);
  });

  it("treats a caller-cancelled response read as abort evidence, not a capture failure", async () => {
    const events: unknown[] = [];
    const external = new AbortController();
    const realFetch = (async (input: Request | URL | string) => {
      const request = new Request(input);
      const body = new ReadableStream({
        start(controller) {
          request.signal.addEventListener(
            "abort",
            () => controller.error(request.signal.reason),
            { once: true },
          );
          controller.enqueue(new TextEncoder().encode("partial"));
        },
      });
      return new Response(body, { status: 200 });
    }) as typeof fetch;
    const tap = new TapFetch(
      realFetch,
      (event) => void events.push(event),
      undefined,
      undefined,
      { timeoutMs: 1_000 },
    );
    tap.beginTurn("episode:provider:2");
    const pending = tap.fetch("https://example.invalid/v1/chat/completions", {
      signal: external.signal,
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    external.abort(new Error("session superseded"));
    await expect(pending).rejects.toThrow("session superseded");
    await expect(tap.flush()).resolves.toBeUndefined();
    expect(events).toMatchObject([
      {
        kind: "provider_raw_request",
        payload: { request_id: "episode:provider:2:attempt:1", attempt: 1 },
      },
      {
        kind: "provider_abort",
        payload: {
          request_id: "episode:provider:2:attempt:1",
          attempt: 1,
          reason: "caller_abort",
        },
      },
    ]);
  });

  it("keeps abort evidence open when a same-prefix retry later succeeds", async () => {
    const events: unknown[] = [];
    const external = new AbortController();
    let calls = 0;
    const realFetch = (async (input: Request | URL | string) => {
      const request = new Request(input);
      calls += 1;
      if (calls === 1)
        return await new Promise<Response>((_, reject) => {
          request.signal.addEventListener(
            "abort",
            () => reject(request.signal.reason),
            { once: true },
          );
          external.abort(new Error("session superseded"));
        });
      return new Response("complete", { status: 200 });
    }) as typeof fetch;
    const tap = new TapFetch(
      realFetch,
      (event) => void events.push(event),
      undefined,
      undefined,
      { timeoutMs: 1_000 },
    );
    tap.beginTurn("episode:provider:3");
    await expect(
      tap.fetch("https://example.invalid/v1/chat/completions", {
        signal: external.signal,
      }),
    ).rejects.toThrow("session superseded");
    tap.beginTurn("episode:provider:3");
    expect(await (await tap.fetch("https://example.invalid")).text()).toBe(
      "complete",
    );
    await expect(tap.flush()).resolves.toBeUndefined();
    expect(events.map((event) => (event as { kind: string }).kind)).toEqual([
      "provider_raw_request",
      "provider_abort",
      "provider_raw_request",
      "provider_raw_response",
    ]);
  });

  it("rejects a cross-origin redirect before dispatch; credentials never leave the origin", async () => {
    const dispatched: { url: string; authorization: string | null }[] = [];
    const realFetch = (async (input: Request | URL | string) => {
      const request = new Request(input);
      dispatched.push({
        url: request.url,
        authorization: request.headers.get("authorization"),
      });
      return new Response(null, {
        status: 302,
        headers: { location: "https://evil.example/v1/chat/completions" },
      });
    }) as typeof fetch;
    const tap = new TapFetch(realFetch, () => {}, undefined, undefined, {
      redirectPolicy: "same-origin-only",
      timeoutMs: 1_000,
    });
    await expect(
      tap.fetch("https://api.example/v1/chat/completions", {
        method: "POST",
        headers: { authorization: "Bearer top-secret" },
        body: "{}",
      }),
    ).rejects.toThrow("cross-origin redirect rejected");
    // Exactly one dispatch happened: the original same-origin request. The
    // cross-origin target was never contacted, so the bearer token could
    // never leak across origins.
    expect(dispatched).toEqual([
      {
        url: "https://api.example/v1/chat/completions",
        authorization: "Bearer top-secret",
      },
    ]);
    await tap.flush();
  });

  it("preserves the caller abort signal across same-origin redirect hops", async () => {
    const external = new AbortController();
    let calls = 0;
    const realFetch = (async (input: Request | URL | string) => {
      const request = new Request(input);
      calls += 1;
      if (calls === 1)
        return new Response(null, {
          status: 307,
          headers: { location: "/v1/redirected" },
        });
      expect(request.url).toBe("https://api.example/v1/redirected");
      expect(request.signal.aborted).toBe(false);
      return await new Promise<Response>((_, reject) => {
        request.signal.addEventListener(
          "abort",
          () => reject(request.signal.reason),
          {
            once: true,
          },
        );
        external.abort(new Error("caller cancelled"));
      });
    }) as typeof fetch;
    const tap = new TapFetch(realFetch, () => {}, undefined, undefined, {
      redirectPolicy: "same-origin-only",
      timeoutMs: 1_000,
    });
    await expect(
      tap.fetch("https://api.example/v1/chat", { signal: external.signal }),
    ).rejects.toThrow("caller cancelled");
    expect(calls).toBe(2);
    await tap.flush();
  });

  it("rejects any redirect under redirect policy none", async () => {
    const realFetch = (async () =>
      new Response(null, {
        status: 307,
        headers: { location: "/v1/elsewhere" },
      })) as typeof fetch;
    const tap = new TapFetch(realFetch, () => {}, undefined, undefined, {
      redirectPolicy: "none",
    });
    await expect(tap.fetch("https://api.example/v1/chat")).rejects.toThrow(
      "redirect forbidden by redirect_policy none",
    );
    await tap.flush();
  });

  const SSE_WITHOUT_USAGE = [
    'data: {"id":"c1","choices":[{"delta":{"role":"assistant","content":""}}]}',
    "",
    'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}',
    "",
    'data: {"id":"c1","choices":[{"delta":{},"finish_reason":"stop"}]}',
    "",
    "data: [DONE]",
    "",
  ].join("\n");
  const SSE_WITH_USAGE = [
    'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}',
    "",
    'data: {"id":"c1","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}',
    "",
    "data: [DONE]",
    "",
  ].join("\n");

  it("rejects a usage-less 2xx stream for retry only after persisting its raw bytes", async () => {
    const events: { kind: string; payload: Record<string, unknown> }[] = [];
    let calls = 0;
    const tap = new TapFetch(
      async () => {
        calls += 1;
        return new Response(calls === 1 ? SSE_WITHOUT_USAGE : SSE_WITH_USAGE, {
          status: 200,
        });
      },
      (event) => void events.push(event),
      undefined,
      undefined,
      undefined,
      true,
    );
    tap.beginTurn("episode:provider:7");
    await expect(tap.fetch("https://api.example/v1/chat")).rejects.toThrow(
      "usage_missing: OpenAI SSE has no usage chunk",
    );
    // Capture precedes the rejection: the exact missing-usage bytes are
    // already durable raw evidence for the abandoned attempt.
    expect(events.map((event) => event.kind)).toEqual([
      "provider_raw_request",
      "provider_raw_response",
    ]);
    expect(events[1].payload).toMatchObject({
      request_id: "episode:provider:7:attempt:1",
      attempt: 1,
      status: 200,
      final: true,
      body_base64: Buffer.from(SSE_WITHOUT_USAGE).toString("base64"),
    });
    // The rejection is not a capture failure, and a same-prefix retry closes
    // the logical turn on a later complete attempt.
    await tap.flush();
    tap.beginTurn("episode:provider:7");
    const retried = await tap.fetch("https://api.example/v1/chat");
    expect(await retried.text()).toBe(SSE_WITH_USAGE);
    await tap.flush();
    expect(events.map((event) => event.kind)).toEqual([
      "provider_raw_request",
      "provider_raw_response",
      "provider_raw_request",
      "provider_raw_response",
    ]);
  });

  it("rejects a usage-less 2xx stream that omits [DONE], still after capture", async () => {
    // The production-observed DeepInfra shape: the HTTP body ends cleanly
    // after the finish chunk without a [DONE] record and without the
    // requested usage chunk. The detector mirrors the Engine's line-based
    // parse, so this rejects for a bounded retry exactly like the
    // [DONE]-terminated variant.
    const withoutDone = [
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}',
      "",
      'data: {"id":"c1","choices":[{"delta":{},"finish_reason":"stop"}]}',
      "",
    ].join("\n");
    const events: { kind: string; payload: Record<string, unknown> }[] = [];
    const tap = new TapFetch(
      async () => new Response(withoutDone, { status: 200 }),
      (event) => void events.push(event),
      undefined,
      undefined,
      undefined,
      true,
    );
    tap.beginTurn("episode:provider:9");
    await expect(tap.fetch("https://api.example/v1/chat")).rejects.toThrow(
      "usage_missing: OpenAI SSE has no usage chunk",
    );
    expect(events.map((event) => event.kind)).toEqual([
      "provider_raw_request",
      "provider_raw_response",
    ]);
    expect(events[1].payload).toMatchObject({
      request_id: "episode:provider:9:attempt:1",
      status: 200,
      final: true,
      body_base64: Buffer.from(withoutDone).toString("base64"),
    });
    await tap.flush();
  });

  it("passes a 2xx stream with usage when SSE rejection is enabled", async () => {
    const tap = new TapFetch(
      async () => new Response(SSE_WITH_USAGE, { status: 200 }),
      () => {},
      undefined,
      undefined,
      undefined,
      true,
    );
    tap.beginTurn("episode:provider:8");
    const response = await tap.fetch("https://api.example/v1/chat");
    expect(await response.text()).toBe(SSE_WITH_USAGE);
    await tap.flush();
  });

  it("keeps the SSE error-chunk and non-2xx paths unchanged", async () => {
    const errorSse =
      'data: {"error":{"code":"upstream_stream_read_error","message":"Upstream response stream was interrupted"}}\n\n';
    const tap = new TapFetch(
      async () => new Response(errorSse, { status: 200 }),
      () => {},
      undefined,
      undefined,
      undefined,
      true,
    );
    await expect(tap.fetch("https://api.example/v1/chat")).rejects.toThrow(
      "provider_transport: upstream_stream_read_error: Upstream response stream was interrupted; stream ended without finish_reason",
    );

    // A glued error chunk (single newlines, no blank-line record framing)
    // must take the SAME embedded-error rejection — not fall through to
    // the usage-missing classifier. The message scan is line-based and
    // mirrors hasOpenAiSseError / the Engine's line-based detection.
    const gluedErrorSse =
      'data: {"id":"c1","choices":[{"delta":{"content":"ok"}}]}\n' +
      'data: {"error":{"code":"upstream_stream_read_error","message":"Upstream response stream was interrupted"}}\n' +
      "data: [DONE]\n";
    const gluedTap = new TapFetch(
      async () => new Response(gluedErrorSse, { status: 200 }),
      () => {},
      undefined,
      undefined,
      undefined,
      true,
    );
    await expect(gluedTap.fetch("https://api.example/v1/chat")).rejects.toThrow(
      "provider_transport: upstream_stream_read_error: Upstream response stream was interrupted; stream ended without finish_reason",
    );

    // A non-2xx error body carries no usage chunk either, but it must still
    // reach Pi unchanged — the new detection never fires off the 2xx path.
    const rateLimited = new TapFetch(
      async () =>
        new Response('{"error":{"message":"slow down","code":429}}', {
          status: 429,
        }),
      () => {},
      undefined,
      undefined,
      undefined,
      true,
    );
    const response = await rateLimited.fetch("https://api.example/v1/chat");
    expect(response.status).toBe(429);
    expect(await response.text()).toBe(
      '{"error":{"message":"slow down","code":429}}',
    );
  });

  describe("connection-stage retry", () => {
    const recordingSleep = (delays: number[]) => (ms: number) => {
      delays.push(ms);
      return Promise.resolve();
    };

    it("retries pre-response transport failures in place as fresh captured attempts", async () => {
      const events: { kind: string; payload: Record<string, unknown> }[] = [];
      const delays: number[] = [];
      let calls = 0;
      const tap = new TapFetch(
        async (input) => {
          calls += 1;
          // Consume the attempt body exactly like a real dispatch would: the
          // retry must rebuild a dispatchable request from captured bytes.
          expect(await (input as Request).text()).toBe('{"hello":"world"}');
          if (calls <= 2) throw new TypeError("fetch failed");
          return new Response("complete", { status: 200 });
        },
        (event) => void events.push(event),
        undefined,
        undefined,
        undefined,
        undefined,
        recordingSleep(delays),
      );
      tap.beginTurn("episode:provider:11");
      expect(
        await (
          await tap.fetch("https://example.invalid", {
            method: "POST",
            body: '{"hello":"world"}',
          })
        ).text(),
      ).toBe("complete");
      expect(calls).toBe(3);
      expect(delays).toEqual([10_000, 30_000]);
      expect(
        events.map((event) => [event.kind, event.payload.attempt]),
      ).toEqual([
        ["provider_raw_request", 1],
        ["provider_raw_request", 2],
        ["provider_raw_request", 3],
        ["provider_raw_response", 3],
      ]);
      expect(events.map((event) => event.payload.request_id)).toEqual([
        "episode:provider:11:attempt:1",
        "episode:provider:11:attempt:2",
        "episode:provider:11:attempt:3",
        "episode:provider:11:attempt:3",
      ]);
      // The 2xx attempt recovers both failed attempts' capture entries.
      await tap.flush();
      expect(() => tap.beginTurn("episode:provider:12")).not.toThrow();
    });

    it("keeps the terminal signature unchanged when connection retries are exhausted", async () => {
      const events: { kind: string; payload: Record<string, unknown> }[] = [];
      const delays: number[] = [];
      let calls = 0;
      const tap = new TapFetch(
        async (input) => {
          calls += 1;
          await (input as Request).text();
          throw new TypeError("fetch failed");
        },
        (event) => void events.push(event),
        undefined,
        undefined,
        undefined,
        undefined,
        recordingSleep(delays),
      );
      tap.beginTurn("episode:provider:13");
      await expect(
        tap.fetch("https://example.invalid", { method: "POST", body: "{}" }),
      ).rejects.toThrow("fetch failed");
      expect(calls).toBe(3);
      expect(delays).toEqual([10_000, 30_000]);
      await expect(tap.flush()).rejects.toThrow(
        "raw_capture: request episode:provider:13:attempt:1 failed before a response",
      );
      expect(
        events.map((event) => [event.kind, event.payload.attempt]),
      ).toEqual([
        ["provider_raw_request", 1],
        ["provider_raw_request", 2],
        ["provider_raw_request", 3],
      ]);
    });

    it("never retries a failure raised after response capture has started", async () => {
      const delays: number[] = [];
      let calls = 0;
      const tap = new TapFetch(
        async () => {
          calls += 1;
          return new Response(
            new ReadableStream({
              start(controller) {
                controller.enqueue(new TextEncoder().encode("partial"));
                controller.error(new Error("socket reset"));
              },
            }),
            { status: 200 },
          );
        },
        () => {},
        undefined,
        undefined,
        undefined,
        undefined,
        recordingSleep(delays),
      );
      tap.beginTurn("episode:provider:14");
      await expect(tap.fetch("https://example.invalid")).rejects.toThrow(
        "request-only evidence; cause=Error: socket reset",
      );
      expect(calls).toBe(1);
      expect(delays).toEqual([]);
      await expect(tap.flush()).rejects.toThrow("request-only evidence");
    });

    it("never retries a usage_missing rejection of a fully captured stream", async () => {
      const delays: number[] = [];
      let calls = 0;
      const tap = new TapFetch(
        async () => {
          calls += 1;
          return new Response(SSE_WITHOUT_USAGE, { status: 200 });
        },
        () => {},
        undefined,
        undefined,
        undefined,
        true,
        recordingSleep(delays),
      );
      tap.beginTurn("episode:provider:16");
      await expect(tap.fetch("https://api.example/v1/chat")).rejects.toThrow(
        "usage_missing: OpenAI SSE has no usage chunk",
      );
      expect(calls).toBe(1);
      expect(delays).toEqual([]);
      await tap.flush();
    });

    it("stops the backoff immediately when the caller aborts", async () => {
      const events: { kind: string; payload: Record<string, unknown> }[] = [];
      const external = new AbortController();
      let calls = 0;
      let backoffEntered!: () => void;
      const entered = new Promise<void>((resolve) => {
        backoffEntered = resolve;
      });
      const tap = new TapFetch(
        async () => {
          calls += 1;
          throw new TypeError("fetch failed");
        },
        (event) => void events.push(event),
        undefined,
        undefined,
        undefined,
        undefined,
        (_ms, signal) => {
          backoffEntered();
          return new Promise<void>((_, reject) => {
            signal.addEventListener("abort", () => reject(signal.reason), {
              once: true,
            });
          });
        },
      );
      tap.beginTurn("episode:provider:15");
      const pending = tap.fetch("https://example.invalid", {
        signal: external.signal,
      });
      await entered;
      expect(calls).toBe(1);
      external.abort(new Error("session superseded"));
      await expect(pending).rejects.toThrow("session superseded");
      expect(calls).toBe(1);
      await expect(tap.flush()).resolves.toBeUndefined();
      expect(
        events.map((event) => [event.kind, event.payload.attempt]),
      ).toEqual([
        ["provider_raw_request", 1],
        ["provider_abort", 1],
      ]);
      expect(events[1].payload.request_id).toBe(
        "episode:provider:15:attempt:1",
      );
    });
  });
});
