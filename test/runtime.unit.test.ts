import { afterEach, describe, expect, it } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Query, SDKMessage } from "@anthropic-ai/claude-agent-sdk";
import type { PluginContext } from "@windline/sdk";
import { ClaudeCodeRuntime } from "../src/runtime.js";
import type { QueryFactory } from "../src/models.js";

const roots: string[] = [];

afterEach(async () => {
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

function fakeMessages(): SDKMessage[] {
  return [
    { type: "system", subtype: "init", session_id: "native-session" } as unknown as SDKMessage,
    {
      type: "assistant",
      parent_tool_use_id: null,
      message: { role: "assistant", content: [], usage: { input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 3 } },
    } as unknown as SDKMessage,
    {
      type: "stream_event",
      parent_tool_use_id: null,
      event: { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hello" } },
    } as unknown as SDKMessage,
    {
      type: "result",
      subtype: "success",
      is_error: false,
      result: "hello",
      session_id: "native-session",
      stop_reason: "end_turn",
      usage: { input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 3 },
      structured_output: { ok: true },
    } as unknown as SDKMessage,
  ];
}

function fakeQueryFactory(capture: Array<Record<string, unknown>>, closeCounts: number[]): QueryFactory {
  return ({ prompt, options }) => {
    capture.push(options as unknown as Record<string, unknown>);
    const queryIndex = closeCounts.length;
    closeCounts.push(0);
    const items = options.model ? fakeMessages() : [];
    let index = 0;
    let closed = false;
    return {
      async next() {
        const value = items[index++];
        return value ? { done: false, value } : { done: true, value: undefined };
      },
      async return() { closed = true; return { done: true, value: undefined }; },
      async throw(error: unknown) { throw error; },
      [Symbol.asyncIterator]() { return this; },
      async supportedModels() {
        return [{ value: "claude-haiku-5-5", displayName: "Claude Haiku 5.5", supportedEffortLevels: ["low", "high"] }];
      },
      close() { closed = true; closeCounts[queryIndex] = closeCounts[queryIndex]! + 1; void prompt; void closed; },
    } as unknown as Query;
  };
}

function fakeContext(dataDir: string, config: Record<string, unknown>, captures: Array<Record<string, unknown>>, deniedPermission?: string): PluginContext {
  return {
    name: "windline-claudecode",
    dataDir,
    config,
    missingWantedScopes: [],
    scopes: { providers: () => [], call: async () => undefined, as: () => undefined },
    permissions: { check: ({ permission }: { permission: string }) => ({ allowed: permission !== deniedPermission }) },
    tokens: { verifyDelegation: () => undefined },
    emit: async (_scope: string, _event: string, data: unknown, run?: (envelope: { data: unknown }) => unknown) => {
      captures.push(data as Record<string, unknown>);
      const result = await run?.({ data });
      return { cancelled: false, cancels: [], errors: [], result };
    },
  } as unknown as PluginContext;
}

async function makeRuntime(config: Record<string, unknown> = {}, deniedPermission?: string) {
  const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-runtime-"));
  roots.push(dataDir);
  const queries: Array<Record<string, unknown>> = [];
  const closeCounts: number[] = [];
  const starts: Array<Record<string, unknown>> = [];
  const runtime = new ClaudeCodeRuntime(fakeQueryFactory(queries, closeCounts));
  await runtime.open(fakeContext(dataDir, config, starts, deniedPermission));
  return { dataDir, runtime, queries, closeCounts, starts };
}

describe("Claude Code inference runtime", () => {
  it("streams a validated response with isolated options, a concrete tool policy, and redacted events", async () => {
    const { runtime, queries, closeCounts, starts } = await makeRuntime({ baseUrl: "http://127.0.0.1:43121", nativeTools: ["Read"] });
    const events: Array<Record<string, unknown>> = [];
    const input = "private user prompt text";
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      maxOutputTokens: 77,
      allowNativeTools: true,
      messages: [{ id: "message-1", role: "user", parts: [{ type: "text", text: input }] }],
      outputSchema: {
        $schema: "https://json-schema.org/draft/2020-12/schema",
        type: "object",
        properties: { ok: { type: "boolean" } },
        required: ["ok"],
        additionalProperties: false,
      },
    }, {
      tools: {
        list: () => [{
          name: "echo",
          description: "Echo a string.",
          inputSchema: { type: "object", properties: { value: { type: "string" } }, required: ["value"], additionalProperties: false },
        }],
        call: async () => ({ content: [{ type: "text", text: "echoed" }] }),
      },
      onEvent: (event) => events.push(event as unknown as Record<string, unknown>),
    });

    expect(result).toMatchObject({ reason: "stop", text: "hello", structuredOutput: { ok: true } });
    expect(result.usage).toMatchObject({ inputTokens: 10, outputTokens: 2, cacheReadTokens: 3 });
    expect(starts).toHaveLength(1);
    expect(starts[0]?.messageCount).toBe(1);
    expect(JSON.stringify(starts[0])).not.toContain(input);
    expect(queries).toHaveLength(2);

    const runOptions = queries[1]!;
    expect(runOptions.pathToClaudeCodeExecutable).toBe("claude");
    expect(runOptions.settingSources).toEqual([]);
    expect(runOptions.settingsDelivery).toBe("initialize");
    expect(Object.hasOwn(runOptions, "maxTurns")).toBe(false);
    expect(runOptions.tools).toEqual(["Read"]);
    expect(runOptions.allowedTools).toEqual(["mcp__windline__echo", "Read"]);
    expect(runOptions.persistSession).toBe(false);
    expect(runOptions.outputFormat).toMatchObject({ type: "json_schema" });
    const env = runOptions.env as Record<string, string>;
    expect(env.ANTHROPIC_BASE_URL).toBe("http://127.0.0.1:43121");
    expect(env.CLAUDE_CODE_MAX_OUTPUT_TOKENS).toBe("77");
    expect(env.HOME).toBe(join((runOptions.env as Record<string, string>).CLAUDE_CONFIG_DIR!, ""));
    expect(env.ANTHROPIC_API_KEY).toBeUndefined();

    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
    expect(events.filter((event) => event.type === "usage")).toHaveLength(1);
    expect(closeCounts).toEqual([1, 1]);
    await runtime.close();
    expect(closeCounts).toEqual([1, 1]);
  });

  it("requires the separate native-tools permission before querying Claude", async () => {
    const { runtime, queries, starts } = await makeRuntime({ baseUrl: "http://localhost:43121", nativeTools: ["Read"] }, "inference.native_tools.use");
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      allowNativeTools: true,
      messages: [{ id: "message-2", role: "user", parts: [{ type: "text", text: "hello" }] }],
    });

    expect(result.reason).toBe("error");
    expect(result.error?.code).toBe("permission_denied");
    expect(queries).toHaveLength(0);
    expect(starts).toHaveLength(0);
    await runtime.close();
  });

  it("keeps partial text and usage when the caller cancels mid-stream", async () => {
    const { runtime } = await makeRuntime({ baseUrl: "http://localhost:43121" });
    const controller = new AbortController();
    const events: Array<Record<string, unknown>> = [];
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-3", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, {
      signal: controller.signal,
      onEvent: (event) => {
        events.push(event as unknown as Record<string, unknown>);
        if (event.type === "text_delta") controller.abort();
      },
    });

    expect(result).toMatchObject({ reason: "cancelled", text: "hello" });
    expect(result.usage).toMatchObject({ inputTokens: 10, outputTokens: 2, cacheReadTokens: 3 });
    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
    expect(events.find((event) => event.type === "finish")?.reason).toBe("cancelled");
    await runtime.close();
  });

  it("rejects structured output that does not match the original JSON Schema", async () => {
    const { runtime } = await makeRuntime({ baseUrl: "http://localhost:43121" });
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-4", role: "user", parts: [{ type: "text", text: "return JSON" }] }],
      outputSchema: {
        type: "object",
        properties: { ok: { type: "string" } },
        required: ["ok"],
        additionalProperties: false,
      },
    });

    expect(result.reason).toBe("error");
    expect(result.error?.code).toBe("provider_error");
    expect(result.error?.message).toContain("matches outputSchema");
    await runtime.close();
  });

  it("serves explicit CLI model reads without impersonating the root principal", async () => {
    const { runtime, queries, starts } = await makeRuntime({ baseUrl: "http://localhost:43121" }, "inference.models.read");
    const models = await runtime.cliModels();

    expect(models.some((model) => model.id === "claude-haiku-5-5")).toBe(true);
    expect(queries).toHaveLength(1);
    expect(starts).toHaveLength(0);
    await runtime.close();
  });

  it("classifies a gateway policy denial when the SDK exits nonzero after its result", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-gateway-error-"));
    roots.push(dataDir);
    const starts: Array<Record<string, unknown>> = [];
    const events: Array<Record<string, unknown>> = [];
    const gatewayBody = "API Error: 403 upstream error (permission_denied): Your request was blocked by our content policy. credential=PRIVATE_GATEWAY_SECRET_27ac";
    const failureMessages = [
      { type: "system", subtype: "init", session_id: "native-session" },
      {
        type: "assistant",
        parent_tool_use_id: null,
        error: "authentication_failed",
        api_error_status: 403,
        message: { role: "assistant", content: [{ type: "text", text: gatewayBody }], usage: { input_tokens: 0, output_tokens: 0 } },
      },
      {
        type: "result",
        subtype: "success",
        is_error: true,
        result: gatewayBody,
        api_error_status: 403,
        usage: { input_tokens: 0, output_tokens: 0 },
      },
    ] as unknown as SDKMessage[];
    const factory: QueryFactory = ({ options }) => {
      let index = 0;
      let failedAfterResult = false;
      return {
        async next() {
          const value = options.model ? failureMessages[index++] : undefined;
          if (value) return { done: false, value };
          if (options.model && !failedAfterResult) {
            failedAfterResult = true;
            throw new Error("API key sentinel in child process stderr");
          }
          return { done: true, value: undefined };
        },
        async return() { return { done: true, value: undefined }; },
        async throw(error: unknown) { throw error; },
        [Symbol.asyncIterator]() { return this; },
        async supportedModels() {
          return [{ value: "claude-haiku-5-5", displayName: "Claude Haiku 5.5" }];
        },
        close() {},
      } as unknown as Query;
    };
    const runtime = new ClaudeCodeRuntime(factory);
    await runtime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, starts));
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-5", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });

    expect(result.reason).toBe("error");
    expect(result.text).toBe("");
    expect(result.error?.code).toBe("permission_denied");
    expect(result.error?.message).not.toContain("sentinel");
    expect((failureMessages[2] as Record<string, unknown>).errors).toBeUndefined();
    expect(JSON.stringify({ result, events })).not.toContain(gatewayBody);
    expect(JSON.stringify({ result, events })).not.toContain("PRIVATE_GATEWAY_SECRET_27ac");
    expect(starts).toHaveLength(1);
    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
    await runtime.close();
  });
});
