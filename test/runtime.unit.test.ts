import { afterEach, describe, expect, it } from "bun:test";
import { mkdir, mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Query, SDKMessage, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import type { HandoffEntry, PluginContext } from "@windline/sdk";
import { ClaudeCodeRuntime } from "../src/runtime.js";
import type { QueryFactory } from "../src/models.js";
import { SessionCache } from "../src/session-cache.js";

const roots: string[] = [];

afterEach(async () => {
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

function fakeMessages(resultText = "hello", streamedText = ["hello"], unexpectedNativeTool?: string): SDKMessage[] {
  return [
    { type: "system", subtype: "init", session_id: "native-session" } as unknown as SDKMessage,
    {
      type: "assistant",
      parent_tool_use_id: null,
      message: { role: "assistant", content: [], usage: { input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 3 } },
    } as unknown as SDKMessage,
    ...streamedText.map((text) => ({
      type: "stream_event",
      parent_tool_use_id: null,
      event: { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
    } as unknown as SDKMessage)),
    ...(unexpectedNativeTool ? [{
      type: "assistant",
      parent_tool_use_id: null,
      message: {
        role: "assistant",
        id: "message-native-tool",
        content: [{ type: "tool_use", id: "tool-use-unexpected", name: unexpectedNativeTool, input: {} }],
        usage: { input_tokens: 10, output_tokens: 2 },
      },
    } as unknown as SDKMessage] : []),
    {
      type: "result",
      subtype: "success",
      is_error: false,
      result: resultText,
      session_id: "native-session",
      stop_reason: "end_turn",
      usage: { input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 3 },
      structured_output: { ok: true },
    } as unknown as SDKMessage,
  ];
}

function fakeQueryFactory(
  capture: Array<Record<string, unknown>>,
  closeCounts: number[],
  modelCatalog: readonly Record<string, unknown>[] = [{ value: "claude-haiku-5-5", displayName: "Claude Haiku 5.5", supportedEffortLevels: ["low", "high"] }],
  resultText = "hello",
  streamedText = ["hello"],
  unexpectedNativeTool?: string,
  promptCapture?: unknown[],
): QueryFactory {
  return ({ prompt, options }) => {
    capture.push(options as unknown as Record<string, unknown>);
    const queryIndex = closeCounts.length;
    closeCounts.push(0);
    const items = options.model ? fakeMessages(resultText, streamedText, unexpectedNativeTool) : [];
    const promptRead = options.model && promptCapture
      ? (async () => {
          const first = await (prompt as AsyncIterable<SDKUserMessage>)[Symbol.asyncIterator]().next();
          if (!first.done) promptCapture.push(first.value.message.content);
        })()
      : Promise.resolve();
    let index = 0;
    let closed = false;
    return {
      async next() {
        await promptRead;
        const value = items[index++];
        return value ? { done: false, value } : { done: true, value: undefined };
      },
      async return() { closed = true; return { done: true, value: undefined }; },
      async throw(error: unknown) { throw error; },
      [Symbol.asyncIterator]() { return this; },
      async supportedModels() {
        return modelCatalog as never;
      },
      close() { closed = true; closeCounts[queryIndex] = closeCounts[queryIndex]! + 1; void prompt; void closed; },
    } as unknown as Query;
  };
}

function fakeContext(
  dataDir: string,
  config: Record<string, unknown>,
  captures: Array<Record<string, unknown>>,
  deniedPermission?: string,
  editRunStart?: (data: Record<string, unknown>) => Record<string, unknown>,
  cancelRunStart = false,
): { context: PluginContext; updateConfig(next: Record<string, unknown>): void } {
  let activeConfig = config;
  const configListeners = new Set<(next: Record<string, unknown>, previous: Record<string, unknown>) => void>();
  const context = {
    name: "windline-claudecode",
    dataDir,
    config: {
      get: () => activeConfig,
      onChange: (listener: (next: Record<string, unknown>, previous: Record<string, unknown>) => void) => {
        configListeners.add(listener);
        return () => configListeners.delete(listener);
      },
    },
    missingWantedScopes: [],
    scopes: { providers: () => [], call: async () => undefined, as: () => undefined },
    permissions: { check: ({ permission }: { permission: string }) => ({ allowed: permission !== deniedPermission }) },
    tokens: { verifyDelegation: () => undefined },
    emit: async (_scope: string, _event: string, data: unknown, run?: (envelope: { data: unknown }) => unknown) => {
      if (_event === "RunStart" && cancelRunStart) return { cancelled: true, cancels: ["check"], errors: [], result: undefined };
      const envelopeData = _event === "RunStart" && editRunStart ? editRunStart(data as Record<string, unknown>) : data;
      captures.push(envelopeData as Record<string, unknown>);
      const result = await run?.({ data: envelopeData });
      return { cancelled: false, cancels: [], errors: [], result };
    },
  } as unknown as PluginContext;
  return {
    context,
    updateConfig(next) {
      const previous = activeConfig;
      activeConfig = next;
      for (const listener of configListeners) listener(next, previous);
    },
  };
}

async function makeRuntime(
  config: Record<string, unknown> = {},
  deniedPermission?: string,
  modelCatalog?: readonly Record<string, unknown>[],
  resultText = "hello",
  streamedText = ["hello"],
  editRunStart?: (data: Record<string, unknown>) => Record<string, unknown>,
  unexpectedNativeTool?: string,
  cancelRunStart = false,
  promptCapture?: unknown[],
) {
  const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-runtime-"));
  roots.push(dataDir);
  const queries: Array<Record<string, unknown>> = [];
  const closeCounts: number[] = [];
  const starts: Array<Record<string, unknown>> = [];
  const runtime = new ClaudeCodeRuntime(fakeQueryFactory(queries, closeCounts, modelCatalog, resultText, streamedText, unexpectedNativeTool, promptCapture));
  const fake = fakeContext(dataDir, config, starts, deniedPermission, editRunStart, cancelRunStart);
  await runtime.open(fake.context);
  return { dataDir, runtime, queries, closeCounts, starts, updateConfig: fake.updateConfig };
}

describe("Claude Code inference runtime", () => {
  it("advertises configured native tools as opt-in capabilities", async () => {
    const enabled = await makeRuntime({ baseUrl: "http://localhost:43121", nativeTools: ["Read"] });
    const defaults = await makeRuntime({ baseUrl: "http://localhost:43121", disabledTools: ["Read", "Bash"] });
    const disabled = await makeRuntime({ baseUrl: "http://localhost:43121", nativeTools: [], disabledTools: ["Read"] });
    const enabledCapabilities = await enabled.runtime.scope().getCapabilities({ caller: "unit-test" });
    expect(enabledCapabilities.nativeToolsDisabled).toBe(false);
    expect(enabledCapabilities.unmediatedNativeTools.map(({ name }) => name)).toEqual(["Read"]);
    const defaultCapabilities = await defaults.runtime.scope().getCapabilities({ caller: "unit-test" });
    expect(defaultCapabilities.nativeToolsDisabled).toBe(false);
    expect(defaultCapabilities.unmediatedNativeTools.map(({ name }) => name)).not.toContain("Read");
    expect(defaultCapabilities.unmediatedNativeTools.map(({ name }) => name)).not.toContain("Bash");
    expect((await disabled.runtime.scope().getCapabilities({ caller: "unit-test" })).nativeToolsDisabled).toBe(true);
    await enabled.runtime.close();
    await defaults.runtime.close();
    await disabled.runtime.close();
  });

  it("keeps the current Claude tool list through RunStart and hides it on the next request", async () => {
    const { runtime, queries, updateConfig } = await makeRuntime(
      { baseUrl: "http://localhost:43121", nativeTools: ["Read", "ToolSearch"] },
      undefined, undefined, "hello", ["hello"], data => {
        updateConfig({ baseUrl: "http://localhost:43121", nativeTools: ["Read", "ToolSearch"], disabledNativeTools: ["Read", "ToolSearch"] });
        return data;
      },
    );
    const run = (allowNativeTools: boolean) => runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5", allowNativeTools,
      messages: [{ id: "message", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, {
      requestApproval: async () => true,
      tools: {
        list: () => ["tool_search", "tool_call"].map(name => ({ name, description: name, inputSchema: { type: "object" } })),
        call: async () => ({ content: [] }),
      },
    });
    expect((await run(true)).reason).toBe("stop");
    expect(queries.at(-1)?.tools).toEqual(["Read", "ToolSearch"]);
    expect((await run(true)).error?.code).toBe("permission_denied");
    expect((await run(false)).reason).toBe("stop");
    expect(queries.at(-1)).toMatchObject({
      tools: [], allowedTools: ["mcp__windline__tool_search", "mcp__windline__tool_call"],
      env: { ENABLE_TOOL_SEARCH: "false" },
    });
    await runtime.close();
  });

  it("lets an in-flight run finish when a committed pause blocks the next run", async () => {
    const initial = { baseUrl: "http://localhost:43121" };
    let paused = false;
    const { runtime, queries, updateConfig } = await makeRuntime(
      initial,
      undefined,
      undefined,
      "hello",
      ["hello"],
      (data) => {
        if (!paused) {
          paused = true;
          updateConfig({ ...initial, enabled: false });
        }
        return data;
      },
    );
    const request = {
      model: "claude-haiku-5-5",
      messages: [{ id: "pause-input", role: "user" as const, parts: [{ type: "text" as const, text: "hello" }] }],
    };

    expect((await runtime.scope().run({ caller: "unit-test" }, request)).reason).toBe("stop");
    const queryCount = queries.length;
    expect((await runtime.scope().run({ caller: "unit-test" }, request)).error?.code).toBe("provider_unavailable");
    expect(queries).toHaveLength(queryCount);
    expect(await runtime.scope().getCapabilities({ caller: "unit-test" })).toMatchObject({ provider: "windline-claudecode" });

    updateConfig({ ...initial, enabled: true });
    expect((await runtime.scope().run({ caller: "unit-test" }, request)).reason).toBe("stop");
    await runtime.close();
  });

  it("uses committed prompt and tool preferences on the next native run", async () => {
    const { runtime, queries, updateConfig } = await makeRuntime({
      baseUrl: "http://localhost:43121", nativeTools: ["Read", "Skill", "Bash"], disabledTools: ["Bash"],
      handoffTokenCap: 24_000, sessionCacheTtlDays: 7,
    });
    updateConfig({
      baseUrl: "http://localhost:43121", nativeTools: ["Read", "Skill", "Bash"], disabledTools: ["Bash"],
      disabledNativeTools: ["Read"], showDiscoveredSkills: true, allowBackgroundTasks: false,
      systemPromptMode: "claude_code", handoffTokenCap: 12_000, sessionCacheTtlDays: 14,
    });
    expect(runtime.runtimeOptions()).toMatchObject({ handoffTokenCap: 12_000, sessionCacheTtlDays: 14 });
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5", allowNativeTools: true, systemPrompt: "Example",
      messages: [{ id: "message", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { requestApproval: async () => true });
    expect(result.reason).toBe("stop");
    expect(queries.at(-1)).toMatchObject({
      systemPrompt: { type: "preset", preset: "claude_code", append: "Example" },
      skills: "all", tools: ["Skill"], env: { CLAUDE_CODE_DISABLE_BACKGROUND_TASKS: "1" },
    });
    await runtime.close();
  });

  it("keeps operator tool exclusions in force after live preference changes", async () => {
    const { runtime, updateConfig } = await makeRuntime({ nativeTools: ["Read"], disabledTools: ["Read"], showDiscoveredSkills: false, allowBackgroundTasks: false });
    updateConfig({ nativeTools: ["Read"], disabledTools: ["Read"], disabledNativeTools: [], showDiscoveredSkills: false, allowBackgroundTasks: false });
    expect(runtime.runtimeOptions()).toMatchObject({ showDiscoveredSkills: false, allowBackgroundTasks: false, nativeTools: [] });
    await runtime.close();
  });

  it("does not expose native tools when requestApproval is missing", async () => {
    const { runtime, queries } = await makeRuntime({ baseUrl: "http://localhost:43121", nativeTools: ["Read"] });
    await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      allowNativeTools: true,
      messages: [{ id: "message-no-approval", role: "user", parts: [{ type: "text", text: "read a file" }] }],
    });

    expect(queries[1]?.tools).toEqual([]);
    await runtime.close();
  });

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
      requestApproval: async () => true,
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
    expect(runOptions.allowedTools).toEqual(["mcp__windline__echo"]);
    expect(runOptions.persistSession).toBe(false);
    expect(runOptions.outputFormat).toMatchObject({ type: "json_schema" });
    expect(runOptions.systemPrompt).toEqual({ type: "custom", prompt: "", snapshot: false });
    expect(runOptions.thinking).toBeUndefined();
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

  it("routes configured native tool permission prompts through the caller and fails closed", async () => {
    const { runtime, queries } = await makeRuntime({ baseUrl: "http://localhost:43121", nativeTools: ["Read", "Edit"] });
    const approvals: Array<Record<string, unknown>> = [];
    let approvalFailure = false;
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      allowNativeTools: true,
      messages: [{ id: "message-approval", role: "user", parts: [{ type: "text", text: "read a file" }] }],
    }, { requestApproval: async (request) => {
      approvals.push(request);
      if (approvalFailure) throw new Error("approval channel failed");
      return true;
    } });

    const options = queries[1]!;
    expect(options.allowedTools).toEqual([]);
    expect(options.tools).toEqual(["Read", "Edit"]);
    expect(options.canUseTool).toBeFunction();
    expect(options.permissionPrompts).toBe("host");
    const hooks = options.hooks as { PreToolUse: Array<{ hooks: Array<(input: Record<string, unknown>) => Promise<Record<string, unknown>>> }> };
    const preToolUse = hooks.PreToolUse[0]!.hooks[0]!;
    expect((await preToolUse({ hook_event_name: "PreToolUse", tool_name: "Read" })).hookSpecificOutput).toMatchObject({ permissionDecision: "ask" });
    expect(await preToolUse({ hook_event_name: "PreToolUse", tool_name: "mcp__windline__lookup" })).toEqual({});
    const canUseTool = options.canUseTool as (name: string, input: Record<string, unknown>, details: Record<string, unknown>) => Promise<Record<string, unknown>>;
    const permission = {
      toolUseID: "tool-read-1",
      signal: new AbortController().signal,
      title: "Read /tmp/example.txt",
      description: "Read one file",
    };
    expect(await canUseTool("Read", { file_path: "/tmp/example.txt" }, permission)).toEqual({ behavior: "allow", toolUseID: "tool-read-1" });
    expect(approvals).toEqual([{
      prompt: "Read /tmp/example.txt\nAction: Read (file_path=/tmp/example.txt)",
      toolCallId: "tool-read-1",
      metadata: { toolName: "Read", nativeTool: "Read", description: "Read one file" },
    }]);
    expect((await canUseTool("Read", { file_path: "/tmp/replayed.txt" }, permission)).behavior).toBe("deny");
    expect((await canUseTool("Read", [] as unknown as Record<string, unknown>, {
      ...permission, toolUseID: "tool-read-malformed-input",
    })).behavior).toBe("deny");
    expect((await canUseTool("Read", {}, { ...permission, toolUseID: "" })).behavior).toBe("deny");
    expect(approvals).toHaveLength(1);
    const commandApproval = await canUseTool("Read", { command: "curl -H 'Authorization: Bearer secret-value' https://example.test" }, {
      toolUseID: "tool-read-command",
      signal: new AbortController().signal,
    });
    expect(commandApproval.behavior).toBe("allow");
    expect(approvals.at(-1)?.prompt).toContain("Command:");
    expect(approvals.at(-1)?.prompt).not.toContain("secret-value");
    const editApproval = await canUseTool("Edit", { file_path: "/workspace/example.ts", old_string: "old", new_string: "new" }, {
      toolUseID: "tool-edit-1",
      signal: new AbortController().signal,
    });
    expect(editApproval.behavior).toBe("allow");
    expect(approvals.at(-1)?.prompt).toContain("Action: Edit (file_path=/workspace/example.ts)");
    const longCommand = `start-${"x".repeat(1_500)}-suffix-marker`;
    await canUseTool("Read", { command: longCommand }, { ...permission, toolUseID: "tool-read-long" });
    expect(approvals.at(-1)?.prompt).toContain("suffix-marker");
    expect((await canUseTool("Bash", {}, permission)).behavior).toBe("deny");
    expect(await canUseTool("mcp__windline__lookup", {}, {
      ...permission,
      mcpServer: { source: "sdk", name: "windline" },
    })).toEqual({ behavior: "allow", toolUseID: "tool-read-1" });
    expect((await canUseTool("mcp__other__lookup", {}, {
      ...permission,
      mcpServer: { source: "sdk", name: "other" },
    })).behavior).toBe("deny");
    approvalFailure = true;
    expect(await canUseTool("Read", {}, { ...permission, toolUseID: "tool-read-2" })).toMatchObject({ behavior: "deny", toolUseID: "tool-read-2" });
    expect(result.reason).toBe("stop");
    await runtime.close();
  });

  it("keeps streamed steps, rounds effort upward, and gates adaptive summarized thinking on model support", async () => {
    const catalog = [{
      value: "claude-haiku-5-5",
      displayName: "Claude Haiku 5.5",
      supportedEffortLevels: ["low", "high"],
      supportsAdaptiveThinking: true,
    }];
    const { runtime, queries } = await makeRuntime(
      { baseUrl: "http://localhost:43121", systemPromptMode: "custom" },
      undefined,
      catalog,
      "SDK's final answer only",
      ["First step. ", "Second step."],
    );
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      effort: "medium",
      systemPrompt: "Caller instruction",
      messages: [{ id: "message-effort", role: "user", parts: [{ type: "text", text: "continue" }] }],
    });

    expect(result).toMatchObject({ reason: "stop", text: "First step. Second step.", effortUsed: "high" });
    expect(queries[1]?.effort).toBe("high");
    expect(queries[1]?.thinking).toEqual({ type: "adaptive", display: "summarized" });
    expect(queries[1]?.systemPrompt).toEqual({ type: "custom", prompt: "Caller instruction", snapshot: false });
    await runtime.close();
  });

  it("uses the documented Claude Code system prompt preset when configured", async () => {
    const { runtime, queries } = await makeRuntime({ baseUrl: "http://localhost:43121", systemPromptMode: "claude_code" });
    await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      systemPrompt: "Additional caller instruction",
      messages: [{ id: "message-preset", role: "user", parts: [{ type: "text", text: "hello" }] }],
    });

    expect(queries[1]?.systemPrompt).toEqual({
      type: "preset",
      preset: "claude_code",
      append: "Additional caller instruction",
      snapshot: false,
    });
    await runtime.close();
  });

  it("reports unexpected upstream native tool calls instead of hiding them", async () => {
    const { runtime, queries } = await makeRuntime(
      { baseUrl: "http://localhost:43121" },
      undefined,
      undefined,
      "hello",
      ["hello"],
      undefined,
      "UnexpectedTool",
    );
    const events: Array<Record<string, unknown>> = [];
    await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-unexpected-tool", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });

    expect(queries[1]?.tools).toEqual([]);
    expect(events).toContainEqual(expect.objectContaining({ type: "tool_call_start", name: "UnexpectedTool", mediation: "native" }));
    await runtime.close();
  });

  it("rejects malformed requests and missing workspaces before RunStart or a query", async () => {
    const { dataDir, runtime, queries, starts } = await makeRuntime({ baseUrl: "http://localhost:43121" });
    const baseEntry = {
      id: "input",
      seq: 1,
      role: "user",
      kind: "message",
      status: "completed",
      parts: [{ type: "text", text: "hello" }],
      hash: "fixture-hash",
      createdAt: 1,
    };
    const baseHandoff = {
      version: 1,
      sessionId: "session-1",
      target: { provider: "windline-claudecode", model: "claude-haiku-5-5" },
      entries: [baseEntry],
      input: { fromEntryId: "input" },
      tools: [],
      systemPromptHash: "caller-defined-hash",
    };
    const invalidHandoffs = [
      { ...baseHandoff, input: { fromEntryId: "missing" } },
      { ...baseHandoff, entries: [baseEntry, { ...baseEntry, seq: 2 }] },
      { ...baseHandoff, entries: [{ ...baseEntry, role: "unknown" }] },
      {
        ...baseHandoff,
        entries: [{ ...baseEntry, parts: [{ type: "attachment_ref", attachmentId: "blob", kind: "image", mimeType: "image/png", sizeBytes: 4 }] }],
      },
    ];
    for (const handoff of invalidHandoffs) {
      const result = await runtime.scope().run({ caller: "unit-test" }, { model: "claude-haiku-5-5", handoff } as never);
      expect(result.error?.code).toBe("invalid_request");
    }
    const missingWorkspace = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      workspaceDir: join(dataDir, "missing-workspace"),
      messages: [{ id: "message-workspace", role: "user", parts: [{ type: "text", text: "hello" }] }],
    });

    expect(missingWorkspace.error?.code).toBe("invalid_request");
    expect(starts).toHaveLength(0);
    expect(queries).toHaveLength(0);
    await runtime.close();
  });

  it("sends every user entry from a present handoff boundary once", async () => {
    const prompts: unknown[] = [];
    const { runtime } = await makeRuntime({ baseUrl: "http://localhost:43121" }, undefined, undefined, "hello", ["hello"], undefined, undefined, false, prompts);
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      handoff: {
        version: 1,
        sessionId: "queued-user-tail",
        target: { provider: "windline-claudecode", model: "claude-haiku-5-5" },
        entries: [
          { id: "older", seq: 1, role: "assistant", kind: "message", status: "completed", parts: [{ type: "text", text: "prior answer" }], hash: "older-hash", createdAt: 1 },
          { id: "first", seq: 2, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "first queued prompt" }], hash: "first-hash", createdAt: 2 },
          { id: "second", seq: 3, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "second queued prompt" }], hash: "second-hash", createdAt: 3 },
        ],
        input: { fromEntryId: "first" },
        tools: [],
      },
    });

    expect(result.reason).toBe("stop");
    expect(prompts).toHaveLength(1);
    const content = prompts[0];
    const text = typeof content === "string"
      ? content
      : Array.isArray(content)
        ? content.flatMap((part) => part && typeof part === "object" && "text" in part && typeof part.text === "string" ? [part.text] : []).join("\n")
        : "";
    expect(text.split("first queued prompt")).toHaveLength(2);
    expect(text.split("second queued prompt")).toHaveLength(2);
    await runtime.close();
  });

  it("rejects malformed tools registries before RunStart or query invocation", async () => {
    const { runtime, queries, starts } = await makeRuntime({ baseUrl: "http://localhost:43121" });
    const malformed = [
      { list: undefined, call: async () => ({ content: [] }) },
      { list: () => { throw new Error("bad registry"); }, call: async () => ({ content: [] }) },
      { list: () => ({ not: "a list" }), call: async () => ({ content: [] }) },
      { list: () => [], call: undefined },
    ];
    for (const tools of malformed) {
      const result = await runtime.scope().run({ caller: "unit-test" }, {
        model: "claude-haiku-5-5",
        messages: [{ id: "message-tools", role: "user", parts: [{ type: "text", text: "hello" }] }],
      }, { tools: tools as never });
      expect(result.error?.code).toBe("invalid_request");
    }
    expect(starts).toHaveLength(0);
    expect(queries).toHaveLength(0);
    await runtime.close();
  });

  it("falls back once when an existing native resume target is missing before any turn work", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-resume-fallback-"));
    roots.push(dataDir);
    const starts: Array<Record<string, unknown>> = [];
    let runCount = 0;
    const factory: QueryFactory = ({ options }) => {
      const items: SDKMessage[] = !options.model
        ? []
        : runCount++ === 0
          ? [{
              type: "result",
              subtype: "success",
              is_error: true,
              startup_failure_reason: "resume_target_not_found",
              result: "No conversation found with session ID",
              usage: { input_tokens: 0, output_tokens: 0 },
            } as unknown as SDKMessage]
          : fakeMessages();
      let index = 0;
      return {
        async next() {
          const value = items[index++];
          return value ? { done: false, value } : { done: true, value: undefined };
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
    await runtime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, starts).context);
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      handoff: {
        version: 1,
        sessionId: "resume-session",
        target: { provider: "windline-claudecode", model: "claude-haiku-5-5" },
        entries: [
          { id: "prior", seq: 1, role: "assistant", kind: "message", status: "completed", parts: [{ type: "text", text: "prior context" }], hash: "prior-hash", createdAt: 1 },
          { id: "input", seq: 2, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "new turn" }], hash: "input-hash", createdAt: 2 },
        ],
        input: { fromEntryId: "input" },
        tools: [],
      },
    });

    expect(result).toMatchObject({ reason: "stop", text: "hello" });
    expect(runCount).toBe(2);
    await runtime.close();
  });

  it("passes the selected model context window into session history budgeting", async () => {
    const { runtime, queries } = await makeRuntime({ baseUrl: "http://localhost:43121" });
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      handoff: {
        version: 1,
        sessionId: "large-context-session",
        target: { provider: "windline-claudecode", model: "claude-haiku-5-5" },
        entries: [
          { id: "prior", seq: 1, role: "assistant", kind: "message", status: "completed", parts: [{ type: "text", text: "prior context" }], hash: "prior-hash", createdAt: 1 },
          { id: "input", seq: 2, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "new turn" }], hash: "input-hash", createdAt: 2 },
        ],
        input: { fromEntryId: "input" },
        tools: [],
        estimates: { inputTokens: 150_000 },
      },
    });

    expect(result.reason).toBe("stop");
    expect(queries).toHaveLength(2);
    await runtime.close();
  });

  it("persists an SDK-reported gateway model window and reuses it for warm history after restart", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-warm-window-"));
    roots.push(dataDir);
    const queryOptions: Array<Record<string, unknown>> = [];
    const prompts: unknown[] = [];
    let modelRunCount = 0;
    const factory: QueryFactory = ({ prompt, options }) => {
      queryOptions.push(options as unknown as Record<string, unknown>);
      const modelUsage = options.model && modelRunCount++ === 0
        ? { "claude-sonnet-5": { contextWindow: 200_000, canonicalModel: "claude-sonnet-5" } }
        : {
            "unrelated-helper": { contextWindow: 999_999 },
            "claude-sonnet-5": { contextWindow: 200_000, canonicalModel: "claude-sonnet-5" },
          };
      const promptRead = options.model
        ? (async () => {
            const first = await (prompt as AsyncIterable<SDKUserMessage>)[Symbol.asyncIterator]().next();
            if (!first.done) prompts.push(first.value.message.content);
          })()
        : Promise.resolve();
      const sessionId = typeof options.resume === "string"
        ? options.resume
        : typeof options.sessionId === "string" ? options.sessionId : "00000000-0000-4000-8000-000000000001";
      const items: SDKMessage[] = options.model ? [
        { type: "system", subtype: "init", session_id: sessionId } as unknown as SDKMessage,
        {
          type: "assistant",
          parent_tool_use_id: null,
          message: { role: "assistant", content: [], usage: { input_tokens: 120_000, output_tokens: 2 } },
        } as unknown as SDKMessage,
        {
          type: "result",
          subtype: "success",
          is_error: false,
          result: "warm response",
          session_id: sessionId,
          stop_reason: "end_turn",
          usage: { input_tokens: 120_000, output_tokens: 2 },
          modelUsage,
        } as unknown as SDKMessage,
      ] : [];
      let index = 0;
      return {
        async next() {
          await promptRead;
          const value = items[index++];
          return value ? { done: false, value } : { done: true, value: undefined };
        },
        async return() { return { done: true, value: undefined }; },
        async throw(error: unknown) { throw error; },
        [Symbol.asyncIterator]() { return this; },
        async supportedModels() {
          return [{ value: "gateway/sonnet-v1", resolvedModel: "claude-sonnet-5", displayName: "Gateway Sonnet" }];
        },
        close() {},
      } as unknown as Query;
    };
    const model = "gateway/sonnet-v1";
    const previous: HandoffEntry = { id: "window-previous", seq: 1, role: "assistant", kind: "message", status: "completed", parts: [{ type: "text", text: "older context" }], hash: "window-previous-hash", createdAt: 1 };
    const firstInput: HandoffEntry = { id: "window-first-input", seq: 2, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "first request" }], hash: "window-first-hash", createdAt: 2 };
    const firstRuntime = new ClaudeCodeRuntime(factory);
    await firstRuntime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, []).context);
    const firstResult = await firstRuntime.scope().run({ caller: "unit-test" }, {
      model,
      systemPrompt: "stable system prompt",
      handoff: {
        version: 1,
        sessionId: "window-session",
        target: { provider: "windline-claudecode", model },
        entries: [previous, firstInput],
        input: { fromEntryId: firstInput.id },
        tools: [],
        estimates: { inputTokens: 1_000 },
      },
    });
    expect(firstResult.reason).toBe("stop");
    expect(firstResult.usage).toMatchObject({ contextTokens: 120_000, contextWindow: 200_000 });
    const stored = await new SessionCache(dataDir).get("window-session");
    expect(stored?.contextWindow).toBe(200_000);
    await firstRuntime.close();

    const foreign: HandoffEntry = { id: "window-foreign", seq: 3, role: "assistant", kind: "message", status: "completed", parts: [{ type: "text", text: "foreign prior turn" }], hash: "window-foreign-hash", createdAt: 3 };
    const current: HandoffEntry = { id: "window-current", seq: 4, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "continue" }], hash: "window-current-hash", createdAt: 4 };
    const secondRuntime = new ClaudeCodeRuntime(factory);
    await secondRuntime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, []).context);
    const secondResult = await secondRuntime.scope().run({ caller: "unit-test" }, {
      model,
      systemPrompt: "stable system prompt",
      handoff: {
        version: 1,
        sessionId: "window-session",
        target: { provider: "windline-claudecode", model },
        entries: [previous, firstInput, foreign, current],
        input: { fromEntryId: current.id },
        tools: [],
        estimates: { systemPromptTokens: 10_000, toolSchemaTokens: 5_000, inputTokens: 15_000 },
      },
    });

    expect(secondResult).toMatchObject({ reason: "stop", text: "warm response" });
    const runOptions = queryOptions.filter((item) => item.model);
    expect(runOptions).toHaveLength(2);
    expect(runOptions[1]?.resume).toBe(stored?.nativeSessionId);
    const warmPrompt = prompts[1];
    const warmText = typeof warmPrompt === "string"
      ? warmPrompt
      : Array.isArray(warmPrompt)
        ? warmPrompt.flatMap((part) => part && typeof part === "object" && "text" in part && typeof part.text === "string" ? [part.text] : []).join("\n")
        : "";
    expect(warmText).toContain("foreign prior turn");
    await secondRuntime.close();
  });

  it("does not retry a confirmed resume failure after text has streamed", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-unsafe-resume-"));
    roots.push(dataDir);
    const starts: Array<Record<string, unknown>> = [];
    let runCount = 0;
    const factory: QueryFactory = ({ options }) => {
      const items: SDKMessage[] = !options.model
        ? []
        : runCount++ === 0
          ? [
              {
                type: "stream_event",
                parent_tool_use_id: null,
                event: { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "partial" } },
              } as unknown as SDKMessage,
              {
                type: "result",
                subtype: "success",
                is_error: true,
                startup_failure_reason: "resume_target_not_found",
                result: "No conversation found with session ID",
                usage: { input_tokens: 0, output_tokens: 0 },
              } as unknown as SDKMessage,
            ]
          : fakeMessages();
      let index = 0;
      return {
        async next() {
          const value = items[index++];
          return value ? { done: false, value } : { done: true, value: undefined };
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
    await runtime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, starts).context);
    const events: Array<Record<string, unknown>> = [];
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      handoff: {
        version: 1,
        sessionId: "unsafe-resume-session",
        target: { provider: "windline-claudecode", model: "claude-haiku-5-5" },
        entries: [
          { id: "prior", seq: 1, role: "assistant", kind: "message", status: "completed", parts: [{ type: "text", text: "prior context" }], hash: "prior-hash", createdAt: 1 },
          { id: "input", seq: 2, role: "user", kind: "message", status: "completed", parts: [{ type: "text", text: "new turn" }], hash: "input-hash", createdAt: 2 },
        ],
        input: { fromEntryId: "input" },
        tools: [],
      },
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });

    expect(result.error).toMatchObject({ code: "provider_error", retryable: false });
    expect(runCount).toBe(1);
    expect(events.filter((event) => event.type === "text_delta")).toHaveLength(1);
    await runtime.close();
  });

  it("settles an in-flight run once on shutdown and removes only its own scratch directory", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-shutdown-"));
    roots.push(dataDir);
    const starts: Array<Record<string, unknown>> = [];
    const scratchRoot = join(dataDir, "scratch");
    const siblingScratch = join(scratchRoot, "other-runtime-live-data");
    await mkdir(siblingScratch, { recursive: true });
    let runQueryStarted!: () => void;
    const started = new Promise<void>((resolveStarted) => { runQueryStarted = resolveStarted; });
    const factory: QueryFactory = ({ options }) => {
      let closing = false;
      let finishNext: ((value: IteratorResult<SDKMessage>) => void) | undefined;
      return {
        next() {
          if (!options.model || closing) return Promise.resolve({ done: true, value: undefined });
          runQueryStarted();
          return new Promise<IteratorResult<SDKMessage>>((resolveNext) => {
            finishNext = resolveNext;
            if (closing) resolveNext({ done: true, value: undefined });
          });
        },
        async return() { return { done: true, value: undefined }; },
        async throw(error: unknown) { throw error; },
        [Symbol.asyncIterator]() { return this; },
        async supportedModels() {
          return [{ value: "claude-haiku-5-5", displayName: "Claude Haiku 5.5" }];
        },
        close() {
          closing = true;
          finishNext?.({ done: true, value: undefined });
        },
      } as unknown as Query;
    };
    const runtime = new ClaudeCodeRuntime(factory);
    await runtime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, starts).context);
    const ownedScratch = (await readdir(scratchRoot)).find((name) => name.startsWith("runtime-"));
    const events: Array<Record<string, unknown>> = [];
    const running = runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-shutdown", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });
    await started;
    await runtime.close();
    const result = await running;

    expect(result.reason).toBe("cancelled");
    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
    expect(new Set(await readdir(scratchRoot))).toEqual(new Set(["home", "other-runtime-live-data"]));
    expect(ownedScratch).toBeDefined();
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

  it("does not expose configured native tools when no approval callback is supplied", async () => {
    const { runtime, queries } = await makeRuntime({
      baseUrl: "http://localhost:43121", nativeTools: ["Read", "Bash", "Skill", "ToolSearch"],
      showDiscoveredSkills: true, allowBackgroundTasks: true,
    });
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      allowNativeTools: true,
      messages: [{ id: "message-no-approval", role: "user", parts: [{ type: "text", text: "hello" }] }],
    });
    const runOptions = queries[1]!;
    expect(runOptions.tools).toEqual([]);
    expect(runOptions.allowedTools).toEqual([]);
    expect(runOptions.disallowedTools).toEqual(["Read", "Bash", "Skill", "ToolSearch"]);
    expect(runOptions.skills).toEqual([]);
    expect(runOptions.plugins).toEqual([]);
    expect(runOptions.env).toMatchObject({ ENABLE_TOOL_SEARCH: "false", CLAUDE_CODE_DISABLE_BACKGROUND_TASKS: "1" });
    expect(runOptions.canUseTool).toBeUndefined();
    expect(runOptions.hooks).toBeUndefined();
    expect(result.reason).toBe("stop");
    await runtime.close();
  });

  it("respects Skill and ToolSearch exclusions even when discovery is requested", async () => {
    const { runtime, queries } = await makeRuntime({
      baseUrl: "http://localhost:43121", showDiscoveredSkills: true,
      nativeTools: ["Read", "Bash", "Skill", "ToolSearch"], disabledTools: ["Skill", "ToolSearch"],
    });
    await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5", allowNativeTools: true,
      messages: [{ id: "message", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { requestApproval: async () => true });
    expect(queries[1]).toMatchObject({
      tools: ["Read", "Bash"], skills: [], plugins: [], settingSources: [],
      env: { ENABLE_TOOL_SEARCH: "false", CLAUDE_CODE_DISABLE_BACKGROUND_TASKS: "0" },
    });
    await runtime.close();
  });

  it("revalidates editable RunStart fields before starting Claude", async () => {
    const { runtime, queries, starts } = await makeRuntime(
      { baseUrl: "http://localhost:43121" },
      undefined,
      undefined,
      "hello",
      ["hello"],
      (data) => ({ ...data, effort: "unsupported" }),
    );
    const events: Array<Record<string, unknown>> = [];
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      effort: "high",
      messages: [{ id: "message-edited", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });

    expect(result.error?.code).toBe("invalid_request");
    expect(starts).toHaveLength(1);
    expect(queries).toHaveLength(0);
    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
    await runtime.close();
  });

  it("finishes once when a RunStart check hook cancels the inference", async () => {
    const { runtime, queries, starts } = await makeRuntime(
      { baseUrl: "http://localhost:43121" },
      undefined,
      undefined,
      "hello",
      ["hello"],
      undefined,
      undefined,
      true,
    );
    const events: Array<Record<string, unknown>> = [];
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-check", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });

    expect(result.error?.code).toBe("permission_denied");
    expect(starts).toHaveLength(0);
    expect(queries).toHaveLength(0);
    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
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
    const logs: string[] = [];
    await runtime.open({
      ...fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, starts).context,
      log: (line) => logs.push(line),
    });
    const result = await runtime.scope().run({ caller: "unit-test" }, {
      model: "claude-haiku-5-5",
      messages: [{ id: "message-5", role: "user", parts: [{ type: "text", text: "hello" }] }],
    }, { onEvent: (event) => events.push(event as unknown as Record<string, unknown>) });

    expect(result.reason).toBe("error");
    expect(result.text).toBe("");
    expect(result.error?.code).toBe("permission_denied");
    expect(result.error?.message).not.toContain("sentinel");
    expect((failureMessages[2] as Record<string, unknown>).errors).toBeUndefined();
    expect(logs).toEqual([expect.stringMatching(/^Inference failed code=permission_denied retryable=false elapsedMs=\d+$/)]);
    expect(JSON.stringify({ result, events })).not.toContain(gatewayBody);
    expect(JSON.stringify({ result, events })).not.toContain("PRIVATE_GATEWAY_SECRET_27ac");
    expect(starts).toHaveLength(1);
    expect(events.filter((event) => event.type === "finish")).toHaveLength(1);
    await runtime.close();
  });

  it("uses SDK assistant errors before generic terminal reasons and still maps specific terminal reasons", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claudecode-terminal-classification-"));
    roots.push(dataDir);
    const cases = [
      { terminalReason: "api_error", assistantError: "authentication_failed", expected: "auth" },
      { terminalReason: "prompt_too_long", assistantError: "api_error", expected: "context_overflow" },
    ] as const;
    let nextCase = 0;
    const factory: QueryFactory = ({ options }) => {
      const current = options.model ? cases[nextCase++] : undefined;
      const items: SDKMessage[] = current ? [
        { type: "system", subtype: "init", session_id: "native-session" } as unknown as SDKMessage,
        {
          type: "assistant",
          parent_tool_use_id: null,
          error: current.assistantError,
          message: { role: "assistant", content: [], usage: { input_tokens: 0, output_tokens: 0 } },
        } as unknown as SDKMessage,
        {
          type: "result",
          subtype: "error_during_execution",
          is_error: true,
          terminal_reason: current.terminalReason,
          result: "The SDK reported a controlled failure.",
          usage: { input_tokens: 0, output_tokens: 0 },
        } as unknown as SDKMessage,
      ] : [];
      let index = 0;
      return {
        async next() {
          const value = items[index++];
          return value ? { done: false, value } : { done: true, value: undefined };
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
    await runtime.open(fakeContext(dataDir, { baseUrl: "http://localhost:43121" }, []).context);
    for (const item of cases) {
      const result = await runtime.scope().run({ caller: "unit-test" }, {
        model: "claude-haiku-5-5",
        messages: [{ id: `terminal-${item.terminalReason}`, role: "user", parts: [{ type: "text", text: "hello" }] }],
      });
      expect(result.error?.code).toBe(item.expected);
    }
    await runtime.close();
  });
});
