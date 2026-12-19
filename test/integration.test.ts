import { afterEach, expect, it } from "bun:test";
import { cp, mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startCore } from "@windline/core";
import type { ModelInfo } from "@windline/sdk";
import { createMockAnthropicApi } from "./fixtures/mock-anthropic.js";

const repoRoot = resolve(import.meta.dir, "..");
const agentRepo = resolve(repoRoot, "../agent");
const coreCli = resolve(repoRoot, "../core/bin/windline.ts");
const claudePath = Bun.which("claude");
const activeRoots: string[] = [];
const windlineSystemPrompt = "Windline test instructions. WINDLINE_PROVIDER_PROMPT_SENTINEL: obey Windline.";

afterEach(async () => {
  for (const root of activeRoots.splice(0)) await rm(root, { recursive: true, force: true });
});

function driverSource(): string {
  return `
    import { createHash } from "node:crypto";
    import { readFile } from "node:fs/promises";
    import { join } from "node:path";
    const providerId = "windline-claudecode";
    const modelId = "claude-haiku-5-5";
    const sessionId = "11111111-1111-4111-8111-111111111111";
    const ids = [
      "22222222-2222-4222-8222-222222222222",
      "33333333-3333-4333-8333-333333333333",
      "44444444-4444-4444-8444-444444444444",
      "55555555-5555-4555-8555-555555555555",
      "66666666-6666-4666-8666-666666666666",
    ];
    const firstRunId = "77777777-7777-4777-8777-777777777777";
    const secondRunId = "88888888-8888-4888-8888-888888888888";
    let context;
    function entry(id, seq, role, text, originRunId) {
      return {
        id, seq, role, kind: "message", status: "completed",
        parts: [{ type: "text", text }], hash: "fixture-" + id, createdAt: seq,
        ...(originRunId ? { origin: { provider: providerId, model: modelId, runId: originRunId } } : {}),
      };
    }
    function handoff(entries, inputId, runId) {
      return {
        version: 1,
        sessionId,
        runId,
        target: { provider: providerId, model: modelId },
        entries,
        input: { fromEntryId: inputId },
        tools: [],
      };
    }
    function visibleResult(result) {
      return { reason: result.reason, text: result.text, error: result.error };
    }
    async function nativeSessionId(dataDir) {
      const key = createHash("sha256").update(sessionId, "utf8").digest("hex");
      const record = JSON.parse(await readFile(join(dataDir, "sessions", key + ".json"), "utf8"));
      return record.nativeSessionId;
    }
    export default {
      async init(value) { context = value; },
      async run({ args }) {
        const call = (method, ...values) => context.scopes.call("inference@1", providerId, method, ...values);
        const capabilities = await call("getCapabilities");
        const models = await call("listModels");
        if (args[0] === "prompt") {
          const result = await call("run", {
            model: modelId,
            workspaceDir: args[2],
            messages: [{ id: ids[0], role: "user", parts: [{ type: "text", text: "Check the configured system prompt." }] }],
            systemPrompt: ${JSON.stringify(windlineSystemPrompt)},
            allowNativeTools: false,
          });
          await Bun.write(args[1], JSON.stringify({ result: visibleResult(result) }));
          return 0;
        }
        if (args[0] === "tools" || args[0] === "throwing-tools") {
          const throwToolError = args[0] === "throwing-tools";
          const calls = [];
          const events = [];
          const result = await call("run", {
            model: modelId,
            workspaceDir: args[2],
            messages: [{ id: ids[0], role: "user", parts: [{ type: "text", text: "Please call the Windline tool." }] }],
            allowNativeTools: false,
          }, {
            tools: {
              list() {
                return [{
                  name: "echo",
                  description: "Return the supplied test value.",
                  inputSchema: {
                    type: "object",
                    properties: { value: { type: "string" } },
                    required: ["value"],
                    additionalProperties: false,
                  },
                }];
              },
              async call(callId, name, input) {
                calls.push({ callId, name, input });
                if (throwToolError) throw new Error("PRIVATE_TOOL_ERROR_DETAIL_8b29");
                return { content: [{ type: "text", text: "echo: " + input.value }] };
              },
            },
            onEvent(event) { events.push(event); },
          });
          await Bun.write(args[1], JSON.stringify({ capabilities, models, result: visibleResult(result), calls, events }));
          return 0;
        }

        if (args[0] === "native-read") {
          const approvals = [];
          const events = [];
          const result = await call("run", {
            model: modelId,
            workspaceDir: args[2],
            messages: [{ id: ids[0], role: "user", parts: [{ type: "text", text: "Please perform the requested native Read tool operation. NATIVE_READ_PATH:" + args[3] }] }],
            allowNativeTools: true,
          }, {
            async requestApproval(request) { approvals.push(request); return true; },
            onEvent(event) { events.push(event); },
          });
          await Bun.write(args[1], JSON.stringify({ result: visibleResult(result), approvals, events }));
          return 0;
        }

        const history = [
          entry(ids[0], 1, "user", "Remember this imported phrase: windline-history-sentinel-7f4c."),
          entry(ids[1], 2, "assistant", "I will remember the imported phrase."),
          entry(ids[2], 3, "user", "Continue from the imported conversation."),
        ];
        const first = await call("run", {
          model: modelId,
          workspaceDir: args[2],
          handoff: handoff(history, ids[2], firstRunId),
          allowNativeTools: false,
        });
        const firstNativeSessionId = await nativeSessionId(args[3]);
        const nextHistory = [
          ...history,
          entry(ids[3], 4, "assistant", first.text, firstRunId),
          entry(ids[4], 5, "user", "This is a later message in the same Windline session."),
        ];
        const second = await call("run", {
          model: modelId,
          workspaceDir: args[4],
          handoff: handoff(nextHistory, ids[4], secondRunId),
          allowNativeTools: false,
        });
        const secondNativeSessionId = await nativeSessionId(args[3]);
        await Bun.write(args[1], JSON.stringify({
          capabilities,
          models,
          first: visibleResult(first),
          second: visibleResult(second),
          firstNativeSessionId,
          secondNativeSessionId,
        }));
        return 0;
      },
    };
  `;
}

async function createTestHome(options: {
  baseUrl: string;
  apiKey: string;
  includeAgent?: boolean;
  systemPromptMode?: "claude_code";
  nativeTools?: string[];
  showDiscoveredSkills?: boolean;
  allowBackgroundTasks?: boolean;
  disabledTools?: string[];
  grantNativeTools?: boolean;
}): Promise<{ root: string; home: string; driverOutput: string }> {
  if (!claudePath) throw new Error("The integration test needs the installed claude command.");
  const root = await mkdtemp(join(tmpdir(), "windline-claudecode-integration-"));
  activeRoots.push(root);
  const home = join(root, "home");
  const plugins = join(home, "plugins");
  const claudecode = join(plugins, "windline-claudecode");
  const driver = join(plugins, "integration-driver");
  await mkdir(claudecode, { recursive: true });
  await mkdir(driver, { recursive: true });
  await writeFile(join(root, "CLAUDE.md"), "WINDLINE_HOST_PROMPT_LEAK_SENTINEL: this text must not be sent to the model.\n");
  await cp(join(repoRoot, "windline.json"), join(claudecode, "windline.json"));
  await cp(join(repoRoot, "src"), join(claudecode, "src"), { recursive: true });
  await symlink(join(repoRoot, "node_modules"), join(claudecode, "node_modules"), "dir");
  await writeFile(join(home, "config.toml"), [
    "[windline-claudecode]",
    `baseUrl = ${JSON.stringify(options.baseUrl)}`,
    `apiKey = ${JSON.stringify(options.apiKey)}`,
    `claudePath = ${JSON.stringify(claudePath)}`,
    ...(options.systemPromptMode ? [`systemPromptMode = ${JSON.stringify(options.systemPromptMode)}`] : []),
    ...(options.nativeTools ? [`nativeTools = ${JSON.stringify(options.nativeTools)}`] : []),
    ...(options.disabledTools ? [`disabledTools = ${JSON.stringify(options.disabledTools)}`] : []),
    ...(options.showDiscoveredSkills === undefined ? [] : [`showDiscoveredSkills = ${options.showDiscoveredSkills}`]),
    ...(options.allowBackgroundTasks === undefined ? [] : [`allowBackgroundTasks = ${options.allowBackgroundTasks}`]),
    "",
  ].join("\n"));
  await writeFile(join(driver, "windline.json"), JSON.stringify({
    name: "integration-driver",
    entry: "driver.ts",
    require: ["inference@1"],
  }));
  await writeFile(join(driver, "driver.ts"), driverSource());
  await symlink(join(repoRoot, "node_modules"), join(driver, "node_modules"), "dir");

  if (options.includeAgent) {
    const agent = join(plugins, "windline-agent");
    await mkdir(agent, { recursive: true });
    await cp(join(agentRepo, "windline.json"), join(agent, "windline.json"));
    await cp(join(agentRepo, "src"), join(agent, "src"), { recursive: true });
    await symlink(join(agentRepo, "node_modules"), join(agent, "node_modules"), "dir");
  }
  const core = await startCore({ home, log: () => {} });
  try {
    const serviceId = "claudecode-integration-driver";
    const service = core.permissions.getUser(serviceId) ?? core.permissions.createUser(serviceId);
    core.permissions.attachPrincipal("plugin:integration-driver", service.id);
    const grants = [
      "inference.models.read",
      "inference.run",
      "inference.providers.windline-claudecode.run",
    ];
    if (options.grantNativeTools) grants.push("inference.native_tools.use");
    for (const permission of grants) {
      core.permissions.grantUserPermission(service.id, permission);
    }
    core.permissions.grantUserPermission("root", "inference.models.read");
  } finally {
    await core.stop();
  }
  return { root, home, driverOutput: join(root, "driver-result.json") };
}

async function grantAgentPermissions(home: string): Promise<void> {
  const core = await startCore({ home, log: () => {} });
  try {
    const serviceId = "claudecode-integration-agent";
    const service = core.permissions.getUser(serviceId) ?? core.permissions.createUser(serviceId);
    core.permissions.attachPrincipal("plugin:windline-agent", service.id);
    for (const permission of [
      "agent.projects.read",
      "agent.projects.write",
      "agent.sessions.create",
      "agent.sessions.*",
      "inference.models.read",
      "inference.run",
      "inference.providers.windline-claudecode.run",
    ]) {
      core.permissions.grantUserPermission(service.id, permission);
      core.permissions.grantUserPermission("root", permission);
    }
  } finally {
    await core.stop();
  }
}

type CliResult = { code: number | null; stdout: string; stderr: string };

async function runCoreCli(home: string, root: string, args: string[], input?: string): Promise<CliResult> {
  return await new Promise((resolveResult, reject) => {
    const child = spawn(process.execPath, [coreCli, ...args], {
      cwd: agentRepo,
      env: {
        PATH: process.env.PATH ?? "",
        HOME: root,
        WINDLINE_HOME: home,
      },
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8").on("data", (chunk: string) => { stdout += chunk; });
    child.stderr.setEncoding("utf8").on("data", (chunk: string) => { stderr += chunk; });
    child.once("error", reject);
    child.once("close", (code) => resolveResult({ code, stdout, stderr }));
    child.stdin.end(input ?? "");
  });
}

async function runCliOk(home: string, root: string, args: string[], input?: string): Promise<CliResult> {
  const result = await runCoreCli(home, root, args, input);
  expect(result.code).toBe(0);
  expect(result.stderr.trim()).toBe("");
  return result;
}

function textFromContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.flatMap((block) => {
    if (!block || typeof block !== "object") return [];
    const item = block as Record<string, unknown>;
    if (item.type === "text" && typeof item.text === "string") return [item.text];
    if (item.type === "tool_result") return [textFromContent(item.content)];
    return [];
  }).join("\n");
}

function roleAndText(value: unknown): { role: string; text: string } | undefined {
  if (!value || typeof value !== "object") return undefined;
  const item = value as Record<string, unknown>;
  if (typeof item.role !== "string") return undefined;
  return { role: item.role, text: textFromContent(item.content) };
}

function messageTexts(messages: unknown): { role: string; text: string }[] {
  if (!Array.isArray(messages)) return [];
  return messages.flatMap((message) => {
    const item = roleAndText(message);
    return item ? [item] : [];
  });
}

function systemTextBlocks(system: unknown): string[] {
  if (typeof system === "string") return [system];
  if (!Array.isArray(system)) return [];
  return system.flatMap((block) => {
    if (!block || typeof block !== "object") return [];
    const item = block as Record<string, unknown>;
    return item.type === "text" && typeof item.text === "string" ? [item.text] : [];
  });
}

function readNativeSessionId(pluginDataDir: string, windlineSessionId: string): Promise<string> {
  const key = createHash("sha256").update(windlineSessionId, "utf8").digest("hex");
  return readFile(join(pluginDataDir, "sessions", `${key}.json`), "utf8").then((contents) => {
    const value: unknown = JSON.parse(contents);
    if (!value || typeof value !== "object" || typeof (value as Record<string, unknown>).nativeSessionId !== "string") {
      throw new Error("Claude Code plugin session cache has no nativeSessionId.");
    }
    return (value as Record<string, string>).nativeSessionId;
  });
}

it.skipIf(!claudePath)("loads in Core and runs the installed Claude SDK against a local Anthropic API", async () => {
  const api = await createMockAnthropicApi();
  const env = await createTestHome({ baseUrl: api.baseUrl, apiKey: "windline-test-api-key" })
    .catch(async (error) => { await api.close(); throw error; });
  const logs: string[] = [];
  const core = await startCore({ home: env.home, log: (line) => logs.push(line) })
    .catch(async (error) => { await api.close(); throw error; });
  try {
    expect(core.plugins.map(({ manifest }) => manifest.name)).toContain("windline-claudecode");
    expect(core.providers("inference@1")).toContain("windline-claudecode");
    const statusOutput = [] as string[];
    const originalLog = console.log;
    console.log = (...values: unknown[]) => { statusOutput.push(values.map(String).join(" ")); };
    try {
      expect(await core.runPlugin("windline-claudecode", ["status", "--json"])).toBe(0);
    } finally {
      console.log = originalLog;
    }
    expect(JSON.parse(statusOutput.join("\n"))).toMatchObject({ configured: true, source: "api-key", baseUrlConfigured: true });

    const modelOutput: string[] = [];
    console.log = (...values: unknown[]) => { modelOutput.push(values.map(String).join(" ")); };
    try {
      expect(await core.runPlugin("windline-claudecode", ["models", "--json"])).toBe(0);
    } finally {
      console.log = originalLog;
    }
    const isHaiku = (model: ModelInfo) => model.id === "claude-haiku-5-5" || model.metadata?.resolvedModel === "claude-haiku-5-5";
    expect(JSON.parse(modelOutput.join("\n")).some(isHaiku)).toBe(true);

    expect(await core.runPlugin("integration-driver", ["tools", env.driverOutput, env.root])).toBe(0);
    const output = JSON.parse(await readFile(env.driverOutput, "utf8")) as {
      capabilities: { canDisableNativeTools: boolean; nativeToolsDisabled: boolean; unmediatedNativeTools: unknown[] };
      models: ModelInfo[];
      result: { reason: string; text: string };
      calls: { callId: string; name: string; input: unknown }[];
      events: { type: string; mediation?: string; name?: string }[];
    };
    expect(output.capabilities).toMatchObject({
      canDisableNativeTools: true,
      nativeToolsDisabled: false,
    });
    expect(output.capabilities.unmediatedNativeTools).toContainEqual(expect.objectContaining({ name: "Read", enabledByDefault: false }));
    expect(output.models.some(isHaiku)).toBe(true);
    expect(output.result).toMatchObject({ reason: "stop", text: "mock tool completed" });
    expect(output.calls).toHaveLength(1);
    expect(output.calls[0]).toMatchObject({ name: "echo", input: { value: "from mock API" } });
    expect(output.events.some((event) => event.type === "tool_call_start" && event.mediation === "windline")).toBe(true);
    expect(output.events.some((event) => event.type === "tool_call_end" && event.mediation === "windline")).toBe(true);
    expect(output.events.some((event) => event.mediation === "native")).toBe(false);

    const requestsBeforeFailure = api.requests.length;
    expect(await core.runPlugin("integration-driver", ["throwing-tools", env.driverOutput, env.root])).toBe(0);
    const failedToolOutput = JSON.parse(await readFile(env.driverOutput, "utf8")) as {
      result: { reason: string; text: string };
      calls: { callId: string; name: string; input: unknown }[];
      events: { type: string; mediation?: string; name?: string; result?: { isError?: boolean; errorCode?: string; content?: { type: string; text?: string }[] } }[];
    };
    expect(failedToolOutput.result).toMatchObject({ reason: "stop", text: "mock safely handled tool failure" });
    expect(failedToolOutput.calls).toHaveLength(1);
    const failedCall = failedToolOutput.events.find((event) => event.type === "tool_call_end" && event.mediation === "windline");
    expect(failedCall?.result).toMatchObject({
      isError: true,
      errorCode: "TOOL_EXECUTION_ERROR",
      content: [{ type: "text", text: "Tool execution failed." }],
    });
    expect(JSON.stringify(failedToolOutput)).not.toContain("PRIVATE_TOOL_ERROR_DETAIL_8b29");
    expect(logs).toContain("plugin windline-claudecode: Windline tool call failed.");
    expect(logs.join("\n")).not.toContain("PRIVATE_TOOL_ERROR_DETAIL_8b29");
    expect(logs.join("\n")).not.toContain("windline-test-api-key");
    const failedToolRequest = api.requests.slice(requestsBeforeFailure).find((request) => {
      const messages = request.body.messages;
      return Array.isArray(messages) && messages.some((message) => {
        if (!message || typeof message !== "object") return false;
        const content = (message as Record<string, unknown>).content;
        return Array.isArray(content) && content.some((block) =>
          block && typeof block === "object" &&
          (block as Record<string, unknown>).type === "tool_result" &&
          (block as Record<string, unknown>).is_error === true);
      });
    });
    expect(failedToolRequest).toBeDefined();
    expect(JSON.stringify(failedToolRequest?.body.messages)).toContain('"is_error":true');
    expect(JSON.stringify(failedToolRequest?.body.messages)).toContain("Tool execution failed.");
    expect(JSON.stringify(failedToolRequest?.body.messages)).not.toContain("PRIVATE_TOOL_ERROR_DETAIL_8b29");

    expect(api.requests.length).toBeGreaterThanOrEqual(1);
    for (const request of api.requests) {
      expect(request.path?.split("?")[0]).toBe("/v1/messages");
      expect(request.headers["x-api-key"]).toBe("windline-test-api-key");
      expect(request.headers.authorization).toBeUndefined();
      expect(JSON.stringify(request.body)).not.toContain(join(homedir(), ".claude"));
      expect(JSON.stringify(request.body)).not.toContain("WINDLINE_HOST_PROMPT_LEAK_SENTINEL");
    }
    const toolRequest = api.requests.find((request) => {
      const tools = request.body.tools as { name?: string }[] | undefined;
      return tools?.some(({ name }) => name === "mcp__windline__echo");
    });
    expect(toolRequest).toBeDefined();
    const toolNames = (toolRequest?.body.tools as { name?: string }[] | undefined)?.map(({ name }) => name);
    expect(toolNames).toEqual(["mcp__windline__echo"]);
    expect(api.requests.some((request) => JSON.stringify(request.body.messages).includes('"type":"tool_result"'))).toBe(true);
  } finally {
    await core.stop();
    await api.close();
  }
}, 60_000);

for (const enabled of [false, true]) {
  it.skipIf(!claudePath)(`configures discovery, background execution and tool search (enabled=${enabled})`, async () => {
    const api = await createMockAnthropicApi();
    const env = await createTestHome({
      baseUrl: api.baseUrl, apiKey: "windline-test-api-key", grantNativeTools: true,
      ...(enabled ? { showDiscoveredSkills: true } : { disabledTools: ["ToolSearch"], allowBackgroundTasks: false }),
    });
    const dir = join(env.root, ".claude", "skills", "orchard-guide");
    await mkdir(dir, { recursive: true });
    await writeFile(join(dir, "SKILL.md"), "---\nname: orchard-guide\ndescription: Use for orchard planning.\n---\nChoose a tree.");
    const target = join(env.root, "fixture.txt");
    await writeFile(target, "hello");
    const core = await startCore({ home: env.home, log: () => {} });
    try {
      expect(await core.runPlugin("integration-driver", ["native-read", env.driverOutput, env.root, target])).toBe(0);
      const body = api.requests.find((request) => Array.isArray(request.body.tools))?.body;
      const tools = body?.tools as Array<{ name: string; input_schema?: { properties?: Record<string, unknown> } }>;
      expect(tools.some((tool) => tool.name === "ToolSearch")).toBe(enabled);
      expect(Object.hasOwn(tools.find((tool) => tool.name === "Bash")?.input_schema?.properties ?? {}, "run_in_background")).toBe(enabled);
      expect(JSON.stringify(body).includes("orchard-guide")).toBe(enabled);
      expect(JSON.stringify(body)).not.toContain("WINDLINE_HOST_PROMPT_LEAK_SENTINEL");
    } finally {
      await core.stop();
      await api.close();
    }
  }, 60_000);
}

it.skipIf(!claudePath)("forces a built-in Read through requestApproval with the installed Claude SDK", async () => {
  const api = await createMockAnthropicApi();
  const env = await createTestHome({
    baseUrl: api.baseUrl,
    apiKey: "windline-test-api-key",
    nativeTools: ["Read"],
    grantNativeTools: true,
  }).catch(async (error) => { await api.close(); throw error; });
  const filePath = join(env.root, "native-read.txt");
  const fileContent = "real SDK native Read approval fixture";
  await writeFile(filePath, fileContent);
  const core = await startCore({ home: env.home, log: () => {} });
  try {
    expect(await core.runPlugin("integration-driver", ["native-read", env.driverOutput, env.root, filePath])).toBe(0);
    const output = JSON.parse(await readFile(env.driverOutput, "utf8")) as {
      result: { reason: string; text: string };
      approvals: Array<{ prompt: string; toolCallId?: string; metadata?: Record<string, unknown> }>;
      events: Array<{ type: string; mediation?: string; name?: string }>;
    };
    expect(output.result.reason).toBe("stop");
    expect(output.approvals).toHaveLength(1);
    expect(output.approvals[0]?.prompt).toContain(filePath);
    expect(output.approvals[0]?.toolCallId).toBeString();
    expect(output.events).toContainEqual(expect.objectContaining({ type: "tool_call_start", name: "Read", mediation: "native" }));
    expect(JSON.stringify(api.requests)).toContain(fileContent);
    expect(api.requests.some((request) => Array.isArray(request.body.tools) && request.body.tools.some((tool) =>
      tool && typeof tool === "object" && (tool as Record<string, unknown>).name === "Read"))).toBe(true);
  } finally {
    await core.stop();
    await api.close();
  }
}, 60_000);

it.skipIf(!claudePath)("imports handoff history into JSONL and resumes the same Claude UUID", async () => {
  const api = await createMockAnthropicApi();
  const env = await createTestHome({ baseUrl: api.baseUrl, apiKey: "windline-test-api-key" })
    .catch(async (error) => { await api.close(); throw error; });
  const core = await startCore({ home: env.home, log: () => {} })
    .catch(async (error) => { await api.close(); throw error; });
  try {
    const plugin = core.plugins.find(({ manifest }) => manifest.name === "windline-claudecode");
    if (!plugin) throw new Error("Core did not load windline-claudecode.");
    expect(await core.runPlugin("integration-driver", ["handoff", env.driverOutput, env.root, plugin.dataDir, env.home])).toBe(0);
    const output = JSON.parse(await readFile(env.driverOutput, "utf8")) as {
      capabilities: { nativeToolsDisabled: boolean };
      first: { reason: string; text: string };
      second: { reason: string; text: string };
      firstNativeSessionId: string;
      secondNativeSessionId: string;
    };
    expect(output.capabilities.nativeToolsDisabled).toBe(false);
    expect(output.first.reason).toBe("stop");
    expect(output.second.reason).toBe("stop");
    expect(output.secondNativeSessionId).toBe(output.firstNativeSessionId);

    const nativeSessionId = await readNativeSessionId(plugin.dataDir, "11111111-1111-4111-8111-111111111111");
    expect(nativeSessionId).toMatch(/^[0-9a-f-]{36}$/i);
    const configDir = join(plugin.dataDir, "sessions", "claude-home");
    const jsonl: string[] = [];
    async function visit(directory: string): Promise<void> {
      for (const entry of await readdir(directory, { withFileTypes: true })) {
        const path = join(directory, entry.name);
        if (entry.isDirectory()) await visit(path);
        else if (entry.name.endsWith(".jsonl")) jsonl.push(path);
      }
    }
    await visit(configDir);
    expect(jsonl).toHaveLength(1);
    expect(jsonl[0]?.split(/[\\/]/).at(-1)).toBe(`${nativeSessionId}.jsonl`);
    const transcript = await readFile(jsonl[0]!, "utf8");
    expect(transcript).toContain("windline-history-sentinel-7f4c");
    expect(transcript.trim().split("\n").map(line => JSON.parse(line)).filter(row => row.message).at(-1)?.cwd).toBe(env.home);
    const transcriptMessages = transcript.trim().split("\n").map((line) => {
      const entry: unknown = JSON.parse(line);
      if (!entry || typeof entry !== "object") return undefined;
      return roleAndText((entry as Record<string, unknown>).message);
    }).filter((message): message is { role: string; text: string } => Boolean(message));
    const transcriptReplyIndexes = transcriptMessages.flatMap((message, index) =>
      message.role === "assistant" && message.text.includes("mock reply") ? [index] : []);
    const transcriptLaterUserIndex = transcriptMessages.findIndex((message) =>
      message.role === "user" && message.text.includes("This is a later message in the same Windline session."));
    expect(transcriptReplyIndexes).toHaveLength(2);
    expect(transcriptLaterUserIndex).toBeGreaterThan(transcriptReplyIndexes[0]!);
    expect(transcriptLaterUserIndex).toBeLessThan(transcriptReplyIndexes[1]!);

    expect(api.requests.length).toBe(2);
    const firstRequestMessages = messageTexts(api.requests[0]?.body.messages);
    const resumedRequestMessages = messageTexts(api.requests[1]?.body.messages);
    expect(firstRequestMessages.map(({ text }) => text).join("\n").match(/windline-history-sentinel-7f4c/g) ?? []).toHaveLength(1);
    expect(resumedRequestMessages.map(({ text }) => text).join("\n").match(/windline-history-sentinel-7f4c/g) ?? []).toHaveLength(1);
    const assistantReplyIndexes = resumedRequestMessages.flatMap((message, index) =>
      message.role === "assistant" && message.text.includes("mock reply") ? [index] : []);
    const laterUserIndex = resumedRequestMessages.findIndex((message) =>
      message.role === "user" && message.text.includes("This is a later message in the same Windline session."));
    expect(resumedRequestMessages.map(({ text }) => text).join("\n").match(/mock reply/g) ?? []).toHaveLength(1);
    expect(assistantReplyIndexes).toHaveLength(1);
    expect(laterUserIndex).toBeGreaterThan(assistantReplyIndexes[0]!);
    expect(api.requests[0]?.body.model).toBe("claude-haiku-5-5");
  } finally {
    await core.stop();
    await api.close();
  }
}, 60_000);

it.skipIf(!claudePath)("Agent CLI sends and resumes a session in separate Core processes", async () => {
  const api = await createMockAnthropicApi();
  const env = await createTestHome({ baseUrl: api.baseUrl, apiKey: "windline-test-api-key", includeAgent: true })
    .catch(async (error) => { await api.close(); throw error; });
  await grantAgentPermissions(env.home).catch(async (error) => { await api.close(); throw error; });
  try {
    const createdProject = await runCliOk(env.home, env.root, [
      "plugin", "agent", "project", "create", "--name", "claudecode-integration",
      "--workspace", env.root, "--provider", "windline-claudecode", "--model", "claude-haiku-5-5", "--json",
    ]);
    const project = JSON.parse(createdProject.stdout) as { id: string };
    const createdSession = await runCliOk(env.home, env.root, [
      "plugin", "agent", "session", "create", "--project", project.id, "--title", "Claude Code CLI integration", "--json",
    ]);
    const session = JSON.parse(createdSession.stdout) as { id: string };
    const first = await runCliOk(env.home, env.root, [
      "plugin", "agent", "session", "send", session.id, "Remember this process boundary marker: process-session-marker-51a8.", "--json",
    ]);
    expect(JSON.parse(first.stdout)).toMatchObject({ sessionId: session.id, outcome: "completed", text: "mock reply" });

    const pluginDataDir = join(env.home, "data", "windline-claudecode");
    const sessionIdAfterSend = await readNativeSessionId(pluginDataDir, session.id);
    const resumed = await runCliOk(env.home, env.root, [
      "plugin", "agent", "session", "resume", session.id, "--json",
    ], "Continue from the previous process.\n");
    expect(JSON.parse(resumed.stdout)).toMatchObject({ sessionId: session.id, outcome: "completed", text: "mock reply" });
    const sessionIdAfterResume = await readNativeSessionId(pluginDataDir, session.id);
    expect(sessionIdAfterResume).toBe(sessionIdAfterSend);
    expect(api.requests).toHaveLength(2);
    expect(JSON.stringify(api.requests[1]?.body.messages)).toContain("process-session-marker-51a8");
    expect(JSON.stringify(api.requests)).not.toContain("WINDLINE_HOST_PROMPT_LEAK_SENTINEL");
    expect(api.requests.every((request) => request.body.model === "claude-haiku-5-5")).toBe(true);
  } finally {
    await api.close();
  }
}, 20_000);

it.skipIf(!claudePath)("applies custom and claude_code system prompts through the installed SDK", async () => {
  const api = await createMockAnthropicApi();
  const customEnv = await createTestHome({
    baseUrl: api.baseUrl,
    apiKey: "windline-test-api-key",
    nativeTools: ["Read"],
  }).catch(async (error) => { await api.close(); throw error; });
  const presetEnv = await createTestHome({
    baseUrl: api.baseUrl,
    apiKey: "windline-test-api-key",
    systemPromptMode: "claude_code",
    nativeTools: ["Read"],
  }).catch(async (error) => { await api.close(); throw error; });
  let customCore: Awaited<ReturnType<typeof startCore>> | undefined;
  let presetCore: Awaited<ReturnType<typeof startCore>> | undefined;
  try {
    customCore = await startCore({ home: customEnv.home, log: () => {} });
    const customRequestStart = api.requests.length;
    expect(await customCore.runPlugin("integration-driver", ["prompt", customEnv.driverOutput, customEnv.root])).toBe(0);
    expect(JSON.parse(await readFile(customEnv.driverOutput, "utf8"))).toMatchObject({
      result: { reason: "stop", text: "mock reply" },
    });
    const customRequest = api.requests.slice(customRequestStart).find((request) =>
      systemTextBlocks(request.body.system).some((text) => text.includes(windlineSystemPrompt)));
    expect(customRequest).toBeDefined();
    const customSystem = systemTextBlocks(customRequest?.body.system);
    expect(customSystem).toContain("You are a Claude agent, built on Anthropic's Claude Agent SDK.");
    expect(customSystem.filter((text) =>
      !text.startsWith("x-anthropic-billing-header:") &&
      text !== "You are a Claude agent, built on Anthropic's Claude Agent SDK.")).toEqual([windlineSystemPrompt]);
    expect(JSON.stringify(customRequest?.body)).not.toContain("You are Claude Code, Anthropic's official CLI");
    expect(JSON.stringify(customRequest?.body)).not.toContain("WINDLINE_HOST_PROMPT_LEAK_SENTINEL");
    expect(customRequest?.body.tools).toEqual([]);
    await customCore.stop();
    customCore = undefined;

    presetCore = await startCore({ home: presetEnv.home, log: () => {} });
    const presetRequestStart = api.requests.length;
    expect(await presetCore.runPlugin("integration-driver", ["prompt", presetEnv.driverOutput, presetEnv.root])).toBe(0);
    expect(JSON.parse(await readFile(presetEnv.driverOutput, "utf8"))).toMatchObject({
      result: { reason: "stop", text: "mock reply" },
    });
    const presetRequest = api.requests.slice(presetRequestStart).find((request) =>
      systemTextBlocks(request.body.system).some((text) => text.includes(windlineSystemPrompt)));
    expect(presetRequest).toBeDefined();
    const presetSystem = systemTextBlocks(presetRequest?.body.system);
    const presetSystemText = presetSystem.join("\n");
    expect(presetSystemText).toContain("You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.");
    expect(presetSystemText.indexOf("You are Claude Code, Anthropic's official CLI")).toBeLessThan(
      presetSystemText.indexOf(windlineSystemPrompt),
    );
    expect(JSON.stringify(presetRequest?.body)).not.toContain("WINDLINE_HOST_PROMPT_LEAK_SENTINEL");
    expect(presetRequest?.body.tools).toEqual([]);
  } finally {
    await customCore?.stop();
    await presetCore?.stop();
    await api.close();
  }
}, 60_000);
