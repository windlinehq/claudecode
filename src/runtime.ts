import { NativeLogin } from "./native-login.js";
import { randomUUID } from "node:crypto";
import { chmod, lstat, mkdir, mkdtemp, open, readFile, rm, stat, symlink } from "node:fs/promises";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import {
  BUILTIN_TOOL_NAMES,
  query as sdkQuery,
  type Options,
  type Query,
  type SDKAssistantMessage,
  type SDKMessage,
  type SDKPartialAssistantMessage,
  type SDKResultMessage,
  type SDKSystemMessage,
  type SDKUserMessage,
} from "@anthropic-ai/claude-agent-sdk";
import type {
  CallInfo,
  InferenceError,
  InferenceRunEndSummary,
  InferenceRunOptions,
  InferenceRunRequest,
  InferenceRunResult,
  InferenceScopeProvider,
  InferenceStreamEvent,
  InferenceToolSpec,
  ModelInfo,
  ProviderCapabilities,
  ReasoningEffort,
  ToolResult,
  TokenUsage,
} from "@windline/sdk";
import type { PluginContext } from "@windline/sdk";
import { INFERENCE_ERROR_CODES, inferencePermissions } from "@windline/sdk";
import type { MessageParam } from "@anthropic-ai/sdk/resources";
import { validateClaudeCodeConfig } from "./config.js";
import { DEFAULT_SESSION_CACHE_TTL_DAYS, prepareTurnInternal } from "./session.js";
import { canonicalDataDir } from "./session-cache.js";
import { type AuthResolution, type ClaudeCodeConfig, minimalEnvironment, resolveAuth } from "./auth.js";
import { ClaudeCodeError, errorForSdkFailure, isResumeFailure, toInferenceError } from "./errors.js";
import { fetchModels, type QueryFactory } from "./models.js";
import { makeToolServer, windlineToolNames } from "./tools.js";
import {
  isObject,
  normalizeOutputSchema,
  readToolSpecs,
  validateEditableFields,
  validateRequestWithArtifacts,
  type ValidatedRequestArtifacts,
} from "./validation.js";

const PROVIDER = "windline-claudecode";
const EFFORTS: ReasoningEffort[] = ["low", "medium", "high", "xhigh", "max"];
const PROGRESS_EVENTS = new Set(["text_delta", "reasoning_delta", "tool_call_start", "tool_call_end"]);
const FAILED_TERMINAL_REASONS = new Set([
  "prompt_too_long", "image_error", "blocking_limit", "five_hour_line_reached", "rapid_refill_breaker",
  "model_error", "api_error", "malformed_tool_use_exhausted", "max_turns", "budget_exhausted",
  "structured_output_retry_exhausted", "turn_setup_failed", "tool_deferred_unavailable",
]);

type PreparedTurn = Awaited<ReturnType<typeof prepareTurnInternal>>;

type QueryAttempt = {
  content: string | MessageParam["content"];
  resume?: string;
  sessionId?: string;
};

type AttemptResult = {
  result: InferenceRunResult;
  nativeSessionId?: string;
  contextWindow?: number;
};

function hasExplicitAuth(config: ClaudeCodeConfig): boolean {
  return Boolean(config.apiKey || config.apiKeyEnv || config.apiKeySecret || config.authTokenEnv || config.oauthTokenEnv);
}

function safeCallback(callback: InferenceRunOptions["onEvent"], event: InferenceStreamEvent): void {
  try { callback?.(event); } catch { /* Consumer callbacks must not break stream settlement. */ }
}

function approvalPrompt(toolName: string, input: Record<string, unknown>, title: string | undefined): string {
  const command = typeof input.command === "string" ? input.command : undefined;
  const safe = (value: string): string => value
    .replace(/\bBearer\s+[^\s'\"]+/gi, "Bearer [redacted]")
    .replace(/((?:token|password|secret|api[-_ ]?key|authorization)\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;]+)/gi, "$1[redacted]");
  const bounded = (value: string, max: number): string => {
    if (value.length <= max) return value;
    const marker = ` … [${value.length - max} chars omitted] … `;
    const side = Math.floor((max - marker.length) / 2);
    return `${value.slice(0, side)}${marker}${value.slice(-side)}`;
  };
  const safeInput = Object.entries(input)
    .filter(([key, value]) => !/(?:secret|token|password|authorization|api.?key|content|text|prompt|old.?string|new.?string)/i.test(key) &&
      (typeof value === "string" || typeof value === "number" || typeof value === "boolean"))
    .map(([key, value]) => `${key}=${bounded(safe(String(value)), 400)}`)
    .join("; ");
  const operation = command ? `Command: ${command}` : `Action: ${toolName}${safeInput ? ` (${safeInput})` : ""}`;
  const base = safe(title || `Allow Claude to use ${toolName}?`);
  const details = safe(operation);
  return [bounded(base, 500), bounded(details, 1_200)].join("\n");
}

function effortFor(model: ModelInfo | undefined, requested: ReasoningEffort | undefined): ReasoningEffort | undefined {
  if (!requested) return undefined;
  if (model?.efforts?.length) {
    const supported = model.efforts.filter((effort) => EFFORTS.includes(effort)).sort((a, b) => EFFORTS.indexOf(a) - EFFORTS.indexOf(b));
    const index = EFFORTS.indexOf(requested);
    return supported.find((effort) => EFFORTS.indexOf(effort) >= index) ?? supported.at(-1);
  }
  if (model?.metadata?.supportsEffort === false) return undefined;
  return requested;
}

function requestMessage(content: string | MessageParam["content"]): AsyncIterable<SDKUserMessage> {
  return (async function* () {
    yield {
      type: "user",
      message: { role: "user", content },
      parent_tool_use_id: null,
      client_composed: true,
    } satisfies SDKUserMessage;
  })();
}

function usageNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;
}

function isContextWindow(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) > 0;
}

function sdkContextWindow(result: SDKResultMessage, requestedModel: string, model: ModelInfo | undefined): number | undefined {
  if (!isObject(result.modelUsage)) return undefined;
  const identifiers = [...new Set([
    requestedModel,
    model?.id,
    typeof model?.metadata?.resolvedModel === "string" ? model.metadata.resolvedModel : undefined,
  ].filter((value): value is string => typeof value === "string" && value.length > 0).map((value) => value.trim().toLowerCase()))];
  const rows = Object.entries(result.modelUsage as Record<string, unknown>);
  // Resolve one exact or canonical row; other rows can belong to SDK subagents.
  for (const identifier of identifiers) {
    const direct = rows.filter(([key]) => key.trim().toLowerCase() === identifier);
    if (direct.length === 1) {
      const value = isObject(direct[0]![1]) ? direct[0]![1].contextWindow : undefined;
      if (isContextWindow(value)) return value;
    }
    if (direct.length > 1) return undefined;
    const aliases = rows.filter(([, usage]) => isObject(usage) &&
      typeof usage.canonicalModel === "string" && usage.canonicalModel.trim().toLowerCase() === identifier);
    if (aliases.length === 1) {
      const value = isObject(aliases[0]![1]) ? aliases[0]![1].contextWindow : undefined;
      if (isContextWindow(value)) return value;
    }
    if (aliases.length > 1) return undefined;
  }
  return undefined;
}

function usageFromRaw(raw: unknown, lastContextTokens?: number): TokenUsage | undefined {
  if (!isObject(raw)) return undefined;
  const inputTokens = usageNumber(raw.input_tokens);
  const outputTokens = usageNumber(raw.output_tokens);
  if (inputTokens === undefined || outputTokens === undefined) return undefined;
  const cacheReadTokens = usageNumber(raw.cache_read_input_tokens);
  const cacheWriteTokens = usageNumber(raw.cache_creation_input_tokens);
  const details = isObject(raw.output_tokens_details) ? raw.output_tokens_details : undefined;
  const reasoningTokens = details ? usageNumber(details.thinking_tokens) : undefined;
  const contextTokens = lastContextTokens ?? inputTokens + (cacheReadTokens ?? 0) + (cacheWriteTokens ?? 0);
  return {
    inputTokens,
    outputTokens,
    ...(reasoningTokens === undefined ? {} : { reasoningTokens }),
    ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }),
    ...(cacheWriteTokens === undefined ? {} : { cacheWriteTokens }),
    ...(contextTokens >= 0 ? { contextTokens } : {}),
  };
}

function sdkUsage(result: SDKResultMessage, lastContextTokens?: number): TokenUsage | undefined {
  return usageFromRaw(result.usage, lastContextTokens);
}

function contextTokensFromAssistant(message: SDKAssistantMessage): number | undefined {
  if (message.parent_tool_use_id !== null || !isObject(message.message.usage)) return undefined;
  const usage = message.message.usage;
  const input = usageNumber(usage.input_tokens);
  if (input === undefined) return undefined;
  return input + (usageNumber(usage.cache_read_input_tokens) ?? 0) + (usageNumber(usage.cache_creation_input_tokens) ?? 0);
}

function runEndSummary(result: InferenceRunResult): InferenceRunEndSummary {
  return {
    reason: result.reason,
    ...(result.effortUsed ? { effortUsed: result.effortUsed } : {}),
    ...(result.usage ? { usage: result.usage } : {}),
    ...(result.compactions?.length ? { compactionCount: result.compactions.length } : {}),
    ...(result.error ? { error: { code: result.error.code, retryable: result.error.retryable, ...(result.error.retryAfterMs !== undefined ? { retryAfterMs: result.error.retryAfterMs } : {}) } } : {}),
  };
}

function findStructuredOutputError(result: SDKResultMessage, assistantError?: SDKAssistantMessage): unknown {
  const raw = result as unknown as Record<string, unknown>;
  const details: string[] = [];
  if (typeof raw.startup_failure_reason === "string") details.push(raw.startup_failure_reason);
  if (Array.isArray(raw.errors)) details.push(...raw.errors.filter((item): item is string => typeof item === "string"));
  if (typeof raw.result === "string") details.push(raw.result);
  if (assistantError && Array.isArray(assistantError.message.content)) {
    for (const block of assistantError.message.content) {
      const item = block as unknown as Record<string, unknown>;
      if (item.type === "text" && typeof item.text === "string") details.push(item.text);
    }
  }
  return details.length ? details.join(" ") : raw.subtype;
}

export class ClaudeCodeRuntime {
  login!: NativeLogin;
  private context?: PluginContext;
  private config: ClaudeCodeConfig = {};
  private stopConfigChange?: () => void;
  private closed = false;
  private modelCache?: { loadedAt: number; authKey: string; models: ModelInfo[] };
  private readonly inFlightModels = new Map<string, { promise: Promise<ModelInfo[]>; controller: AbortController; waiters: number }>();
  private configGeneration = 0;
  private cachedScope?: InferenceScopeProvider;
  private canonicalRoot?: string;
  private readonly activeQueries = new Set<Query>();
  private readonly activeControllers = new Set<AbortController>();
  private readonly queryDrainWaiters = new Set<() => void>();
  private readonly makeQuery: QueryFactory;
  private scratchDir?: string;
  private scratchOwner?: string;

  constructor(queryFactory: QueryFactory = sdkQuery) {
    this.makeQuery = queryFactory;
  }

  async open(context: PluginContext): Promise<void> {
    this.context = context;
    this.config = context.config.get() as ClaudeCodeConfig;
    this.validateConfig(this.config);
    this.login = new NativeLogin(context, ["sessions", "claude-home", ".credentials.json"], hasExplicitAuth(this.config));
    await this.ensureRuntimeDirectories(context.dataDir);
    this.canonicalRoot = canonicalDataDir(context.dataDir);
    this.stopConfigChange = context.config.onChange((next) => {
      this.config = next as ClaudeCodeConfig;
      this.validateConfig(this.config);
      this.configGeneration += 1;
      this.modelCache = undefined;
    });
  }

  runtimeOptions(config = this.config) {
    const availableTools = this.configuredNativeTools(config);
    const disabledNativeTools = new Set(config.disabledNativeTools ?? []);
    return {
      handoffTokenCap: config.handoffTokenCap ?? 16_000,
      sessionCacheTtlDays: config.sessionCacheTtlDays ?? DEFAULT_SESSION_CACHE_TTL_DAYS,
      enabled: config.enabled ?? true,
      availableTools,
      nativeTools: availableTools.filter((name) => !disabledNativeTools.has(name)),
      disableClaudeCodeTools: config.disableClaudeCodeTools ?? false,
      systemPromptMode: config.systemPromptMode ?? "custom",
      allowBackgroundTasks: config.allowBackgroundTasks ?? true,
      showDiscoveredSkills: config.showDiscoveredSkills ?? false,
    };
  }

  configOptionNames(): string[] {
    return this.configuredNativeTools();
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.stopConfigChange?.();
    this.stopConfigChange = undefined;
    this.modelCache = undefined;
    for (const entry of this.inFlightModels.values()) entry.controller.abort();
    this.inFlightModels.clear();
    for (const controller of this.activeControllers) controller.abort();
    for (const query of this.activeQueries) {
      try { query.close(); } catch { /* Shutdown continues after an SDK close error. */ }
    }
    if (this.activeQueries.size > 0) {
      let timeout: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([
        new Promise<void>((resolve) => this.queryDrainWaiters.add(resolve)),
        new Promise<void>((resolve) => { timeout = setTimeout(resolve, 1_000); }),
      ]);
      if (timeout) clearTimeout(timeout);
    }
    if (this.activeQueries.size === 0) await this.cleanupScratch();
  }

  private warn(message: string): void {
    try { this.context?.log(message); } catch { /* Diagnostics must not interrupt a run. */ }
  }

  scope(): InferenceScopeProvider {
    return (this.cachedScope ??= {
      getCapabilities: (call) => this.getCapabilities(call),
      listModels: (call) => this.listModels(call),
      run: (call, req, opts) => this.run(call, req, opts),
    });
  }

  private validateConfig(config: ClaudeCodeConfig): void {
    validateClaudeCodeConfig(config);
  }

  private nativeToolNames(options = this.runtimeOptions()): string[] {
    return options.disableClaudeCodeTools ? [] : options.nativeTools;
  }

  private configuredNativeTools(config = this.config): string[] {
    const configured = config.nativeTools ?? [...BUILTIN_TOOL_NAMES];
    const disabled = new Set(config.disabledTools ?? []);
    return configured.filter((name) => !disabled.has(name));
  }

  // Point Claude at skills alone. Loading the whole project or user settings
  // would also opt into shell hooks, credentials and unrelated plugins.
  private async skillPlugins(root: string, cwd: string, configDir: string): Promise<NonNullable<Options["plugins"]>> {
    const plugins: NonNullable<Options["plugins"]> = [];
    const user = process.env.CLAUDE_CONFIG_DIR || join(homedir(), ".claude");
    const sources = new Map([
      [resolve(user, "skills"), "user-skills"],
      [resolve(configDir, "skills"), "windline-skills"],
      [resolve(cwd, ".claude", "skills"), "project-skills"],
    ]);
    for (const [source, name] of sources) {
      const directory = await stat(source).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== "ENOENT") throw error;
      });
      if (!directory?.isDirectory()) continue;
      const path = join(root, name);
      await mkdir(path, { mode: 0o700 });
      await symlink(source, join(path, "skills"), "dir");
      plugins.push({ type: "local", path });
    }
    return plugins;
  }

  private async ensureRuntimeDirectories(dataDir: string): Promise<void> {
    const directories = [
      join(dataDir, "scratch"),
      join(dataDir, "scratch", "home"),
      join(dataDir, "sessions"),
      join(dataDir, "sessions", "claude-home"),
    ];
    for (const path of directories) {
      await mkdir(path, { recursive: true, mode: 0o700 });
      const stat = await lstat(path);
      if (!stat.isDirectory() || stat.isSymbolicLink()) throw new ClaudeCodeError("provider_unavailable", "Claude isolation directories must be real directories.");
      await chmod(path, 0o700);
    }
    const root = join(dataDir, "scratch", `runtime-${randomUUID()}`);
    await mkdir(root, { mode: 0o700 });
    const owner = randomUUID();
    try {
      const marker = await open(join(root, ".windline-owner"), "wx", 0o600);
      try { await marker.writeFile(owner, "utf8"); }
      finally { await marker.close(); }
      this.scratchDir = root;
      this.scratchOwner = owner;
      for (const name of ["tmp", "xdg-config", "xdg-cache", "xdg-data"]) {
        const path = join(root, name);
        await mkdir(path, { mode: 0o700 });
        const stat = await lstat(path);
        if (!stat.isDirectory() || stat.isSymbolicLink()) throw new ClaudeCodeError("provider_unavailable", "Claude isolation directories must be real directories.");
        await chmod(path, 0o700);
      }
    } catch (error) {
      await this.cleanupScratch();
      throw error;
    }
  }

  private async cleanupScratch(): Promise<void> {
    const root = this.scratchDir;
    const owner = this.scratchOwner;
    if (!root || !owner) return;
    try {
      const stat = await lstat(root);
      if (!stat.isDirectory() || stat.isSymbolicLink()) return;
      if (await readFile(join(root, ".windline-owner"), "utf8") !== owner) return;
      await rm(root, { recursive: true, force: false });
      this.scratchDir = undefined;
      this.scratchOwner = undefined;
    } catch {
      // Keep scratch data when ownership or filesystem state cannot be verified.
    }
  }

  private removeQuery(query: Query): void {
    this.activeQueries.delete(query);
    if (this.activeQueries.size === 0) {
      for (const resolve of this.queryDrainWaiters) resolve();
      this.queryDrainWaiters.clear();
    }
  }

  private async validateWorkspaceDir(workspaceDir: string | undefined): Promise<void> {
    if (workspaceDir === undefined) return;
    try {
      const workspaceStat = await stat(resolve(workspaceDir));
      if (!workspaceStat.isDirectory()) throw new Error("invalid workspace directory");
    } catch {
      throw new ClaudeCodeError("invalid_request", "workspaceDir must be an existing directory.");
    }
  }

  private requirePermission(call: CallInfo, permission: string, delegation?: string): void {
    if (delegation) {
      try { this.context!.tokens.verifyDelegation(delegation, { expectedPlugin: this.context!.name }); }
      catch { throw new ClaudeCodeError("permission_denied", "The inference delegation is invalid for this provider."); }
    }
    const result = delegation
      ? this.context!.permissions.check({ permission, delegation, caller: call.caller })
      : this.context!.permissions.check({ permission, principal: call.caller });
    if (!result.allowed) throw new ClaudeCodeError("permission_denied", `Permission denied: ${permission}.`);
  }

  private async getCapabilities(call: CallInfo): Promise<ProviderCapabilities> {
    this.requireReady();
    this.requirePermission(call, inferencePermissions.modelsRead);
    const nativeTools = this.nativeToolNames();
    return {
      provider: PROVIDER,
      label: "Claude Agent SDK",
      supportsStreaming: true,
      supportsTools: true,
      supportsStructuredOutput: true,
      supportsImages: true,
      canDisableNativeTools: true,
      nativeToolsDisabled: nativeTools.length === 0,
      unmediatedNativeTools: nativeTools.map((name) => ({ name, canDisable: true, enabledByDefault: false })),
      triggersOwnCompaction: false,
      exposesCompactionBoundary: false,
    };
  }

  private async listModels(call: CallInfo): Promise<ModelInfo[]> {
    this.requireReady();
    this.requirePermission(call, inferencePermissions.modelsRead);
    const config = this.config;
    return this.login.use(async () => {
      const auth = await resolveAuth(this.context!, config);
      const models = await this.getModels(auth, undefined, config);
      return models.map((model) => ({ ...model }));
    });
  }

  /** CLI entry points run as root; model reads here are an explicit plugin command, not a user inference-scope call. */
  async cliModels(): Promise<ModelInfo[]> {
    this.requireReady();
    const config = this.config;
    const auth = await resolveAuth(this.context!, config);
    const models = await this.getModels(auth, undefined, config);
    return models.map((model) => ({ ...model }));
  }

  private async run(call: CallInfo, original: InferenceRunRequest, options: InferenceRunOptions = {}): Promise<InferenceRunResult> {
    const runId = original?.runId;
    const started = performance.now();
    let finished = false;
    const publish = (event: InferenceStreamEvent): void => {
      if (!finished && !options.signal?.aborted && !this.closed) safeCallback(options.onEvent, event);
    };
    const eventOptions: InferenceRunOptions = { ...options, onEvent: publish };
    const finish = (result: InferenceRunResult): InferenceRunResult => {
      if (finished) return result;
      finished = true;
      if (result.reason === "error") {
        const code = result.error?.code;
        const category = typeof code === "string" && Object.hasOwn(INFERENCE_ERROR_CODES, code) ? code : "unknown";
        // Only correlate Windline-generated UUIDs. Callers can supply arbitrary strings.
        const id = runId;
        const run = typeof id === "string" && /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id) ? ` run=${id}` : "";
        this.warn(`Inference failed${run} code=${category} retryable=${result.error?.retryable === true} elapsedMs=${Math.round(performance.now() - started)}`);
      }
      if (result.usage) safeCallback(options.onEvent, { type: "usage", usage: result.usage });
      safeCallback(options.onEvent, {
        type: "finish",
        reason: result.reason,
        ...(result.effortUsed ? { effortUsed: result.effortUsed } : {}),
        ...(result.structuredOutput === undefined ? {} : { structuredOutput: result.structuredOutput }),
        ...(result.usage ? { usage: result.usage } : {}),
        ...(result.error ? { error: result.error } : {}),
      });
      return result;
    };

    if (options.signal?.aborted) return finish({ reason: "cancelled", text: "" });
    try {
      this.requireReady();
      const toolSpecs = readToolSpecs(options.tools);
      const validatedOptions: InferenceRunOptions = options.tools
        ? { ...eventOptions, tools: { list: () => toolSpecs, call: options.tools.call.bind(options.tools) } }
        : eventOptions;
      const artifacts = validateRequestWithArtifacts(original, validatedOptions, toolSpecs);
      const config = this.config;
      const configOptions = this.runtimeOptions(config);
      const eligibleNativeTools = original.allowNativeTools === true ? this.nativeToolNames(configOptions) : [];
      await this.validateWorkspaceDir(original.workspaceDir);
      this.requirePermission(call, inferencePermissions.run, original.delegation);
      this.requirePermission(call, inferencePermissions.providerRun(PROVIDER), original.delegation);
      if (original.allowNativeTools === true) {
        if (!eligibleNativeTools.length) throw new ClaudeCodeError("permission_denied", "No Claude Code native tools are enabled by provider configuration.");
        this.requirePermission(call, inferencePermissions.nativeToolsUse, original.delegation);
      }
      if (!configOptions.enabled) throw new ClaudeCodeError("provider_unavailable", "New Claude Code inference runs are disabled in provider configuration.");
      if (options.signal?.aborted) return finish({ reason: "cancelled", text: "" });

      const event: Record<string, unknown> = {
        provider: PROVIDER,
        ...(runId ? { runId } : {}),
        caller: call.caller,
        ...(original.ownerUserId ? { ownerUserId: original.ownerUserId } : {}),
        model: original.model,
        ...(original.effort ? { effort: original.effort } : {}),
        ...(original.fast === undefined ? {} : { fast: original.fast }),
        ...(original.maxOutputTokens ? { maxOutputTokens: original.maxOutputTokens } : {}),
        messageCount: original.handoff?.entries.length ?? original.messages?.length ?? 0,
        hasSystemPrompt: Boolean(original.systemPrompt),
        hasTools: Boolean(toolSpecs.length || original.handoff?.tools.length),
        hasOutputSchema: Boolean(original.outputSchema),
        allowNativeTools: original.allowNativeTools === true,
      };

      let result: InferenceRunResult | undefined;
      const emitted = await this.context!.emit("inference@1", "RunStart", event, async (envelope) => {
        const data = envelope.data as typeof event;
        const effective: InferenceRunRequest = { ...original, model: String(data.model ?? original.model) };
        if (Object.hasOwn(data, "effort")) effective.effort = data.effort as ReasoningEffort | undefined;
        if (Object.hasOwn(data, "fast")) effective.fast = data.fast as boolean | undefined;
        if (Object.hasOwn(data, "maxOutputTokens")) effective.maxOutputTokens = data.maxOutputTokens as number | undefined;
        try {
          validateEditableFields(effective);
          result = await this.login.use(() => this.executeRun(effective, validatedOptions, toolSpecs, eligibleNativeTools, configOptions, config, artifacts));
        } catch (error) {
          const mapped = toInferenceError(error, options.signal?.aborted);
          result = mapped.code === "cancelled"
            ? { reason: "cancelled", text: "" }
            : { reason: "error", text: "", error: mapped };
        }
        return result ? runEndSummary(result) : { reason: "error" };
      }, { editableFields: ["/model", "/effort", "/fast", "/maxOutputTokens"] });

      if (options.signal?.aborted || this.closed) {
        return finish({
          reason: "cancelled",
          text: result?.text ?? "",
          ...(result?.reasoning ? { reasoning: result.reasoning } : {}),
          ...(result?.usage ? { usage: result.usage } : {}),
        });
      }
      if (emitted.cancelled || !result) {
        const error: InferenceError = { code: "permission_denied", message: "Inference run was rejected by a policy check.", retryable: false };
        return finish({ reason: "error", text: "", error });
      }
      return finish(result);
    } catch (error) {
      const mapped = toInferenceError(error, options.signal?.aborted);
      if (mapped.code === "cancelled") return finish({ reason: "cancelled", text: "" });
      return finish({ reason: "error", text: "", error: mapped });
    }
  }

  private async executeRun(
    req: InferenceRunRequest,
    options: InferenceRunOptions,
    toolSpecs: readonly InferenceToolSpec[],
    eligibleNativeTools: string[],
    configOptions: ReturnType<ClaudeCodeRuntime["runtimeOptions"]>,
    config: ClaudeCodeConfig,
    artifacts: ValidatedRequestArtifacts,
  ): Promise<InferenceRunResult> {
    const controller = new AbortController();
    this.activeControllers.add(controller);
    const abort = () => controller.abort();
    options.signal?.addEventListener("abort", abort, { once: true });
    if (options.signal?.aborted) controller.abort();
    let prepared: PreparedTurn | undefined;
    let skillRoot: string | undefined;
    try {
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const cwd = req.workspaceDir ? resolve(req.workspaceDir) : join(this.context!.dataDir, "scratch", "home");
      const auth = await resolveAuth(this.context!, config);
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const models = await this.getModels(auth, controller.signal, config);
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const model = models.find((item) => item.id === req.model || item.metadata?.resolvedModel === req.model);
      if (!model && !auth.baseUrl) throw new ClaudeCodeError("model_not_found", "The selected model is not in Claude Code's available model list.");
      const effortUsed = effortFor(model, req.effort);
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const { systemPromptMode } = configOptions;
      const nativeTools = options.requestApproval ? eligibleNativeTools : [];
      const showSkills = configOptions.showDiscoveredSkills && nativeTools.includes("Skill");
      const background = nativeTools.length > 0 && configOptions.allowBackgroundTasks;
      const prepareArgs = {
        warn: (message: string) => this.warn(message),
        dataDir: this.context!.dataDir,
        cwd,
        contextWindow: model?.contextWindow,
        systemPromptMode,
        authKey: auth.fingerprint,
        nativeConfig: { nativeTools, showSkills, background },
        req,
        opts: options,
        config: {
          handoffTokenCap: configOptions.handoffTokenCap,
          sessionCacheTtlDays: configOptions.sessionCacheTtlDays,
        },
      };
      prepared = await prepareTurnInternal(prepareArgs, {
        trustedRequest: true,
        ...(this.canonicalRoot ? { canonicalRoot: this.canonicalRoot } : {}),
        ...(options.tools ? { toolSpecs } : {}),
      });
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const outputValidator = artifacts.outputValidator;
      const queryOptions = await this.baseOptions(
        auth,
        this.context!.dataDir,
        cwd,
        controller,
        req,
        effortUsed,
        model,
        config,
        systemPromptMode,
        artifacts.normalizedOutputSchema,
      );
      queryOptions.env = {
        ...queryOptions.env,
        ENABLE_TOOL_SEARCH: nativeTools.includes("ToolSearch") ? "true" : "false",
        CLAUDE_CODE_DISABLE_BACKGROUND_TASKS: background ? "0" : "1",
      };
      if (showSkills) {
        skillRoot = await mkdtemp(join(this.scratchDir!, "skills-"));
        queryOptions.plugins = await this.skillPlugins(skillRoot, cwd, auth.configDir);
        queryOptions.skills = "all";
      }
      let attempt = this.attemptFromPrepared(prepared);
      let attemptResult: AttemptResult;
      const resumeProgress = { hasOutputOrToolCall: false };
      try {
        attemptResult = await this.runAttempt(attempt, queryOptions, req, eligibleNativeTools, options, controller.signal, effortUsed, outputValidator, resumeProgress, toolSpecs, model, artifacts.toolValidators);
      } catch (error) {
        if (!attempt.resume || controller.signal.aborted || !isResumeFailure(error)) throw error;
        if (resumeProgress.hasOutputOrToolCall) {
          throw new ClaudeCodeError("provider_error", "The resumed Claude session failed after producing output; the request was not retried.", false, "resume_fallback_unsafe");
        }
        this.warn("Native session resume failed before output. Retrying with handoff history.");
        const fallback = await prepared.fallback();
        attempt = { content: fallback.content, ...(fallback.sessionId ? { sessionId: fallback.sessionId } : {}) };
        attemptResult = await this.runAttempt(attempt, queryOptions, req, eligibleNativeTools, options, controller.signal, effortUsed, outputValidator, { hasOutputOrToolCall: false }, toolSpecs, model, artifacts.toolValidators);
      }

      if (attemptResult.result.reason === "stop" || attemptResult.result.reason === "length") {
        const nativeId = attemptResult.nativeSessionId ?? attempt.resume ?? attempt.sessionId;
        if (nativeId) await prepared.commit(nativeId, attemptResult.result.usage?.contextTokens, attemptResult.contextWindow);
      }
      return attemptResult.result;
    } finally {
      options.signal?.removeEventListener("abort", abort);
      this.activeControllers.delete(controller);
      if (prepared) await prepared.close().catch(() => this.warn("Session cleanup failed."));
      if (skillRoot) await rm(skillRoot, { recursive: true, force: true }).catch(() => this.warn("Skill directory cleanup failed."));
    }
  }

  private attemptFromPrepared(prepared: PreparedTurn): QueryAttempt {
    return {
      content: prepared.content,
      ...(prepared.resume ? { resume: prepared.resume } : {}),
      ...(prepared.sessionId ? { sessionId: prepared.sessionId } : {}),
    };
  }

  private async runAttempt(
    attempt: QueryAttempt,
    baseOptions: Options,
    req: InferenceRunRequest,
    eligibleNativeTools: string[],
    runOptions: InferenceRunOptions,
    signal: AbortSignal,
    effortUsed: ReasoningEffort | undefined,
    outputValidator: ((value: unknown) => boolean) | undefined,
    progress: { hasOutputOrToolCall: boolean },
    toolSpecs: readonly InferenceToolSpec[],
    modelInfo: ModelInfo | undefined,
    toolValidators: ReadonlyMap<string, (value: unknown) => boolean>,
  ): Promise<AttemptResult> {
    if (signal.aborted) return { result: { reason: "cancelled", text: "" } };
    const requestApproval = runOptions.requestApproval;
    const allowedNativeTools = requestApproval ? eligibleNativeTools : [];
    const nativeApprovalIds = new Set<string>();
    const emit = (event: InferenceStreamEvent) => {
      if (!progress.hasOutputOrToolCall && PROGRESS_EVENTS.has(event.type)) progress.hasOutputOrToolCall = true;
      if (event.type === "tool_call_end" && event.mediation === "windline" && event.result.isError && !event.result.cancelled) {
        this.warn("Windline tool call failed.");
      }
      runOptions.onEvent?.(event);
    };
    const server = makeToolServer(runOptions.tools, emit, signal, toolSpecs, toolValidators);
    const canUseTool: Options["canUseTool"] = requestApproval
      ? async (toolName, input, permission) => {
          const toolUseID = typeof permission?.toolUseID === "string" ? permission.toolUseID : "";
          if (typeof toolName !== "string" || !toolName.trim() || !isObject(input) || !isObject(permission) ||
            !toolUseID.trim() || !permission.signal || typeof permission.signal.aborted !== "boolean" ||
            typeof permission.signal.addEventListener !== "function" || typeof permission.signal.removeEventListener !== "function") {
            return { behavior: "deny", message: "Native tool approval was not granted.", toolUseID };
          }
          // The Windline MCP bridge has its own authorization path. Never route
          // it through native approval; the bridge authorizes its execution.
          if (toolName.startsWith("mcp__windline__") || toolName === "StructuredOutput") {
            const isWindlineSdkTool = toolName.startsWith("mcp__windline__") &&
              permission.mcpServer?.source === "sdk" && permission.mcpServer.name === "windline";
            return isWindlineSdkTool
              ? { behavior: "allow", toolUseID: permission.toolUseID }
              : { behavior: "deny", message: "This tool is not eligible for native approval.", toolUseID: permission.toolUseID };
          }
          if (!allowedNativeTools.includes(toolName) || permission.signal.aborted || signal.aborted ||
            nativeApprovalIds.has(toolUseID)) {
            return { behavior: "deny", message: "Native tool approval was not granted.", toolUseID };
          }
          // SDK permission prompts are one-shot. Reserving the ID before the
          // callback also rejects concurrent duplicates and stale replays.
          nativeApprovalIds.add(toolUseID);
          const prompt = approvalPrompt(toolName, input, permission.title);
          try {
            const approved = await requestApproval({
              prompt,
              toolCallId: toolUseID,
              metadata: {
                toolName,
                nativeTool: toolName,
                ...(permission.description ? { description: permission.description } : {}),
                ...(permission.decisionReason ? { decisionReason: permission.decisionReason } : {}),
              },
            }, permission.signal);
            return approved === true && !permission.signal.aborted && !signal.aborted
              ? { behavior: "allow", toolUseID }
              : { behavior: "deny", message: "Native tool approval was not granted.", toolUseID };
          } catch {
            return { behavior: "deny", message: "Native tool approval could not be completed.", toolUseID };
          }
        }
      : undefined;
    const queryOptions: Options = {
      ...baseOptions,
      ...(attempt.resume ? { resume: attempt.resume } : {}),
      ...(attempt.sessionId ? { sessionId: attempt.sessionId } : {}),
      ...(server ? { mcpServers: { windline: server } } : {}),
      tools: allowedNativeTools,
      allowedTools: windlineToolNames(toolSpecs),
      ...(!requestApproval && eligibleNativeTools.length ? { disallowedTools: eligibleNativeTools } : {}),
      ...(requestApproval ? {
        permissionPrompts: "host" as const,
        hooks: {
          PreToolUse: [{
            onFailure: "block" as const,
            hooks: [async (hookInput: { hook_event_name?: string; tool_name?: string }) => {
              if (hookInput.hook_event_name !== "PreToolUse" || !allowedNativeTools.includes(hookInput.tool_name ?? "")) return {};
              return {
                hookSpecificOutput: {
                  hookEventName: "PreToolUse" as const,
                  permissionDecision: "ask" as const,
                  permissionDecisionReason: "Windline requires approval for each native tool call.",
                },
              };
            }],
          }],
        },
      } : {}),
      ...(canUseTool ? { canUseTool } : {}),
    };
    const query = this.trackQuery({ prompt: requestMessage(attempt.content), options: queryOptions });
    const textParts: string[] = [];
    const reasoningParts: string[] = [];
    const nativeCalls = new Map<string, { name: string; input: unknown }>();
    const completedNativeCalls = new Set<string>();
    let sdkResult: SDKResultMessage | undefined;
    let sdkAssistantError: SDKAssistantMessage["error"];
    let sdkAssistantErrorMessage: SDKAssistantMessage | undefined;
    let nativeSessionId: string | undefined;
    let currentContextTokens: number | undefined;
    let partialUsage: TokenUsage | undefined;
    let sdkAborted = false;

    try {
      for await (const message of query) {
        if (signal.aborted) break;
        if (message.type === "system" && message.subtype === "init") {
          nativeSessionId = (message as SDKSystemMessage).session_id;
          continue;
        }
        if (message.type === "stream_event") {
          this.handleStreamEvent(message as SDKPartialAssistantMessage, textParts, reasoningParts, emit);
          continue;
        }
        if (message.type === "assistant") {
          const assistant = message as SDKAssistantMessage;
          if ((assistant as unknown as Record<string, unknown>).aborted === true) sdkAborted = true;
          if (assistant.error) {
            sdkAssistantError = assistant.error;
            sdkAssistantErrorMessage = assistant;
          }
          const contextTokens = contextTokensFromAssistant(assistant);
          if (contextTokens !== undefined) currentContextTokens = contextTokens;
          partialUsage = usageFromRaw(assistant.message.usage, currentContextTokens) ?? partialUsage;
          this.handleAssistantTools(assistant, nativeCalls, emit);
          continue;
        }
        if (message.type === "user") {
          this.handleToolResults(message as SDKMessage, nativeCalls, completedNativeCalls, emit);
          continue;
        }
        if (message.type === "result") {
          sdkResult = message as SDKResultMessage;
          if (typeof sdkResult.session_id === "string") nativeSessionId = sdkResult.session_id;
          continue;
        }
      }
    } catch (error) {
      if (!signal.aborted && !sdkResult) throw error;
    } finally {
      this.removeQuery(query);
      try { query.close(); } catch { this.warn("SDK query cleanup failed."); }
    }

    const terminalReason = (sdkResult as unknown as Record<string, unknown> | undefined)?.terminal_reason;
    const resultWasAborted = terminalReason === "aborted_streaming" || terminalReason === "aborted_tools";
    if (signal.aborted || sdkAborted || resultWasAborted) {
      const usage = sdkResult ? sdkUsage(sdkResult, currentContextTokens) : partialUsage;
      const partial: InferenceRunResult = {
        reason: "cancelled",
        text: textParts.join(""),
        ...(reasoningParts.length ? { reasoning: reasoningParts.join("") } : {}),
        ...(usage ? { usage } : {}),
      };
      return { result: partial, ...(nativeSessionId ? { nativeSessionId } : {}) };
    }
    if (!sdkResult) throw new ClaudeCodeError("provider_error", "Claude Code ended without a result message.", true);
    if (attempt.resume && isResumeFailure(sdkResult)) {
      throw new ClaudeCodeError(
        "provider_error",
        "Claude native session could not resume.",
        false,
        progress.hasOutputOrToolCall ? "resume_fallback_unsafe" : "session_resume_failed",
      );
    }
    if (sdkResult.subtype !== "success" || sdkResult.is_error || FAILED_TERMINAL_REASONS.has(String(terminalReason))) {
      const usage = sdkUsage(sdkResult, currentContextTokens);
      const resultFields = sdkResult as unknown as Record<string, unknown>;
      const assistantFields = sdkAssistantErrorMessage as unknown as Record<string, unknown> | undefined;
      const rawStatus = resultFields.api_error_status ?? assistantFields?.api_error_status;
      const resultStatus = typeof rawStatus === "number" && Number.isInteger(rawStatus) && rawStatus >= 100 && rawStatus <= 599
        ? rawStatus
        : undefined;
      const mapped = errorForSdkFailure({
        code: (typeof resultFields.startup_failure_reason === "string" ? resultFields.startup_failure_reason : undefined) ??
          sdkAssistantError ??
          (typeof resultFields.terminal_reason === "string" ? resultFields.terminal_reason : undefined) ??
          (sdkResult.subtype === "success" ? "unknown" : sdkResult.subtype),
        status: resultStatus,
        message: findStructuredOutputError(sdkResult, sdkAssistantErrorMessage),
        signalAborted: signal.aborted,
        startupFailureReason: resultFields.startup_failure_reason,
        terminalReason: resultFields.terminal_reason,
      });
      return {
        result: {
          reason: "error",
          text: textParts.join(""),
          ...(reasoningParts.length ? { reasoning: reasoningParts.join("") } : {}),
          ...(usage ? { usage } : {}),
          error: mapped,
        },
        ...(nativeSessionId ? { nativeSessionId } : {}),
      };
    }

    const streamedText = textParts.join("");
    const text = streamedText || (typeof sdkResult.result === "string" ? sdkResult.result : "");
    const contextWindow = sdkContextWindow(sdkResult, req.model, modelInfo);
    const usage = sdkUsage(sdkResult, currentContextTokens);
    if (usage && contextWindow !== undefined) usage.contextWindow = contextWindow;
    let structuredOutput: unknown;
    if (req.outputSchema !== undefined) {
      if (!Object.hasOwn(sdkResult, "structured_output") || sdkResult.structured_output === undefined || !outputValidator?.(sdkResult.structured_output)) {
        return {
          result: {
            reason: "error",
            text,
            ...(reasoningParts.length ? { reasoning: reasoningParts.join("") } : {}),
            ...(usage ? { usage } : {}),
            error: { code: "provider_error", message: "Claude Code did not return output that matches outputSchema.", retryable: false },
          },
          ...(nativeSessionId ? { nativeSessionId } : {}),
        };
      }
      structuredOutput = sdkResult.structured_output;
    } else if (Object.hasOwn(sdkResult, "structured_output")) {
      structuredOutput = sdkResult.structured_output;
    }

    const reason = sdkResult.stop_reason === "max_tokens" ? "length" : "stop";
    const result: InferenceRunResult = {
      reason,
      text,
      ...(reasoningParts.length ? { reasoning: reasoningParts.join("") } : {}),
      ...(effortUsed ? { effortUsed } : {}),
      ...(structuredOutput === undefined ? {} : { structuredOutput }),
      ...(usage ? { usage } : {}),
    };
    return {
      result,
      ...(nativeSessionId ? { nativeSessionId } : {}),
      ...(contextWindow === undefined ? {} : { contextWindow }),
    };
  }

  private handleStreamEvent(message: SDKPartialAssistantMessage, text: string[], reasoning: string[], callback: InferenceRunOptions["onEvent"]): void {
    if (message.parent_tool_use_id !== null || message.event.type !== "content_block_delta") return;
    const delta = message.event.delta as unknown as Record<string, unknown>;
    if (delta.type === "text_delta" && typeof delta.text === "string") {
      text.push(delta.text);
      safeCallback(callback, { type: "text_delta", text: delta.text });
    } else if (delta.type === "thinking_delta" && typeof delta.thinking === "string") {
      reasoning.push(delta.thinking);
      safeCallback(callback, { type: "reasoning_delta", text: delta.thinking });
    }
  }

  private handleAssistantTools(
    message: SDKAssistantMessage,
    active: Map<string, { name: string; input: unknown }>,
    callback: InferenceRunOptions["onEvent"],
  ): void {
    if (message.parent_tool_use_id !== null || !Array.isArray(message.message.content)) return;
    for (const content of message.message.content as unknown as Record<string, unknown>[]) {
      if (content.type !== "tool_use" || typeof content.name !== "string" || typeof content.id !== "string") continue;
      const name = content.name;
      if (name.startsWith("mcp__windline__") || name === "StructuredOutput") continue;
      if (active.has(content.id)) continue;
      const input = content.input;
      active.set(content.id, { name, input });
      safeCallback(callback, { type: "tool_call_start", callId: content.id, name, input, mediation: "native" });
    }
  }

  private handleToolResults(
    message: SDKMessage,
    active: Map<string, { name: string; input: unknown }>,
    completed: Set<string>,
    callback: InferenceRunOptions["onEvent"],
  ): void {
    if (!isObject(message) || message.type !== "user" || !isObject(message.message) || !Array.isArray(message.message.content)) return;
    for (const content of message.message.content) {
      if (!isObject(content) || content.type !== "tool_result" || typeof content.tool_use_id !== "string") continue;
      const callId = content.tool_use_id;
      const call = active.get(callId);
      if (!call || completed.has(callId)) continue;
      completed.add(callId);
      const parts: ToolResult["content"] = [];
      if (typeof content.content === "string") parts.push({ type: "text", text: content.content });
      else if (Array.isArray(content.content)) {
        for (const item of content.content) {
          if (isObject(item) && item.type === "text" && typeof item.text === "string") parts.push({ type: "text", text: item.text });
          else if (isObject(item) && item.type === "image" && isObject(item.source) && item.source.type === "base64" && typeof item.source.data === "string" && typeof item.source.media_type === "string") {
            parts.push({ type: "image", data: item.source.data, mimeType: item.source.media_type });
          }
        }
      }
      const result: ToolResult = {
        content: parts.length ? parts : [{ type: "text", text: "Tool completed." }],
        ...(content.is_error === true ? { isError: true } : {}),
      };
      safeCallback(callback, { type: "tool_call_end", callId, name: call.name, mediation: "native", result });
    }
  }

  private async getModels(auth: AuthResolution, signal?: AbortSignal, config = this.config): Promise<ModelInfo[]> {
    if (signal?.aborted) return [];
    if (this.modelCache && this.modelCache.authKey === auth.fingerprint && Date.now() - this.modelCache.loadedAt < 60_000) return this.modelCache.models;
    const generation = this.configGeneration;
    const key = `${generation}\u0000${auth.fingerprint}`;
    let entry = this.inFlightModels.get(key);
    if (!entry) {
      const controller = new AbortController();
      const promise = (async () => {
        const options = await this.baseOptions(auth, this.context!.dataDir, this.context!.dataDir, undefined, undefined, undefined, undefined, config);
        const models = await fetchModels((params) => this.trackQuery(params), options, controller.signal, (query) => this.removeQuery(query));
        if (!this.closed && !controller.signal.aborted && generation === this.configGeneration && models.length > 0) {
          this.modelCache = { loadedAt: Date.now(), authKey: auth.fingerprint, models };
        }
        return models;
      })();
      entry = { promise, controller, waiters: 0 };
      this.inFlightModels.set(key, entry);
      const currentEntry = entry;
      void promise.finally(() => {
        if (this.inFlightModels.get(key) === currentEntry) this.inFlightModels.delete(key);
      }).catch(() => undefined);
    }

    const active = entry;
    active.waiters += 1;
    let released = false;
    const release = (abortIfEmpty: boolean) => {
      if (released) return;
      released = true;
      active.waiters -= 1;
      if (abortIfEmpty && active.waiters === 0) active.controller.abort();
    };

    if (!signal) {
      try {
        return await active.promise;
      } finally {
        release(false);
      }
    }

    return await new Promise<ModelInfo[]>((resolvePromise, rejectPromise) => {
      let settled = false;
      const onAbort = () => {
        if (settled) return;
        settled = true;
        signal.removeEventListener("abort", onAbort);
        release(true);
        resolvePromise([]);
      };
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
      active.promise.then(
        (models) => {
          if (settled) return;
          settled = true;
          signal.removeEventListener("abort", onAbort);
          release(false);
          resolvePromise(models);
        },
        (error) => {
          if (settled) return;
          settled = true;
          signal.removeEventListener("abort", onAbort);
          release(false);
          rejectPromise(error);
        },
      );
    });
  }

  private async baseOptions(
    auth: AuthResolution,
    dataDir: string,
    cwd: string,
    controller: AbortController | undefined,
    req?: InferenceRunRequest,
    effortUsed?: ReasoningEffort,
    modelInfo?: ModelInfo,
    config = this.config,
    systemPromptMode = this.runtimeOptions(config).systemPromptMode,
    normalizedOutputSchema?: Record<string, unknown>,
  ): Promise<Options> {
    const configDir = auth.configDir;
    const scratchDir = this.scratchDir ?? join(dataDir, "scratch");
    const tmpDir = join(scratchDir, "tmp");
    const extraEnv = { ...auth.environment };
    if (req?.maxOutputTokens !== undefined) extraEnv.CLAUDE_CODE_MAX_OUTPUT_TOKENS = String(req.maxOutputTokens);
    const env = minimalEnvironment(configDir, tmpDir, {
      ...extraEnv,
      XDG_CONFIG_HOME: join(scratchDir, "xdg-config"),
      XDG_CACHE_HOME: join(scratchDir, "xdg-cache"),
      XDG_DATA_HOME: join(scratchDir, "xdg-data"),
    });
    const options: Options = {
      ...(controller ? { abortController: controller } : {}),
      cwd,
      env,
      settingSources: [],
      strictMcpConfig: true,
      skills: [],
      plugins: [],
      enableFileCheckpointing: false,
      permissionMode: "default",
      permissionPrompts: "none",
      tools: [],
      allowedTools: [],
      systemPrompt: systemPromptMode === "claude_code"
        ? { type: "preset", preset: "claude_code", append: req?.systemPrompt ?? "", snapshot: false }
        : { type: "custom", prompt: req?.systemPrompt ?? "", snapshot: false },
      settings: {
        autoCompactEnabled: false,
        idleCompaction: false,
        fastMode: req?.fast === true,
      },
      settingsDelivery: "initialize",
      model: req?.model,
      ...(effortUsed ? { effort: effortUsed } : {}),
      ...(req?.outputSchema ? { outputFormat: { type: "json_schema", schema: normalizedOutputSchema ?? normalizeOutputSchema(req.outputSchema) } } : {}),
      ...(modelInfo?.metadata?.supportsAdaptiveThinking === true ? { thinking: { type: "adaptive", display: "summarized" } } : {}),
      includePartialMessages: true,
      verbatimPrompts: true,
      persistSession: Boolean(req?.handoff),
      pathToClaudeCodeExecutable: config.claudePath || "claude",
    };
    return options;
  }

  private trackQuery(params: Parameters<QueryFactory>[0]): Query {
    if (this.closed) throw new ClaudeCodeError("provider_unavailable", "The Claude Code provider is shutting down.");
    const query = this.makeQuery(params);
    this.activeQueries.add(query);
    return query;
  }

  private requireReady(): void {
    if (!this.context) throw new ClaudeCodeError("provider_unavailable", "The Claude Code provider has not initialized.");
    if (this.closed) throw new ClaudeCodeError("provider_unavailable", "The Claude Code provider is shutting down.");
  }
}
