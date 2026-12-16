import { chmod, lstat, mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import {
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
import Ajv2020 from "ajv/dist/2020.js";
import type {
  CallInfo,
  InferenceError,
  InferenceRunEndSummary,
  InferenceRunOptions,
  InferenceRunRequest,
  InferenceRunResult,
  InferenceScopeProvider,
  InferenceStreamEvent,
  ModelInfo,
  ProviderCapabilities,
  ReasoningEffort,
  ToolResult,
  TokenUsage,
} from "@windline/sdk";
import type { PluginContext } from "@windline/sdk";
import { inferencePermissions } from "@windline/sdk";
import type { MessageParam } from "@anthropic-ai/sdk/resources";
import { prepareTurn } from "./session.js";
import { type AuthResolution, type ClaudeCodeConfig, minimalEnvironment, resolveAuth } from "./auth.js";
import { ClaudeCodeError, errorForSdkFailure, isResumeFailure, toInferenceError } from "./errors.js";
import { fetchModels, type QueryFactory } from "./models.js";
import { makeToolServer, windlineToolNames } from "./tools.js";

const PROVIDER = "windline-claudecode";
const EFFORTS: ReasoningEffort[] = ["low", "medium", "high", "xhigh", "max"];
const HAIKU_ID = "claude-haiku-5-5";

type PreparedTurn = Awaited<ReturnType<typeof prepareTurn>>;

type QueryAttempt = {
  content: string | MessageParam["content"];
  resume?: string;
  sessionId?: string;
};

type AttemptResult = {
  result: InferenceRunResult;
  nativeSessionId?: string;
};

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function safeCallback(callback: InferenceRunOptions["onEvent"], event: InferenceStreamEvent): void {
  try { callback?.(event); } catch { /* Consumer callbacks must not break stream settlement. */ }
}

function validateRequest(req: InferenceRunRequest): void {
  if (!req || typeof req !== "object" || typeof req.model !== "string" || !req.model.trim()) {
    throw new ClaudeCodeError("invalid_request", "A model id is required.");
  }
  if (Boolean(req.messages) === Boolean(req.handoff)) {
    throw new ClaudeCodeError("invalid_request", "Exactly one of messages or handoff is required.");
  }
  if (req.effort !== undefined && !EFFORTS.includes(req.effort)) {
    throw new ClaudeCodeError("invalid_request", "Unsupported reasoning effort.");
  }
  if (req.maxOutputTokens !== undefined && (!Number.isInteger(req.maxOutputTokens) || req.maxOutputTokens < 1)) {
    throw new ClaudeCodeError("invalid_request", "maxOutputTokens must be a positive integer.");
  }
  if (req.messages) {
    if (!Array.isArray(req.messages) || req.messages.length === 0) throw new ClaudeCodeError("invalid_request", "messages must contain at least one message.");
    for (const message of req.messages) {
      if (!message || typeof message.id !== "string" || !Array.isArray(message.parts)) throw new ClaudeCodeError("invalid_request", "Invalid inference message.");
    }
  }
  if (req.handoff) {
    if (req.handoff.version !== 1 || typeof req.handoff.sessionId !== "string" || !req.handoff.sessionId || !Array.isArray(req.handoff.entries)) {
      throw new ClaudeCodeError("invalid_request", "Invalid context handoff.");
    }
    if (!req.handoff.input || typeof req.handoff.input.fromEntryId !== "string") {
      throw new ClaudeCodeError("invalid_request", "Context handoff input is missing its entry boundary.");
    }
  }
  if (req.outputSchema !== undefined) compileSchema(req.outputSchema);
}

function compileSchema(schema: Record<string, unknown>): (value: unknown) => boolean {
  try {
    const ajv = new Ajv2020({ allErrors: false, strict: false, validateFormats: false });
    return ajv.compile(schema);
  } catch {
    throw new ClaudeCodeError("invalid_request", "outputSchema is not a valid JSON Schema 2020-12 document.");
  }
}

const unsupportedDraft20Keywords = new Set([
  "contentSchema",
  "dependentSchemas",
  "maxContains",
  "minContains",
  "prefixItems",
  "unevaluatedItems",
  "unevaluatedProperties",
]);

function normalizeOutputSchema(schema: Record<string, unknown>): Record<string, unknown> {
  const walk = (value: unknown): unknown => {
    if (Array.isArray(value)) return value.map(walk);
    if (!isObject(value)) return value;
    const result: Record<string, unknown> = {};
    for (const [key, child] of Object.entries(value)) {
      if (key === "$schema") continue;
      if (unsupportedDraft20Keywords.has(key)) {
        throw new ClaudeCodeError("invalid_request", `outputSchema uses a keyword unsupported by Claude structured output: ${key}.`);
      }
      const normalizedKey = key === "$defs" ? "definitions" : key;
      let normalizedValue = walk(child);
      if (key === "$ref" && typeof child === "string") normalizedValue = child.replace(/^#\/$defs\//, "#/definitions/");
      if (key === "dependentRequired" && isObject(child)) {
        const dependencies = isObject(result.dependencies) ? result.dependencies : {};
        for (const [name, required] of Object.entries(child)) dependencies[name] = required;
        result.dependencies = dependencies;
        continue;
      }
      result[normalizedKey] = normalizedValue;
    }
    return result;
  };
  return walk(schema) as Record<string, unknown>;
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
  private context?: PluginContext;
  private config: ClaudeCodeConfig = {};
  private closed = false;
  private modelCache?: { loadedAt: number; authKey: string; models: ModelInfo[] };
  private readonly activeQueries = new Set<Query>();
  private readonly activeControllers = new Set<AbortController>();
  private readonly makeQuery: QueryFactory;

  constructor(queryFactory: QueryFactory = sdkQuery) {
    this.makeQuery = queryFactory;
  }

  async open(context: PluginContext): Promise<void> {
    this.context = context;
    this.config = context.config as ClaudeCodeConfig;
    this.validateConfig(this.config);
    await this.ensureRuntimeDirectories(context.dataDir);
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    for (const controller of this.activeControllers) controller.abort();
    for (const query of this.activeQueries) query.close();
    this.activeQueries.clear();
    this.activeControllers.clear();
  }

  scope(): InferenceScopeProvider {
    return {
      getCapabilities: (call) => this.getCapabilities(call),
      listModels: (call) => this.listModels(call),
      run: (call, req, opts) => this.run(call, req, opts),
    };
  }

  private validateConfig(config: ClaudeCodeConfig): void {
    if (config.nativeTools !== undefined) {
      if (!Array.isArray(config.nativeTools) || config.nativeTools.some((name) => typeof name !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(name))) {
        throw new ClaudeCodeError("invalid_request", "nativeTools must contain valid Claude Code tool names.");
      }
      if (new Set(config.nativeTools).size !== config.nativeTools.length) throw new ClaudeCodeError("invalid_request", "nativeTools must not contain duplicates.");
    }
  }

  private async ensureRuntimeDirectories(dataDir: string): Promise<void> {
    const directories = [
      join(dataDir, "scratch"),
      join(dataDir, "scratch", "tmp"),
      join(dataDir, "scratch", "home"),
      join(dataDir, "scratch", "xdg-config"),
      join(dataDir, "scratch", "xdg-cache"),
      join(dataDir, "scratch", "xdg-data"),
      join(dataDir, "sessions"),
      join(dataDir, "sessions", "claude-home"),
    ];
    for (const path of directories) {
      await mkdir(path, { recursive: true, mode: 0o700 });
      const stat = await lstat(path);
      if (!stat.isDirectory() || stat.isSymbolicLink()) throw new ClaudeCodeError("provider_unavailable", "Claude isolation directories must be real directories.");
      await chmod(path, 0o700);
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
    return {
      provider: PROVIDER,
      label: "Claude Agent SDK",
      supportsStreaming: true,
      supportsTools: true,
      supportsStructuredOutput: true,
      supportsImages: true,
      canDisableNativeTools: true,
      nativeToolsDisabled: true,
      unmediatedNativeTools: (this.config.nativeTools ?? []).map((name) => ({ name, canDisable: true, enabledByDefault: false })),
      triggersOwnCompaction: false,
      exposesCompactionBoundary: false,
    };
  }

  private async listModels(call: CallInfo): Promise<ModelInfo[]> {
    this.requireReady();
    this.requirePermission(call, inferencePermissions.modelsRead);
    const auth = await resolveAuth(this.context!, this.config);
    const models = await this.getModels(auth);
    return models.map((model) => ({ ...model }));
  }

  /** CLI entry points run as root; model reads here are an explicit plugin command, not a user inference-scope call. */
  async cliModels(): Promise<ModelInfo[]> {
    this.requireReady();
    const auth = await resolveAuth(this.context!, this.config);
    const models = await this.getModels(auth);
    return models.map((model) => ({ ...model }));
  }

  private async run(call: CallInfo, original: InferenceRunRequest, options: InferenceRunOptions = {}): Promise<InferenceRunResult> {
    const runId = original?.runId;
    let finished = false;
    const finish = (result: InferenceRunResult): InferenceRunResult => {
      if (finished) return result;
      finished = true;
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
      validateRequest(original);
      this.requirePermission(call, inferencePermissions.run, original.delegation);
      this.requirePermission(call, inferencePermissions.providerRun(PROVIDER), original.delegation);
      if (original.allowNativeTools === true) {
        if (!this.config.nativeTools?.length) throw new ClaudeCodeError("permission_denied", "No Claude Code native tools are enabled by provider configuration.");
        this.requirePermission(call, inferencePermissions.nativeToolsUse, original.delegation);
      }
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
        hasTools: Boolean(options.tools?.list().length || original.handoff?.tools.length),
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
          validateRequest(effective);
          result = await this.executeRun(effective, options);
        } catch (error) {
          const mapped = toInferenceError(error, options.signal?.aborted);
          result = mapped.code === "cancelled"
            ? { reason: "cancelled", text: "" }
            : { reason: "error", text: "", error: mapped };
        }
        return result ? runEndSummary(result) : { reason: "error" };
      }, { editableFields: ["/model", "/effort", "/fast", "/maxOutputTokens"] });

      if (!result && options.signal?.aborted) return finish({ reason: "cancelled", text: "" });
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

  private async executeRun(req: InferenceRunRequest, options: InferenceRunOptions): Promise<InferenceRunResult> {
    const controller = new AbortController();
    this.activeControllers.add(controller);
    const abort = () => controller.abort();
    options.signal?.addEventListener("abort", abort, { once: true });
    if (options.signal?.aborted) controller.abort();
    let prepared: PreparedTurn | undefined;
    try {
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const auth = await resolveAuth(this.context!, this.config);
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const models = await this.getModels(auth, controller.signal);
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const model = models.find((item) => item.id === req.model || item.metadata?.resolvedModel === req.model);
      if (!model && !auth.baseUrl) throw new ClaudeCodeError("model_not_found", "The selected model is not in Claude Code's available model list.");
      const effortUsed = effortFor(model, req.effort);
      const cwd = req.workspaceDir ? resolve(req.workspaceDir) : join(this.context!.dataDir, "scratch", "home");
      await mkdir(cwd, { recursive: true, mode: 0o700 });
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      prepared = await prepareTurn({
        dataDir: this.context!.dataDir,
        cwd,
        authKey: auth.fingerprint,
        req,
        opts: options,
        config: {
          ...(this.config.handoffTokenCap === undefined ? {} : { handoffTokenCap: this.config.handoffTokenCap }),
          ...(this.config.sessionCacheTtlDays === undefined ? {} : { sessionCacheTtlDays: this.config.sessionCacheTtlDays }),
        },
      });
      if (controller.signal.aborted) return { reason: "cancelled", text: "" };
      const outputValidator = req.outputSchema ? compileSchema(req.outputSchema) : undefined;
      const queryOptions = await this.baseOptions(auth, this.context!.dataDir, cwd, controller, req, effortUsed);
      let attempt = this.attemptFromPrepared(prepared);
      let attemptResult: AttemptResult;
      const resumeProgress = { hasOutputOrToolCall: false };
      try {
        attemptResult = await this.runAttempt(attempt, queryOptions, req, options, controller.signal, effortUsed, outputValidator, resumeProgress);
      } catch (error) {
        if (!attempt.resume || controller.signal.aborted || !isResumeFailure(error)) throw error;
        if (resumeProgress.hasOutputOrToolCall) {
          throw new ClaudeCodeError("provider_error", "The resumed Claude session failed after producing output; the request was not retried.", false, "resume_fallback_unsafe");
        }
        const fallback = await prepared.fallback();
        attempt = { content: fallback.content, ...(fallback.sessionId ? { sessionId: fallback.sessionId } : {}) };
        attemptResult = await this.runAttempt(attempt, queryOptions, req, options, controller.signal, effortUsed, outputValidator, { hasOutputOrToolCall: false });
      }

      if (attemptResult.result.reason === "stop" || attemptResult.result.reason === "length") {
        const nativeId = attemptResult.nativeSessionId ?? attempt.resume ?? attempt.sessionId;
        if (nativeId) await prepared.commit(nativeId, attemptResult.result.usage?.contextTokens);
      }
      return attemptResult.result;
    } finally {
      options.signal?.removeEventListener("abort", abort);
      this.activeControllers.delete(controller);
      if (prepared) await prepared.close().catch(() => undefined);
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
    runOptions: InferenceRunOptions,
    signal: AbortSignal,
    effortUsed: ReasoningEffort | undefined,
    outputValidator: ((value: unknown) => boolean) | undefined,
    progress: { hasOutputOrToolCall: boolean },
  ): Promise<AttemptResult> {
    if (signal.aborted) return { result: { reason: "cancelled", text: "" } };
    const allowedNativeTools = req.allowNativeTools === true ? this.config.nativeTools ?? [] : [];
    const toolSpecs = runOptions.tools?.list() ?? [];
    const emit = (event: InferenceStreamEvent) => {
      if (["text_delta", "reasoning_delta", "tool_call_start", "tool_call_end"].includes(event.type)) progress.hasOutputOrToolCall = true;
      safeCallback(runOptions.onEvent, event);
    };
    const server = makeToolServer(runOptions.tools, emit, signal, toolSpecs);
    const queryOptions: Options = {
      ...baseOptions,
      ...(attempt.resume ? { resume: attempt.resume } : {}),
      ...(attempt.sessionId ? { sessionId: attempt.sessionId } : {}),
      ...(server ? { mcpServers: { windline: server } } : {}),
      tools: allowedNativeTools,
      allowedTools: [...windlineToolNames(toolSpecs), ...allowedNativeTools],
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
          if (assistant.error) {
            sdkAssistantError = assistant.error;
            sdkAssistantErrorMessage = assistant;
          }
          if (assistant.parent_tool_use_id === null && Array.isArray(assistant.message.content) && assistant.message.content.some((block) => {
            const type = (block as unknown as Record<string, unknown>).type;
            return type === "text" || type === "thinking" || type === "tool_use";
          })) progress.hasOutputOrToolCall = true;
          const contextTokens = contextTokensFromAssistant(assistant);
          if (contextTokens !== undefined) currentContextTokens = contextTokens;
          partialUsage = usageFromRaw(assistant.message.usage, currentContextTokens) ?? partialUsage;
          this.handleAssistantTools(assistant, allowedNativeTools, nativeCalls, emit);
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
      this.activeQueries.delete(query);
      query.close();
    }

    if (signal.aborted) {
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
    if (sdkResult.subtype !== "success" || sdkResult.is_error) {
      const usage = sdkUsage(sdkResult, currentContextTokens);
      const resultStatus = (sdkResult as unknown as Record<string, unknown>).api_error_status;
      const mapped = errorForSdkFailure({
        code: sdkAssistantError ?? (sdkResult.subtype === "success" ? "unknown" : sdkResult.subtype),
        status: typeof resultStatus === "number" ? resultStatus : undefined,
        message: findStructuredOutputError(sdkResult, sdkAssistantErrorMessage),
        signalAborted: signal.aborted,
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

    let text = textParts.join("");
    if (typeof sdkResult.result === "string") text = sdkResult.result;
    const usage = sdkUsage(sdkResult, currentContextTokens);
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
    return { result, ...(nativeSessionId ? { nativeSessionId } : {}) };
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
    allowedNativeTools: string[],
    active: Map<string, { name: string; input: unknown }>,
    callback: InferenceRunOptions["onEvent"],
  ): void {
    if (message.parent_tool_use_id !== null || !Array.isArray(message.message.content)) return;
    for (const content of message.message.content as unknown as Record<string, unknown>[]) {
      if (content.type !== "tool_use" || typeof content.name !== "string" || typeof content.id !== "string") continue;
      const name = content.name;
      if (name.startsWith("mcp__windline__") || name === "StructuredOutput" || !allowedNativeTools.includes(name)) continue;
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

  private async getModels(auth: AuthResolution, signal?: AbortSignal): Promise<ModelInfo[]> {
    if (this.modelCache && this.modelCache.authKey === auth.fingerprint && Date.now() - this.modelCache.loadedAt < 60_000) return this.modelCache.models;
    const options = await this.baseOptions(auth, this.context!.dataDir, this.context!.dataDir, undefined);
    const models = await fetchModels((params) => this.trackQuery(params), options, signal, (query) => this.activeQueries.delete(query));
    this.modelCache = { loadedAt: Date.now(), authKey: auth.fingerprint, models };
    return models;
  }

  private async baseOptions(
    auth: AuthResolution,
    dataDir: string,
    cwd: string,
    controller: AbortController | undefined,
    req?: InferenceRunRequest,
    effortUsed?: ReasoningEffort,
  ): Promise<Options> {
    const configDir = auth.configDir;
    const tmpDir = join(dataDir, "scratch", "tmp");
    const extraEnv = { ...auth.environment };
    if (req?.maxOutputTokens !== undefined) extraEnv.CLAUDE_CODE_MAX_OUTPUT_TOKENS = String(req.maxOutputTokens);
    const env = minimalEnvironment(configDir, tmpDir, {
      ...extraEnv,
      XDG_CONFIG_HOME: join(dataDir, "scratch", "xdg-config"),
      XDG_CACHE_HOME: join(dataDir, "scratch", "xdg-cache"),
      XDG_DATA_HOME: join(dataDir, "scratch", "xdg-data"),
    });
    const nativeToolsAllowed = req?.allowNativeTools === true ? this.config.nativeTools ?? [] : [];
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
      tools: nativeToolsAllowed,
      allowedTools: [...nativeToolsAllowed],
      systemPrompt: { type: "custom", prompt: req?.systemPrompt ?? "", snapshot: false },
      settings: {
        autoCompactEnabled: false,
        idleCompaction: false,
        fastMode: req?.fast === true,
      },
      settingsDelivery: "initialize",
      model: req?.model,
      ...(effortUsed ? { effort: effortUsed } : {}),
      ...(req?.outputSchema ? { outputFormat: { type: "json_schema", schema: normalizeOutputSchema(req.outputSchema) } } : {}),
      includePartialMessages: true,
      verbatimPrompts: true,
      persistSession: Boolean(req?.handoff),
      pathToClaudeCodeExecutable: this.config.claudePath || "claude",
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
