import { describe, expect, it } from "bun:test";
import type { Options, Query, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import { toInferenceError, errorForSdkFailure, isResumeFailure, ClaudeCodeError } from "../src/errors.js";
import { fetchModels, mapModels, type QueryFactory } from "../src/models.js";
import { compileSchema, normalizeOutputSchema, validateRequest } from "../src/validation.js";

const sdkModels = [{ value: "claude-sonnet-5", displayName: "Claude Sonnet", supportedEffortLevels: ["low", "high"] }];

describe("Claude Code model catalog and errors", () => {
  it("maps SDK models and always includes Haiku 5.5", () => {
    const models = mapModels(sdkModels as never);
    expect(models.map(({ id }) => id)).toEqual(["claude-sonnet-5", "claude-haiku-5-5"]);
    expect(models[0]?.efforts).toEqual(["low", "high"]);
    expect(models[1]?.contextWindow).toBe(1_000_000);
    expect(models.every((model) => model.provider === "windline-claudecode" && model.supportsStreaming)).toBe(true);
    const adaptive = mapModels([{ value: "claude-opus-5", displayName: "Claude Opus", supportsAdaptiveThinking: true }] as never);
    expect(adaptive[0]?.metadata?.supportsAdaptiveThinking).toBe(true);
  });

  it("labels SDK aliases with their current versions and hides default", () => {
    const models = mapModels([
      { value: "default", displayName: "Default", resolvedModel: "claude-opus-5-5" },
      { value: "opus", displayName: "Opus", resolvedModel: "claude-opus-5-5" },
      { value: "fable", displayName: "Fable", resolvedModel: "claude-fable-5" },
      { value: "sonnet[1m]", displayName: "Sonnet", resolvedModel: "claude-sonnet-6-20261201" },
      { value: "haiku", displayName: "Haiku", resolvedModel: "claude-haiku-5-5" },
      { value: "custom", displayName: "Custom" },
    ] as never);
    expect(models.map(({ id, label }) => [id, label])).toEqual([
      ["opus", "Claude Opus 5.5"],
      ["fable", "Claude Fable 5"],
      ["sonnet[1m]", "Claude Sonnet 6 (1M context)"],
      ["haiku", "Claude Haiku 5.5"],
      ["custom", "Custom"],
    ]);
  });

  it("uses a closed, sanitized error mapping", () => {
    const error = errorForSdkFailure({ code: "rate_limit_error", status: 429, message: "api key=never-show-this" });
    expect(error.code).toBe("rate_limit");
    expect(error.retryable).toBe(true);
    expect(JSON.stringify(error)).not.toContain("never-show-this");
    expect(toInferenceError(new Error("private stderr text")).message).not.toContain("private stderr text");
    expect(isResumeFailure(new Error("Could not resume session file"))).toBe(true);
    expect(isResumeFailure(new Error("No conversation found with session ID 123"))).toBe(true);
    expect(isResumeFailure({
      type: "result", subtype: "success", is_error: true, result: "No conversation found with session ID 123",
    })).toBe(true);
    expect(isResumeFailure({
      type: "result", subtype: "success", is_error: false, result: "No conversation found with session ID 123",
    })).toBe(false);
    expect(isResumeFailure({
      type: "result", subtype: "error_during_execution", startup_failure_reason: "resume_target_not_found", errors: [],
    })).toBe(true);
    expect(isResumeFailure({
      type: "result", subtype: "error_during_execution", status: 403, errors: ["Session not found"],
    })).toBe(false);
    expect(isResumeFailure(new Error("Invalid JSONL session transcript: malformed parentUuid chain"))).toBe(true);
    expect(isResumeFailure(new ClaudeCodeError("provider_error", "Resume failed after output.", false, "resume_fallback_unsafe"))).toBe(false);
    expect(toInferenceError(Object.assign(new Error("The input history cannot fit."), {
      name: "InferenceError",
      code: "context_overflow",
      retryable: false,
    }))).toMatchObject({ code: "context_overflow", retryable: false });
    expect(errorForSdkFailure({ code: "authentication_failed", status: 401 }).code).toBe("auth");
    expect(errorForSdkFailure({ code: "authentication_failed", status: 401, message: "permission denied" }).code).toBe("auth");
    expect(errorForSdkFailure({ code: "authentication_failed", status: 403 }).code).toBe("permission_denied");
    expect(errorForSdkFailure({ code: "rate_limit", status: 429 }).code).toBe("rate_limit");
    expect(errorForSdkFailure({ code: "server_error", status: 500 }).retryable).toBe(true);
    expect(errorForSdkFailure({
      code: "authentication_failed",
      status: 403,
      message: "API Error: 403 upstream error (permission_denied): Your request was blocked by our content policy.",
    }).code).toBe("permission_denied");
    expect(errorForSdkFailure({ code: "invalid_request", message: "prompt is too long" }).code).toBe("context_overflow");
    expect(errorForSdkFailure({ code: "invalid_request", message: "prompt too long" }).code).toBe("context_overflow");
    expect(errorForSdkFailure({ terminalReason: "prompt_too_long" }).code).toBe("context_overflow");
    expect(errorForSdkFailure({ terminalReason: "image_error" }).code).toBe("invalid_request");
    for (const terminalReason of ["blocking_limit", "five_hour_line_reached", "rapid_refill_breaker"]) {
      expect(errorForSdkFailure({ terminalReason })).toMatchObject({ code: "rate_limit", retryable: true });
    }
    for (const code of ["permission_error", "access_denied", "forbidden"]) {
      expect(errorForSdkFailure({ code, status: 403 }).code).toBe("permission_denied");
    }
    expect(errorForSdkFailure({ startupFailureReason: "gateway_signin_required" }).code).toBe("auth");
    expect(errorForSdkFailure({ startupFailureReason: "provider_not_allowed" }).code).toBe("permission_denied");
    expect(errorForSdkFailure({ startupFailureReason: "proxy_invalid" }).code).toBe("invalid_request");
    expect(errorForSdkFailure({ startupFailureReason: "temp_dir_unusable" }).code).toBe("provider_unavailable");
    expect(errorForSdkFailure({ code: "ENOENT", message: "spawn failed" })).toMatchObject({ code: "provider_unavailable", retryable: true });
    expect(toInferenceError(Object.assign(new Error("spawn claude ENOENT"), { code: "ENOENT" }))).toMatchObject({
      code: "provider_unavailable",
      retryable: true,
    });
    expect(toInferenceError(Object.assign(new Error("forbidden"), { status: 403 })).code).toBe("permission_denied");
    expect(toInferenceError(Object.assign(new Error("unauthorized"), { status: 401 })).code).toBe("auth");
    for (const code of ["permission_error", "access_denied", "forbidden"]) {
      expect(errorForSdkFailure({ code }).code).toBe("permission_denied");
    }
    expect(isResumeFailure({
      subtype: "success", is_error: true, api_error_status: 403, result: "No conversation found with session ID",
    })).toBe(false);
  });

  it("normalizes draft 2020-12 schemas without changing field names or pointer escapes", () => {
    const normalized = normalizeOutputSchema({
      $schema: "https://json-schema.org/draft/2020-12/schema",
      type: "object",
      properties: {
        "$defs": { type: "string" },
        "$ref": { type: "string" },
        item: { $ref: "#/$defs/part~1name" },
      },
      $defs: { "part/name": { type: "string" } },
      dependentRequired: { first: ["second"] },
      dependencies: { first: ["third"] },
    });

    expect(normalized.properties).toEqual({
      "$defs": { type: "string" },
      "$ref": { type: "string" },
      item: { $ref: "#/definitions/part~1name" },
    });
    expect(normalized.definitions).toEqual({ "part/name": { type: "string" } });
    expect(normalized.dependencies).toEqual({ first: ["third", "second"] });
    expect(Object.hasOwn(normalized, "$defs")).toBe(false);
    expect(() => normalizeOutputSchema({ type: "object", dependentSchemas: { item: true } })).toThrow();
    expect(() => normalizeOutputSchema({ type: "object", unevaluatedProperties: false })).toThrow();
  });

  it("rewrites nested $defs pointers while preserving properties and escaped map names", () => {
    const normalized = normalizeOutputSchema({
      type: "object",
      properties: {
        "$defs": { type: "object" },
        item: { $defs: { "part/name": { type: "string" } } },
        nestedRef: { $ref: "#/properties/item/$defs/part~1name" },
        propertyRef: { $ref: "#/properties/$defs" },
      },
    });

    expect(normalized.properties).toMatchObject({
      item: { definitions: { "part/name": { type: "string" } } },
      nestedRef: { $ref: "#/properties/item/definitions/part~1name" },
      propertyRef: { $ref: "#/properties/$defs" },
    });
    const validate = compileSchema(normalized);
    expect(validate({ "$defs": {}, item: {}, nestedRef: "ok", propertyRef: {} })).toBe(true);
    expect(validate({ "$defs": {}, item: {}, nestedRef: 4, propertyRef: {} })).toBe(false);
  });

  it("compares normalized $defs and definitions entries before rejecting conflicts", () => {
    const normalized = normalizeOutputSchema({
      $defs: {
        item: {
          $defs: { inner: { type: "string" } },
          properties: { "$defs": { type: "number" } },
          $ref: "#/$defs/item/$defs/inner",
        },
      },
      definitions: {
        item: {
          definitions: { inner: { type: "string" } },
          properties: { "$defs": { type: "number" } },
          $ref: "#/definitions/item/definitions/inner",
        },
      },
    });

    expect(normalized.definitions).toMatchObject({
      item: {
        definitions: { inner: { type: "string" } },
        properties: { "$defs": { type: "number" } },
        $ref: "#/definitions/item/definitions/inner",
      },
    });
    expect(() => normalizeOutputSchema({
      $defs: { shared: { type: "string" } },
      definitions: { shared: { type: "number" } },
    })).toThrow("conflicting $defs and definitions");
  });

  it("rejects malformed tool registries as invalid requests", () => {
    const request = {
      model: "claude-haiku-5-5",
      messages: [{ id: "input", role: "user", parts: [{ type: "text", text: "hello" }] }],
    };
    expect(() => validateRequest(request, { tools: { list: undefined, call: async () => ({ content: [] }) } as never }))
      .toThrow("inference request is malformed");
    expect(() => validateRequest(request, { tools: { list: () => { throw new Error("bad registry"); }, call: async () => ({ content: [] }) } }))
      .toThrow("inference request is malformed");
  });

  it("accepts a caller-provided system prompt hash without imposing an adapter format", () => {
    expect(() => validateRequest({
      model: "claude-haiku-5-5",
      handoff: {
        version: 1,
        sessionId: "session",
        target: { provider: "windline-claudecode", model: "claude-haiku-5-5" },
        entries: [{
          id: "input",
          seq: 1,
          role: "user",
          kind: "message",
          status: "completed",
          parts: [{ type: "text", text: "hello" }],
          hash: "entry-hash",
          createdAt: 1,
        }],
        input: { fromEntryId: "input" },
        tools: [],
        systemPromptHash: "arbitrary-sdk-string",
      },
    })).not.toThrow();
  });

  it("closes model discovery and stops waiting when aborted", async () => {
    let closed = false;
    let abortDiscovery!: () => void;
    const factory: QueryFactory = ({ options }: { prompt: string | AsyncIterable<SDKUserMessage>; options: Options }) => {
      const query = {
        next: async () => ({ done: true, value: undefined }),
        return: async () => ({ done: true, value: undefined }),
        throw: async (error: unknown) => { throw error; },
        [Symbol.asyncIterator]() { return this; },
        supportedModels: () => new Promise<typeof sdkModels>((resolve) => {
          abortDiscovery = () => resolve(sdkModels);
          options.abortController?.signal.addEventListener("abort", abortDiscovery, { once: true });
        }),
        close() { closed = true; abortDiscovery?.(); },
      } as unknown as Query;
      return query;
    };
    const outer = new AbortController();
    const pending = fetchModels(factory, {} as Options, outer.signal);
    await Promise.resolve();
    outer.abort();
    const models = await pending;
    expect(closed).toBe(true);
    expect(models).toEqual([]);
  });
});
