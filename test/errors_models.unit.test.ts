import { describe, expect, it } from "bun:test";
import type { Options, Query, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import { toInferenceError, errorForSdkFailure, isResumeFailure, ClaudeCodeError } from "../src/errors.js";
import { fetchModels, mapModels, type QueryFactory } from "../src/models.js";

const sdkModels = [{ value: "claude-sonnet-5", displayName: "Claude Sonnet", supportedEffortLevels: ["low", "high"] }];

describe("Claude Code model catalog and errors", () => {
  it("maps SDK models and always includes Haiku 5.5", () => {
    const models = mapModels(sdkModels as never);
    expect(models.map(({ id }) => id)).toEqual(["claude-sonnet-5", "claude-haiku-5-5"]);
    expect(models[0]?.efforts).toEqual(["low", "high"]);
    expect(models[1]?.contextWindow).toBe(1_000_000);
    expect(models.every((model) => model.provider === "windline-claudecode" && model.supportsStreaming)).toBe(true);
  });

  it("uses a closed, sanitized error mapping", () => {
    const error = errorForSdkFailure({ code: "rate_limit_error", status: 429, message: "api key=never-show-this" });
    expect(error.code).toBe("rate_limit");
    expect(error.retryable).toBe(true);
    expect(JSON.stringify(error)).not.toContain("never-show-this");
    expect(toInferenceError(new Error("private stderr text")).message).not.toContain("private stderr text");
    expect(isResumeFailure(new Error("Could not resume session file"))).toBe(true);
    expect(isResumeFailure(new Error("No conversation found with session ID 123"))).toBe(true);
    expect(isResumeFailure(new ClaudeCodeError("provider_error", "Resume failed after output.", false, "resume_fallback_unsafe"))).toBe(false);
    expect(toInferenceError(Object.assign(new Error("The input history cannot fit."), {
      name: "InferenceError",
      code: "context_overflow",
      retryable: false,
    }))).toMatchObject({ code: "context_overflow", retryable: false });
    expect(errorForSdkFailure({ code: "authentication_failed", status: 401 }).code).toBe("auth");
    expect(errorForSdkFailure({ code: "authentication_failed", status: 401, message: "permission denied" }).code).toBe("auth");
    expect(errorForSdkFailure({ code: "rate_limit", status: 429 }).code).toBe("rate_limit");
    expect(errorForSdkFailure({ code: "server_error", status: 500 }).retryable).toBe(true);
    expect(errorForSdkFailure({
      code: "authentication_failed",
      status: 403,
      message: "API Error: 403 upstream error (permission_denied): Your request was blocked by our content policy.",
    }).code).toBe("permission_denied");
    expect(errorForSdkFailure({ code: "invalid_request", message: "prompt is too long" }).code).toBe("context_overflow");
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
    expect(models.some((model) => model.id === "claude-haiku-5-5")).toBe(true);
  });
});
