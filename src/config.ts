import { BUILTIN_TOOL_NAMES } from "@anthropic-ai/claude-agent-sdk";
import type { ConfigDetails, ConfigExtension, ConfigRecord } from "@windline/sdk";
import type { ClaudeCodeConfig } from "./auth.js";

const TOOL_NAME = /^[A-Za-z0-9_-]{1,64}$/;
const AUTH_FIELDS = ["oauthTokenEnv", "authTokenEnv", "apiKeyEnv", "apiKeySecret", "apiKey"] as const;

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

/** Validate cross-field constraints for config.toml before Core commits or reloads it. */
export function validateClaudeCodeConfig(values: ConfigRecord): void {
  const config = values as ClaudeCodeConfig;

  const authSources = AUTH_FIELDS.filter((key) => config[key] !== undefined && config[key] !== "");
  if (authSources.length > 1) {
    throw new TypeError("Configure only one Claude Code authentication source.");
  }

  for (const key of ["enabled", "disableClaudeCodeTools", "allowBackgroundTasks", "showDiscoveredSkills"] as const) {
    if (config[key] !== undefined && typeof config[key] !== "boolean") {
      throw new TypeError(`${key} must be a boolean.`);
    }
  }

  for (const [key, names] of [
    ["nativeTools", config.nativeTools],
    ["disabledTools", config.disabledTools],
    ["disabledNativeTools", config.disabledNativeTools],
  ] as const) {
    if (names === undefined) continue;
    if (!isStringArray(names) || names.some((name) => !TOOL_NAME.test(name))) {
      throw new TypeError(`${key} must contain valid Claude Code tool names.`);
    }
    if (new Set(names).size !== names.length) throw new TypeError(`${key} must not contain duplicates.`);
  }

  if (config.handoffTokenCap !== undefined &&
      (!Number.isSafeInteger(config.handoffTokenCap) || config.handoffTokenCap < 1_024 || config.handoffTokenCap > 64_000)) {
    throw new TypeError("handoffTokenCap must be an integer from 1,024 to 64,000 tokens.");
  }
  if (config.sessionCacheTtlDays !== undefined &&
      (!Number.isSafeInteger(config.sessionCacheTtlDays) || config.sessionCacheTtlDays < 1 || config.sessionCacheTtlDays > 365)) {
    throw new TypeError("sessionCacheTtlDays must be an integer from 1 to 365 days.");
  }
  if (config.systemPromptMode !== undefined && config.systemPromptMode !== "custom" && config.systemPromptMode !== "claude_code") {
    throw new TypeError("systemPromptMode must be custom or claude_code.");
  }

}

export function configDetails(nativeTools: readonly string[]): ConfigDetails {
  return {
    options: {
      availableNativeTools: nativeTools.map((name) => ({ value: name, label: name })),
    },
  };
}

/** Runtime additions to the manifest schema. Options come from active operator policy. */
export function configExtension(getNativeTools: () => readonly string[]): ConfigExtension {
  return {
    validate: validateClaudeCodeConfig,
    describe: (_query) => configDetails(getNativeTools()),
  };
}
