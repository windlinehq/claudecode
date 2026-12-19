import { afterEach, expect, it } from "bun:test";
import { access, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ConfigRecord, PluginContext } from "@windline/sdk";
import plugin from "../src/index.js";
import { validateClaudeCodeConfig } from "../src/config.js";

const roots: string[] = [];

afterEach(async () => {
  await plugin.unload();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

function makeContext(dataDir: string, initial: ConfigRecord): { context: PluginContext; commit(next: ConfigRecord): void } {
  let values = initial;
  const listeners = new Set<(next: ConfigRecord, previous: ConfigRecord) => void | Promise<void>>();
  const config = {
    get: () => values,
    onChange: (listener: (next: ConfigRecord, previous: ConfigRecord) => void | Promise<void>) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    onInvalidate: () => () => undefined,
    invalidate: () => undefined,
  };
  const context = {
    name: "windline-claudecode",
    dataDir,
    missingWantedScopes: [],
    config,
    scopes: { providers: () => [], call: async () => undefined, as: () => undefined },
    permissions: { check: () => ({ allowed: true }) },
    tokens: { verifyDelegation: () => undefined },
    log: () => undefined,
    emit: async () => ({ cancelled: false, cancels: [], errors: [] }),
  } as unknown as PluginContext;
  return {
    context,
    commit(next) {
      validateClaudeCodeConfig(next);
      const previous = values;
      values = next;
      for (const listener of listeners) void listener(next, previous);
    },
  };
}

it("exposes only user-editable config fields and config permissions", async () => {
  const manifest = JSON.parse(await readFile(new URL("../windline.json", import.meta.url), "utf8")) as {
    provides: string[];
    permissions: string[];
    config: { properties: Record<string, { "x-windline"?: { editable?: boolean } }> };
  };
  const editable = Object.entries(manifest.config.properties)
    .filter(([, schema]) => schema["x-windline"]?.editable === true)
    .map(([name]) => name);

  expect(manifest.provides).toEqual(["inference@1"]);
  expect(manifest.permissions).toContain("config.plugins.windline-claudecode.read");
  expect(manifest.permissions).toContain("config.plugins.windline-claudecode.write");
  expect(manifest.permissions.some((permission) => permission.startsWith("settings."))).toBe(false);
  expect(editable).toEqual([
    "systemPromptMode", "disableClaudeCodeTools", "disabledNativeTools", "handoffTokenCap", "sessionCacheTtlDays",
  ]);
  for (const key of ["claudePath", "apiKey", "apiKeySecret", "apiKeyEnv", "authTokenEnv", "oauthTokenEnv", "baseUrl", "enabled", "nativeTools", "disabledTools", "allowBackgroundTasks", "showDiscoveredSkills"]) {
    expect(manifest.config.properties[key]?.["x-windline"]?.editable).not.toBe(true);
  }
});

it("keeps operator allowlists out of editable config and hides excluded choices", async () => {
  expect(() => validateClaudeCodeConfig({
    nativeTools: ["Read", "Write"], disabledTools: ["Write"], disabledNativeTools: ["Read"],
  })).not.toThrow();
  expect(() => validateClaudeCodeConfig({ nativeTools: ["Read"], disabledTools: ["Read"], disabledNativeTools: ["Read"] }))
    .not.toThrow();
  expect(() => validateClaudeCodeConfig({ apiKeyEnv: "ANTHROPIC_API_KEY", apiKey: "hidden" }))
    .toThrow("Configure only one Claude Code authentication source.");

  const root = await mkdtemp(join(tmpdir(), "windline-claudecode-config-"));
  roots.push(root);
  const { context } = makeContext(join(root, "plugin-data"), {
    apiKey: "must-not-appear-in-config-details",
    nativeTools: ["Read", "Write"],
    disabledTools: ["Write"],
  });
  await plugin.init(context);
  await expect(access(join(root, "plugin-data", "settings.json"))).rejects.toMatchObject({ code: "ENOENT" });
  const description = await plugin.config!.describe!({
    values: { disabledNativeTools: ["Bash"] },
    userId: "config-test-user",
  });

  expect(description.options?.availableNativeTools?.map((option) => option.value)).toEqual(["Read"]);
  expect(JSON.stringify(description)).not.toContain("must-not-appear-in-config-details");
  expect(JSON.stringify(description)).not.toContain("Write");
});

it("applies committed config updates through the runtime listener", async () => {
  const root = await mkdtemp(join(tmpdir(), "windline-claudecode-config-"));
  roots.push(root);
  const initial: ConfigRecord = {
    baseUrl: "http://localhost:43121",
    nativeTools: ["Read", "Skill"],
    disabledTools: ["Skill"],
    handoffTokenCap: 24_000,
    sessionCacheTtlDays: 7,
    systemPromptMode: "custom",
  };
  const { context, commit } = makeContext(join(root, "plugin-data"), initial);
  await plugin.init(context);

  const updated = {
    ...initial,
    disabledNativeTools: ["Read"],
    handoffTokenCap: 12_000,
    sessionCacheTtlDays: 14,
    systemPromptMode: "claude_code",
  };
  validateClaudeCodeConfig(updated);
  commit(updated);
  const capabilities = await Object.getOwnPropertyDescriptor(plugin.scopes!["inference@1"], "getCapabilities")!.value({ caller: "config-test" });
  expect(capabilities.nativeToolsDisabled).toBe(true);
});
