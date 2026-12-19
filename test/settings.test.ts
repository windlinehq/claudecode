import { afterEach, expect, it } from "bun:test";
import { mkdtemp, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { InferenceScopeProvider, PluginContext, SettingInput, SettingsItem, SettingsScopeProvider } from "@windline/sdk";
import plugin from "../src/index.js";

const roots: string[] = [];

afterEach(async () => {
  await plugin.unload();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

function findInput(items: SettingsItem[], id: string): SettingInput | undefined {
  for (const item of items) {
    if (item.kind === "input" && item.id === id) return item;
    if (item.kind === "group") {
      const found: SettingInput | undefined = findInput(item.items, id);
      if (found) return found;
    }
  }
  return undefined;
}

function callableSettings(scope: SettingsScopeProvider): SettingsScopeProvider {
  return Object.fromEntries(Object.keys(scope).map((name) => [name, Object.getOwnPropertyDescriptor(scope, name)?.value])) as SettingsScopeProvider;
}

function callableInference(scope: InferenceScopeProvider): InferenceScopeProvider {
  return Object.fromEntries(Object.keys(scope).map((name) => [name, Object.getOwnPropertyDescriptor(scope, name)?.value])) as InferenceScopeProvider;
}

it("persists committed settings on restart and gates only new inference runs", async () => {
  const root = await mkdtemp(join(tmpdir(), "windline-claudecode-settings-"));
  roots.push(root);
  const context = {
    name: "windline-claudecode",
    config: { handoffTokenCap: 24_000, nativeTools: ["Read", "Write"], disabledTools: ["Write"] },
    dataDir: join(root, "plugin-data"),
    permissions: { check: () => ({ allowed: true }) },
    tokens: { verifyDelegation: () => ({ userId: "settings-test-user", permissions: ["settings.providers.*"] }) },
    scopes: { providers: () => [], call: async () => undefined, as: () => undefined },
    emit: async () => ({ cancelled: false, cancels: [], errors: [] }),
  } as unknown as PluginContext;
  await plugin.init(context);

  const call = { caller: "settings-test" };
  const settings = callableSettings(plugin.scopes["settings@1"] as SettingsScopeProvider);
  const inference = callableInference(plugin.scopes["inference@1"] as InferenceScopeProvider);
  const opened = await settings.open(call, { delegation: "settings-proof" });
  expect(opened.ok).toBe(true);
  if (!opened.ok) return;

  const inputId = "disableClaudeCodeTools";
  expect(findInput(opened.snapshot.items, inputId)).toMatchObject({ mode: "live", type: "boolean", value: false });
  const changed = await settings.change(call, {
    sessionId: opened.snapshot.sessionId, delegation: "settings-proof", revision: opened.snapshot.revision,
    inputId, mode: "live", op: "set", value: true,
  });
  expect(changed.ok).toBe(true);
  if (!changed.ok) return;
  expect(changed.snapshot.dirty).toEqual([]);
  expect(await inference.getCapabilities(call)).toMatchObject({ nativeToolsDisabled: true, unmediatedNativeTools: [] });

  const staged = await settings.change(call, {
    sessionId: opened.snapshot.sessionId,
    delegation: "settings-proof",
    revision: changed.snapshot.revision,
    inputId: "handoffTokenCap",
    mode: "configured",
    op: "set",
    value: 12_288,
  });
  expect(staged.ok).toBe(true);
  if (!staged.ok) return;
  expect(staged.snapshot.dirty).toEqual(["handoffTokenCap"]);

  const saved = await settings.save(call, {
    sessionId: staged.snapshot.sessionId,
    delegation: "settings-proof",
    revision: staged.snapshot.revision,
  });
  expect(saved.ok).toBe(true);
  if (!saved.ok) return;
  expect(findInput(saved.snapshot.items, "handoffTokenCap")?.value).toBe(12_288);
  expect((await stat(context.dataDir)).mode & 0o777).toBe(0o700);
  expect((await stat(join(context.dataDir, "settings.json"))).mode & 0o777).toBe(0o600);

  await plugin.unload();
  await plugin.init(context);
  const afterRestart = await settings.open(call, { delegation: "settings-proof" });
  expect(afterRestart.ok).toBe(true);
  if (!afterRestart.ok) return;
  expect(findInput(afterRestart.snapshot.items, inputId)?.value).toBe(true);
  expect(findInput(afterRestart.snapshot.items, "handoffTokenCap")?.value).toBe(12_288);

  const cleared = await settings.change(call, {
    sessionId: afterRestart.snapshot.sessionId,
    delegation: "settings-proof",
    revision: afterRestart.snapshot.revision,
    inputId: "handoffTokenCap",
    mode: "configured",
    op: "clear",
  });
  expect(cleared.ok).toBe(true);
  if (!cleared.ok) return;
  const reset = await settings.save(call, {
    sessionId: cleared.snapshot.sessionId,
    delegation: "settings-proof",
    revision: cleared.snapshot.revision,
  });
  expect(reset.ok).toBe(true);
  if (!reset.ok) return;
  expect(findInput(reset.snapshot.items, "handoffTokenCap")?.value).toBe(24_000);

  const disabled = await settings.change(call, {
    sessionId: reset.snapshot.sessionId,
    delegation: "settings-proof",
    revision: reset.snapshot.revision,
    inputId: "enabled",
    mode: "live",
    op: "set",
    value: false,
  });
  expect(disabled.ok).toBe(true);
  await plugin.unload();
  await plugin.init(context);
  const afterLiveRestart = await settings.open(call, { delegation: "settings-proof" });
  expect(afterLiveRestart.ok).toBe(true);
  if (!afterLiveRestart.ok) return;
  expect(findInput(afterLiveRestart.snapshot.items, "enabled")?.value).toBe(false);
  expect(await inference.getCapabilities(call)).toMatchObject({ provider: "windline-claudecode" });
  const result = await inference.run(call, {
    model: "claude-haiku-5-5",
    messages: [{ id: "settings-input", role: "user", parts: [{ type: "text", text: "hello" }] }],
  });
  expect(result.reason).toBe("error");
  expect(result.error?.code).toBe("provider_unavailable");
  const enabledReset = await settings.change(call, {
    sessionId: afterLiveRestart.snapshot.sessionId,
    delegation: "settings-proof",
    revision: afterLiveRestart.snapshot.revision,
    inputId: "enabled",
    mode: "live",
    op: "clear",
  });
  expect(enabledReset.ok).toBe(true);
  if (!enabledReset.ok) return;
  expect(findInput(enabledReset.snapshot.items, "enabled")?.value).toBe(true);
  const restoredTools = await settings.change(call, {
    sessionId: enabledReset.snapshot.sessionId, delegation: "settings-proof", revision: enabledReset.snapshot.revision,
    inputId, mode: "live", op: "clear",
  });
  expect(restoredTools.ok).toBe(true);
  if (!restoredTools.ok) return;
  expect(findInput(restoredTools.snapshot.items, inputId)?.value).toBe(false);
  const normal = await inference.getCapabilities(call);
  expect(normal.nativeToolsDisabled).toBe(false);
  expect(normal.unmediatedNativeTools.map(tool => tool.name)).toEqual(["Read"]);
});

it("commits tool and session settings together and honors configured exclusions after restart", async () => {
  const root = await mkdtemp(join(tmpdir(), "windline-claudecode-settings-"));
  roots.push(root);
  const context = {
    name: "windline-claudecode",
    config: { handoffTokenCap: 24_000, nativeTools: ["Read", "Write", "Skill"], disabledTools: ["Write"] },
    dataDir: join(root, "plugin-data"),
    permissions: { check: () => ({ allowed: true }) },
    tokens: { verifyDelegation: () => ({ userId: "settings-test-user", permissions: ["settings.providers.*"] }) },
    scopes: { providers: () => [], call: async () => undefined, as: () => undefined },
    emit: async () => ({ cancelled: false, cancels: [], errors: [] }),
  } as unknown as PluginContext;
  await plugin.init(context);

  const call = { caller: "settings-test" };
  const settings = callableSettings(plugin.scopes["settings@1"] as SettingsScopeProvider);
  const inference = callableInference(plugin.scopes["inference@1"] as InferenceScopeProvider);
  const delegation = "settings-proof";
  const opened = await settings.open(call, { delegation });
  if (!opened.ok) throw new Error("Failed to open settings.");
  let { snapshot } = opened;
  const { sessionId } = snapshot;
  expect(findInput(snapshot.items, "native.Write")).toBeUndefined();
  const invalid = await settings.change(call, {
    sessionId, delegation, revision: snapshot.revision, inputId: "sessionCacheTtlDays", mode: "configured", op: "set", value: 0,
  });
  expect(invalid.ok).toBe(false);
  const changes = [
    ["sessionCacheTtlDays", 7],
    ["native.Read", false], ["showDiscoveredSkills", true], ["allowBackgroundTasks", false],
    ["systemPromptMode", "claude_code"],
  ] as const;
  const initial = await inference.getCapabilities(call);
  for (const [inputId, value] of changes) {
    const changed = await settings.change(call, {
      sessionId, delegation, revision: snapshot.revision, inputId, mode: "configured", op: "set", value,
    });
    if (!changed.ok) throw new Error(`Failed to stage ${inputId}.`);
    snapshot = changed.snapshot;
  }
  expect(await inference.getCapabilities(call)).toEqual(initial);
  const saved = await settings.save(call, { sessionId, delegation, revision: snapshot.revision });
  expect(saved.ok).toBe(true);
  await plugin.unload();
  await plugin.init(context);
  const restored = await settings.open(call, { delegation });
  if (!restored.ok) throw new Error("Failed to reopen settings.");
  for (const [inputId, value] of changes) expect(findInput(restored.snapshot.items, inputId)?.value).toBe(value);
  const capabilities = await inference.getCapabilities(call);
  expect(capabilities.unmediatedNativeTools.map(tool => tool.name)).toEqual(["Skill"]);
});
