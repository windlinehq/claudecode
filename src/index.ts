import {
  createSettingsProvider,
  SETTINGS_EDITABLE_FIELDS,
  SETTINGS_EVENT_SCHEMAS,
  type InferenceScopeProvider,
  type PluginContext,
  type PluginRunInvocation,
  type SettingsItem,
  type SettingsPatch,
  type SettingsScopeProvider,
} from "@windline/sdk";
import { authStatus, runAuthCommand } from "./auth.js";
import { registerCli } from "./cli.js";
import { ClaudeCodeRuntime } from "./runtime.js";
import { RuntimeSettingsStore } from "./settings-store.js";

const PROVIDER = "windline-claudecode";
const inferenceEditableFields = {
  "inference@1:RunStart": ["/model", "/effort", "/fast", "/maxOutputTokens"],
} as const;

const inferenceEventSchemas = {
  "inference@1:RunStart": {
    type: "object",
    properties: {
      provider: { type: "string", const: PROVIDER },
      runId: { type: "string" },
      caller: { type: "string", minLength: 1 },
      ownerUserId: { type: "string" },
      model: { type: "string", minLength: 1 },
      effort: { enum: ["low", "medium", "high", "xhigh", "max"] },
      fast: { type: "boolean" },
      maxOutputTokens: { type: "integer", minimum: 1 },
      messageCount: { type: "integer", minimum: 0 },
      hasSystemPrompt: { type: "boolean" },
      hasTools: { type: "boolean" },
      hasOutputSchema: { type: "boolean" },
      allowNativeTools: { type: "boolean" },
    },
    required: ["provider", "caller", "model", "messageCount", "hasSystemPrompt", "hasTools", "hasOutputSchema", "allowNativeTools"],
    additionalProperties: false,
  },
} as const;

const editableFields = { ...SETTINGS_EDITABLE_FIELDS, ...inferenceEditableFields } as const;
const eventSchemas = { ...SETTINGS_EVENT_SCHEMAS, ...inferenceEventSchemas } as const;

const methodNames = ["getCapabilities", "listModels", "run"] as const satisfies ReadonlyArray<keyof InferenceScopeProvider>;
const settingsMethodNames = ["open", "refresh", "change", "save", "discard", "action", "close"] as const satisfies ReadonlyArray<keyof SettingsScopeProvider>;
let runtime: ClaudeCodeRuntime | undefined;
let settings: ReturnType<typeof createSettingsProvider> | undefined;
let settingsStore: RuntimeSettingsStore | undefined;

const inferenceScope = new Proxy(Object.create(null) as InferenceScopeProvider, {
  ownKeys: () => [...methodNames],
  getOwnPropertyDescriptor(_target, property) {
    if (typeof property !== "string" || !methodNames.includes(property as typeof methodNames[number])) return undefined;
    return {
      configurable: true,
      enumerable: true,
      value: (...args: unknown[]) => {
        if (!runtime) throw new Error("windline-claudecode has not finished initializing.");
        const implementation = runtime.scope()[property as keyof InferenceScopeProvider] as (...values: unknown[]) => unknown;
        return implementation(...args);
      },
    };
  },
});

const settingsScope = new Proxy(Object.create(null) as SettingsScopeProvider, {
  ownKeys: () => [...settingsMethodNames],
  getOwnPropertyDescriptor(_target, property) {
    if (typeof property !== "string" || !settingsMethodNames.includes(property as typeof settingsMethodNames[number])) return undefined;
    return {
      configurable: true,
      enumerable: true,
      value: (...args: unknown[]) => {
        if (!runtime) throw new Error("windline-claudecode has not finished initializing.");
        if (!settings) throw new Error("windline-claudecode settings have not finished initializing.");
        const implementation = settings.scope[property as keyof SettingsScopeProvider] as (...values: unknown[]) => unknown;
        return implementation(...args);
      },
    };
  },
});

function settingsItems(): SettingsItem[] {
  const values = runtime!.settingsValues();
  return [{ kind: "group", id: "runtime", label: "Runtime", items: [
    { kind: "input", id: "handoffTokenCap", label: "Handoff history token cap", description: "Maximum history tokens included in new runs. Clearing restores the startup config or the 16,000-token default.", type: "number", mode: "configured", min: 1_024, max: 64_000, step: 1, unit: "tokens", value: values.handoffTokenCap, default: values.handoffTokenCapDefault },
    { kind: "input", id: "enabled", label: "Accept new inference runs", description: "Disabling rejects new inference calls. Active runs and model discovery continue.", type: "boolean", mode: "live", value: values.enabled, default: true },
    { kind: "input", id: "disableClaudeCodeTools", label: "Disable Claude Code Tools", description: "Hide Claude Code built-ins from new requests. Windline tools remain available.", type: "boolean", mode: "live", value: values.disableClaudeCodeTools, default: values.disableClaudeCodeToolsDefault, ...(values.disableClaudeCodeToolsDefault ? { disabled: true, disabledReason: "No native tools are enabled in the Claude Code configuration." } : {}) },
  ] }];
}

function validateSettings(patch: SettingsPatch) {
  const issues = [];
  for (const [id, value] of Object.entries(patch)) {
    if (id === "handoffTokenCap" && value !== undefined && (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1_024 || value > 64_000)) {
      issues.push({ inputId: id, message: "Use an integer from 1,024 to 64,000 tokens." });
    } else if ((id === "enabled" || id === "disableClaudeCodeTools") && value !== undefined && typeof value !== "boolean") {
      issues.push({ inputId: id, message: "Choose true or false." });
    } else if (id !== "handoffTokenCap" && id !== "enabled" && id !== "disableClaudeCodeTools") {
      issues.push({ inputId: id, message: "This setting is not supported." });
    }
  }
  return issues;
}

export default {
  scopes: { "inference@1": inferenceScope, "settings@1": settingsScope },
  editableFields,
  eventSchemas,
  async init(context: PluginContext): Promise<void> {
    const opened = new ClaudeCodeRuntime();
    await opened.open(context);
    const openedSettingsStore = await RuntimeSettingsStore.open(context.dataDir);
    opened.applySettings(openedSettingsStore.patch());
    runtime = opened;
    settingsStore = openedSettingsStore;
    settings = createSettingsProvider(context, {
      title: "Claude Code",
      items: settingsItems,
      validate: validateSettings,
      commit: async (patch) => {
        await settingsStore!.apply(patch);
        runtime!.applySettings(patch);
      },
    });
  },
  async unload(): Promise<void> {
    await settings?.dispose();
    settings = undefined;
    settingsStore = undefined;
    await runtime?.close();
    runtime = undefined;
  },
  async run(invocation: PluginRunInvocation): Promise<number> {
    const current = runtime;
    if (!current) {
      console.error("windline-claudecode has not finished initializing.");
      return 1;
    }
    const { context, args } = invocation;
    const runCli = registerCli(context, {
      status: () => authStatus(context, context.config),
      login: () => runAuthCommand(context, context.config, "login"),
      logout: () => runAuthCommand(context, context.config, "logout"),
      models: () => current.cliModels(),
    });
    return runCli(args);
  },
};
