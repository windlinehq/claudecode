import {
  createSettingsProvider,
  SETTINGS_EDITABLE_FIELDS,
  SETTINGS_EVENT_SCHEMAS,
  type InferenceScopeProvider,
  type PluginContext,
  type PluginRunInvocation,
  type SettingsItem,
  type SettingsScopeProvider,
} from "@windline/sdk";
import { authStatus, runAuthCommand } from "./auth.js";
import { registerCli } from "./cli.js";
import { ClaudeCodeRuntime } from "./runtime.js";
import { RuntimeSettingsStore, validateSettings } from "./settings-store.js";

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
    {
      kind: "input", id: "sessionCacheTtlDays", label: "Session cache lifetime", type: "number",
      mode: "configured", min: 1, max: 365, step: 1, unit: "days",
      description: "Remove expired session cache entries on future handoffs.",
      value: values.sessionCacheTtlDays, default: values.sessionCacheTtlDaysDefault,
    },
    {
      kind: "input", id: "systemPromptMode", label: "System prompt", type: "select", mode: "configured",
      description: "Choose whether to append Windline instructions to Claude Code’s built-in prompt.",
      options: [{ value: "custom", label: "Windline only" }, { value: "claude_code", label: "Claude Code and Windline" }],
      value: values.systemPromptMode, default: values.systemPromptModeDefault,
    },
    {
      kind: "input", id: "allowBackgroundTasks", label: "Allow background tasks", type: "boolean", mode: "configured",
      description: "Allow background execution during approved native runs.",
      value: values.allowBackgroundTasks, default: values.allowBackgroundTasksDefault,
      ...(!values.allowBackgroundTasksDefault ? { disabled: true, disabledReason: "Disabled in the provider configuration." } : {}),
    },
    {
      kind: "input", id: "showDiscoveredSkills", label: "Show discovered skills", type: "boolean", mode: "configured",
      description: "Share workspace and user skills with Claude Code on native runs with Skill enabled.",
      value: values.showDiscoveredSkills, default: values.showDiscoveredSkillsDefault,
      ...(!values.skillsAvailable ? { disabled: true, disabledReason: "The provider configuration disables skill discovery or the Skill tool." } : {}),
    },
  ] }, {
    kind: "group", id: "native", label: "Claude Code built-ins",
    description: "Choose tools for approved native runs. Disable Claude Code Tools takes precedence over these choices.",
    items: values.availableTools.map(name => ({
      kind: "input", type: "boolean", mode: "configured", id: `native.${name}`, label: name,
      value: values.nativeTools.includes(name), default: true,
    })),
  }];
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
    return current.login.cli(args, () => runCli(args));
  },
};
