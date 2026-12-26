import {
  type InferenceScopeProvider,
  type PluginContext,
  type PluginRunInvocation,
} from "@windline/sdk";
import { authStatus, runAuthCommand } from "./auth.js";
import { claudeCodeCliDoc, registerCli } from "./cli.js";
import { runSetup } from "./setup.js";
import { configExtension } from "./config.js";
import { ClaudeCodeRuntime } from "./runtime.js";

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

const methodNames = ["getCapabilities", "listModels", "run"] as const satisfies ReadonlyArray<keyof InferenceScopeProvider>;
let runtime: ClaudeCodeRuntime | undefined;

const scopeDescriptors = new Map<string, PropertyDescriptor>(
  methodNames.map((method) => [
    method,
    {
      configurable: true,
      enumerable: true,
      value: (...args: unknown[]) => {
        if (!runtime) throw new Error("windline-claudecode has not finished initializing.");
        const implementation = runtime.scope()[method] as (...values: unknown[]) => unknown;
        return implementation(...args);
      },
    },
  ]),
);

const inferenceScope = new Proxy(Object.create(null) as InferenceScopeProvider, {
  ownKeys: () => [...methodNames],
  getOwnPropertyDescriptor(_target, property) {
    return typeof property === "string" ? scopeDescriptors.get(property) : undefined;
  },
});

export default {
  config: configExtension(() => runtime?.configOptionNames() ?? []),
  scopes: { "inference@1": inferenceScope },
  editableFields: inferenceEditableFields,
  eventSchemas: inferenceEventSchemas,
  async init(context: PluginContext): Promise<void> {
    const opened = new ClaudeCodeRuntime();
    await opened.open(context);
    runtime = opened;
  },
  async unload(): Promise<void> {
    await runtime?.close();
    runtime = undefined;
  },
  async run(invocation: PluginRunInvocation): Promise<number> {
    const current = runtime;
    if (!current) {
      console.error("windline-claudecode has not finished initializing.");
      return 1;
    }
    const { context, args, cli } = invocation;
    const status = () => current.login.use(() => authStatus(context, context.config.get()), "status");
    const login = async () => {
      await current.login.use(async () => {
        await runAuthCommand(context, context.config.get(), "login");
        return 0;
      }, "login");
    };
    const runCli = registerCli(context, {
      status,
      login,
      logout: () => current.login.use(async () => { await runAuthCommand(context, context.config.get(), "logout"); return 0; }, "logout").then(() => {}),
      models: () => current.login.use(() => current.cliModels(), "models"),
      migrateSecrets: () => current.login.use(async () => 0, "migrate-secrets").then(() => {}),
    }, params => runSetup(invocation, params, claudeCodeCliDoc, {
      signedIn: async () => (await status()).isolatedLogin === true,
      login,
    }));
    return runCli(args, cli);
  },
};
