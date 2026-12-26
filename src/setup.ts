import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { isAbsolute, join } from "node:path";
import { promisify } from "node:util";
import type { CliDocSpec, ConfigPatch, ConfigValue, PluginRunInvocation } from "@windline/sdk";
import { ClaudeCodeError } from "./errors.js";
import { AUTH_FIELDS } from "./auth.js";

type SetupInvocation = PluginRunInvocation & {
  readonly setupConfig?: { patch(input: ConfigPatch): Promise<void> };
};

type Actions = {
  signedIn(): Promise<boolean>;
  login(): Promise<void>;
};

const plugin = "claudecode";
const command = "windline plugin claudecode";
const binaryField = "claudePath";
const apiKeyVariable = "ANTHROPIC_API_KEY";
const verify = `Check authentication with ${command} status and available models with ${command} models.`;
const reload = `Run windline plugin reload ${plugin} if the runtime is running, or start the runtime when ready.`;
const guide = [
  `Run ${command} setup in a terminal to check the executable and set up authentication.`,
  `Install claude on PATH, or use windline config set ${plugin} ${binaryField} to enter an executable path.`,
  `For a subscription, run ${command} login in Windline's isolated profile after checking that no explicit credentials are configured.`,
  `For API access, use windline config set ${plugin} apiKeyEnv with a quoted variable name such as "${apiKeyVariable}", or set apiKeySecret to a quoted secret:<id>:<provider> reference. Supply the variable to the Windline runtime.`,
  `To move an existing isolated file-based login to Windline secrets, stop the runtime and run ${command} migrate-secrets.`,
  verify,
  reload,
];

const execute = promisify(execFile);

// A version check uses its own working directory and home and never prints CLI output.
async function checkBinary(binary: string, cwd: string): Promise<string | undefined> {
  const executable = Bun.which(binary, { cwd });
  if (!executable) return undefined;
  const home = await mkdtemp(join(tmpdir(), "windline-claudecode-version-"));
  try {
    const { stdout } = await execute(executable, ["--version"], {
      cwd: home,
      env: {
        PATH: process.env.PATH,
        SystemRoot: process.env.SystemRoot,
        HOME: home,
        USERPROFILE: home,
        TMPDIR: home,
        TEMP: home,
        TMP: home,
        CLAUDE_CONFIG_DIR: home,
      },
      maxBuffer: 4096,
      timeout: 5_000,
      killSignal: "SIGKILL",
    });
    const match = /^(\d{1,4})\.(\d{1,4})\.(\d{1,4}) \(Claude Code\)$/.exec(stdout.trim());
    if (!match) return undefined;
    const [major, minor, patch] = match.slice(1).map(Number) as [number, number, number];
    if (major < 2 || (major === 2 && (minor < 1 || (minor === 1 && patch < 327)))) return undefined;
    return match.slice(1).join(".");
  } catch {
    return undefined;
  } finally {
    await rm(home, { recursive: true, force: true });
  }
}

export async function runSetup(
  invocation: SetupInvocation,
  args: readonly string[],
  doc: CliDocSpec,
  actions: Actions,
): Promise<number> {
  const { cli, context, userId, setupConfig } = invocation;
  const json = args.length === 1 && args[0] === "--json";
  const guidance = json ? JSON.stringify({ guidance: guide }) : guide.join("\n");
  if (!cli) {
    if (args.length && !json) return 2;
    console.log(guidance);
    return 0;
  }
  const { io, prompts } = cli;
  if (args.length && !json) return cli.printUsageError("Check the arguments for setup.", doc, ["setup"]);
  if (json || !cli.interactive) {
    io.out(guidance);
    return 0;
  }
  if (userId !== "root") {
    io.err("Run setup from the local Windline CLI.");
    return 1;
  }

  try {
    const current = context.config.get();
    const configured = AUTH_FIELDS.filter(field => current[field] !== undefined);
    const patch: Record<string, ConfigValue> = {};
    const summary: string[] = [];
    const binaryChoice = await prompts.select("Which claude executable should Windline use?", [
      { value: "keep", label: current[binaryField] ? "Keep the configured executable" : "Use claude from PATH" },
      { value: "custom", label: "Use an absolute path to a trusted executable" },
      ...(current[binaryField] ? [{ value: "default" as const, label: "Use claude from PATH instead" }] : []),
      { value: "exit", label: "Exit" },
    ] as const);
    if (binaryChoice === "exit") return 0;
    if (binaryChoice === "custom") {
      const path = await prompts.text("Enter the executable's absolute path", {
        validate: value => isAbsolute(value) && !/[\x00-\x1f\x7f]/.test(value) ? undefined : "Enter an absolute path.",
      });
      if (path !== current[binaryField]) {
        patch[binaryField] = path;
        summary.push("Use the selected executable path.");
      }
    } else if (binaryChoice === "default") {
      patch[binaryField] = null;
      summary.push("Use claude from PATH.");
    }

    io.out(configured.length ? "An explicit credential source is configured." : "Windline uses an isolated login profile.");
    const auth = await prompts.select("How should Windline authenticate?", [
      { value: "subscription", label: "Use a Claude subscription" },
      { value: "keep", label: "Keep the current authentication settings" },
      { value: "env", label: "Use an API key environment variable" },
      { value: "secret", label: "Use a Windline API key secret reference" },
      { value: "exit", label: "Exit" },
    ] as const);
    if (auth === "exit") return 0;
    if (auth !== "keep" && configured.includes("apiKey")) {
      io.err(`A legacy plaintext key is configured. Remove it with windline config unset ${plugin} apiKey before switching authentication, or keep your current settings.`);
      return 1;
    }

    if (auth === "env") {
      const name = await prompts.text("Enter the variable name the Windline runtime will read", {
        defaultValue: apiKeyVariable,
        validate: value => /^[A-Za-z_][A-Za-z0-9_]*$/.test(value) ? undefined : "Enter an environment variable name.",
      });
      if (current.apiKeyEnv !== name) patch.apiKeyEnv = name;
    } else if (auth === "secret") {
      const ref = await prompts.password("Enter an existing secret:<id>:<provider> reference", {
        validate: value => /^secret:[^:\s]+:[^:\s]+$/.test(value) ? undefined : "Enter a secret:<id>:<provider> reference.",
      });
      if (current.apiKeySecret !== ref) patch.apiKeySecret = ref;
    }
    if (auth !== "keep") {
      const selected = auth === "env" ? "apiKeyEnv" : auth === "secret" ? "apiKeySecret" : undefined;
      const removed = configured.filter(field => field !== selected);
      for (const field of removed) patch[field] = null;
      if (selected && selected in patch) summary.push(auth === "env"
        ? "Use the selected API key environment variable."
        : "Use the selected Windline API key secret reference.");
      if (removed.length) summary.push(`Remove the saved credential source settings (${removed.join(", ")}).`);
      if (removed.length && auth === "subscription") summary.push("Use the isolated login profile.");
    }

    const changes = Object.keys(patch).length > 0;
    if (changes && !setupConfig) {
      io.err("Update Windline Core to save these settings from setup. Use windline config set or unset to edit them manually.");
      io.out(guide.join("\n"));
      return 1;
    }
    if (changes) {
      for (const line of summary) io.out(line);
      if (!await prompts.confirm("Check the executable and save these settings?", false)) return 0;
    }
    const binary = binaryField in patch ? patch[binaryField] : current[binaryField];
    const version = await checkBinary(typeof binary === "string" ? binary : "claude", context.dataDir);
    if (!version) {
      io.err("Could not check Claude Code 2.1.327 or newer. Install or update claude on PATH, or rerun setup with its absolute path.");
      return 1;
    }
    io.out(`Checked Claude Code ${version}.`);

    if (changes && setupConfig) {
      try {
        await setupConfig.patch(patch);
      } catch (error) {
        if (cli.isCancelled(error)) return cli.printError(error);
        io.err("Could not save setup settings. Check the plugin's config permissions and rerun setup to load the latest settings.");
        return 1;
      }
      io.out("Setup settings saved.");
      if (auth === "env") io.out("Set the API key in the Windline runtime's environment before starting or restarting it.");
      if (auth === "subscription") io.out(`Run ${command} setup again to check the isolated login with the saved settings.`);
      io.out(reload);
      io.out(verify);
      return 0;
    }

    if (auth === "subscription") {
      if (await actions.signedIn()) {
        io.out("The isolated profile is already signed in.");
      } else {
        io.out("Choose your Claude subscription account in the Claude Code sign-in flow. If you already use Claude Code, sign in with the same account in Windline's isolated profile.");
        if (!await prompts.confirm("Start Claude Code sign-in?", false)) return 0;
        await actions.login();
        io.out("Login completed.");
        io.out(reload);
      }
    }
    if (auth === "env") io.out("Check that the API key variable is set in the Windline runtime's environment.");
    io.out(verify);
    return 0;
  } catch (error) {
    if (cli.isCancelled(error)) return cli.printError(error);
    if (error instanceof ClaudeCodeError && error.inferenceError.code === "cancelled") {
      io.err("Setup cancelled.");
      return 130;
    }
    io.err(`Setup could not finish. Check ${command} status for authentication diagnostics.`);
    return 1;
  }
}
