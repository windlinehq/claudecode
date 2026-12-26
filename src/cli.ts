import { copyClaudeConfig } from "./auth.js";
import { ClaudeCodeError } from "./errors.js";
import type { CliDocSpec, ModelInfo, PluginCliHost, PluginContext } from "@windline/sdk";

export interface CliActions {
  status(): Promise<unknown>;
  login(): Promise<void>;
  logout(): Promise<void>;
  models(): Promise<readonly ModelInfo[]>;
  migrateSecrets?(): Promise<void>;
}

type CliCommand = "setup" | "login" | "logout" | "status" | "models" | "copy-config" | "migrate-secrets";

const commands: readonly CliCommand[] = ["setup", "login", "logout", "status", "models", "copy-config", "migrate-secrets"];
const copyUsage = "windline plugin claudecode copy-config [--force] [source-path]";
const usage = `Usage
  windline plugin claudecode setup [--json]
  windline plugin claudecode migrate-secrets
  windline plugin claudecode login
  windline plugin claudecode logout [--json]
  windline plugin claudecode status [--json]
  windline plugin claudecode models [--json]
  ${copyUsage}
  windline plugin claudecode --help`;

export const claudeCodeCliDoc: CliDocSpec = {
  title: "Windline Claude Code",
  command: "windline plugin claudecode",
  sections: [
    {
      title: "Account",
      commands: [
        { name: "status", hint: "Show authentication status", args: "[--json]" },
        { name: "login", hint: "Sign in to the isolated Claude Code home" },
        { name: "logout", hint: "Sign out of the isolated Claude Code home", args: "[--json]" },
      ],
    },
    {
      title: "Catalog & setup",
      commands: [
        { name: "setup", hint: "Check the executable and set up authentication", flags: [
          { flag: "--json", hint: "Print setup guidance as JSON" },
        ], tip: "Run in a terminal to configure Claude Code or sign in to Claude." },
        { name: "models", hint: "List available Claude Code models", args: "[--json]" },
        { name: "copy-config", hint: "Copy .claude.json into the isolated home", args: "[--force] [source-path]" },
        { name: "migrate-secrets", hint: "Migrate the isolated login to secret storage" },
      ],
    },
  ],
};

function out(cli: PluginCliHost | undefined, line: string): void {
  if (cli) cli.io.out(line);
  else console.log(line);
}

function err(cli: PluginCliHost | undefined, line: string): void {
  if (cli) cli.io.err(line);
  else console.error(line);
}

function printFallbackHelp(cli: PluginCliHost | undefined, command?: CliCommand): void {
  if (command === "setup") out(cli, "Usage\n  windline plugin claudecode setup [--json]");
  else if (command === "login") out(cli, "Usage\n  windline plugin claudecode login");
  else if (command === "logout") out(cli, "Usage\n  windline plugin claudecode logout [--json]");
  else if (command === "status") out(cli, "Usage\n  windline plugin claudecode status [--json]");
  else if (command === "models") out(cli, "Usage\n  windline plugin claudecode models [--json]");
  else if (command === "copy-config") out(cli, `Usage\n  ${copyUsage}`);
  else if (command === "migrate-secrets") out(cli, "Usage\n  windline plugin claudecode migrate-secrets");
  else out(cli, usage);
}

function cleanTerminalText(value: string): string {
  return value.replace(/[\u0000-\u001f\u007f-\u009f]/g, " ").replace(/\s+/g, " ").trim();
}

function errorText(error: unknown): string {
  if (error instanceof Error && error.message) return cleanTerminalText(error.message);
  return "Claude Code command failed.";
}

function jsonText(value: unknown): string {
  const encoded = JSON.stringify(value);
  return encoded === undefined ? "null" : encoded;
}

function printStatus(status: unknown, json: boolean, cli: PluginCliHost | undefined): void {
  if (json) {
    out(cli, jsonText(status));
    return;
  }

  if (status && typeof status === "object" && !Array.isArray(status)) {
    const fields = status as Record<string, unknown>;
    const signedIn = fields.signedIn ?? fields.authenticated;
    if (typeof signedIn === "boolean") {
      if (signedIn) {
        out(cli, "Signed in to the isolated Claude Code home.");
      } else {
        const text = "Signed out of the isolated Claude Code home.";
        out(cli, cli?.ui.color ? cli.ui.pc.yellow(text) : text);
      }
      return;
    }
    if (typeof fields.configured === "boolean") {
      if (fields.configured) {
        const source = typeof fields.source === "string" ? ` (${cleanTerminalText(fields.source)})` : "";
        out(cli, `Claude Code authentication is configured${source}.`);
      } else if (fields.isolatedLogin === true) {
        out(cli, "Signed in to the isolated Claude Code home.");
      } else {
        const text = "Claude Code authentication is not configured.";
        out(cli, cli?.ui.color ? cli.ui.pc.yellow(text) : text);
      }
      return;
    }
  }
  out(cli, jsonText(status));
}

function printModels(models: readonly ModelInfo[], json: boolean, cli: PluginCliHost | undefined): void {
  if (json) {
    out(cli, jsonText(models));
    return;
  }
  if (models.length === 0) {
    out(cli, cli?.ui.color ? cli.emptyHint("No models returned.") : "No models returned.");
    return;
  }
  if (cli?.ui.color) {
    out(cli, cli.table(["ID", "Label"], models.map((model) => [cleanTerminalText(model.id), cleanTerminalText(model.label)])));
    return;
  }
  for (const model of models) out(cli, `${cleanTerminalText(model.id)}\t${cleanTerminalText(model.label)}`);
}

function parseJsonFlag(args: readonly string[]): boolean {
  if (args.length === 0) return false;
  if (args.length === 1 && args[0] === "--json") return true;
  throw new Error(usage);
}

function usageFailure(cli: PluginCliHost | undefined, message: string, topic?: readonly string[], fallbackUsage = usage): number {
  if (cli?.interactive) return cli.printUsageError(message, claudeCodeCliDoc, topic);
  err(cli, fallbackUsage);
  return 2;
}

function runtimeFailure(cli: PluginCliHost | undefined, error: unknown): number {
  if (cli?.isCancelled(error)) return cli.printError(error);
  const text = errorText(error);
  err(cli, cli?.ui.color ? cli.ui.pc.red(cli.terminalLine(text)) : text);
  return error instanceof ClaudeCodeError && error.inferenceError.code === "cancelled" ? 130 : 1;
}

/**
 * Bind Claude Code's provider-specific auth and model actions to Core's plugin CLI.
 * The callbacks own all provider state; the command adapter only handles arguments
 * and terminal output.
 */
export function registerCli(
  context: PluginContext,
  actions: CliActions,
  setup?: (args: readonly string[]) => Promise<number>,
): (args: readonly string[], cli?: PluginCliHost) => Promise<number> {
  if (context.name !== "windline-claudecode") {
    throw new Error(`Claude Code CLI cannot register for plugin ${JSON.stringify(context.name)}.`);
  }

  return async (inputArgs: readonly string[], cli?: PluginCliHost): Promise<number> => {
    const topic = cli
      ? cli.parseHelpTopic(inputArgs, claudeCodeCliDoc)
      : inputArgs[0] === "help"
        ? inputArgs.slice(1)
        : inputArgs.length === 1 && (inputArgs[0] === "--help" || inputArgs[0] === "-h")
          ? []
          : inputArgs.length === 2 && (inputArgs[1] === "--help" || inputArgs[1] === "-h")
            ? [inputArgs[0]!]
            : undefined;

    if (topic) {
      if (!topic.length && !cli?.interactive) {
        out(cli, usage);
        return 0;
      }
      if (cli) {
        const rendered = cli.renderHelp(claudeCodeCliDoc, topic);
        if (rendered) {
          out(cli, rendered);
          return 0;
        }
        err(cli, cli.ui.pc.red("Unknown help topic. Try windline plugin claudecode --help."));
        return 2;
      }
      if (topic.length === 1 && commands.includes(topic[0] as CliCommand)) {
        printFallbackHelp(cli, topic[0] as CliCommand);
        return 0;
      }
      err(cli, "Unknown help topic. Try windline plugin claudecode --help.");
      return 2;
    }

    let args = [...inputArgs];
    if (args.length === 0) {
      if (!cli?.interactive) {
        out(cli, usage);
        return 0;
      }
      try {
        const picked = await cli.browseMenu(claudeCodeCliDoc);
        if (!picked) return 0;
        args = picked;
        if (args[0] === "logout") {
          if (!(await cli.prompts.confirm("Sign out of the isolated Claude Code home?"))) return 0;
        } else if (args[0] === "migrate-secrets") {
          if (!(await cli.prompts.confirm("Migrate the isolated Claude Code login to secret storage?"))) return 0;
        } else if (args[0] === "copy-config") {
          const source = await cli.prompts.text("Source .claude.json path (leave blank for ~/.claude.json)", {
            placeholder: "~/.claude.json",
            allowEmpty: true,
          });
          const force = await cli.prompts.confirm("Overwrite an existing isolated .claude.json?");
          if (force) args.push("--force");
          if (source) args.push(source);
        }
      } catch (error) {
        return runtimeFailure(cli, error);
      }
    }

    const [command, ...rest] = args;
    if (!commands.includes(command as CliCommand)) {
      return usageFailure(cli, `Unknown Claude Code command "${command}".`, []);
    }
    if (command === "setup") {
      if (setup) return setup(rest);
      return usageFailure(cli, "Setup is unavailable in this invocation.", ["setup"]);
    }

    if (command === "migrate-secrets") {
      if (rest.length > 0) {
        return usageFailure(cli, "Check the arguments for migrate-secrets.", ["migrate-secrets"]);
      }
      if (!actions.migrateSecrets) {
        return usageFailure(cli, "migrate-secrets is unavailable in this invocation.", ["migrate-secrets"]);
      }
      try {
        await actions.migrateSecrets();
        const text = "Isolated login migration complete.";
        out(cli, cli?.ui.color ? cli.ui.pc.green(text) : text);
        return 0;
      } catch (error) {
        return runtimeFailure(cli, error);
      }
    }

    if (command === "copy-config") {
      const force = rest.includes("--force");
      const paths = rest.filter((arg) => arg !== "--force");
      if (paths.length > 1 || paths[0]?.startsWith("-") || rest.length - paths.length > 1) {
        return usageFailure(cli, "Check the arguments for copy-config.", ["copy-config"], copyUsage);
      }
      try {
        await copyClaudeConfig(context.dataDir, paths[0], force);
        const text = "Copied .claude.json into the isolated Claude Code home.";
        out(cli, cli?.ui.color ? cli.ui.pc.green(text) : text);
        return 0;
      } catch (error) {
        return runtimeFailure(cli, error);
      }
    }

    if (command === "login") {
      if (rest.length > 0) {
        return usageFailure(cli, "Check the arguments for login.", ["login"]);
      }
      try {
        await actions.login();
        const text = "Claude Code login completed.";
        out(cli, cli?.ui.color ? cli.ui.pc.green(text) : text);
        return 0;
      } catch (error) {
        return runtimeFailure(cli, error);
      }
    }

    let json: boolean;
    try {
      json = parseJsonFlag(rest);
    } catch {
      return usageFailure(cli, `Check the arguments for ${command}.`, [command]);
    }

    try {
      if (command === "status") {
        printStatus(await actions.status(), json, cli);
      } else if (command === "logout") {
        await actions.logout();
        if (json) out(cli, jsonText({ loggedOut: true }));
        else {
          const text = "Logged out of the isolated Claude Code home.";
          out(cli, cli?.ui.color ? cli.ui.pc.green(text) : text);
        }
      } else if (command === "models") {
        printModels(await actions.models(), json, cli);
      }
      return 0;
    } catch (error) {
      return runtimeFailure(cli, error);
    }
  };
}
