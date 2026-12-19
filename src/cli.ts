import { copyClaudeConfig } from "./auth.js";
import type { ModelInfo, PluginContext } from "@windline/sdk";

export interface CliActions {
  status(): Promise<unknown>;
  login(): Promise<void>;
  logout(): Promise<void>;
  models(): Promise<readonly ModelInfo[]>;
}

type CliCommand = "login" | "logout" | "status" | "models" | "copy-config";

const commands: readonly CliCommand[] = ["login", "logout", "status", "models", "copy-config"];
const copyUsage = "windline plugin claudecode copy-config [--force] [source-path]";
const usage = `Usage
  windline plugin claudecode migrate-secrets
  windline plugin claudecode login
  windline plugin claudecode logout [--json]
  windline plugin claudecode status [--json]
  windline plugin claudecode models [--json]
  ${copyUsage}
  windline plugin claudecode --help`;

function printHelp(command?: CliCommand): void {
  if (command === "login") console.log("Usage\n  windline plugin claudecode login");
  else if (command === "logout") console.log("Usage\n  windline plugin claudecode logout [--json]");
  else if (command === "status") console.log("Usage\n  windline plugin claudecode status [--json]");
  else if (command === "models") console.log("Usage\n  windline plugin claudecode models [--json]");
  else if (command === "copy-config") console.log(`Usage\n  ${copyUsage}`);
  else console.log(usage);
}

function errorText(error: unknown): string {
  if (error instanceof Error && error.message) return cleanTerminalText(error.message);
  return "Claude Code command failed.";
}

function cleanTerminalText(value: string): string {
  return value.replace(/[\u0000-\u001f\u007f-\u009f]/g, " ").replace(/\s+/g, " ").trim();
}

function jsonText(value: unknown): string {
  const encoded = JSON.stringify(value);
  return encoded === undefined ? "null" : encoded;
}

function printStatus(status: unknown, json: boolean): void {
  if (json) {
    console.log(jsonText(status));
    return;
  }

  if (status && typeof status === "object" && !Array.isArray(status)) {
    const fields = status as Record<string, unknown>;
    const signedIn = fields.signedIn ?? fields.authenticated;
    if (typeof signedIn === "boolean") {
      console.log(signedIn
        ? "Signed in to the isolated Claude Code home."
        : "Signed out of the isolated Claude Code home.");
      return;
    }
    if (typeof fields.configured === "boolean") {
      if (fields.configured) {
        const source = typeof fields.source === "string" ? ` (${cleanTerminalText(fields.source)})` : "";
        console.log(`Claude Code authentication is configured${source}.`);
      } else if (fields.isolatedLogin === true) {
        console.log("Signed in to the isolated Claude Code home.");
      } else {
        console.log("Claude Code authentication is not configured.");
      }
      return;
    }
  }
  console.log(jsonText(status));
}

function printModels(models: readonly ModelInfo[], json: boolean): void {
  if (json) {
    console.log(jsonText(models));
    return;
  }
  if (models.length === 0) {
    console.log("No models returned.");
    return;
  }
  for (const model of models) console.log(`${cleanTerminalText(model.id)}\t${cleanTerminalText(model.label)}`);
}

function parseJsonFlag(args: readonly string[]): boolean {
  if (args.length === 0) return false;
  if (args.length === 1 && args[0] === "--json") return true;
  throw new Error(usage);
}

/**
 * Bind Claude Code's provider-specific auth and model actions to Core's plugin CLI.
 * The callbacks own all provider state; the command adapter only handles arguments
 * and terminal output.
 */
export function registerCli(
  context: PluginContext,
  actions: CliActions,
): (args: readonly string[]) => Promise<number> {
  if (context.name !== "windline-claudecode") {
    throw new Error(`Claude Code CLI cannot register for plugin ${JSON.stringify(context.name)}.`);
  }

  return async (args: readonly string[]): Promise<number> => {
    const [command, ...rest] = args;
    if (!command || (command === "--help" && rest.length === 0)) {
      printHelp();
      return 0;
    }
    if (rest.length === 1 && rest[0] === "--help" && commands.includes(command as CliCommand)) {
      printHelp(command as CliCommand);
      return 0;
    }
    if (!commands.includes(command as CliCommand)) {
      console.error(usage);
      return 2;
    }

    if (command === "copy-config") {
      const force = rest.includes("--force");
      const paths = rest.filter((arg) => arg !== "--force");
      if (paths.length > 1 || paths[0]?.startsWith("-") || rest.length - paths.length > 1) {
        console.error(copyUsage);
        return 2;
      }
      try {
        await copyClaudeConfig(context.dataDir, paths[0], force);
        console.log("Copied .claude.json into the isolated Claude Code home.");
        return 0;
      } catch (error) {
        console.error(errorText(error));
        return 1;
      }
    }

    if (command === "login") {
      if (rest.length > 0) {
        console.error(usage);
        return 2;
      }
      try {
        await actions.login();
        console.log("Claude Code login completed.");
        return 0;
      } catch (error) {
        console.error(errorText(error));
        return 1;
      }
    }

    let json: boolean;
    try {
      json = parseJsonFlag(rest);
    } catch {
      console.error(usage);
      return 2;
    }

    try {
      if (command === "status") {
        printStatus(await actions.status(), json);
      } else if (command === "logout") {
        await actions.logout();
        if (json) console.log(jsonText({ loggedOut: true }));
        else console.log("Logged out of the isolated Claude Code home.");
      } else if (command === "models") {
        printModels(await actions.models(), json);
      }
      return 0;
    } catch (error) {
      console.error(errorText(error));
      return 1;
    }
  };
}
