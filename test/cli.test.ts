import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, spyOn } from "bun:test";
import type { CliPrompts, ModelInfo, PluginContext } from "@windline/sdk";
import { createPluginCliHost } from "@windline/core";
import { registerCli } from "../src/cli.js";

const context = { name: "windline-claudecode" } as PluginContext;
const model: ModelInfo = {
  provider: "windline-claudecode",
  id: "claude-haiku-5-5",
  label: "Claude\nHaiku 5.5",
  supportsTools: true,
  supportsStreaming: true,
};

const output: { stdout: string[]; stderr: string[] } = { stdout: [], stderr: [] };
let logSpy: ReturnType<typeof spyOn> | undefined;
let errorSpy: ReturnType<typeof spyOn> | undefined;

function capture(): void {
  output.stdout.length = 0;
  output.stderr.length = 0;
  logSpy = spyOn(console, "log").mockImplementation((...values: unknown[]) => {
    output.stdout.push(values.map(String).join(" "));
  });
  errorSpy = spyOn(console, "error").mockImplementation((...values: unknown[]) => {
    output.stderr.push(values.map(String).join(" "));
  });
}

afterEach(() => {
  logSpy?.mockRestore();
  errorSpy?.mockRestore();
  logSpy = undefined;
  errorSpy = undefined;
});

describe("windline-claudecode CLI", () => {
  it("prints help without invoking provider actions", async () => {
    capture();
    let called = false;
    const run = registerCli(context, {
      async status() { called = true; return {}; },
      async login() { called = true; },
      async logout() { called = true; },
      async models() { called = true; return []; },
    });

    expect(await run([])).toBe(0);
    expect(output.stdout.join("\n")).toContain("windline plugin claudecode login");
    expect(await run(["models", "--help"])).toBe(0);
    expect(output.stdout.at(-1)).toContain("models [--json]");
    expect(called).toBe(false);
    expect(() => registerCli({ name: "other-plugin" } as PluginContext, {
      async status() { return {}; }, async login() {}, async logout() {}, async models() { return []; },
    })).toThrow("cannot register for plugin");
  });

  it("dispatches auth, status, and models actions with human and JSON output", async () => {
    capture();
    const calls: string[] = [];
    const run = registerCli(context, {
      async status() { calls.push("status"); return { configured: true, source: "oauth-env" }; },
      async login() { calls.push("login"); },
      async logout() { calls.push("logout"); },
      async models() { calls.push("models"); return [model]; },
    });

    expect(await run(["status"])).toBe(0);
    expect(output.stdout.at(-1)).toBe("Claude Code authentication is configured (oauth-env).");
    expect(await run(["status", "--json"])).toBe(0);
    expect(JSON.parse(output.stdout.at(-1)!)).toEqual({ configured: true, source: "oauth-env" });
    expect(await run(["models"])).toBe(0);
    expect(output.stdout.at(-1)).toBe("claude-haiku-5-5\tClaude Haiku 5.5");
    expect(await run(["models", "--json"])).toBe(0);
    expect(JSON.parse(output.stdout.at(-1)!)).toEqual([model]);
    expect(await run(["login"])).toBe(0);
    expect(await run(["logout", "--json"])).toBe(0);
    expect(JSON.parse(output.stdout.at(-1)!)).toEqual({ loggedOut: true });
    expect(calls).toEqual(["status", "status", "models", "models", "login", "logout"]);
  });

  it("rejects unsupported arguments and reports provider failures", async () => {
    capture();
    const run = registerCli(context, {
      async status() { throw new Error("status failed"); },
      async login() { throw new Error("login failed"); },
      async logout() {},
      async models() { return []; },
    });

    expect(await run(["login", "--json"])).toBe(2);
    expect(output.stderr.at(-1)).toContain("Usage");
    expect(await run(["status", "--verbose"])).toBe(2);
    expect(await run(["unknown"])).toBe(2);
    expect(await run(["status"])).toBe(1);
    expect(output.stderr.at(-1)).toBe("status failed");
    expect(await run(["login"])).toBe(1);
    expect(output.stderr.at(-1)).toBe("login failed");
  });
});

it("copies a private Claude config and requires --force to replace it without printing its contents", async () => {
  capture();
  const dataDir = await mkdtemp(join(tmpdir(), "claude-copy-"));
  try {
    const source = join(dataDir, "source.json");
    const target = join(dataDir, "sessions", "claude-home", ".claude.json");
    const run = registerCli({ ...context, dataDir }, {
      async status() { return {}; }, async login() {}, async logout() {}, async models() { return []; },
    });
    await writeFile(source, "private-invalid");
    expect(await run(["copy-config", source])).toBe(1);
    await writeFile(source, '{"private":true}');
    expect(await run(["copy-config", source])).toBe(0);
    expect((await stat(target)).mode & 0o777).toBe(0o600);
    await writeFile(source, "{}");
    expect(await run(["copy-config", source])).toBe(1);
    expect(await readFile(target, "utf8")).toBe('{"private":true}');
    expect(await run(["copy-config", "--force", source])).toBe(0);
    expect(await readFile(target, "utf8")).toBe("{}");
    expect((await stat(target)).mode & 0o777).toBe(0o600);
    await writeFile(source, "invalid");
    expect(await run(["copy-config", source, "--force"])).toBe(1);
    expect(await readFile(target, "utf8")).toBe("{}");
    expect(JSON.stringify(output)).not.toContain("private");
  } finally {
    await rm(dataDir, { recursive: true, force: true });
  }
});

it("supports Core-style interactive menu, confirmations, and per-command help", async () => {
  const out: string[] = [];
  const err: string[] = [];
  const io = { out: (line: string) => out.push(line), err: (line: string) => err.push(line) };
  const calls: string[] = [];
  const answers: (string | boolean)[] = ["models", "logout", false, "logout", true, "migrate-secrets", true];
  const prompts: CliPrompts = {
    async select(_message, options) {
      const next = String(answers.shift());
      expect(options.map((o) => String(o.value))).toContain(next);
      return next as never;
    },
    async multiselect() { return []; },
    async text() { return ""; },
    async password() { return ""; },
    async confirm() { return answers.shift() === true; },
  };
  const host = createPluginCliHost({ interactive: true, io, prompts });
  const run = registerCli(context, {
    async status() { calls.push("status"); return { signedIn: true }; },
    async login() { calls.push("login"); },
    async logout() { calls.push("logout"); },
    async models() { calls.push("models"); return [model]; },
    async migrateSecrets() { calls.push("migrate-secrets"); },
  });

  expect(await run(["--help"], host)).toBe(0);
  expect(out[0]).toContain("Windline Claude Code  windline plugin claudecode <command> [options]");
  expect(out[0]).toContain("Account");
  expect(await run(["help", "migrate-secrets"], host)).toBe(0);
  expect(out.at(-1)).toContain("windline plugin claudecode migrate-secrets");

  expect(await run([], host)).toBe(0);
  expect(await run([], host)).toBe(0);
  expect(await run([], host)).toBe(0);
  expect(await run([], host)).toBe(0);
  expect(calls).toEqual(["models", "logout", "migrate-secrets"]);
  expect(answers).toHaveLength(0);
});
