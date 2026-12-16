import { afterEach, describe, expect, it, spyOn } from "bun:test";
import type { ModelInfo, PluginContext } from "@windline/sdk";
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
