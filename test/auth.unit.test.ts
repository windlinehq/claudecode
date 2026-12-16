import { afterEach, describe, expect, it } from "bun:test";
import { chmod, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PluginContext } from "@windline/sdk";
import { authStatus, minimalEnvironment, resolveAuth, runAuthCommand, validateBaseUrl } from "../src/auth.js";

const roots: string[] = [];

afterEach(async () => {
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

function context(dataDir: string, secretResult?: { metadata?: unknown; value: string }): PluginContext {
  return {
    name: "windline-claudecode",
    dataDir,
    missingWantedScopes: [],
    config: {},
    scopes: {
      providers: () => ["secret-store"],
      call: async () => secretResult,
      as: () => undefined,
    },
  } as unknown as PluginContext;
}

describe("Claude Code auth isolation", () => {
  it("reads only an explicitly selected credential variable", async () => {
    const auth = await resolveAuth(context("/tmp/windline-claudecode"), {
      oauthTokenEnv: "CLAUDE_CODE_OAUTH_TOKEN",
      baseUrl: "https://api.example.test/v1",
    }, {
      CLAUDE_CODE_OAUTH_TOKEN: "chosen-token",
      ANTHROPIC_API_KEY: "unselected-host-key",
      HOME: "/host/home",
    });

    expect(auth.source).toBe("oauth-env");
    expect(auth.environment).toEqual({
      CLAUDE_CODE_OAUTH_TOKEN: "chosen-token",
      ANTHROPIC_BASE_URL: "https://api.example.test/v1",
    });
    expect(auth.secretValues).toEqual(["chosen-token"]);
    expect(auth.fingerprint).not.toContain("chosen-token");
  });

  it("supports a gateway bearer token without reading any unselected host credential", async () => {
    const auth = await resolveAuth(context("/tmp/windline-claudecode"), {
      authTokenEnv: "GATEWAY_AUTH_TOKEN",
      baseUrl: "https://gateway.example.test/anthropic",
    }, {
      GATEWAY_AUTH_TOKEN: "selected-bearer-token",
      ANTHROPIC_AUTH_TOKEN: "unselected-host-token",
      ANTHROPIC_API_KEY: "unselected-host-key",
    });

    expect(auth.source).toBe("auth-token-env");
    expect(auth.environment).toEqual({
      ANTHROPIC_AUTH_TOKEN: "selected-bearer-token",
      ANTHROPIC_BASE_URL: "https://gateway.example.test/anthropic",
    });
    expect(auth.fingerprint).not.toContain("selected-bearer-token");
    const empty = await resolveAuth(context("/tmp/windline-claudecode"), {}, {
      ANTHROPIC_AUTH_TOKEN: "unselected-host-token",
      ANTHROPIC_API_KEY: "unselected-host-key",
    });
    expect(empty.environment).toEqual({});
  });

  it("reports configured gateway credentials without consulting the isolated Claude account", async () => {
    const envName = `WINDLINE_TEST_GATEWAY_${randomUUID().replaceAll("-", "_")}`;
    process.env[envName] = "test-bearer";
    try {
      const status = await authStatus(context("/tmp/windline-claudecode"), {
        authTokenEnv: envName,
        baseUrl: "https://gateway.example.test/v1",
        claudePath: "/must-not-run",
      });
      expect(status).toMatchObject({
        configured: true,
        source: "auth-token-env",
        credentialAvailable: true,
        isolatedLogin: false,
      });
    } finally {
      delete process.env[envName];
    }
  });

  it("resolves explicit secret references without exposing secrets in environment setup", async () => {
    const auth = await resolveAuth(context("/tmp/windline-claudecode", { metadata: {}, value: "secret-key" }), {
      apiKeySecret: "secret:claude-key:secret-store",
    }, {});

    expect(auth.source).toBe("api-key-secret");
    expect(auth.environment).toEqual({ ANTHROPIC_API_KEY: "secret-key" });
    expect(auth.fingerprint).not.toContain("secret-key");
  });

  it("builds a minimal environment and restricts HTTP endpoints to loopback", () => {
    const env = minimalEnvironment("/isolated/claude-home", "/isolated/tmp", {}, {
      PATH: "/usr/bin",
      LANG: "C.UTF-8",
      HOME: "/host/home",
      API_TOKEN: "host-secret",
    });

    expect(env.HOME).toBe("/isolated/claude-home");
    expect(env.CLAUDE_CONFIG_DIR).toBe("/isolated/claude-home");
    expect(env.CLAUDE_CODE_PROJECT_DIR_NAME).toBe("windline");
    expect(env.PATH).toBe("/usr/bin");
    expect(env.API_TOKEN).toBeUndefined();
    expect(env.HOME).not.toBe("/host/home");
    expect(validateBaseUrl("http://localhost:4321/v1")).toBe("http://localhost:4321/v1");
    expect(() => validateBaseUrl("http://example.com/v1")).toThrow();
    expect(() => validateBaseUrl("https://user:pass@example.com/v1")).toThrow();
  });

  it("keeps isolated login identity fingerprints stable across non-auth settings changes", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claude-auth-"));
    roots.push(dataDir);
    const configDir = join(dataDir, "sessions", "claude-home");
    await mkdir(configDir, { recursive: true });
    const pluginContext = context(dataDir);
    await writeFile(join(configDir, ".claude.json"), JSON.stringify({
      oauthAccount: { accountUuid: "same-account", emailAddress: "same@example.test" },
      projects: { one: { trustDialogAccepted: true } },
    }));
    const first = await resolveAuth(pluginContext, {});
    await writeFile(join(configDir, ".claude.json"), JSON.stringify({
      oauthAccount: { accountUuid: "same-account", emailAddress: "same@example.test" },
      projects: { two: { trustDialogAccepted: false } },
      arbitrarySetting: "changed",
    }));
    const second = await resolveAuth(pluginContext, {});

    expect(first.fingerprint).toBe(second.fingerprint);
  });

  it("uses isolated `claude auth status` output instead of treating a config file as proof of login", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claude-status-"));
    roots.push(dataDir);
    const configDir = join(dataDir, "sessions", "claude-home");
    await mkdir(configDir, { recursive: true });
    await writeFile(join(configDir, ".claude.json"), "{}\n");
    const cliPath = join(dataDir, "fake-claude");
    const response = JSON.stringify({ loggedIn: false, authMethod: "none", configDirectory: configDir, loginExpiresAt: null });
    await writeFile(cliPath, `#!/bin/sh\nprintf '%s\\n' '${response}'\n`);
    await chmod(cliPath, 0o700);

    const status = await authStatus(context(dataDir), { claudePath: cliPath });
    expect(status).toMatchObject({
      configured: false,
      source: "none",
      credentialAvailable: false,
      isolatedLogin: false,
      authMethod: "none",
      loginExpiresAt: null,
    });
  });

  it("matches the canonical isolated config directory when dataDir is a symlink", async () => {
    const actualDir = await mkdtemp(join(tmpdir(), "windline-claude-status-real-"));
    roots.push(actualDir);
    const aliasDir = join(tmpdir(), `windline-claude-status-link-${randomUUID()}`);
    roots.push(aliasDir);
    await symlink(actualDir, aliasDir, "dir");
    const canonicalConfigDir = join(actualDir, "sessions", "claude-home");
    await mkdir(canonicalConfigDir, { recursive: true });
    const cliPath = join(actualDir, "fake-claude");
    const response = JSON.stringify({ loggedIn: true, authMethod: "claude.ai", configDirectory: canonicalConfigDir });
    await writeFile(cliPath, `#!/bin/sh\nprintf '%s\\n' '${response}'\n`);
    await chmod(cliPath, 0o700);

    const status = await authStatus(context(aliasDir), { claudePath: cliPath });
    expect(status).toMatchObject({
      configured: true,
      source: "isolated-home",
      credentialAvailable: true,
      isolatedLogin: true,
    });
  });

  it("times out and terminates a hung isolated auth status process", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "windline-claude-status-timeout-"));
    roots.push(dataDir);
    const cliPath = join(dataDir, "fake-claude");
    const pidPath = join(dataDir, "status.pid");
    await writeFile(cliPath, `#!/bin/sh\necho $$ > '${pidPath}'\nexec sleep 60\n`);
    await chmod(cliPath, 0o700);

    await expect(authStatus(context(dataDir), { claudePath: cliPath }, 100)).rejects.toThrow("status command timed out");
    const childPid = Number(await readFile(pidPath, "utf8"));
    let childStillRunning = true;
    for (let attempt = 0; attempt < 50; attempt++) {
      try { process.kill(childPid, 0); }
      catch { childStillRunning = false; break; }
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    expect(childStillRunning).toBe(false);
  });

  it("does not mutate an isolated account while explicit credentials are configured", async () => {
    await expect(runAuthCommand(context("/tmp/windline-claudecode"), {
      authTokenEnv: "GATEWAY_AUTH_TOKEN",
      claudePath: "/must-not-run",
    }, "logout")).rejects.toThrow("disabled while explicit credentials are configured");
  });
});
