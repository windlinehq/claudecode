import { expect, test } from "bun:test";
import { createHash, randomBytes } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startCore } from "@windline/core";

const repoRoot = resolve(import.meta.dir, "..");
const agentRepo = resolve(repoRoot, "../agent");
const coreCli = resolve(repoRoot, "../core/bin/windline.ts");
const claudePath = Bun.which("claude");
const liveRequested = process.env.WINDLINE_CLAUDE_LIVE === "1";
const authToken = process.env.ANTHROPIC_AUTH_TOKEN ?? "";
const baseUrl = process.env.ANTHROPIC_BASE_URL ?? "";
const liveTestTimeoutMs = 480_000;
const cliTimeoutMs = 90_000;

type CliResult = { code: number | null; stdout: string; stderr: string; timedOut: boolean };

function redact(value: string): string {
  const secrets = [authToken, baseUrl];
  try {
    secrets.push(new URL(baseUrl).origin);
  } catch {
    // Keep the exact supplied endpoint in the redaction list if it is malformed.
  }
  let safe = value;
  for (const secret of secrets) {
    if (secret) safe = safe.replaceAll(secret, "[redacted]");
  }
  return safe;
}

async function runCoreCli(home: string, root: string, args: string[], input?: string): Promise<CliResult> {
  return await new Promise((resolveResult) => {
    const child = spawn(process.execPath, [coreCli, ...args], {
      cwd: agentRepo,
      detached: process.platform !== "win32",
      env: {
        PATH: process.env.PATH ?? "",
        HOME: root,
        WINDLINE_HOME: home,
        ANTHROPIC_AUTH_TOKEN: authToken,
        ANTHROPIC_BASE_URL: baseUrl,
      },
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    let settled = false;
    const finish = (code: number | null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolveResult({ code, stdout: redact(stdout), stderr: redact(stderr), timedOut });
    };
    const timer = setTimeout(() => {
      timedOut = true;
      if (process.platform !== "win32" && child.pid !== undefined) {
        try {
          process.kill(-child.pid, "SIGKILL");
        } catch {
          child.kill("SIGKILL");
        }
      } else {
        child.kill("SIGKILL");
      }
    }, cliTimeoutMs);
    child.stdout.setEncoding("utf8").on("data", (chunk: string) => { stdout += chunk; });
    child.stderr.setEncoding("utf8").on("data", (chunk: string) => { stderr += chunk; });
    child.once("error", () => finish(null));
    child.once("close", (code) => finish(code));
    child.stdin.end(input ?? "");
  });
}

async function runCliOk(home: string, root: string, args: string[], input?: string): Promise<CliResult> {
  const result = await runCoreCli(home, root, args, input);
  if (result.timedOut) throw new Error("Core CLI command timed out.");
  if (result.code !== 0 || result.stderr.trim()) throw new Error("Core CLI command failed.");
  return result;
}

async function nativeSessionId(pluginDataDir: string, sessionId: string): Promise<string> {
  const key = createHash("sha256").update(sessionId, "utf8").digest("hex");
  const value: unknown = JSON.parse(await readFile(join(pluginDataDir, "sessions", `${key}.json`), "utf8"));
  if (!value || typeof value !== "object" || typeof (value as Record<string, unknown>).nativeSessionId !== "string") {
    throw new Error("Claude Code session cache has no nativeSessionId.");
  }
  return (value as Record<string, string>).nativeSessionId;
}

async function listJsonl(directory: string): Promise<string[]> {
  const found: string[] = [];
  async function visit(path: string): Promise<void> {
    for (const item of await readdir(path, { withFileTypes: true })) {
      const child = join(path, item.name);
      if (item.isDirectory()) await visit(child);
      else if (item.name.endsWith(".jsonl")) found.push(child);
    }
  }
  await visit(directory);
  return found;
}

function assistantModels(transcript: string): string[] {
  const models: string[] = [];
  for (const line of transcript.split(/\r?\n/)) {
    try {
      const record: unknown = JSON.parse(line);
      if (!record || typeof record !== "object") continue;
      const row = record as Record<string, unknown>;
      if (row.type !== "assistant" || !row.message || typeof row.message !== "object") continue;
      const model = (row.message as Record<string, unknown>).model;
      if (typeof model === "string") models.push(model);
    } catch {
      // Ignore non-JSONL lines and continue looking for assistant records.
    }
  }
  return models;
}

function safeReply(value: string): string {
  const normalized = redact(value.replace(/[\u0000-\u001f\u007f-\u009f]/g, " ").replace(/\s+/g, " ").trim());
  return normalized.length > 100 ? `${normalized.slice(0, 97)}...` : normalized;
}

test.skipIf(!liveRequested)("manually checks two Haiku turns through Core Agent CLI with explicit Anthropic auth", async () => {
  let phase = "checking required inputs";
  let root: string | undefined;
  let core: Awaited<ReturnType<typeof startCore>> | undefined;
  try {
    if (!authToken || !baseUrl) {
      throw new Error("Both ANTHROPIC_AUTH_TOKEN and ANTHROPIC_BASE_URL are required.");
    }
    if (!claudePath) throw new Error("An installed Claude Code CLI is required.");

    root = await mkdtemp(join(tmpdir(), "windline-claudecode-live-"));
    const home = join(root, "home");
    const plugins = join(home, "plugins");
    const provider = join(plugins, "windline-claudecode");
    const agent = join(plugins, "windline-agent");
    await mkdir(provider, { recursive: true });
    await mkdir(agent, { recursive: true });

    phase = "preparing the temporary Windline home";
    await cp(join(repoRoot, "windline.json"), join(provider, "windline.json"));
    await cp(join(repoRoot, "src"), join(provider, "src"), { recursive: true });
    await symlink(join(repoRoot, "node_modules"), join(provider, "node_modules"), "dir");
    await cp(join(agentRepo, "windline.json"), join(agent, "windline.json"));
    await cp(join(agentRepo, "src"), join(agent, "src"), { recursive: true });
    await symlink(join(agentRepo, "node_modules"), join(agent, "node_modules"), "dir");
    await writeFile(join(home, "config.toml"), `[windline-claudecode]\nclaudePath = ${JSON.stringify(claudePath)}\nauthTokenEnv = "ANTHROPIC_AUTH_TOKEN"\nbaseUrl = ${JSON.stringify(baseUrl)}\nsystemPromptMode = "claude_code"\n`);

    phase = "setting up Agent permissions";
    core = await startCore({ home, log: () => {} });
    const serviceId = "claudecode-live-agent";
    const service = core.permissions.createUser(serviceId);
    core.permissions.attachPrincipal("plugin:windline-agent", service.id);
    const grants = [
      "agent.projects.read",
      "agent.projects.write",
      "agent.sessions.create",
      "agent.sessions.*",
      "inference.models.read",
      "inference.run",
      "inference.providers.windline-claudecode.run",
    ];
    for (const permission of grants) {
      core.permissions.grantUserPermission(service.id, permission);
      core.permissions.grantUserPermission("root", permission);
    }
    await core.stop();
    core = undefined;

    phase = "listing the Haiku model";
    const listedModels = await runCliOk(home, root, ["plugin", "claudecode", "models", "--json"]);
    expect(JSON.parse(listedModels.stdout)).toContainEqual(expect.objectContaining({ id: "claude-haiku-5-5" }));
    const projectResult = await runCliOk(home, root, [
      "plugin", "agent", "project", "create", "--name", "claudecode-live-smoke", "--workspace", root,
      "--provider", "windline-claudecode", "--model", "claude-haiku-5-5", "--json",
    ]);
    const project = JSON.parse(projectResult.stdout) as { id: string };
    const sessionResult = await runCliOk(home, root, [
      "plugin", "agent", "session", "create", "--project", project.id, "--title", "Claude Haiku live smoke", "--json",
    ]);
    const session = JSON.parse(sessionResult.stdout) as { id: string };

    const recallMarker = `windline-${randomBytes(18).toString("hex")}`;
    phase = "sending the first Haiku turn";
    const first = await runCliOk(home, root, [
      "plugin", "agent", "session", "send", session.id,
      `Remember this exact identifier for my next message: ${recallMarker}. Reply with only ACK.`, "--json",
    ]);
    const firstOutput = JSON.parse(first.stdout) as { outcome: string; text: string };
    expect(firstOutput.outcome).toBe("completed");
    const firstReply = firstOutput.text;
    expect(firstReply).toMatch(/^\s*ACK\s*$/i);
    const pluginDataDir = join(home, "data", "windline-claudecode");
    const firstNativeId = await nativeSessionId(pluginDataDir, session.id);

    phase = "resuming the same Haiku session in a second CLI process";
    const second = await runCliOk(home, root, [
      "plugin", "agent", "session", "resume", session.id, "--json",
    ], "What exact identifier did I ask you to remember? Reply with only that identifier.\n");
    const secondOutput = JSON.parse(second.stdout) as { outcome: string; text: string };
    expect(secondOutput.outcome).toBe("completed");
    const secondReply = secondOutput.text;
    expect(secondReply.trim()).toBe(recallMarker);
    expect(await nativeSessionId(pluginDataDir, session.id)).toBe(firstNativeId);

    phase = "checking the native Claude transcript";
    const claudeHome = join(pluginDataDir, "sessions", "claude-home");
    const transcripts = await listJsonl(claudeHome);
    expect(transcripts).toHaveLength(1);
    const transcript = await readFile(transcripts[0]!, "utf8");
    expect(transcript).not.toContain('"type":"tool_use"');
    expect(transcript).not.toContain('"type":"tool_result"');
    const models = assistantModels(transcript);
    expect(models.length).toBeGreaterThanOrEqual(2);
    expect(models.every((model) => /haiku/i.test(model))).toBe(true);

    console.log(`Claude live smoke passed: assistant_model=${safeReply(models[0]!)} replies=[${safeReply(firstReply)}, ${safeReply(secondReply)}]`);
  } catch {
    throw new Error(`Claude Code live smoke failed during ${phase}. Captured CLI output was redacted.`);
  } finally {
    try {
      await core?.stop();
    } catch {
      // Do not allow cleanup errors from child processes to print sensitive configuration.
    }
    if (root) {
      try {
        await rm(root, { recursive: true, force: true });
      } catch {
        // Keep cleanup failures from exposing paths or credential-bearing state.
      }
    }
  }
}, liveTestTimeoutMs);
