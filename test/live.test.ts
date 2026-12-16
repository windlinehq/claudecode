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
const oauthToken = process.env.CLAUDE_CODE_OAUTH_TOKEN;
const liveEnabled = process.env.WINDLINE_CLAUDE_LIVE === "1" && Boolean(oauthToken) && Boolean(claudePath);

type CliResult = { code: number | null; stdout: string; stderr: string };

async function runCoreCli(home: string, root: string, args: string[], input?: string): Promise<CliResult> {
  if (!oauthToken) throw new Error("Set CLAUDE_CODE_OAUTH_TOKEN to run this opt-in smoke test.");
  return await new Promise((resolveResult, reject) => {
    const child = spawn(process.execPath, [coreCli, ...args], {
      cwd: agentRepo,
      env: {
        PATH: process.env.PATH ?? "",
        HOME: root,
        WINDLINE_HOME: home,
        CLAUDE_CODE_OAUTH_TOKEN: oauthToken,
      },
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8").on("data", (chunk: string) => { stdout += chunk; });
    child.stderr.setEncoding("utf8").on("data", (chunk: string) => { stderr += chunk; });
    child.once("error", reject);
    child.once("close", (code) => resolveResult({ code, stdout, stderr }));
    child.stdin.end(input ?? "");
  });
}

async function runCliOk(home: string, root: string, args: string[], input?: string): Promise<CliResult> {
  const result = await runCoreCli(home, root, args, input);
  expect(result).toMatchObject({ code: 0, stderr: "" });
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

test.skipIf(!liveEnabled)("manually checks two Haiku turns through Core Agent CLI with OAuth", async () => {
  const root = await mkdtemp(join(tmpdir(), "windline-claudecode-live-"));
  const home = join(root, "home");
  const plugins = join(home, "plugins");
  const provider = join(plugins, "windline-claudecode");
  const agent = join(plugins, "windline-agent");
  await mkdir(provider, { recursive: true });
  await mkdir(agent, { recursive: true });

  let core: Awaited<ReturnType<typeof startCore>> | undefined;
  try {
    await cp(join(repoRoot, "windline.json"), join(provider, "windline.json"));
    await cp(join(repoRoot, "src"), join(provider, "src"), { recursive: true });
    await symlink(join(repoRoot, "node_modules"), join(provider, "node_modules"), "dir");
    await cp(join(agentRepo, "windline.json"), join(agent, "windline.json"));
    await cp(join(agentRepo, "src"), join(agent, "src"), { recursive: true });
    await symlink(join(agentRepo, "node_modules"), join(agent, "node_modules"), "dir");
    await writeFile(join(home, "config.toml"), `[windline-claudecode]\nclaudePath = ${JSON.stringify(claudePath)}\noauthTokenEnv = "CLAUDE_CODE_OAUTH_TOKEN"\n`);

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
    const token = `windline-${randomBytes(18).toString("hex")}`;
    const first = await runCliOk(home, root, [
      "plugin", "agent", "session", "send", session.id,
      `Remember this exact identifier for my next message: ${token}. Reply with only ACK.`, "--json",
    ]);
    expect((JSON.parse(first.stdout) as { text: string }).text).toMatch(/\bACK\b/i);
    const pluginDataDir = join(home, "data", "windline-claudecode");
    const firstNativeId = await nativeSessionId(pluginDataDir, session.id);

    const second = await runCliOk(home, root, [
      "plugin", "agent", "session", "resume", session.id, "--json",
    ], "What exact identifier did I ask you to remember? Reply with only that identifier.\n");
    const turn = JSON.parse(second.stdout) as { text: string };
    expect(turn.text).toContain(token);
    expect(await nativeSessionId(pluginDataDir, session.id)).toBe(firstNativeId);

    const claudeHome = join(pluginDataDir, "sessions", "claude-home");
    const transcripts = await listJsonl(claudeHome);
    expect(transcripts).toHaveLength(1);
    const transcript = await readFile(transcripts[0]!, "utf8");
    expect(transcript).not.toContain('"type":"tool_use"');
    expect(transcript).not.toContain('"type":"tool_result"');
  } finally {
    await core?.stop();
    await rm(root, { recursive: true, force: true });
  }
});
