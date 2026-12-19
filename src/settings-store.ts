import { randomUUID } from "node:crypto";
import { constants as fsConstants } from "node:fs";
import { chmod, lstat, mkdir, open, rename, unlink } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { SettingsPatch } from "@windline/sdk";

export type RuntimeSettings = {
  handoffTokenCap?: number;
  enabled?: boolean;
  sessionCacheTtlDays?: number;
  [tool: `native.${string}`]: boolean | undefined;
  systemPromptMode?: "custom" | "claude_code";
  allowBackgroundTasks?: boolean;
  showDiscoveredSkills?: boolean;
  disableClaudeCodeTools?: boolean;
};

const SETTINGS_FILE = "settings.json";
const MAX_SETTINGS_BYTES = 65_536;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function settingIssue(id: string, value: unknown): string | undefined {
  if (value === undefined) return;
  switch (id) {
    case "handoffTokenCap":
      return typeof value === "number" && Number.isSafeInteger(value) && value >= 1_024 && value <= 64_000
        ? undefined : "Use an integer from 1,024 to 64,000 tokens.";
    case "sessionCacheTtlDays":
      return typeof value === "number" && Number.isSafeInteger(value) && value >= 1 && value <= 365
        ? undefined : "Use an integer from 1 to 365 days.";
    case "systemPromptMode":
      return value === "custom" || value === "claude_code" ? undefined : "Choose a system prompt mode.";
    case "allowBackgroundTasks":
    case "showDiscoveredSkills":
    case "disableClaudeCodeTools":
    case "enabled":
      return typeof value === "boolean" ? undefined : "Choose true or false.";
    default:
      if (/^native\.[A-Za-z0-9_-]{1,64}$/.test(id) && typeof value === "boolean") return;
      return "Unsupported runtime setting.";
  }
}

export function validateSettings(patch: SettingsPatch) {
  return Object.entries(patch).flatMap(([inputId, value]) => {
    const message = settingIssue(inputId, value);
    return message ? [{ inputId, message }] : [];
  });
}

export function mergeSettings(current: RuntimeSettings, patch: Record<string, unknown>): RuntimeSettings {
  const next: Record<string, unknown> = { ...current };
  for (const [id, value] of Object.entries(patch)) {
    const issue = settingIssue(id, value);
    if (issue) throw new TypeError(issue);
    if (value === undefined) delete next[id];
    else next[id] = value;
  }
  return next as RuntimeSettings;
}

function parseSettings(value: unknown): RuntimeSettings {
  if (!isRecord(value) || value.version !== 1 || !isRecord(value.values)) {
    throw new Error("Runtime settings file is invalid.");
  }
  return mergeSettings({}, value.values);
}

export class RuntimeSettingsStore {
  private values: RuntimeSettings;
  private pending: Promise<void> = Promise.resolve();

  private constructor(private readonly dataDir: string, values: RuntimeSettings) {
    this.values = values;
  }

  static async open(dataDir: string): Promise<RuntimeSettingsStore> {
    return new RuntimeSettingsStore(dataDir, await readSettings(join(dataDir, SETTINGS_FILE)));
  }

  patch(): SettingsPatch {
    return { ...this.values };
  }

  async apply(patch: SettingsPatch): Promise<void> {
    const update = this.pending.then(async () => {
      if (Object.keys(patch).length === 0) return;
      const next = mergeSettings(this.values, patch);
      await writeSettings(join(this.dataDir, SETTINGS_FILE), next);
      this.values = next;
    });
    this.pending = update.catch(() => undefined);
    await update;
  }
}

async function readSettings(path: string): Promise<RuntimeSettings> {
  await ensurePrivateDirectory(dirname(path));
  let handle;
  try {
    handle = await open(path, fsConstants.O_RDONLY | fsConstants.O_NONBLOCK | (fsConstants.O_NOFOLLOW ?? 0));
    const stat = await handle.stat();
    if (!stat.isFile() || stat.size > MAX_SETTINGS_BYTES || stat.nlink !== 1 || (stat.mode & 0o077) !== 0) {
      throw new Error("Runtime settings file is invalid.");
    }
    return parseSettings(JSON.parse(await handle.readFile({ encoding: "utf8" })) as unknown);
  } catch (error) {
    if (isRecord(error) && error.code === "ENOENT") return {};
    throw error;
  } finally {
    await handle?.close().catch(() => undefined);
  }
}

async function writeSettings(path: string, values: RuntimeSettings): Promise<void> {
  const serialized = JSON.stringify({ version: 1, values });
  if (Buffer.byteLength(serialized) > MAX_SETTINGS_BYTES) throw new TypeError("Runtime settings exceed 64 KiB.");
  const directory = dirname(path);
  await ensurePrivateDirectory(directory);

  const temporaryPath = join(directory, `.settings-${randomUUID()}.tmp`);
  let handle;
  try {
    handle = await open(temporaryPath,
      fsConstants.O_CREAT | fsConstants.O_EXCL | fsConstants.O_WRONLY | (fsConstants.O_NOFOLLOW ?? 0),
      0o600);
    await handle.writeFile(serialized, "utf8");
    await handle.sync();
    await handle.close();
    handle = undefined;
    await rename(temporaryPath, path);
    const directoryHandle = await open(directory, fsConstants.O_RDONLY | (fsConstants.O_DIRECTORY ?? 0));
    try { await directoryHandle.sync(); } finally { await directoryHandle.close(); }
  } finally {
    await handle?.close().catch(() => undefined);
    await unlink(temporaryPath).catch(() => undefined);
  }
}

async function ensurePrivateDirectory(directory: string): Promise<void> {
  await mkdir(directory, { recursive: true, mode: 0o700 });
  const directoryStat = await lstat(directory);
  if (!directoryStat.isDirectory() || directoryStat.isSymbolicLink()) {
    throw new Error("Runtime settings directory must be a real directory.");
  }
  await chmod(directory, 0o700);
}
