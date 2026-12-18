import { randomUUID } from "node:crypto";
import { constants as fsConstants } from "node:fs";
import { chmod, lstat, mkdir, open, rename, unlink } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { SettingsPatch } from "@windline/sdk";

export type RuntimeSettings = {
  handoffTokenCap?: number;
  enabled?: boolean;
  disableClaudeCodeTools?: boolean;
};

const SETTINGS_FILE = "settings.json";
const MAX_SETTINGS_BYTES = 4_096;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseSettings(value: unknown): RuntimeSettings {
  if (!isRecord(value) || value.version !== 1 || !isRecord(value.values)) {
    throw new Error("Runtime settings file is invalid.");
  }
  const stored = value.values;
  if (Object.keys(stored).some((key) => key !== "handoffTokenCap" && key !== "enabled" && key !== "disableClaudeCodeTools")) {
    throw new Error("Runtime settings file is invalid.");
  }
  const result: RuntimeSettings = {};
  if (Object.hasOwn(stored, "handoffTokenCap")) {
    const cap = stored.handoffTokenCap;
    if (typeof cap !== "number" || !Number.isSafeInteger(cap) || cap < 1_024 || cap > 64_000) {
      throw new Error("Runtime settings file is invalid.");
    }
    result.handoffTokenCap = cap;
  }
  if (Object.hasOwn(stored, "disableClaudeCodeTools")) {
    if (typeof stored.disableClaudeCodeTools !== "boolean") throw new Error("Runtime settings file is invalid.");
    result.disableClaudeCodeTools = stored.disableClaudeCodeTools;
  }
  if (Object.hasOwn(stored, "enabled")) {
    if (typeof stored.enabled !== "boolean") throw new Error("Runtime settings file is invalid.");
    result.enabled = stored.enabled;
  }
  return result;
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
      const next = { ...this.values };
      for (const [key, value] of Object.entries(patch)) {
        if (key === "handoffTokenCap") {
          if (value === undefined) delete next.handoffTokenCap;
          else if (typeof value === "number" && Number.isSafeInteger(value) && value >= 1_024 && value <= 64_000) next.handoffTokenCap = value;
          else throw new TypeError("Invalid handoff token cap.");
        } else if (key === "enabled" || key === "disableClaudeCodeTools") {
          if (value === undefined) delete next[key];
          else if (typeof value === "boolean") next[key] = value;
          else throw new TypeError("Invalid boolean setting.");
        } else {
          throw new TypeError(`Unsupported setting: ${key}.`);
        }
      }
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
  const directory = dirname(path);
  await ensurePrivateDirectory(directory);

  const temporaryPath = join(directory, `.settings-${randomUUID()}.tmp`);
  let handle;
  try {
    handle = await open(temporaryPath,
      fsConstants.O_CREAT | fsConstants.O_EXCL | fsConstants.O_WRONLY | (fsConstants.O_NOFOLLOW ?? 0),
      0o600);
    await handle.writeFile(JSON.stringify({ version: 1, values }), "utf8");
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
