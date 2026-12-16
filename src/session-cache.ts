import { createHash, randomUUID } from "node:crypto";
import { constants as fsConstants, realpathSync } from "node:fs";
import { chmod, lstat, mkdir, open, readdir, rename, unlink } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import type { CompactionReport, ContextHandoff, HandoffEntry } from "@windline/sdk";

export const CLAUDE_PROVIDER = "windline-claudecode";
const DEFAULT_TTL_DAYS = 30;
const MAX_TTL_DAYS = 365;
const MAX_RECORD_BYTES = 16 * 1024 * 1024;
const MAX_LIST_ITEMS = 100_000;
const MAX_STRING_LENGTH = 16_384;

/** Resolve trusted ancestors before enforcing no-symlink traversal below dataDir. */
export function canonicalDataDir(dataDir: string): string {
  if (typeof dataDir !== "string" || dataDir.length === 0) {
    throw new TypeError("Session cache dataDir must be a non-empty path.");
  }
  const absolute = resolve(dataDir);
  let current = absolute;
  const missing: string[] = [];
  while (true) {
    try {
      const canonicalAncestor = realpathSync(current);
      return resolve(canonicalAncestor, ...missing);
    } catch (error) {
      const code = errorCode(error);
      if (code !== "ENOENT" && code !== "ENOTDIR") throw error;
      const parent = dirname(current);
      if (parent === current) throw error;
      missing.unshift(basename(current));
      current = parent;
    }
  }
}

export type CoveredEntry = { id: string; hash: string; imported: boolean };

export type SessionRecord = {
  nativeSessionId: string;
  compatibility: string;
  model: string;
  cwd: string;
  coverage: CoveredEntry[];
  served: string[];
  compactions: CompactionReport[];
  contextTokens?: number;
  /** SDK-reported active model window, retained only when known. */
  contextWindow?: number;
};

/**
 * Rebuildable, TTL-limited session metadata. Windline session IDs never become
 * path components; cache names are SHA-256 digests and cache contents are
 * validated on every read.
 */
export class SessionCache {
  readonly directory: string;
  readonly nativeProjectDirectory: string;
  private readonly ttlMs: number;

  constructor(dataDir: string, ttlDays = DEFAULT_TTL_DAYS) {
    if (typeof dataDir !== "string" || dataDir.length === 0) {
      throw new TypeError("Session cache dataDir must be a non-empty path.");
    }
    if (!Number.isFinite(ttlDays) || ttlDays < 1 || ttlDays > MAX_TTL_DAYS) {
      throw new RangeError(`Session cache ttlDays must be between 1 and ${MAX_TTL_DAYS}.`);
    }
    this.directory = join(canonicalDataDir(dataDir), "sessions");
    this.nativeProjectDirectory = join(this.directory, "claude-home", "projects", "windline");
    this.ttlMs = ttlDays * 24 * 60 * 60 * 1000;
  }

  async get(sessionId: string): Promise<SessionRecord | undefined> {
    const path = this.pathFor(sessionId);
    if (!(await isSafeDirectoryChain(this.directory))) return undefined;

    let handle;
    try {
      handle = await open(path, fsConstants.O_RDONLY | fsConstants.O_NONBLOCK | (fsConstants.O_NOFOLLOW ?? 0));
      const stat = await handle.stat();
      if (!stat.isFile()) return undefined;
      if (Date.now() - stat.mtimeMs > this.ttlMs || stat.size > MAX_RECORD_BYTES) {
        await handle.close();
        handle = undefined;
        await unlink(path).catch(ignoreMissing);
        return undefined;
      }
      const record = parseRecord(JSON.parse(await handle.readFile({ encoding: "utf8" })) as unknown);
      return record;
    } catch {
      // A missing, corrupt, expired, or symlinked cache record is a cache miss.
      return undefined;
    } finally {
      await handle?.close().catch(() => undefined);
    }
  }

  async set(sessionId: string, value: SessionRecord): Promise<void> {
    const path = this.pathFor(sessionId);
    const record = parseRecord(value);
    if (!record) throw new TypeError("Invalid session cache record.");

    await mkdir(this.directory, { recursive: true, mode: 0o700 });
    if (!(await isSafeDirectoryChain(this.directory))) {
      throw new Error("Session cache path must be a directory, not a symbolic link.");
    }
    await chmod(this.directory, 0o700);

    const serialized = JSON.stringify(record);
    if (Buffer.byteLength(serialized, "utf8") > MAX_RECORD_BYTES) {
      throw new RangeError("Session cache record is too large.");
    }

    const tempPath = join(this.directory, `.${basename(path)}.${randomUUID()}.tmp`);
    let handle;
    try {
      handle = await open(tempPath,
        fsConstants.O_CREAT | fsConstants.O_EXCL | fsConstants.O_WRONLY | (fsConstants.O_NOFOLLOW ?? 0),
        0o600);
      await handle.writeFile(serialized, "utf8");
      await handle.sync();
      await handle.close();
      handle = undefined;
      await rename(tempPath, path);
    } catch (error) {
      await handle?.close().catch(() => undefined);
      await unlink(tempPath).catch(() => undefined);
      throw error;
    }
  }

  async delete(sessionId: string): Promise<void> {
    const path = this.pathFor(sessionId);
    if (!(await isSafeDirectoryChain(this.directory))) return;
    await unlink(path).catch(ignoreMissing);
  }

  /** Remove old cache records and their matching native transcripts. */
  async prune(): Promise<void> {
    const cutoff = Date.now() - this.ttlMs;
    await this.pruneDirectory(this.directory, cutoff, (name) => name.endsWith(".json"));
    await this.pruneDirectory(this.nativeProjectDirectory, cutoff, (name) => name.endsWith(".jsonl"));
  }

  private async pruneDirectory(directory: string, cutoff: number, accepts: (name: string) => boolean): Promise<void> {
    if (!(await isSafeDirectoryChain(directory))) return;
    let names: string[];
    try {
      names = await readdir(directory);
    } catch {
      return;
    }
    await Promise.all(names.filter(accepts).map(async (name) => {
      const path = join(directory, name);
      try {
        const stat = await lstat(path);
        if (stat.isFile() && !stat.isSymbolicLink() && stat.mtimeMs < cutoff) {
          await unlink(path).catch(ignoreMissing);
        }
      } catch {
        // Pruning is best effort; a later call can retry.
      }
    }));
  }

  private pathFor(sessionId: string): string {
    if (typeof sessionId !== "string" || sessionId.length === 0 || sessionId.length > 4096) {
      throw new TypeError("Session id must be a non-empty string of at most 4096 characters.");
    }
    const key = createHash("sha256").update(sessionId, "utf8").digest("hex");
    return join(this.directory, `${key}.json`);
  }
}

export function compatibilityKey(args: {
  model: string;
  cwd: string;
  authKey: string;
  systemPromptHash: string;
  tools: unknown;
  allowNativeTools: boolean;
  nativeConfig?: { nativeTools: string[]; showSkills: boolean; background: boolean };
}): string {
  return hash(stableJson({
    provider: CLAUDE_PROVIDER,
    model: args.model,
    cwd: args.cwd,
    authKey: hash(args.authKey),
    systemPromptHash: args.systemPromptHash,
    tools: args.tools,
    allowNativeTools: args.allowNativeTools,
    ...(args.nativeConfig ? { nativeConfig: args.nativeConfig } : {}),
  }));
}

/** Check that every cached transcript position still agrees with canonical history. */
export function canResume(record: SessionRecord, handoff: ContextHandoff, compatibility: string): boolean {
  try {
    if (!isRecordShape(record) || record.compatibility !== compatibility || !isHandoffShape(handoff) || !validInputBoundary(handoff)) {
      return false;
    }

    const positions = new Map<string, { index: number; hash: string }>();
    for (let index = 0; index < handoff.entries.length; index += 1) {
      const entry = handoff.entries[index]!;
      if (positions.has(entry.id)) return false;
      positions.set(entry.id, { index, hash: entry.hash });
    }

    let lastIndex = -1;
    const coveredIds = new Set<string>();
    for (const covered of record.coverage) {
      if (coveredIds.has(covered.id)) return false;
      coveredIds.add(covered.id);
      const current = positions.get(covered.id);
      if (!current) {
        if (wasCoveredByOwnCompaction(record, handoff.entries, covered.id)) continue;
        return false;
      }
      if (current.hash !== covered.hash || current.index <= lastIndex) return false;
      lastIndex = current.index;
    }

    const inputIndex = handoff.input
      ? handoff.entries.findIndex((entry) => entry.id === handoff.input!.fromEntryId)
      : -1;
    if (lastIndex >= 0 && inputIndex <= lastIndex) return false;

    for (let index = 0; index < lastIndex; index += 1) {
      const entry = handoff.entries[index]!;
      if (coveredIds.has(entry.id) || wasServedByClaude(record, entry) || matchingOwnCompaction(record, entry)) continue;
      return false;
    }

    for (let index = 0; index < handoff.entries.length; index += 1) {
      const entry = handoff.entries[index]!;
      for (const part of entry.parts) {
        if (part.type !== "compaction") continue;
        const covered = record.coverage.some((item) => item.id === entry.id && item.hash === entry.hash);
        if (!covered && (index !== 0 || !matchingOwnCompaction(record, entry))) return false;
      }
    }
    return true;
  } catch {
    return false;
  }
}

/** Entries before the new input which still need to be supplied to Claude. */
export function missedHistory(
  record: SessionRecord | undefined,
  handoff: ContextHandoff,
  compatibility?: string,
): HandoffEntry[] {
  if (!isHandoffShape(handoff) || !validInputBoundary(handoff)) return [];
  const prior = entriesBeforeInput(handoff).filter(isImportableEntry);
  if (!record || !compatibility || !canResume(record, handoff, compatibility)) return prior;

  const covered = new Set(record.coverage.map((entry) => entry.id));
  return prior.filter((entry) => !covered.has(entry.id) && !wasServedByClaude(record, entry) && !matchingOwnCompaction(record, entry));
}

export function entriesBeforeInput(handoff: ContextHandoff): HandoffEntry[] {
  if (!handoff.input) return handoff.entries;
  const index = handoff.entries.findIndex((entry) => entry.id === handoff.input!.fromEntryId);
  return index < 0 ? [] : handoff.entries.slice(0, index);
}

export function isImportableEntry(entry: HandoffEntry): boolean {
  for (const part of entry.parts) {
    if (part.type === "compaction") return typeof part.summary === "string" && part.summary.length > 0;
  }
  return true;
}

export function isReadableCompaction(entry: HandoffEntry): boolean {
  return entry.parts.some((part) => part.type === "compaction" && typeof part.summary === "string" && part.summary.length > 0);
}

function wasServedByClaude(record: SessionRecord, entry: HandoffEntry): boolean {
  return entry.origin?.provider === CLAUDE_PROVIDER && typeof entry.origin.runId === "string" && record.served.includes(entry.origin.runId);
}

function matchingOwnCompaction(record: SessionRecord, entry: HandoffEntry): boolean {
  return entry.parts.some((part) => part.type === "compaction" && part.owner === "harness" && part.provider === CLAUDE_PROVIDER &&
    record.compactions.some((report) => report.owner === "harness" && report.provider === CLAUDE_PROVIDER &&
      report.coversThroughMessageId === part.coversThroughMessageId && (report.summary ?? null) === (part.summary ?? null)));
}

function wasCoveredByOwnCompaction(record: SessionRecord, entries: HandoffEntry[], missingId: string): boolean {
  const seenIndex = record.coverage.findIndex((entry) => entry.id === missingId);
  const leading = entries[0];
  if (seenIndex < 0 || !leading || !matchingOwnCompaction(record, leading)) return false;
  return leading.parts.some((part) => {
    if (part.type !== "compaction") return false;
    const boundaryIndex = record.coverage.findIndex((entry) => entry.id === part.coversThroughMessageId);
    return boundaryIndex >= 0 && seenIndex <= boundaryIndex;
  });
}

function validInputBoundary(handoff: ContextHandoff): boolean {
  return !handoff.input || handoff.entries.some((entry) => entry.id === handoff.input!.fromEntryId);
}

function isHandoffShape(value: unknown): value is ContextHandoff {
  return isObject(value) && Array.isArray(value.entries) &&
    (value.input === undefined || (isObject(value.input) && typeof value.input.fromEntryId === "string")) &&
    value.entries.every((entry: unknown) => isObject(entry) && typeof entry.id === "string" &&
      typeof entry.hash === "string" && Array.isArray(entry.parts) &&
      entry.parts.every((part: unknown) => isObject(part) && typeof part.type === "string"));
}

function isRecordShape(value: unknown): value is SessionRecord {
  if (!isObject(value) || typeof value.nativeSessionId !== "string" || !value.nativeSessionId ||
      typeof value.compatibility !== "string" || !value.compatibility || typeof value.model !== "string" ||
      typeof value.cwd !== "string" || !Array.isArray(value.coverage) || value.coverage.length > MAX_LIST_ITEMS ||
      !value.coverage.every((item) => isObject(item) && typeof item.id === "string" && typeof item.hash === "string" && typeof item.imported === "boolean") ||
      !Array.isArray(value.served) || value.served.length > MAX_LIST_ITEMS || !value.served.every((item) => typeof item === "string") ||
      !Array.isArray(value.compactions) || value.compactions.length > MAX_LIST_ITEMS || !value.compactions.every(isOwnCompaction)) return false;
  if (value.contextTokens !== undefined && (typeof value.contextTokens !== "number" || !Number.isFinite(value.contextTokens) || value.contextTokens < 0)) return false;
  if (value.contextWindow !== undefined && (!Number.isSafeInteger(value.contextWindow) || (value.contextWindow as number) < 1)) return false;
  if (!isUuid(value.nativeSessionId)) return false;
  return true;
}

function isOwnCompaction(value: unknown): value is CompactionReport {
  return isObject(value) && value.owner === "harness" && value.provider === CLAUDE_PROVIDER &&
    typeof value.coversThroughMessageId === "string" &&
    (value.summary === undefined || value.summary === null || typeof value.summary === "string");
}

function parseRecord(value: unknown): SessionRecord | undefined {
  if (!isRecordShape(value)) return undefined;
  const strings = [value.nativeSessionId, value.compatibility, value.model, value.cwd,
    ...value.coverage.flatMap(({ id, hash }) => [id, hash]), ...value.served];
  if (strings.some((item) => item.length > MAX_STRING_LENGTH) ||
      value.compactions.some((item) => item.coversThroughMessageId.length > MAX_STRING_LENGTH ||
        (typeof item.summary === "string" && item.summary.length > MAX_STRING_LENGTH))) return undefined;
  return {
    nativeSessionId: value.nativeSessionId,
    compatibility: value.compatibility,
    model: value.model,
    cwd: value.cwd,
    coverage: value.coverage.map((entry) => ({ id: entry.id, hash: entry.hash, imported: entry.imported })),
    served: [...value.served],
    compactions: value.compactions.map((item) => ({
      owner: "harness",
      provider: CLAUDE_PROVIDER,
      ...(item.summary === undefined ? {} : { summary: item.summary }),
      coversThroughMessageId: item.coversThroughMessageId,
    })),
    ...(value.contextTokens === undefined ? {} : { contextTokens: value.contextTokens }),
    ...(value.contextWindow === undefined ? {} : { contextWindow: value.contextWindow }),
  };
}

function hash(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function isUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value);
}

function stableJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableJson).join(",")}]`;
  if (isObject(value)) {
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${stableJson(value[key])}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

function isObject(value: unknown): value is Record<string, any> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

async function isSafeDirectory(path: string): Promise<boolean> {
  try {
    const stat = await lstat(path);
    return stat.isDirectory() && !stat.isSymbolicLink();
  } catch {
    return false;
  }
}

async function isSafeDirectoryChain(path: string): Promise<boolean> {
  const absolute = resolve(path);
  const parts = absolute.split("/").filter(Boolean);
  let current = "/";
  for (const part of parts) {
    current = join(current, part);
    if (!(await isSafeDirectory(current))) return false;
  }
  return true;
}

function isMissing(error: unknown): boolean {
  return errorCode(error) === "ENOENT";
}

function ignoreMissing(error: unknown): void {
  if (!isMissing(error)) throw error;
}

function errorCode(error: unknown): unknown {
  if ((typeof error !== "object" && typeof error !== "function") || error === null) return undefined;
  return (error as { code?: unknown }).code;
}
