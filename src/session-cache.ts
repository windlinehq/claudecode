import { createHash, randomUUID, type Hash } from "node:crypto";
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
const PRUNE_CONCURRENCY = 32;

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
  readonly canonicalRoot: string;
  readonly directory: string;
  readonly nativeProjectDirectory: string;
  readonly ttlMs: number;

  constructor(dataDir: string, ttlDays = DEFAULT_TTL_DAYS) {
    if (typeof dataDir !== "string" || dataDir.length === 0) {
      throw new TypeError("Session cache dataDir must be a non-empty path.");
    }
    if (!Number.isFinite(ttlDays) || ttlDays < 1 || ttlDays > MAX_TTL_DAYS) {
      throw new RangeError(`Session cache ttlDays must be between 1 and ${MAX_TTL_DAYS}.`);
    }
    this.canonicalRoot = canonicalDataDir(dataDir);
    this.directory = join(this.canonicalRoot, "sessions");
    this.nativeProjectDirectory = join(this.directory, "claude-home", "projects", "windline");
    this.ttlMs = ttlDays * 24 * 60 * 60 * 1000;
  }

  /** Internal helper to construct a SessionCache when canonicalRoot is already resolved. */
  static fromCanonicalRoot(canonicalRoot: string, ttlDays = DEFAULT_TTL_DAYS): SessionCache {
    if (typeof canonicalRoot !== "string" || canonicalRoot.length === 0) {
      throw new TypeError("Session cache dataDir must be a non-empty path.");
    }
    if (!Number.isFinite(ttlDays) || ttlDays < 1 || ttlDays > MAX_TTL_DAYS) {
      throw new RangeError(`Session cache ttlDays must be between 1 and ${MAX_TTL_DAYS}.`);
    }
    const instance = Object.create(SessionCache.prototype) as {
      canonicalRoot: string;
      directory: string;
      nativeProjectDirectory: string;
      ttlMs: number;
    };
    instance.canonicalRoot = canonicalRoot;
    instance.directory = join(canonicalRoot, "sessions");
    instance.nativeProjectDirectory = join(instance.directory, "claude-home", "projects", "windline");
    instance.ttlMs = ttlDays * 24 * 60 * 60 * 1000;
    return instance as SessionCache;
  }

  async get(sessionId: string): Promise<SessionRecord | undefined> {
    const path = this.pathFor(sessionId);
    if (!(await isSafeDirectoryChain(this.directory, this.canonicalRoot))) return undefined;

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
    if (!(await isSafeDirectoryChain(this.directory, this.canonicalRoot))) {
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
    if (!(await isSafeDirectoryChain(this.directory, this.canonicalRoot))) return;
    await unlink(path).catch(ignoreMissing);
  }

  /** Remove old cache records and their matching native transcripts. */
  async prune(): Promise<void> {
    const cutoff = Date.now() - this.ttlMs;
    await this.pruneDirectory(this.directory, cutoff, (name) => name.endsWith(".json"));
    await this.pruneDirectory(this.nativeProjectDirectory, cutoff, (name) => name.endsWith(".jsonl"));
  }

  private async pruneDirectory(directory: string, cutoff: number, accepts: (name: string) => boolean): Promise<void> {
    if (!(await isSafeDirectoryChain(directory, this.canonicalRoot))) return;
    let entries;
    try {
      entries = await readdir(directory, { withFileTypes: true });
    } catch {
      return;
    }
    const targets: string[] = [];
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i]!;
      if (!accepts(entry.name) || entry.isSymbolicLink() || entry.isDirectory()) continue;
      targets.push(entry.name);
    }
    if (!targets.length) return;
    let next = 0;
    const workerCount = Math.min(PRUNE_CONCURRENCY, targets.length);
    const workers: Promise<void>[] = [];
    for (let w = 0; w < workerCount; w += 1) {
      workers.push((async () => {
        while (next < targets.length) {
          const name = targets[next++]!;
          const path = join(directory, name);
          try {
            const stat = await lstat(path);
            if (stat.isFile() && !stat.isSymbolicLink() && stat.mtimeMs < cutoff) {
              await unlink(path).catch(ignoreMissing);
            }
          } catch {
            // Pruning is best effort; a later call can retry.
          }
        }
      })());
    }
    await Promise.all(workers);
  }

  private pathFor(sessionId: string): string {
    if (typeof sessionId !== "string" || sessionId.length === 0 || sessionId.length > 4096) {
      throw new TypeError("Session id must be a non-empty string of at most 4096 characters.");
    }
    const key = createHash("sha256").update(sessionId, "utf8").digest("hex");
    return join(this.directory, `${key}.json`);
  }
}

export function hashStableJson(value: unknown): string {
  const hasher = createHash("sha256");
  updateStableJson(hasher, value);
  return hasher.digest("hex");
}

export function compatibilityKeyWithHashes(args: {
  model: string;
  cwd: string;
  authKeyHash: string;
  systemPromptHash: string;
  toolsHash: string;
  allowNativeTools: boolean;
  nativeConfig?: { nativeTools: string[]; showSkills: boolean; background: boolean };
}): string {
  return hashStableJson({
    provider: CLAUDE_PROVIDER,
    model: args.model,
    cwd: args.cwd,
    authKey: args.authKeyHash,
    systemPromptHash: args.systemPromptHash,
    tools: args.toolsHash,
    allowNativeTools: args.allowNativeTools,
    ...(args.nativeConfig ? { nativeConfig: args.nativeConfig } : {}),
  });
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
  return compatibilityKeyWithHashes({
    model: args.model,
    cwd: args.cwd,
    authKeyHash: hash(args.authKey),
    systemPromptHash: args.systemPromptHash,
    toolsHash: hashStableJson(args.tools),
    allowNativeTools: args.allowNativeTools,
    ...(args.nativeConfig ? { nativeConfig: args.nativeConfig } : {}),
  });
}

function evaluateResume(
  record: SessionRecord,
  handoff: ContextHandoff,
  compatibility: string,
  trustedHandoff: boolean,
): { resumable: false } | { resumable: true; coverageMap: Map<string, { index: number; hash: string }>; servedSet: Set<string>; inputIndex: number } {
  try {
    if (!isRecordShape(record) || record.compatibility !== compatibility || (!trustedHandoff && !isHandoffShape(handoff))) {
      return { resumable: false };
    }

    const entries = handoff.entries;
    const positions = new Map<string, { index: number; hash: string }>();
    for (let index = 0; index < entries.length; index += 1) {
      const entry = entries[index]!;
      if (positions.has(entry.id)) return { resumable: false };
      positions.set(entry.id, { index, hash: entry.hash });
    }

    const inputId = handoff.input?.fromEntryId;
    const inputIndex = inputId !== undefined ? (positions.get(inputId)?.index ?? -1) : -1;
    if (inputId !== undefined && inputIndex < 0) return { resumable: false };

    const coverageMap = new Map<string, { index: number; hash: string }>();
    for (let i = 0; i < record.coverage.length; i += 1) {
      const covered = record.coverage[i]!;
      if (coverageMap.has(covered.id)) return { resumable: false };
      coverageMap.set(covered.id, { index: i, hash: covered.hash });
    }

    let compactionBoundaryIndex = -1;
    const leading = entries[0];
    if (leading && matchingOwnCompaction(record, leading)) {
      for (const part of leading.parts) {
        if (part.type !== "compaction") continue;
        const cov = coverageMap.get(part.coversThroughMessageId);
        if (cov !== undefined && cov.index > compactionBoundaryIndex) {
          compactionBoundaryIndex = cov.index;
        }
      }
    }

    let lastIndex = -1;
    for (let i = 0; i < record.coverage.length; i += 1) {
      const covered = record.coverage[i]!;
      const current = positions.get(covered.id);
      if (!current) {
        if (i <= compactionBoundaryIndex) continue;
        return { resumable: false };
      }
      if (current.hash !== covered.hash || current.index <= lastIndex) return { resumable: false };
      lastIndex = current.index;
    }

    if (lastIndex >= 0 && inputIndex <= lastIndex) return { resumable: false };

    const servedSet = new Set(record.served);
    for (let index = 0; index < lastIndex; index += 1) {
      const entry = entries[index]!;
      if (coverageMap.has(entry.id) || wasServedByClaudeSet(servedSet, entry) || matchingOwnCompaction(record, entry)) continue;
      return { resumable: false };
    }

    for (let index = 0; index < entries.length; index += 1) {
      const entry = entries[index]!;
      for (const part of entry.parts) {
        if (part.type !== "compaction") continue;
        const cov = coverageMap.get(entry.id);
        const covered = cov !== undefined && cov.hash === entry.hash;
        if (!covered && (index !== 0 || !matchingOwnCompaction(record, entry))) return { resumable: false };
      }
    }
    return { resumable: true, coverageMap, servedSet, inputIndex: inputId !== undefined ? inputIndex : entries.length };
  } catch {
    return { resumable: false };
  }
}

/** Single-pass internal planner for prepareTurn so canResume is never run twice. */
export function planResume(
  record: SessionRecord | undefined,
  handoff: ContextHandoff,
  compatibility: string | undefined,
  trustedHandoff = false,
): { canResume: boolean; historyToSend: HandoffEntry[] } {
  if (!trustedHandoff && !isHandoffShape(handoff)) {
    return { canResume: false, historyToSend: [] };
  }
  if (record && compatibility) {
    const evaluated = evaluateResume(record, handoff, compatibility, true);
    if (evaluated.resumable) {
      const historyToSend: HandoffEntry[] = [];
      for (let i = 0; i < evaluated.inputIndex; i += 1) {
        const entry = handoff.entries[i]!;
        if (
          isImportableEntry(entry) &&
          !evaluated.coverageMap.has(entry.id) &&
          !wasServedByClaudeSet(evaluated.servedSet, entry) &&
          !matchingOwnCompaction(record, entry)
        ) {
          historyToSend.push(entry);
        }
      }
      return { canResume: true, historyToSend };
    }
  }
  const prior = entriesBeforeInput(handoff);
  const historyToSend: HandoffEntry[] = [];
  for (let i = 0; i < prior.length; i += 1) {
    const entry = prior[i]!;
    if (isImportableEntry(entry)) historyToSend.push(entry);
  }
  return { canResume: false, historyToSend };
}

/** Check that every cached transcript position still agrees with canonical history. */
export function canResume(record: SessionRecord, handoff: ContextHandoff, compatibility: string): boolean {
  return evaluateResume(record, handoff, compatibility, false).resumable;
}

/** Entries before the new input which still need to be supplied to Claude. */
export function missedHistory(
  record: SessionRecord | undefined,
  handoff: ContextHandoff,
  compatibility?: string,
): HandoffEntry[] {
  if (!isHandoffShape(handoff) || !validInputBoundary(handoff)) return [];
  return planResume(record, handoff, compatibility, true).historyToSend;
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

function wasServedByClaudeSet(servedSet: ReadonlySet<string>, entry: HandoffEntry): boolean {
  return entry.origin?.provider === CLAUDE_PROVIDER && typeof entry.origin.runId === "string" && servedSet.has(entry.origin.runId);
}

function matchingOwnCompaction(record: SessionRecord, entry: HandoffEntry): boolean {
  return entry.parts.some((part) => part.type === "compaction" && part.owner === "harness" && part.provider === CLAUDE_PROVIDER &&
    record.compactions.some((report) => report.owner === "harness" && report.provider === CLAUDE_PROVIDER &&
      report.coversThroughMessageId === part.coversThroughMessageId && (report.summary ?? null) === (part.summary ?? null)));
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
  if (
    value.nativeSessionId.length > MAX_STRING_LENGTH ||
    value.compatibility.length > MAX_STRING_LENGTH ||
    value.model.length > MAX_STRING_LENGTH ||
    value.cwd.length > MAX_STRING_LENGTH
  ) return undefined;
  const coverage: CoveredEntry[] = new Array(value.coverage.length);
  for (let i = 0; i < value.coverage.length; i += 1) {
    const entry = value.coverage[i]!;
    if (entry.id.length > MAX_STRING_LENGTH || entry.hash.length > MAX_STRING_LENGTH) return undefined;
    coverage[i] = { id: entry.id, hash: entry.hash, imported: entry.imported };
  }
  const served: string[] = new Array(value.served.length);
  for (let i = 0; i < value.served.length; i += 1) {
    const item = value.served[i]!;
    if (item.length > MAX_STRING_LENGTH) return undefined;
    served[i] = item;
  }
  const compactions: CompactionReport[] = new Array(value.compactions.length);
  for (let i = 0; i < value.compactions.length; i += 1) {
    const item = value.compactions[i]!;
    if (
      item.coversThroughMessageId.length > MAX_STRING_LENGTH ||
      (typeof item.summary === "string" && item.summary.length > MAX_STRING_LENGTH)
    ) return undefined;
    compactions[i] = {
      owner: "harness",
      provider: CLAUDE_PROVIDER,
      ...(item.summary === undefined ? {} : { summary: item.summary }),
      coversThroughMessageId: item.coversThroughMessageId,
    };
  }
  return {
    nativeSessionId: value.nativeSessionId,
    compatibility: value.compatibility,
    model: value.model,
    cwd: value.cwd,
    coverage,
    served,
    compactions,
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

function updateStableJson(hasher: Hash, value: unknown): void {
  if (Array.isArray(value)) {
    hasher.update("[");
    for (let i = 0; i < value.length; i += 1) {
      if (i > 0) hasher.update(",");
      updateStableJson(hasher, value[i]);
    }
    hasher.update("]");
    return;
  }
  if (isObject(value)) {
    const keys = Object.keys(value).sort();
    hasher.update("{");
    for (let i = 0; i < keys.length; i += 1) {
      if (i > 0) hasher.update(",");
      const key = keys[i]!;
      hasher.update(JSON.stringify(key));
      hasher.update(":");
      updateStableJson(hasher, value[key]);
    }
    hasher.update("}");
    return;
  }
  hasher.update(JSON.stringify(value) ?? "null");
}

function isObject(value: unknown): value is Record<string, any> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

export function directoryChainFrom(target: string, root?: string): string[] {
  const absolute = resolve(target);
  if (root) {
    const canonicalRoot = resolve(root);
    if (absolute === canonicalRoot) return [canonicalRoot];
    const prefix = canonicalRoot.endsWith("/") ? canonicalRoot : `${canonicalRoot}/`;
    if (absolute.startsWith(prefix)) {
      const relative = absolute.slice(prefix.length).split("/").filter(Boolean);
      const chain: string[] = [canonicalRoot];
      let current = canonicalRoot;
      for (const part of relative) {
        current = join(current, part);
        chain.push(current);
      }
      return chain;
    }
  }
  const parts = absolute.split("/").filter(Boolean);
  const chain: string[] = [];
  let current = absolute.startsWith("/") ? "/" : "";
  for (const part of parts) {
    current = current ? join(current, part) : part;
    chain.push(current);
  }
  return chain;
}

async function isSafeDirectory(path: string): Promise<boolean> {
  try {
    const stat = await lstat(path);
    return stat.isDirectory() && !stat.isSymbolicLink();
  } catch {
    return false;
  }
}

async function isSafeDirectoryChain(path: string, root?: string): Promise<boolean> {
  const chain = directoryChainFrom(path, root);
  for (let i = 0; i < chain.length; i += 1) {
    if (!(await isSafeDirectory(chain[i]!))) return false;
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
