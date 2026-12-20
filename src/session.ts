import { createHash, randomUUID } from "node:crypto";
import { resolve } from "node:path";
import type { ContextHandoff, InferenceRunOptions, InferenceRunRequest, InferenceToolSpec } from "@windline/sdk";
import {
  inferenceError,
  prependHistory,
  selectHistoryInternal,
  turnContentInternal,
  type ClaudeContent,
  type SelectedHistory,
} from "./handoff.js";
import {
  CLAUDE_PROVIDER,
  SessionCache,
  canResume,
  canonicalDataDir,
  compatibilityKey,
  compatibilityKeyWithHashes,
  entriesBeforeInput,
  hashStableJson,
  missedHistory,
  planResume,
  type SessionRecord,
} from "./session-cache.js";
import {
  CLAUDE_CODE_PROJECT_DIR_NAME,
  claudeConfigDir,
  hasNativeSessionFromRoot,
  removeNativeSessionFromRoot,
  writeSessionHistory,
} from "./session-jsonl.js";

export const DEFAULT_SESSION_CACHE_TTL_DAYS = 30;
const AUTO_PRUNE_INTERVAL_MS = 15 * 60 * 1000;
const PRUNE_TRACKER_MAX = 256;
const sessionLockTails = new Map<string, Promise<void>>();
const lastPruneByDir = new Map<string, { at: number; ttlMs: number }>();

export { CLAUDE_CODE_PROJECT_DIR_NAME, claudeConfigDir };
export { SessionCache, canResume, compatibilityKey, missedHistory };
export type { SessionRecord };

export type PrepareTurnConfig = {
  handoffTokenCap?: number;
  sessionCacheTtlDays?: number;
};

export type PreparedFallback = { content: ClaudeContent; sessionId?: string };

export type PreparedTurn = {
  content: ClaudeContent;
  resume?: string;
  sessionId?: string;
  fallback(): Promise<PreparedFallback>;
  commit(nativeId: string, contextTokens?: number, contextWindow?: number): Promise<void>;
  close(): Promise<void>;
};

export type PrepareTurnArgs = {
  warn?: (message: string) => void;
  dataDir: string;
  cwd: string;
  contextWindow?: number;
  systemPromptMode?: "custom" | "claude_code";
  /** Non-secret fingerprint of the selected auth mode/account/backend. */
  authKey: string;
  nativeConfig?: { nativeTools: string[]; showSkills: boolean; background: boolean };
  req: InferenceRunRequest;
  opts: InferenceRunOptions;
  config?: PrepareTurnConfig;
};

export type PrepareTurnInternalOptions = {
  trustedRequest?: boolean;
  canonicalRoot?: string;
  toolSpecs?: readonly InferenceToolSpec[];
};

/**
 * Prepare one Claude Code prompt and its optional native-session continuation.
 * Claude's transcript cache remains rebuildable from the canonical handoff.
 */
export async function prepareTurn(args: PrepareTurnArgs): Promise<PreparedTurn> {
  return prepareTurnInternal(args);
}

/** Internal variant allowing trusted callers downstream of validateRequest to avoid redundant work. */
export async function prepareTurnInternal(
  args: PrepareTurnArgs,
  internal?: PrepareTurnInternalOptions,
): Promise<PreparedTurn> {
  if (!args || typeof args.dataDir !== "string" || !args.dataDir || typeof args.cwd !== "string" || !args.cwd) {
    throw new TypeError("prepareTurn requires dataDir and cwd paths.");
  }
  if (typeof args.authKey !== "string") throw new TypeError("prepareTurn requires a non-secret authKey fingerprint.");
  throwIfAborted(args.opts.signal);

  const trustedRequest = internal?.trustedRequest === true;
  const cwd = resolve(args.cwd);
  const req = args.req;
  const opts = args.opts;
  const content = await turnContentInternal(req, opts, trustedRequest);
  if (!req.handoff) {
    return {
      content,
      fallback: async () => ({ content }),
      commit: async () => undefined,
      close: async () => undefined,
    };
  }

  const handoff = req.handoff;
  if (!trustedRequest) validateSessionHandoff(handoff);
  const canonicalRoot = internal?.canonicalRoot ?? canonicalDataDir(args.dataDir);
  const releaseSessionLock = await acquireSessionLock(`${resolve(args.dataDir)}\u0000${handoff.sessionId}`, opts.signal);
  try {
    const ttlDays = args.config?.sessionCacheTtlDays ?? DEFAULT_SESSION_CACHE_TTL_DAYS;
    const cache = SessionCache.fromCanonicalRoot(canonicalRoot, ttlDays);
    const invalidate = () => cache.delete(handoff.sessionId).catch(() => args.warn?.("Session cache invalidation failed."));
    const now = Date.now();
    const prevPrune = lastPruneByDir.get(cache.directory);
    if (!prevPrune || now - prevPrune.at >= AUTO_PRUNE_INTERVAL_MS || cache.ttlMs < prevPrune.ttlMs) {
      try {
        await cache.prune();
        if (lastPruneByDir.size >= PRUNE_TRACKER_MAX && !lastPruneByDir.has(cache.directory)) {
          const oldest = lastPruneByDir.keys().next().value;
          if (oldest !== undefined) lastPruneByDir.delete(oldest);
        }
        lastPruneByDir.set(cache.directory, { at: now, ttlMs: cache.ttlMs });
      } catch {
        args.warn?.("Session cache pruning failed.");
      }
    }

    const systemPromptHash = hash([
      args.systemPromptMode ?? "custom",
      handoff.systemPromptHash ?? "",
      req.systemPrompt ?? "",
    ].join("\u0000"));
    const toolSpecs = internal?.toolSpecs ?? opts.tools?.list() ?? handoff.tools ?? [];
    const authKeyHash = hash(args.authKey);
    const toolsHash = hashStableJson(toolSpecs);
    const compatibilityFor = (targetCwd: string) => compatibilityKeyWithHashes({
      model: req.model,
      cwd: targetCwd,
      authKeyHash,
      systemPromptHash,
      toolsHash,
      allowNativeTools: req.allowNativeTools === true,
      nativeConfig: args.nativeConfig,
    });

    const compatibility = compatibilityFor(cwd);
    const baseRecord = await cache.get(handoff.sessionId);
    // Claude stores all Windline transcripts in the same private project.
    // Check the prior cwd with today's prompt, tools, auth and model. The SDK
    // resumes in the new cwd and commit records it only after a successful turn.
    const previousKey = baseRecord && baseRecord.cwd !== cwd ? compatibilityFor(baseRecord.cwd) : compatibility;
    const nativeTranscriptExists = baseRecord
      ? await hasNativeSessionFromRoot(canonicalRoot, baseRecord.nativeSessionId)
      : false;
    if (baseRecord && !nativeTranscriptExists) await invalidate();
    const planned = baseRecord && nativeTranscriptExists
      ? planResume(baseRecord, handoff, previousKey, true)
      : planResume(undefined, handoff, undefined, true);
    const resumedRecord = planned.canResume ? baseRecord : undefined;
    const contextWindow = isContextWindow(resumedRecord?.contextWindow) ? resumedRecord.contextWindow : args.contextWindow;
    const historyToSend = planned.historyToSend;
    const tokenCap = args.config?.handoffTokenCap;
    const historyOptions = {
      tokenCap,
      contextWindow,
      systemPrompt: req.systemPrompt,
      toolSpecs,
      ...(resumedRecord?.contextTokens === undefined ? {} : { contextTokens: resumedRecord.contextTokens }),
    };
    const selected = selectHistoryInternal(handoff, historyToSend, historyOptions, trustedRequest);
    let activeNativeId: string | undefined;
    let activeResume: string | undefined;
    let activeSessionId: string | undefined;
    let activeRecord: SessionRecord | undefined = resumedRecord;
    let activeSelected = selected;
    let activeContent: ClaudeContent;
    let committed = false;
    let closed = false;
    let fallbackPromise: Promise<PreparedFallback> | undefined;

    if (resumedRecord) {
      activeNativeId = resumedRecord.nativeSessionId;
      activeResume = resumedRecord.nativeSessionId;
      activeContent = prependHistory(content, selected.content);
    } else if (selected.content) {
      try {
        const written = await writeSessionHistory({ dataDir: args.dataDir, canonicalRoot, cwd, handoff, selected });
        activeNativeId = written.nativeSessionId;
        activeResume = written.nativeSessionId;
        activeContent = content;
      } catch {
        args.warn?.("Native transcript import failed. Including history in the prompt.");
        activeRecord = undefined;
        const fresh = await makeFallbackPlan({ args, canonicalRoot, invalidate, content, cwd, tokenCap, contextWindow, toolSpecs, removeNativeId: undefined, trustedRequest });
        activeNativeId = fresh.sessionId;
        activeSessionId = fresh.sessionId;
        activeContent = fresh.content;
        activeSelected = fresh.selected;
        fallbackPromise = Promise.resolve({ content: fresh.content, sessionId: fresh.sessionId });
      }
    } else {
      activeNativeId = randomUUID();
      activeSessionId = activeNativeId;
      activeContent = content;
    }

    const fallback = async (): Promise<PreparedFallback> => {
      if (fallbackPromise) return fallbackPromise;
      fallbackPromise = (async () => {
        const removeNativeId = activeNativeId;
        activeRecord = undefined;
        activeResume = undefined;
        await invalidate();
        const fresh = await makeFallbackPlan({ args, canonicalRoot, invalidate, content, cwd, tokenCap, contextWindow, toolSpecs, removeNativeId, trustedRequest });
        activeNativeId = fresh.sessionId;
        activeSelected = fresh.selected;
        return { content: fresh.content, sessionId: fresh.sessionId };
      })();
      return fallbackPromise;
    };

    const commit = async (nativeId: string, contextTokens?: number, reportedContextWindow?: number): Promise<void> => {
      if (committed || closed) return;
      if (typeof nativeId !== "string" || !nativeId || nativeId !== activeNativeId) {
        await invalidate();
        committed = true;
        return;
      }

      const inputIndex = handoff.entries.findIndex((entry) => entry.id === handoff.input!.fromEntryId);
      const coverage = mergeCoverage({
        handoff,
        inputIndex,
        selected: activeSelected,
        previous: activeRecord,
        provider: CLAUDE_PROVIDER,
      });
      const runId = req.runId ?? handoff.runId;
      const served = [...(activeRecord?.served ?? [])];
      if (runId && !served.includes(runId)) served.push(runId);
      const storedContextWindow = isContextWindow(reportedContextWindow) ? reportedContextWindow
        : isContextWindow(activeRecord?.contextWindow) ? activeRecord.contextWindow
          : isContextWindow(resumedRecord?.contextWindow) ? resumedRecord.contextWindow
            : undefined;
      const record: SessionRecord = {
        nativeSessionId: nativeId,
        compatibility,
        model: req.model,
        cwd,
        coverage,
        served: served.slice(-20_000),
        compactions: activeRecord?.compactions ?? [],
        ...(isContextTokenCount(contextTokens)
          ? { contextTokens }
          : activeRecord?.contextTokens === undefined ? {} : { contextTokens: activeRecord.contextTokens }),
        ...(storedContextWindow === undefined ? {} : { contextWindow: storedContextWindow }),
      };

      try {
        await cache.set(handoff.sessionId, record);
      } catch {
        args.warn?.("Session cache write failed. The next turn may need to rebuild history.");
        // Cache writes are an optimization. The transcript can be rebuilt from
        // the canonical handoff, so a write failure must not fail a completed run.
        await invalidate();
      }
      committed = true;
    };

    const close = async (): Promise<void> => {
      if (closed) return;
      closed = true;
      try {
        if (!committed) {
          await invalidate();
          if (activeNativeId) await removeNativeSessionFromRoot(canonicalRoot, activeNativeId);
        }
      } finally {
        releaseSessionLock();
      }
    };

    return {
      content: activeContent,
      ...(activeResume ? { resume: activeResume } : {}),
      ...(!activeResume && activeSessionId ? { sessionId: activeSessionId } : {}),
      fallback,
      commit,
      close,
    };
  } catch (error) {
    releaseSessionLock();
    throw error;
  }
}

async function makeFallbackPlan(args: {
  args: PrepareTurnArgs;
  canonicalRoot: string;
  invalidate: () => Promise<void>;
  content: ClaudeContent;
  cwd: string;
  tokenCap: number | undefined;
  contextWindow: number | undefined;
  toolSpecs: unknown;
  removeNativeId: string | undefined;
  trustedRequest: boolean;
}): Promise<{ content: ClaudeContent; sessionId: string; selected: SelectedHistory }> {
  if (args.removeNativeId) await removeNativeSessionFromRoot(args.canonicalRoot, args.removeNativeId);
  const handoff = args.args.req.handoff;
  if (!handoff) {
    return { content: args.content, sessionId: randomUUID(), selected: { content: "", header: "", included: [], omitted: [] } };
  }
  const allPrior = entriesBeforeInput(handoff);
  const selected = selectHistoryInternal(handoff, allPrior, {
    tokenCap: args.tokenCap,
    contextWindow: args.contextWindow,
    systemPrompt: args.args.req.systemPrompt,
    toolSpecs: args.toolSpecs,
  }, args.trustedRequest);
  await args.invalidate();
  return {
    content: prependHistory(args.content, selected.content),
    sessionId: randomUUID(),
    selected,
  };
}

function mergeCoverage(args: {
  handoff: ContextHandoff;
  inputIndex: number;
  selected: SelectedHistory;
  previous: SessionRecord | undefined;
  provider: string;
}): SessionRecord["coverage"] {
  if (args.inputIndex < 0) throw inferenceError("invalid_request", "The handoff input entry is missing.");
  const existing = new Map((args.previous?.coverage ?? []).map((item) => [item.id, item]));
  const previousServed = new Set(args.previous?.served ?? []);
  const included = new Set(args.selected.included.map((entry) => entry.id));
  const result = [...(args.previous?.coverage ?? [])];

  for (let index = 0; index < args.inputIndex; index += 1) {
    const entry = args.handoff.entries[index]!;
    if (existing.has(entry.id)) continue;
    const servedByThisProvider = entry.origin?.provider === args.provider &&
      typeof entry.origin.runId === "string" && previousServed.has(entry.origin.runId);
    result.push({ id: entry.id, hash: entry.hash, imported: servedByThisProvider || included.has(entry.id) });
  }

  // turnContent sends every user entry from the input boundary through the
  // handoff tail. Mark each as covered so a later turn won't send it twice.
  for (let index = args.inputIndex; index < args.handoff.entries.length; index += 1) {
    const entry = args.handoff.entries[index]!;
    if (index !== args.inputIndex && entry.role !== "user") continue;
    if (!existing.has(entry.id)) result.push({ id: entry.id, hash: entry.hash, imported: true });
  }
  return result.slice(-100_000);
}

function validateSessionHandoff(handoff: ContextHandoff): void {
  if (!handoff || typeof handoff.sessionId !== "string" || !handoff.sessionId || !Array.isArray(handoff.entries) || !handoff.input) {
    throw inferenceError("invalid_request", "The session handoff is malformed.");
  }
  const seen = new Set<string>();
  for (const entry of handoff.entries) {
    if (!entry || typeof entry.id !== "string" || !entry.id || typeof entry.hash !== "string" || !Array.isArray(entry.parts) || seen.has(entry.id)) {
      throw inferenceError("invalid_request", "The session handoff contains an invalid or duplicate entry.");
    }
    seen.add(entry.id);
  }
  if (!seen.has(handoff.input.fromEntryId)) throw inferenceError("invalid_request", "The handoff input entry is missing.");
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw inferenceError("cancelled", "Inference input preparation was cancelled.");
}

async function acquireSessionLock(key: string, signal?: AbortSignal): Promise<() => void> {
  const previous = sessionLockTails.get(key) ?? Promise.resolve();
  let unlockCurrent!: () => void;
  const current = new Promise<void>((resolve) => { unlockCurrent = resolve; });
  const tail = previous.catch(() => undefined).then(() => current);
  sessionLockTails.set(key, tail);

  try {
    if (signal?.aborted) throw inferenceError("cancelled", "Inference input preparation was cancelled.");
    if (signal) {
      await new Promise<void>((resolvePromise, rejectPromise) => {
        let settled = false;
        const cleanup = () => signal.removeEventListener("abort", onAbort);
        const onAbort = () => {
          if (settled) return;
          settled = true;
          cleanup();
          rejectPromise(inferenceError("cancelled", "Inference input preparation was cancelled."));
        };
        signal.addEventListener("abort", onAbort, { once: true });
        previous.then(() => {
          if (settled) return;
          settled = true;
          cleanup();
          resolvePromise();
        }, () => {
          if (settled) return;
          settled = true;
          cleanup();
          resolvePromise();
        });
      });
    } else {
      await previous.catch(() => undefined);
    }
    if (signal?.aborted) throw inferenceError("cancelled", "Inference input preparation was cancelled.");
  } catch (error) {
    unlockCurrent();
    void tail.then(() => {
      if (sessionLockTails.get(key) === tail) sessionLockTails.delete(key);
    });
    throw error;
  }

  let released = false;
  return () => {
    if (released) return;
    released = true;
    unlockCurrent();
    void tail.then(() => {
      if (sessionLockTails.get(key) === tail) sessionLockTails.delete(key);
    });
  };
}

function hash(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function isContextTokenCount(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function isContextWindow(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) > 0;
}
