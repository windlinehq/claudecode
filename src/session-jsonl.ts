import { randomUUID } from "node:crypto";
import { constants as fsConstants } from "node:fs";
import { link, lstat, mkdir, open, unlink } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import type { ContextHandoff, HandoffEntry, HandoffEntryPart, ToolResultPart } from "@windline/sdk";
import { renderHistoryEntry, type SelectedHistory } from "./handoff.js";
import { canonicalDataDir, CLAUDE_PROVIDER, directoryChainFrom } from "./session-cache.js";

export const CLAUDE_CODE_PROJECT_DIR_NAME = "windline";
const MAX_TRANSCRIPT_BYTES = 16 * 1024 * 1024;
const MAX_TOOL_ARGUMENT_CHARS = 1_000;
const MAX_TOOL_RESULT_CHARS = 2_000;

type JsonTextBlock = { type: "text"; text: string };
type JsonToolUseBlock = { type: "tool_use"; id: string; name: string; input: unknown };
type JsonToolResultBlock = {
  type: "tool_result";
  tool_use_id: string;
  content: string | JsonTextBlock[];
  is_error?: boolean;
};
type JsonBlock = JsonTextBlock | JsonToolUseBlock | JsonToolResultBlock;
type TranscriptEntry = Record<string, unknown>;

export type WrittenSession = { nativeSessionId: string; path: string };

export function claudeConfigDir(dataDir: string): string {
  return join(canonicalDataDir(dataDir), "sessions", "claude-home");
}

export function claudeProjectDirName(): string {
  return CLAUDE_CODE_PROJECT_DIR_NAME;
}

export function nativeSessionPath(dataDir: string, nativeSessionId: string): string {
  if (!isUuid(nativeSessionId)) throw new TypeError("Native Claude session ID must be a UUID.");
  return join(claudeConfigDir(dataDir), "projects", CLAUDE_CODE_PROJECT_DIR_NAME, `${nativeSessionId}.jsonl`);
}

function nativeProjectDirFromRoot(canonicalRoot: string): string {
  return join(canonicalRoot, "sessions", "claude-home", "projects", CLAUDE_CODE_PROJECT_DIR_NAME);
}

/** Check that a cached native-session transcript still exists as a regular file. */
export async function hasNativeSession(dataDir: string, nativeSessionId: string): Promise<boolean> {
  try {
    return await hasNativeSessionFromRoot(canonicalDataDir(dataDir), nativeSessionId);
  } catch {
    return false;
  }
}

export async function hasNativeSessionFromRoot(canonicalRoot: string, nativeSessionId: string): Promise<boolean> {
  try {
    if (!isUuid(nativeSessionId)) return false;
    const directory = nativeProjectDirFromRoot(canonicalRoot);
    if (!(await hasSafeDirectoryChain(directory, canonicalRoot))) return false;
    const stat = await lstat(join(directory, `${nativeSessionId}.jsonl`));
    return stat.isFile() && !stat.isSymbolicLink() && stat.size > 0;
  } catch {
    return false;
  }
}

/** Write a minimal, linear Claude Code transcript for a new SDK resume. */
export async function writeSessionHistory(args: {
  dataDir: string;
  canonicalRoot?: string;
  cwd: string;
  handoff: ContextHandoff;
  selected: SelectedHistory;
  nativeSessionId?: string;
}): Promise<WrittenSession> {
  const nativeSessionId = args.nativeSessionId ?? randomUUID();
  if (!isUuid(nativeSessionId)) throw new TypeError("Native Claude session ID must be a UUID.");
  const cwd = resolve(args.cwd);
  const root = args.canonicalRoot ?? canonicalDataDir(args.dataDir);
  const directory = nativeProjectDirFromRoot(root);
  const path = join(directory, `${nativeSessionId}.jsonl`);
  await ensureDirectory(directory, root);

  const lines = buildTranscript(args.handoff, args.selected, nativeSessionId, cwd);
  if (!lines.length) throw new Error("Cannot write an empty Claude session transcript.");
  const serialized = `${lines.map((entry) => JSON.stringify(entry)).join("\n")}\n`;
  if (Buffer.byteLength(serialized, "utf8") > MAX_TRANSCRIPT_BYTES) {
    throw new RangeError("Synthesized Claude session transcript is too large.");
  }

  const tempPath = join(directory, `.${basename(path)}.${randomUUID()}.tmp`);
  let handle;
  let linked = false;
  try {
    handle = await open(tempPath,
      fsConstants.O_CREAT | fsConstants.O_EXCL | fsConstants.O_WRONLY | (fsConstants.O_NOFOLLOW ?? 0),
      0o600);
    await handle.writeFile(serialized, "utf8");
    await handle.sync();
    await handle.close();
    handle = undefined;
    // link() creates the destination atomically and fails if it already exists.
    await link(tempPath, path);
    linked = true;
    await unlink(tempPath);
    await syncDirectory(directory);
    return { nativeSessionId, path };
  } catch (error) {
    await handle?.close().catch(() => undefined);
    await unlink(tempPath).catch(() => undefined);
    if (linked) await unlink(path).catch(() => undefined);
    throw error;
  }
}

export async function removeNativeSession(dataDir: string, nativeSessionId: string): Promise<void> {
  if (!isUuid(nativeSessionId)) return;
  try {
    await removeNativeSessionFromRoot(canonicalDataDir(dataDir), nativeSessionId);
  } catch {
    // Missing or unsafe paths are already unusable as resumable sessions.
  }
}

export async function removeNativeSessionFromRoot(canonicalRoot: string, nativeSessionId: string): Promise<void> {
  if (!isUuid(nativeSessionId)) return;
  try {
    const parent = nativeProjectDirFromRoot(canonicalRoot);
    if (!(await hasSafeDirectoryChain(parent, canonicalRoot))) return;
    await unlink(join(parent, `${nativeSessionId}.jsonl`)).catch(ignoreMissing);
  } catch {
    // Missing or unsafe paths are already unusable as resumable sessions.
  }
}

function buildTranscript(
  handoff: ContextHandoff,
  selected: SelectedHistory,
  sessionId: string,
  cwd: string,
): TranscriptEntry[] {
  const result: TranscriptEntry[] = [];
  const toolCalls = pairedToolCalls(handoff.entries, selected.included);
  const generatedIds = new Map<string, string>();
  const callAssistantEntries = new Map<string, string>();
  let parentUuid: string | null = null;

  const append = (type: string, fields: Record<string, unknown> = {}): string => {
    const uuid = randomUUID();
    result.push({
      type,
      uuid,
      parentUuid,
      isSidechain: false,
      sessionId,
      timestamp: new Date().toISOString(),
      cwd,
      userType: "external",
      entrypoint: "sdk-ts",
      gitBranch: "HEAD",
      ...fields,
    });
    parentUuid = uuid;
    return uuid;
  };

  // A compact boundary resets the native transcript's active chain. Seed the
  // summary first so the handoff header and selected tail remain after it.
  for (const entry of selected.included) {
    const compaction = entry.parts.find((part) => part.type === "compaction");
    if (compaction?.type === "compaction") {
      if (typeof compaction.summary !== "string" || !compaction.summary.length) continue;
      const logicalParentUuid = parentUuid;
      const boundaryUuid = randomUUID();
      result.push({
        type: "system",
        subtype: "compact_boundary",
        uuid: boundaryUuid,
        parentUuid: null,
        logicalParentUuid,
        isSidechain: false,
        isMeta: false,
        level: "info",
        content: "Conversation compacted",
        compactMetadata: { trigger: "manual", preTokens: 0 },
        sessionId,
        timestamp: new Date().toISOString(),
        cwd,
        userType: "external",
        entrypoint: "sdk-ts",
        gitBranch: "HEAD",
      });
      parentUuid = boundaryUuid;
      append("user", {
        parentUuid: boundaryUuid,
        isCompactSummary: true,
        isVisibleInTranscriptOnly: true,
        message: { role: "user", content: compaction.summary },
      });
      continue;
    }
  }

  if (selected.header) {
    const transcriptHeader = selected.header.replace(
      "Earlier attachments, images, reasoning, and tool state are not included.",
      "Earlier attachment bytes and reasoning are not included. Historical tool calls are context and are not re-executed.",
    );
    append("user", { message: { role: "user", content: transcriptHeader } });
  }

  for (const entry of selected.included) {
    if (entry.parts.some((part) => part.type === "compaction")) continue;

    const ownProvider = entry.origin?.provider === CLAUDE_PROVIDER;
    if (entry.untrusted || entry.role === "system") {
      const text = renderHistoryEntry(entry);
      append("user", { message: { role: "user", content: text } });
      continue;
    }

    if (entry.role === "assistant") {
      const { blocks, sourceCallIds } = assistantBlocks(entry, ownProvider, toolCalls, generatedIds);
      const messageId = `msg_${randomUUID().replaceAll("-", "")}`;
      const stopReason = sourceCallIds.length > 0 ? "tool_use" : "end_turn";
      if (!blocks.length) {
        append("assistant", { message: assistantMessage(handoff, entry, [{ type: "text", text: renderHistoryEntry(entry) }], "end_turn", messageId) });
        continue;
      }
      const uuid = append("assistant", {
        message: assistantMessage(handoff, entry, blocks, stopReason, messageId),
      });
      for (let i = 0; i < sourceCallIds.length; i += 1) {
        callAssistantEntries.set(sourceCallIds[i]!, uuid);
      }
      continue;
    }

    if (entry.role === "tool" || entry.role === "user") {
      const blocks = userBlocks(entry, ownProvider, toolCalls, generatedIds, callAssistantEntries);
      if (!blocks.length) {
        append("user", { message: { role: "user", content: renderHistoryEntry(entry) } });
      } else {
        const sourceIds = new Set(blocks.flatMap((item) => item.sourceToolAssistantUUID ? [item.sourceToolAssistantUUID] : []));
        append("user", {
          ...(sourceIds.size === 1 ? { sourceToolAssistantUUID: [...sourceIds][0] } : {}),
          message: { role: "user", content: blocks.map((item) => item.block) },
        });
      }
    }
  }
  return result;
}

type PairedCallInfo = { nativeName: string; input: Record<string, unknown> };

function assistantBlocks(
  entry: HandoffEntry,
  ownProvider: boolean,
  pairedCalls: Map<string, PairedCallInfo>,
  generatedIds: Map<string, string>,
): { blocks: JsonBlock[]; sourceCallIds: string[] } {
  if (!ownProvider) return { blocks: [{ type: "text", text: renderHistoryEntry(entry) }], sourceCallIds: [] };
  const blocks: JsonBlock[] = [];
  const sourceCallIds: string[] = [];
  for (const part of entry.parts) {
    if (part.type === "text") blocks.push({ type: "text", text: part.text });
    else if (part.type === "tool_result") blocks.push({ type: "text", text: renderLabeledPart(entry, part) });
    else if (part.type === "tool_call") {
      const paired = pairedCalls.get(part.callId);
      if (paired) {
        const id = syntheticToolId(part.callId, generatedIds);
        blocks.push({ type: "tool_use", id, name: paired.nativeName, input: paired.input });
        sourceCallIds.push(part.callId);
      } else {
        blocks.push({ type: "text", text: renderLabeledPart(entry, part) });
      }
    } else if (part.type === "reasoning") {
      // Reasoning is never written to synthesized transcripts.
    }
  }
  if (!blocks.length) blocks.push({ type: "text", text: renderHistoryEntry(entry) });
  return { blocks, sourceCallIds };
}

function userBlocks(
  entry: HandoffEntry,
  ownProvider: boolean,
  pairedCalls: Map<string, PairedCallInfo>,
  generatedIds: Map<string, string>,
  callAssistantEntries: Map<string, string>,
): { block: JsonBlock; sourceToolAssistantUUID?: string }[] {
  if (!ownProvider) return [{ block: { type: "text", text: renderHistoryEntry(entry) } }];
  const blocks: { block: JsonBlock; sourceToolAssistantUUID?: string }[] = [];
  for (const part of entry.parts) {
    if (part.type === "text") blocks.push({ block: { type: "text", text: part.text } });
    else if (part.type === "tool_result" && pairedCalls.has(part.callId) && generatedIds.has(part.callId)) {
      const callId = generatedIds.get(part.callId)!;
      const assistantUuid = callAssistantEntries.get(part.callId);
      if (assistantUuid) {
        blocks.push({
          block: {
            type: "tool_result",
            tool_use_id: callId,
            content: toolResultText(part.content),
            ...(part.isError || part.cancelled || entry.status !== "completed" ? { is_error: true } : {}),
          },
          sourceToolAssistantUUID: assistantUuid,
        });
      } else {
        blocks.push({ block: { type: "text", text: renderLabeledPart(entry, part) } });
      }
    } else if (part.type === "tool_call") {
      blocks.push({ block: { type: "text", text: renderLabeledPart(entry, part) } });
    } else if (part.type === "tool_result") {
      blocks.push({ block: { type: "text", text: renderLabeledPart(entry, part) } });
    } else if (part.type === "attachment_ref") {
      blocks.push({ block: { type: "text", text: `[Attachment ${part.name ?? "unnamed attachment"}; ${part.mimeType}; ${part.sizeBytes} bytes]` } });
    } else if (part.type === "compaction" && typeof part.summary === "string") {
      blocks.push({ block: { type: "text", text: `[Compaction summary]\n${part.summary}` } });
    } else if (part.type === "reasoning") {
      // Reasoning is intentionally excluded.
    } else {
      blocks.push({ block: { type: "text", text: "[Unsupported historical content]" } });
    }
  }
  return blocks;
}

function assistantMessage(
  handoff: ContextHandoff,
  entry: HandoffEntry,
  content: JsonBlock[],
  stopReason: "tool_use" | "end_turn",
  messageId: string,
): Record<string, unknown> {
  return {
    id: messageId,
    type: "message",
    role: "assistant",
    model: entry.origin?.model ?? handoff.target.model,
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    usage: { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 },
  };
}

function pairedToolCalls(allEntries: HandoffEntry[], selectedEntries: HandoffEntry[]): Map<string, PairedCallInfo> {
  type CallOccurrence = { entry: HandoffEntry; index: number; part: Extract<HandoffEntryPart, { type: "tool_call" }> };
  type ResultOccurrence = { entry: HandoffEntry; index: number; part: Extract<HandoffEntryPart, { type: "tool_result" }> };
  const calls = new Map<string, CallOccurrence[]>();
  const results = new Map<string, ResultOccurrence[]>();
  const selected = new Set(selectedEntries.map((entry) => entry.id));
  for (let index = 0; index < allEntries.length; index += 1) {
    const entry = allEntries[index]!;
    if (entry.origin?.provider !== CLAUDE_PROVIDER) continue;
    for (const part of entry.parts) {
      if (part.type === "tool_call" && typeof part.callId === "string" && part.callId) {
        const occurrences = calls.get(part.callId) ?? [];
        occurrences.push({ entry, index, part });
        calls.set(part.callId, occurrences);
      } else if (part.type === "tool_result" && typeof part.callId === "string" && part.callId) {
        const occurrences = results.get(part.callId) ?? [];
        occurrences.push({ entry, index, part });
        results.set(part.callId, occurrences);
      }
    }
  }

  const paired = new Map<string, PairedCallInfo>();
  for (const [callId, callOccurrences] of calls) {
    const resultOccurrences = results.get(callId) ?? [];
    if (callOccurrences.length !== 1 || resultOccurrences.length !== 1) continue;
    const call = callOccurrences[0]!;
    const result = resultOccurrences[0]!;
    if (!selected.has(call.entry.id) || !selected.has(result.entry.id) ||
        call.index + 1 !== result.index || call.entry.role !== "assistant" ||
        (result.entry.role !== "tool" && result.entry.role !== "user") ||
        call.entry.kind !== "message" || result.entry.kind !== "message" ||
        call.entry.untrusted === true || result.entry.untrusted === true ||
        call.entry.status !== "completed" || result.entry.status !== "completed" ||
        call.part.name !== result.part.name ||
        (call.part.mediation !== undefined && call.part.mediation !== "windline" && call.part.mediation !== "native")) continue;

    const nativeName = call.part.mediation === "native" ? call.part.name : nativeToolName(call.part.name);
    if (!isValidNativeToolName(nativeName)) continue;
    let serialized: string | undefined;
    try {
      serialized = JSON.stringify(call.part.input);
    } catch {
      continue;
    }
    if (serialized === undefined || serialized.length > MAX_TOOL_ARGUMENT_CHARS || serialized.charCodeAt(0) !== 123) continue;
    let input: unknown;
    try {
      input = JSON.parse(serialized);
    } catch {
      continue;
    }
    if (!isObject(input)) continue;
    paired.set(callId, { nativeName, input });
  }
  return paired;
}

function syntheticToolId(sourceId: string, generatedIds: Map<string, string>): string {
  let generated = generatedIds.get(sourceId);
  if (!generated) {
    generated = `toolu_${randomUUID().replaceAll("-", "")}`;
    generatedIds.set(sourceId, generated);
  }
  return generated;
}

function nativeToolName(name: string): string {
  return name.startsWith("mcp__windline__") ? name : `mcp__windline__${name}`;
}

function isValidNativeToolName(name: string): boolean {
  return /^[A-Za-z0-9_.-]{1,128}$/.test(name);
}

function toolResultText(content: ToolResultPart[]): string | JsonTextBlock[] {
  const blocks = content.flatMap((part): JsonTextBlock[] => {
    if (part.type === "text") return [{ type: "text", text: part.text }];
    if (part.type === "image") return [{ type: "text", text: `[image result omitted: ${part.mimeType}]` }];
    return [{ type: "text", text: part.text ?? `[tool resource: ${part.mimeType ?? "unknown type"}]` }];
  });
  const joined = blocks.map((block) => block.text).join("\n");
  const bounded = truncateTail(joined, MAX_TOOL_RESULT_CHARS);
  return bounded;
}

function renderPart(part: HandoffEntryPart): string {
  if (part.type === "tool_call") {
    const input = safeJson(part.input);
    const shortened = input.length > 1_000 ? `${input.slice(0, 500)}\n[arguments shortened]\n${input.slice(-500)}` : input;
    return `Tool call ${safeLabel(part.name)}: ${shortened}`;
  }
  if (part.type === "tool_result") {
    const text = part.content.map((item) => item.type === "text" ? item.text
      : item.type === "image" ? `[image result omitted: ${item.mimeType}]`
        : item.text ?? `[tool resource: ${item.mimeType ?? "unknown type"}]`).join("\n");
    const status = part.cancelled ? " [cancelled]" : part.isError ? " [error]" : "";
    return `Tool result ${safeLabel(part.name)}${status}: ${truncateTail(text, MAX_TOOL_RESULT_CHARS)}`;
  }
  return "[Unsupported historical content]";
}

function renderLabeledPart(entry: HandoffEntry, part: HandoffEntryPart): string {
  const role = entry.role === "tool" || part.type === "tool_call" || part.type === "tool_result"
    ? "tool"
    : entry.role === "assistant" ? "assistant" : "user";
  const provider = entry.origin?.provider ?? "user";
  return `[History; ${role}; entry=${safeLabel(entry.id)}; seq=${safeLabel(String(entry.seq))}; provider=${safeLabel(provider)}; status=${entry.status}]\n${renderPart(part)}`;
}

function truncateTail(text: string, maximum: number): string {
  return text.length <= maximum ? text : `[earlier output shortened]\n${text.slice(-maximum)}`;
}

function safeLabel(value: string): string {
  return value.replace(/[\r\n\t\0]/g, " ").slice(0, 2_000);
}

async function ensureDirectory(path: string, root?: string): Promise<void> {
  const components = directoryChainFrom(path, root);
  for (let i = 0; i < components.length; i += 1) {
    const directory = components[i]!;
    try {
      const stat = await lstat(directory);
      if (!stat.isDirectory() || stat.isSymbolicLink()) {
        throw new Error("Claude session directory must not be a symbolic link.");
      }
      continue;
    } catch (error) {
      if (errorCode(error) !== "ENOENT") throw error;
    }
    try {
      await mkdir(directory, { mode: 0o700 });
    } catch (error) {
      if (errorCode(error) !== "EEXIST") throw error;
    }
    const stat = await lstat(directory);
    if (!stat.isDirectory() || stat.isSymbolicLink()) {
      throw new Error("Claude session directory must not be a symbolic link.");
    }
  }
}

async function hasSafeDirectoryChain(path: string, root?: string): Promise<boolean> {
  const components = directoryChainFrom(path, root);
  for (let i = 0; i < components.length; i += 1) {
    try {
      const stat = await lstat(components[i]!);
      if (!stat.isDirectory() || stat.isSymbolicLink()) return false;
    } catch {
      return false;
    }
  }
  return true;
}

async function syncDirectory(path: string): Promise<void> {
  let handle;
  try {
    handle = await open(path, fsConstants.O_RDONLY);
    await handle.sync();
  } catch {
    // Some filesystems do not support fsync on directories.
  } finally {
    await handle?.close().catch(() => undefined);
  }
}

function safeJson(value: unknown): string {
  try {
    return JSON.stringify(value) ?? "null";
  } catch {
    return "[unavailable JSON value]";
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value);
}

function errorCode(error: unknown): unknown {
  if ((typeof error !== "object" && typeof error !== "function") || error === null) return undefined;
  return (error as { code?: unknown }).code;
}

function ignoreMissing(error: unknown): void {
  if (errorCode(error) !== "ENOENT") throw error;
}
