import { createHash, randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, symlink, unlink, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";
import type { ContextHandoff, HandoffEntry } from "@windline/sdk";
import {
  CLAUDE_CODE_PROJECT_DIR_NAME,
  SessionCache,
  canResume,
  claudeConfigDir,
  compatibilityKey,
  prepareTurn,
} from "../src/session.js";
import { nativeSessionPath } from "../src/session-jsonl.js";

const roots: string[] = [];
const provider = "windline-claudecode";
const cwd = "/workspace/project";

afterEach(async () => {
  await Promise.all(roots.splice(0).map((path) => rm(path, { recursive: true, force: true })));
});

async function makeRoot(): Promise<string> {
  const path = await mkdtemp(join(tmpdir(), "windline-claudecode-session-"));
  roots.push(path);
  return path;
}

function entry(
  id: string,
  role: HandoffEntry["role"] = "user",
  text = id,
  overrides: Partial<HandoffEntry> = {},
): HandoffEntry {
  return {
    id,
    seq: 1,
    role,
    kind: "message",
    status: "completed",
    parts: [{ type: "text", text }],
    hash: `hash-${id}`,
    createdAt: 1,
    ...overrides,
  };
}

function handoff(entries: HandoffEntry[], inputId: string, runId = "run-1"): ContextHandoff {
  return {
    version: 1,
    sessionId: "windline/session:unsafe/path",
    runId,
    target: { provider, model: "claude-haiku-5-5" },
    entries,
    input: { fromEntryId: inputId },
    tools: [],
  };
}

function request(value: ContextHandoff, model = "claude-haiku-5-5") {
  return { runId: value.runId, model, handoff: value };
}

function textContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.flatMap((block) => block && typeof block === "object" && "text" in block && typeof block.text === "string"
    ? [block.text]
    : []).join("\n");
}

function baseRecord(nativeSessionId = randomUUID(), overrides: Partial<Awaited<ReturnType<SessionCache["get"]>> & object> = {}) {
  return {
    nativeSessionId,
    compatibility: "compat-a",
    model: "claude-haiku-5-5",
    cwd,
    coverage: [],
    served: [],
    compactions: [],
    ...overrides,
  };
}

describe("Claude session cache", () => {
  test("stores validated records under hashed names and prunes expired cache and transcript files", async () => {
    const root = await makeRoot();
    const cache = new SessionCache(root, 1);
    const nativeId = randomUUID();
    const value = baseRecord(nativeId, { coverage: [{ id: "turn-1", hash: "h1", imported: true }], served: ["run-1"] });
    await cache.set("../../unsafe/session", value);
    expect(await cache.get("../../unsafe/session")).toEqual(value);
    const names = await readdir(cache.directory);
    expect(names).toEqual([`${createHash("sha256").update("../../unsafe/session").digest("hex")}.json`]);

    await mkdir(cache.nativeProjectDirectory, { recursive: true });
    const nativePath = nativeSessionPath(root, nativeId);
    await writeFile(nativePath, "{}\n");
    const expired = new Date(Date.now() - 3 * 24 * 60 * 60 * 1000);
    const cachePath = join(cache.directory, names[0]!);
    await utimes(cachePath, expired, expired);
    await utimes(nativePath, expired, expired);
    await cache.prune();
    await expect(readFile(cachePath)).rejects.toMatchObject({ code: "ENOENT" });
    await expect(readFile(nativePath)).rejects.toMatchObject({ code: "ENOENT" });
  });

  test("treats malformed and symlinked records as misses without touching the target", async () => {
    const root = await makeRoot();
    const cache = new SessionCache(root);
    const key = "symlink-key";
    await cache.set("seed", baseRecord());
    const target = join(root, "outside.json");
    await writeFile(target, JSON.stringify(baseRecord(randomUUID(), { nativeSessionId: "invalid" })));
    const recordPath = join(cache.directory, `${createHash("sha256").update(key).digest("hex")}.json`);
    await symlink(target, recordPath);
    expect(await cache.get(key)).toBeUndefined();
    await cache.delete(key);
    expect(await readFile(target, "utf8")).toContain('"nativeSessionId":"invalid"');
  });

  test("rejects invalid records and TTL settings", async () => {
    const cache = new SessionCache(await makeRoot());
    await expect(cache.set("bad", { ...baseRecord(), nativeSessionId: "" })).rejects.toThrow("Invalid session cache record");
    await expect(cache.set("bad-window", { ...baseRecord(), contextWindow: 0 })).rejects.toThrow("Invalid session cache record");
    await expect(cache.set("fractional-window", { ...baseRecord(), contextWindow: 128_000.5 })).rejects.toThrow("Invalid session cache record");
    expect(() => new SessionCache("/tmp/session-cache", 0)).toThrow("ttlDays");
    expect(() => new SessionCache("/tmp/session-cache", 366)).toThrow("ttlDays");
  });
});

describe("session compatibility checks", () => {
  const compatibility = compatibilityKey({
    model: "claude-haiku-5-5",
    cwd,
    authKey: "non-secret-fingerprint",
    systemPromptHash: "system-hash",
    tools: [],
    allowNativeTools: false,
  });

  test("allows appended entries and rejects changed, reordered, or middle-inserted history", () => {
    const a = entry("a");
    const b = entry("b", "assistant", "answer", { seq: 2 });
    const c = entry("c", "user", "next", { seq: 3 });
    const record = baseRecord(randomUUID(), {
      compatibility,
      coverage: [{ id: a.id, hash: a.hash, imported: true }, { id: b.id, hash: b.hash, imported: true }],
    });
    expect(canResume(record, handoff([a, b, c], "c"), compatibility)).toBe(true);
    expect(canResume(record, handoff([a, { ...b, hash: "changed" }, c], "c"), compatibility)).toBe(false);
    expect(canResume(record, handoff([b, a, c], "c"), compatibility)).toBe(false);
    expect(canResume(record, handoff([a, entry("middle"), b, c], "c"), compatibility)).toBe(false);
  });

  test("accepts output from a served Claude run and only imports later foreign history", async () => {
    const root = await makeRoot();
    const cache = new SessionCache(root);
    const prepareCompatibility = compatibilityKey({
      model: "claude-haiku-5-5",
      cwd,
      authKey: "non-secret-fingerprint",
      systemPromptHash: createHash("sha256").update("custom\u0000\u0000").digest("hex"),
      tools: [],
      allowNativeTools: false,
    });
    const old = entry("old", "user", "old request");
    const input1 = entry("input-1", "user", "first question", { seq: 2 });
    const record = baseRecord(randomUUID(), {
      compatibility: prepareCompatibility,
      coverage: [old, input1].map((item) => ({ id: item.id, hash: item.hash, imported: true })),
      served: ["run-1"],
    });
    const answer = entry("answer-1", "assistant", "first answer", {
      seq: 3,
      origin: { provider, model: "claude-haiku-5-5", runId: "run-1" },
    });
    const foreign = entry("foreign", "assistant", "outside update", { seq: 4, origin: { provider: "windline-codex", model: "gpt-test" } });
    const input2 = entry("input-2", "user", "second question", { seq: 5 });
    const next = handoff([old, input1, answer, foreign, input2], "input-2", "run-2");
    expect(canResume(record, next, prepareCompatibility)).toBe(true);

    await mkdir(cache.nativeProjectDirectory, { recursive: true });
    await writeFile(nativeSessionPath(root, record.nativeSessionId), "{}\n");
    await cache.set(next.sessionId, record);
    const prepared = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "non-secret-fingerprint",
      req: request(next, "claude-haiku-5-5"),
      opts: {},
    });
    expect(prepared.resume).toBe(record.nativeSessionId);
    expect(prepared.sessionId).toBeUndefined();
    expect(textContent(prepared.content)).toContain("outside update");
    expect(textContent(prepared.content)).not.toContain("first answer");
    expect(textContent(prepared.content)).toContain("second question");
    await prepared.close();
  });

  test("changes compatibility when model, auth fingerprint, workspace, prompt, or tools change", () => {
    const base = { model: "claude-haiku-5-5", cwd, authKey: "auth-a", systemPromptHash: "prompt-a", tools: [], allowNativeTools: false };
    const original = compatibilityKey(base);
    expect(compatibilityKey({ ...base, model: "claude-sonnet-5" })).not.toBe(original);
    expect(compatibilityKey({ ...base, authKey: "auth-b" })).not.toBe(original);
    expect(compatibilityKey({ ...base, cwd: "/workspace/other" })).not.toBe(original);
    expect(compatibilityKey({ ...base, systemPromptHash: "prompt-b" })).not.toBe(original);
    expect(compatibilityKey({ ...base, tools: [{ name: "lookup" }] })).not.toBe(original);
  });
});

describe("prepareTurn", () => {
  test("writes imported history atomically, resumes the seeded session, and commits only after success", async () => {
    const root = await makeRoot();
    const previous = entry("previous", "user", "remember the blue folder", {
      parts: [{ type: "text", text: "remember the blue folder" }, { type: "reasoning", text: "private thought" }],
      origin: { provider: "windline-codex", model: "gpt-test" },
    });
    const call = entry("tool-call", "assistant", "", {
      seq: 2,
      parts: [{ type: "tool_call", callId: "codex-call-id", name: "lookup", input: { key: "blue" } }],
      origin: { provider, model: "claude-haiku-5-5", runId: "run-old" },
    });
    const result = entry("tool-result", "tool", "", {
      seq: 3,
      parts: [{ type: "tool_result", callId: "codex-call-id", name: "lookup", content: [{ type: "text", text: "folder found" }] }],
      origin: { provider, model: "claude-haiku-5-5", runId: "run-old" },
    });
    const current = entry("current", "user", "Find the folder", { seq: 4 });
    const value = handoff([previous, call, result, current], "current");
    const prepared = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "non-secret-fingerprint",
      req: request(value),
      opts: {},
    });

    expect(prepared.resume).toBeDefined();
    expect(prepared.sessionId).toBeUndefined();
    expect(prepared.content).toBe("Find the folder");
    expect(claudeConfigDir(root)).toContain(join("sessions", "claude-home"));
    expect(CLAUDE_CODE_PROJECT_DIR_NAME).toBe("windline");
    const path = nativeSessionPath(root, prepared.resume!);
    const rows = (await readFile(path, "utf8")).trim().split("\n").map((line) => JSON.parse(line));
    expect(rows[0].type).toBe("user");
    expect(rows[0].message.content).toContain("Context handoff.");
    expect(rows.map((row) => JSON.stringify(row)).join("\n")).toContain("remember the blue folder");
    expect(rows.map((row) => JSON.stringify(row)).join("\n")).not.toContain("private thought");
    expect(rows.map((row) => JSON.stringify(row)).join("\n")).not.toContain("codex-call-id");
    const toolUse = rows.find((row) => row.type === "assistant" && row.message.content[0]?.type === "tool_use");
    const toolResult = rows.find((row) => row.type === "user" && Array.isArray(row.message.content) && row.message.content[0]?.type === "tool_result");
    expect(toolUse.message.content[0].name).toBe("mcp__windline__lookup");
    expect(toolResult.message.content[0].tool_use_id).toBe(toolUse.message.content[0].id);
    expect(toolResult.sourceToolAssistantUUID).toBe(toolUse.uuid);
    expect(rows.indexOf(toolResult)).toBe(rows.indexOf(toolUse) + 1);
    expect(toolUse.message.id).toMatch(/^msg_/);

    await prepared.commit(prepared.resume!);
    await prepared.close();
    const record = await new SessionCache(root).get(value.sessionId);
    expect(record?.nativeSessionId).toBe(prepared.resume);
    expect(record?.coverage.map(({ id }) => id)).toEqual(["previous", "tool-call", "tool-result", "current"]);
    expect(record?.served).toEqual(["run-1"]);
  });

  test("resumes a valid cache without re-sending its history and falls back fresh on divergence", async () => {
    const root = await makeRoot();
    const old = entry("old", "user", "old canonical request");
    const first = entry("first-input", "user", "first prompt", { seq: 2 });
    const firstHandoff = handoff([old, first], "first-input", "run-1");
    const initial = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(firstHandoff), opts: {} });
    await initial.commit(initial.resume!);
    await initial.close();

    const answer = entry("answer", "assistant", "Claude answer", {
      seq: 3,
      origin: { provider, model: "claude-haiku-5-5", runId: "run-1" },
    });
    const second = entry("second-input", "user", "second prompt", { seq: 4 });
    const same = handoff([old, first, answer, second], "second-input", "run-2");
    const resumed = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(same), opts: {} });
    expect(resumed.resume).toBe(initial.resume);
    expect(resumed.sessionId).toBeUndefined();
    expect(textContent(resumed.content)).toBe("second prompt");
    await resumed.commit(resumed.resume!);
    await resumed.close();

    const editedOld = { ...old, hash: "edited" };
    const third = entry("third-input", "user", "third prompt", { seq: 5 });
    const diverged = handoff([editedOld, first, answer, second, third], "third-input", "run-3");
    const fresh = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(diverged), opts: {} });
    expect(fresh.resume).toBeDefined();
    expect(fresh.resume).not.toBe(initial.resume);
    expect(textContent(fresh.content)).toBe("third prompt");
    const transcript = await readFile(nativeSessionPath(root, fresh.resume!), "utf8");
    expect(transcript).toContain("old canonical request");
    await fresh.close();
  });

  test("renders unsafe tool pairs as labeled history instead of orphaning JSONL blocks", async () => {
    const cases = [
      {
        label: "untrusted",
        entries: (current: HandoffEntry[]) => [
          entry("unsafe-untrusted-call", "assistant", "", {
            seq: 1,
            untrusted: true,
            parts: [{ type: "tool_call", callId: "untrusted-call", name: "lookup", input: {} }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          entry("unsafe-untrusted-result", "tool", "", {
            seq: 2,
            untrusted: true,
            parts: [{ type: "tool_result", callId: "untrusted-call", name: "lookup", content: [{ type: "text", text: "result" }] }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          ...current,
        ],
      },
      {
        label: "nonadjacent",
        entries: (current: HandoffEntry[]) => [
          entry("unsafe-distant-call", "assistant", "", {
            seq: 1,
            parts: [{ type: "tool_call", callId: "distant-call", name: "lookup", input: {} }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          entry("unsafe-distant-middle", "user", "intervening message", { seq: 2 }),
          entry("unsafe-distant-result", "tool", "", {
            seq: 3,
            parts: [{ type: "tool_result", callId: "distant-call", name: "lookup", content: [{ type: "text", text: "result" }] }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          ...current,
        ],
      },
      {
        label: "duplicate ID",
        entries: (current: HandoffEntry[]) => [
          entry("unsafe-duplicate-call-1", "assistant", "", {
            seq: 1,
            parts: [{ type: "tool_call", callId: "duplicate-call", name: "lookup", input: {} }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          entry("unsafe-duplicate-call-2", "assistant", "", {
            seq: 2,
            parts: [{ type: "tool_call", callId: "duplicate-call", name: "lookup", input: {} }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          entry("unsafe-duplicate-result", "tool", "", {
            seq: 3,
            parts: [{ type: "tool_result", callId: "duplicate-call", name: "lookup", content: [{ type: "text", text: "result" }] }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          ...current,
        ],
      },
      {
        label: "invalid tool name",
        entries: (current: HandoffEntry[]) => [
          entry("unsafe-invalid-call", "assistant", "", {
            seq: 1,
            parts: [{ type: "tool_call", callId: "invalid-call", name: "lookup/unsafe", input: {} }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          entry("unsafe-invalid-result", "tool", "", {
            seq: 2,
            parts: [{ type: "tool_result", callId: "invalid-call", name: "lookup/unsafe", content: [{ type: "text", text: "result" }] }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          ...current,
        ],
      },
      {
        label: "oversized arguments",
        entries: (current: HandoffEntry[]) => [
          entry("unsafe-large-call", "assistant", "", {
            seq: 1,
            parts: [{ type: "tool_call", callId: "large-call", name: "lookup", input: { value: "x".repeat(2_000) } }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          entry("unsafe-large-result", "tool", "", {
            seq: 2,
            parts: [{ type: "tool_result", callId: "large-call", name: "lookup", content: [{ type: "text", text: "result" }] }],
            origin: { provider, model: "claude-haiku-5-5" },
          }),
          ...current,
        ],
      },
    ];

    for (const [index, testCase] of cases.entries()) {
      const root = await makeRoot();
      const current = entry(`unsafe-current-${index}`, "user", "new prompt", {
        seq: testCase.label === "nonadjacent" || testCase.label === "duplicate ID" ? 4 : 3,
      });
      const entries = testCase.entries([current]);
      const prepared = await prepareTurn({
        dataDir: root,
        cwd,
        authKey: "auth",
        req: request(handoff(entries, current.id)),
        opts: {},
      });
      const rows = (await readFile(nativeSessionPath(root, prepared.resume!), "utf8"))
        .trim().split("\n").map((line) => JSON.parse(line));
      const blocks = rows.flatMap((row) => Array.isArray(row.message?.content) ? row.message.content : []);
      expect(blocks.some((block) => block.type === "tool_use")).toBe(false);
      expect(blocks.some((block) => block.type === "tool_result")).toBe(false);
      expect(rows.map((row) => JSON.stringify(row)).join("\n")).toContain("[History;");
      if (testCase.label === "oversized arguments") {
        const transcript = rows.map((row) => JSON.stringify(row)).join("\n");
        expect(transcript).toContain("[arguments shortened]");
        expect(transcript).not.toContain("x".repeat(1_500));
      }
      await prepared.close();
    }
  });

  test("bounds structured tool results and keeps native tool names unprefixed", async () => {
    const root = await makeRoot();
    const call = entry("bounded-native-call", "assistant", "", {
      seq: 1,
      parts: [{ type: "tool_call", callId: "bounded-native", name: "Bash", mediation: "native", input: { command: "pwd" } }],
      origin: { provider, model: "claude-haiku-5-5" },
    });
    const result = entry("bounded-native-result", "tool", "", {
      seq: 2,
      parts: [{ type: "tool_result", callId: "bounded-native", name: "Bash", isError: true, content: [{ type: "text", text: "output".repeat(1_000) }] }],
      origin: { provider, model: "claude-haiku-5-5" },
    });
    const current = entry("bounded-native-current", "user", "continue", { seq: 3 });
    const prepared = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([call, result, current], current.id)),
      opts: {},
    });
    const rows = (await readFile(nativeSessionPath(root, prepared.resume!), "utf8"))
      .trim().split("\n").map((line) => JSON.parse(line));
    const blocks = rows.flatMap((row) => Array.isArray(row.message?.content) ? row.message.content : []);
    const use = blocks.find((block) => block.type === "tool_use");
    const toolResult = blocks.find((block) => block.type === "tool_result");
    expect(use.name).toBe("Bash");
    expect(JSON.stringify(use.input).length).toBeLessThanOrEqual(1_000);
    expect(toolResult.content).toContain("[earlier output shortened]");
    expect(toolResult.content.length).toBeLessThanOrEqual(2_100);
    expect(toolResult.is_error).toBe(true);
    await prepared.close();
  });

  test("writes a compaction boundary and summary before the handoff header", async () => {
    const root = await makeRoot();
    const compact = entry("compact-summary", "assistant", "", {
      kind: "compaction",
      parts: [{ type: "compaction", owner: "plugin", summary: "summary text", coversThroughMessageId: "old" }],
    });
    const tail = entry("compact-tail", "user", "tail text", { seq: 2 });
    const current = entry("compact-current", "user", "new prompt", { seq: 3 });
    const prepared = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([compact, tail, current], current.id)),
      opts: {},
    });
    const rows = (await readFile(nativeSessionPath(root, prepared.resume!), "utf8"))
      .trim().split("\n").map((line) => JSON.parse(line));
    const boundaryIndex = rows.findIndex((row) => row.type === "system" && row.subtype === "compact_boundary");
    const summaryIndex = rows.findIndex((row) => row.isCompactSummary === true);
    const headerIndex = rows.findIndex((row) => row.message?.content?.includes?.("Context handoff."));
    expect(boundaryIndex).toBeGreaterThanOrEqual(0);
    expect(summaryIndex).toBe(boundaryIndex + 1);
    expect(headerIndex).toBe(summaryIndex + 1);
    expect(rows[headerIndex]!.parentUuid).toBe(rows[summaryIndex]!.uuid);
    await prepared.close();
  });

  test("covers every user entry sent from the input boundary and persists reported context tokens", async () => {
    const root = await makeRoot();
    const old = entry("coverage-old", "user", "older context");
    const first = entry("coverage-input", "user", "first queued prompt", { seq: 2 });
    const queued = entry("coverage-queued", "user", "second queued prompt", { seq: 3 });
    const initialHandoff = handoff([old, first, queued], first.id, "coverage-run-1");
    const initial = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(initialHandoff), opts: {} });
    expect(textContent(initial.content)).toContain("first queued prompt");
    expect(textContent(initial.content)).toContain("second queued prompt");
    await initial.commit(initial.resume!, 12_345);
    await initial.close();

    const recordAfterFirst = await new SessionCache(root).get(initialHandoff.sessionId);
    expect(recordAfterFirst?.contextTokens).toBe(12_345);
    expect(recordAfterFirst?.coverage.map(({ id }) => id)).toEqual([old.id, first.id, queued.id]);

    const answer = entry("coverage-answer", "assistant", "answer to both prompts", {
      seq: 4,
      origin: { provider, model: "claude-haiku-5-5", runId: "coverage-run-1" },
    });
    const next = entry("coverage-next", "user", "next turn", { seq: 5 });
    const nextHandoff = handoff([old, first, queued, answer, next], next.id, "coverage-run-2");
    const resumed = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(nextHandoff), opts: {} });
    expect(resumed.resume).toBe(initial.resume);
    expect(textContent(resumed.content)).toBe("next turn");
    await resumed.commit(resumed.resume!, 9_876);
    await resumed.close();

    const recordAfterResume = await new SessionCache(root).get(nextHandoff.sessionId);
    expect(recordAfterResume?.contextTokens).toBe(9_876);
    expect(recordAfterResume?.coverage.map(({ id }) => id)).toContain(queued.id);
  });

  test("uses a 1M context window for resumed history after more than 96K tokens were used", async () => {
    const root = await makeRoot();
    const first = entry("million-window-first", "user", "first prompt");
    const initial = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      contextWindow: 1_000_000,
      req: request(handoff([first], first.id, "million-window-run-1")),
      opts: {},
    });
    await mkdir(new SessionCache(root).nativeProjectDirectory, { recursive: true });
    await writeFile(nativeSessionPath(root, initial.sessionId!), "{}\n");
    await initial.commit(initial.sessionId!, 100_000);
    await initial.close();

    const foreign = entry("million-window-foreign", "assistant", "foreign history", {
      seq: 2,
      origin: { provider: "windline-codex", model: "gpt-test" },
    });
    const current = entry("million-window-current", "user", "continue", { seq: 3 });
    const nextHandoff = handoff([first, foreign, current], current.id, "million-window-run-2");
    nextHandoff.estimates = { inputTokens: 100_000 };
    const resumed = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      contextWindow: 1_000_000,
      req: request(nextHandoff),
      opts: {},
    });

    expect(resumed.resume).toBe(initial.sessionId);
    expect(textContent(resumed.content)).toContain("foreign history");
    const fallback = await resumed.fallback();
    expect(textContent(fallback.content)).toContain("foreign history");
    await resumed.close();
  });

  test("keeps the committed cache when preflight history budgeting fails before native work", async () => {
    const root = await makeRoot();
    const old = entry("preflight-cache-old", "user", "old context");
    const first = entry("preflight-cache-first", "user", "first prompt", { seq: 2 });
    const initial = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([old, first], first.id, "preflight-cache-run-1")),
      opts: {},
    });
    await initial.commit(initial.resume!);
    await initial.close();
    const cache = new SessionCache(root);
    const before = await cache.get("windline/session:unsafe/path");

    const foreign = entry("preflight-cache-foreign", "assistant", "foreign context", {
      seq: 3,
      origin: { provider: "windline-codex", model: "gpt-test" },
    });
    const current = entry("preflight-cache-current", "user", "continue", { seq: 4 });
    const overflow = handoff([old, first, foreign, current], current.id, "preflight-cache-run-2");
    overflow.estimates = { inputTokens: 120_000 };
    await expect(prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(overflow),
      opts: {},
    })).rejects.toMatchObject({ code: "context_overflow" });

    expect(await cache.get(overflow.sessionId)).toEqual(before);
    expect(await readFile(nativeSessionPath(root, before!.nativeSessionId), "utf8")).toContain("old context");
  });

  test("defaults prompt mode to custom and prevents cache reuse across prompt modes", async () => {
    const root = await makeRoot();
    const old = entry("prompt-mode-old", "user", "old context");
    const first = entry("prompt-mode-first", "user", "first prompt", { seq: 2 });
    const initial = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([old, first], first.id, "prompt-mode-run-1")),
      opts: {},
    });
    await initial.commit(initial.resume!);
    await initial.close();

    const answer = entry("prompt-mode-answer", "assistant", "first answer", {
      seq: 3,
      origin: { provider, model: "claude-haiku-5-5", runId: "prompt-mode-run-1" },
    });
    const second = entry("prompt-mode-second", "user", "second prompt", { seq: 4 });
    const secondHandoff = handoff([old, first, answer, second], second.id, "prompt-mode-run-2");
    const custom = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      systemPromptMode: "custom",
      req: request(secondHandoff),
      opts: {},
    });
    expect(custom.resume).toBe(initial.resume);
    await custom.commit(custom.resume!);
    await custom.close();

    const nextAnswer = entry("prompt-mode-answer-2", "assistant", "second answer", {
      seq: 5,
      origin: { provider, model: "claude-haiku-5-5", runId: "prompt-mode-run-2" },
    });
    const third = entry("prompt-mode-third", "user", "third prompt", { seq: 6 });
    const thirdHandoff = handoff([old, first, answer, second, nextAnswer, third], third.id, "prompt-mode-run-3");
    const claudeCode = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      systemPromptMode: "claude_code",
      req: request(thirdHandoff),
      opts: {},
    });
    expect(claudeCode.resume).toBeDefined();
    expect(claudeCode.resume).not.toBe(initial.resume);
    await claudeCode.close();
  });

  test("seeds a fresh session when cached metadata points to a missing native transcript", async () => {
    const root = await makeRoot();
    const old = entry("missing-file-old", "user", "older context");
    const first = entry("missing-file-first", "user", "first prompt", { seq: 2 });
    const firstHandoff = handoff([old, first], first.id, "missing-file-run-1");
    const initial = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(firstHandoff), opts: {} });
    await initial.commit(initial.resume!);
    await initial.close();
    await unlink(nativeSessionPath(root, initial.resume!));

    const answer = entry("missing-file-answer", "assistant", "previous answer", {
      seq: 3,
      origin: { provider, model: "claude-haiku-5-5", runId: "missing-file-run-1" },
    });
    const next = entry("missing-file-next", "user", "second prompt", { seq: 4 });
    const nextHandoff = handoff([old, first, answer, next], next.id, "missing-file-run-2");
    const prepared = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(nextHandoff), opts: {} });

    expect(prepared.resume).toBeDefined();
    expect(prepared.resume).not.toBe(initial.resume);
    expect(textContent(prepared.content)).toBe("second prompt");
    expect(await new SessionCache(root).get(nextHandoff.sessionId)).toBeUndefined();
    const transcript = await readFile(nativeSessionPath(root, prepared.resume!), "utf8");
    expect(transcript).toContain("older context");
    expect(transcript).toContain("previous answer");
    await prepared.close();
  });

  test("fallback uses a fresh session ID and mechanical history without resuming", async () => {
    const root = await makeRoot();
    const old = entry("old", "user", "history before resume");
    const current = entry("current", "user", "/compact now", { seq: 2 });
    const value = handoff([old, current], "current");
    const prepared = await prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(value), opts: {} });
    const brokenResume = prepared.resume!;
    const fallback = await prepared.fallback();
    expect(fallback.sessionId).toBeDefined();
    expect(fallback.sessionId).not.toBe(brokenResume);
    expect(textContent(fallback.content)).toContain("history before resume");
    expect(textContent(fallback.content)).toContain("User message:");
    expect(textContent(fallback.content)).toContain("/compact now");
    expect(await new SessionCache(root).get(value.sessionId)).toBeUndefined();
    await expect(readFile(nativeSessionPath(root, brokenResume))).rejects.toMatchObject({ code: "ENOENT" });
    await prepared.commit(fallback.sessionId!);
    await prepared.close();
    expect((await new SessionCache(root).get(value.sessionId))?.nativeSessionId).toBe(fallback.sessionId);
  });

  test("uses a new sessionId without resume when history is empty", async () => {
    const root = await makeRoot();
    const current = entry("current", "user", "first prompt");
    const prepared = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([current], "current")),
      opts: {},
    });
    expect(prepared.resume).toBeUndefined();
    expect(prepared.sessionId).toMatch(/^[0-9a-f-]{36}$/);
    await prepared.close();
  });

  test("serializes turns for the same Windline session through close", async () => {
    const root = await makeRoot();
    const firstInput = entry("first-lock-input", "user", "first");
    const first = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([firstInput], firstInput.id, "lock-run-1")),
      opts: {},
    });
    const cache = new SessionCache(root);
    await mkdir(cache.nativeProjectDirectory, { recursive: true });
    await writeFile(nativeSessionPath(root, first.sessionId!), "{}\n");
    await first.commit(first.sessionId!);

    const secondInput = entry("second-lock-input", "user", "second", { seq: 2 });
    const next = handoff([firstInput, secondInput], secondInput.id, "lock-run-2");
    let secondStarted = false;
    const secondPromise = prepareTurn({ dataDir: root, cwd, authKey: "auth", req: request(next), opts: {} })
      .then((prepared) => { secondStarted = true; return prepared; });
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 10));
    expect(secondStarted).toBe(false);

    await first.close();
    const second = await secondPromise;
    expect(second.resume).toBe(first.sessionId);
    expect(second.content).toBe("second");
    await second.close();
  });

  test("mechanically falls back if the isolated session path is unsafe", async () => {
    const root = await makeRoot();
    const outside = join(root, "outside");
    await mkdir(outside);
    await symlink(outside, join(root, "sessions"));
    const old = entry("old", "user", "history in canonical handoff");
    const current = entry("current", "user", "new prompt", { seq: 2 });
    const prepared = await prepareTurn({
      dataDir: root,
      cwd,
      authKey: "auth",
      req: request(handoff([old, current], "current")),
      opts: {},
    });
    expect(prepared.resume).toBeUndefined();
    expect(prepared.sessionId).toBeDefined();
    expect(textContent(prepared.content)).toContain("history in canonical handoff");
    expect(textContent(prepared.content)).toContain("new prompt");
    await prepared.close();
  });

  test("allows symlinked ancestors of dataDir after canonicalizing the trusted root", async () => {
    const actualParent = await makeRoot();
    const aliasParent = await makeRoot();
    const aliasedAncestor = join(aliasParent, "linked-data-root");
    await symlink(actualParent, aliasedAncestor, "dir");
    const dataDir = join(aliasedAncestor, "plugin-data");
    const old = entry("symlink-ancestor-old", "user", "history under a trusted alias");
    const current = entry("symlink-ancestor-current", "user", "new prompt", { seq: 2 });
    const prepared = await prepareTurn({
      dataDir,
      cwd,
      authKey: "auth",
      req: request(handoff([old, current], current.id)),
      opts: {},
    });

    expect(prepared.resume).toBeDefined();
    const transcript = await readFile(nativeSessionPath(dataDir, prepared.resume!), "utf8");
    expect(transcript).toContain("history under a trusted alias");
    await prepared.close();
  });
});
