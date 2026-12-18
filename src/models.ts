import type { Options, Query, SDKUserMessage, ModelInfo as ClaudeModelInfo } from "@anthropic-ai/claude-agent-sdk";
import type { ModelInfo, ReasoningEffort } from "@windline/sdk";

export type QueryFactory = (params: {
  prompt: string | AsyncIterable<SDKUserMessage>;
  options: Options;
}) => Query;

const PROVIDER = "windline-claudecode";
const EFFORTS = ["low", "medium", "high", "xhigh", "max"] as const satisfies readonly ReasoningEffort[];
const HAIKU_ID = "claude-haiku-5-5";

function staticHaiku(): ModelInfo {
  return {
    provider: PROVIDER,
    id: HAIKU_ID,
    label: "Claude Haiku 5.5",
    contextWindow: 1_000_000,
    supportsTools: true,
    supportsStreaming: true,
    supportsStructuredOutput: true,
    supportsImages: true,
    efforts: [...EFFORTS],
    metadata: { source: "Claude Code Agent SDK model catalog fallback" },
  };
}

function modelLabel(model: ClaudeModelInfo, id: string): string {
  const display = model.displayName?.trim();
  for (const name of [model.resolvedModel, id, display]) {
    const match = name?.match(/\b(?:claude[ -]([a-z]+)|(opus|sonnet|haiku|fable))[ -](\d{1,2})(?:[.-](\d{1,2}))?\b/i);
    if (!match) continue;
    const [, canonicalFamily, shortFamily, major, minor] = match;
    const family = canonicalFamily ?? shortFamily;
    const title = family!.charAt(0).toUpperCase() + family!.slice(1).toLowerCase();
    const context = /\[1m\]|\(1m context\)/i.test([id, display, model.resolvedModel].join(" "));
    return `Claude ${title} ${major}${minor ? "." + minor : ""}${context ? " (1M context)" : ""}`;
  }
  return display || id;
}

function normalizeModel(model: ClaudeModelInfo): ModelInfo | undefined {
  const id = typeof model.value === "string" ? model.value.trim() : "";
  if (!id || id.toLowerCase() === "default") return undefined;
  const efforts = (model.supportedEffortLevels ?? []).filter((effort): effort is ReasoningEffort => EFFORTS.includes(effort));
  return {
    provider: PROVIDER,
    id,
    label: modelLabel(model, id),
    ...(id === HAIKU_ID || model.resolvedModel === HAIKU_ID ? { contextWindow: 1_000_000 } : {}),
    supportsTools: true,
    supportsStreaming: true,
    supportsStructuredOutput: true,
    supportsImages: true,
    ...(typeof model.supportsFastMode === "boolean" ? { supportsFast: model.supportsFastMode } : {}),
    ...(efforts.length ? { efforts: [...new Set(efforts)] } : {}),
    metadata: {
      description: model.description,
      ...(model.resolvedModel ? { resolvedModel: model.resolvedModel } : {}),
      ...(typeof model.supportsEffort === "boolean" ? { supportsEffort: model.supportsEffort } : {}),
      ...(typeof model.supportsAdaptiveThinking === "boolean" ? { supportsAdaptiveThinking: model.supportsAdaptiveThinking } : {}),
    },
  };
}

export function mapModels(models: readonly ClaudeModelInfo[]): ModelInfo[] {
  const mapped = models.flatMap((model) => {
    const row = normalizeModel(model);
    return row ? [row] : [];
  });
  if (!mapped.some((model) => model.id === HAIKU_ID || model.metadata?.resolvedModel === HAIKU_ID)) mapped.push(staticHaiku());
  return mapped;
}

function waitUntilClosed(signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
}

async function* idlePrompt(signal: AbortSignal): AsyncGenerator<never, void, void> {
  await waitUntilClosed(signal);
}

export async function fetchModels(
  factory: QueryFactory,
  options: Options,
  signal?: AbortSignal,
  onClose?: (query: Query) => void,
): Promise<ModelInfo[]> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) controller.abort();
  if (controller.signal.aborted) {
    signal?.removeEventListener("abort", abort);
    return [];
  }
  const queryOptions = { ...options, abortController: controller };
  let query: Query | undefined;
  try {
    query = factory({ prompt: idlePrompt(controller.signal), options: queryOptions });
    void query.next().catch(() => undefined);
    const models = await Promise.race([query.supportedModels(), waitUntilClosed(controller.signal).then(() => [])]);
    if (controller.signal.aborted || models.length === 0) return [];
    return mapModels(models);
  } finally {
    controller.abort();
    if (query) {
      try { query.close(); } catch { /* Discovery cleanup must not replace its result. */ }
      finally { onClose?.(query); }
    }
    signal?.removeEventListener("abort", abort);
  }
}
