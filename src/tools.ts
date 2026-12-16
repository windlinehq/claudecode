import { randomUUID } from "node:crypto";
import Ajv2020 from "ajv/dist/2020.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import type { InferenceStreamEvent, InferenceToolBridge, InferenceToolSpec, ToolResult } from "@windline/sdk";
import { createSdkMcpServer } from "@anthropic-ai/claude-agent-sdk";
import { ClaudeCodeError } from "./errors.js";

type JsonSchema = Record<string, unknown>;
type EventCallback = (event: InferenceStreamEvent) => void;
type Validator = (value: unknown) => boolean;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function compileValidator(schema: JsonSchema): Validator {
  try {
    const ajv = new Ajv2020({ allErrors: false, strict: false, validateFormats: false });
    return ajv.compile(schema);
  } catch {
    throw new ClaudeCodeError("invalid_request", "A Windline tool has an invalid JSON Schema.");
  }
}

function callIdFrom(extra: unknown, used: Set<string>): string {
  const candidate = isObject(extra)
    ? (typeof extra.toolUseID === "string" ? extra.toolUseID : typeof extra.toolUseId === "string" ? extra.toolUseId : undefined)
    : undefined;
  const base = candidate && candidate.length > 0 ? candidate : randomUUID();
  let callId = base;
  let suffix = 1;
  while (used.has(callId)) callId = `${base}-${suffix++}`;
  used.add(callId);
  return callId;
}

function toMcpResult(result: ToolResult): CallToolResult {
  const content: CallToolResult["content"] = result.content.map((part) => {
    if (part.type === "image") return { type: "image", data: part.data, mimeType: part.mimeType };
    if (part.type === "resource") {
      return {
        type: "resource",
        resource: {
          uri: part.uri,
          ...(part.mimeType ? { mimeType: part.mimeType } : {}),
          text: part.text ?? "",
        },
      };
    }
    return { type: "text", text: part.text };
  });
  if (!content.length) content.push({ type: "text", text: result.isError ? "Tool execution failed." : "Tool completed." });
  return { content, ...(result.isError || result.cancelled ? { isError: true } : {}) };
}

function safeEvent(callback: EventCallback | undefined, event: InferenceStreamEvent): void {
  try { callback?.(event); } catch { /* Consumer callbacks must not interrupt the harness protocol. */ }
}

function cancelledResult(): ToolResult {
  return {
    content: [{ type: "text", text: "The inference turn was cancelled." }],
    isError: true,
    errorCode: "TOOL_RUN_CANCELLED",
    cancelled: true,
  };
}

async function callUntilCancelled(
  bridge: InferenceToolBridge,
  callId: string,
  name: string,
  input: unknown,
  signal: AbortSignal,
): Promise<ToolResult> {
  if (signal.aborted) return cancelledResult();

  let onAbort: (() => void) | undefined;
  const cancelled = new Promise<ToolResult>((resolve) => {
    onAbort = () => resolve(cancelledResult());
    signal.addEventListener("abort", onAbort, { once: true });
  });

  try {
    const call = Promise.resolve().then(() => bridge.call(callId, name, input, signal));
    return await Promise.race([call, cancelled]);
  } catch {
    return signal.aborted
      ? cancelledResult()
      : { content: [{ type: "text", text: "Tool execution failed." }], isError: true, errorCode: "TOOL_EXECUTION_ERROR" };
  } finally {
    if (onAbort) signal.removeEventListener("abort", onAbort);
  }
}

export function makeToolServer(
  bridge: InferenceToolBridge | undefined,
  callback: EventCallback | undefined,
  signal: AbortSignal,
  providedSpecs?: readonly InferenceToolSpec[],
): ReturnType<typeof createSdkMcpServer> | undefined {
  if (!bridge) return undefined;
  const specs = providedSpecs ?? bridge.list();
  if (!specs.length) return undefined;

  const byName = new Map<string, { spec: InferenceToolSpec; validator: Validator }>();
  for (const spec of specs) {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(spec.name) || byName.has(spec.name)) {
      throw new ClaudeCodeError("invalid_request", "Windline tool names must be unique and use letters, digits, underscores, or hyphens.");
    }
    if (!isObject(spec.inputSchema)) throw new ClaudeCodeError("invalid_request", `Tool ${spec.name} must have an object JSON Schema.`);
    byName.set(spec.name, { spec, validator: compileValidator(spec.inputSchema) });
  }

  // Keep the SDK's supported in-process MCP config and server instance, while
  // registering raw handlers so JSON Schema never passes through a Zod shape.
  const server = createSdkMcpServer({ name: "windline", version: "0.1.0" });
  server.instance.server.registerCapabilities({ tools: { listChanged: false } });
  server.instance.server.setRequestHandler(ListToolsRequestSchema, () => ({
    tools: specs.map((spec) => ({
      name: spec.name,
      description: spec.description,
      inputSchema: spec.inputSchema,
      _meta: { "anthropic/alwaysLoad": true },
    })),
  }));

  const usedCallIds = new Set<string>();
  server.instance.server.setRequestHandler(CallToolRequestSchema, async (request, extra) => {
    const registration = byName.get(request.params.name);
    if (!registration) return toMcpResult({ content: [{ type: "text", text: "Tool not found." }], isError: true, errorCode: "TOOL_NOT_FOUND" });

    const { spec, validator } = registration;
    const input: unknown = request.params.arguments ?? {};
    const callId = callIdFrom(extra, usedCallIds);
    safeEvent(callback, { type: "tool_call_start", callId, name: spec.name, input, mediation: "windline" });

    let result: ToolResult;
    if (!validator(input)) {
      result = { content: [{ type: "text", text: "Tool arguments do not match the declared schema." }], isError: true, errorCode: "TOOL_INVALID_INPUT" };
    } else {
      const callSignal = extra.signal === signal ? signal : AbortSignal.any([signal, extra.signal]);
      result = await callUntilCancelled(bridge, callId, spec.name, input, callSignal);
    }

    safeEvent(callback, { type: "tool_call_end", callId, name: spec.name, mediation: "windline", result });
    return toMcpResult(result);
  });

  return server;
}

export function windlineToolNames(specs: readonly InferenceToolSpec[] | undefined): string[] {
  if (!specs?.length) return [];
  return specs.map((spec) => `mcp__windline__${spec.name}`);
}
