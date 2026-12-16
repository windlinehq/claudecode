import { randomUUID } from "node:crypto";
import Ajv2020 from "ajv/dist/2020.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import type { InferenceStreamEvent, InferenceToolBridge, InferenceToolSpec, ToolResult } from "@windline/sdk";
import { createSdkMcpServer, tool } from "@anthropic-ai/claude-agent-sdk";
import { z } from "zod/v4";
import { ClaudeCodeError } from "./errors.js";

type JsonSchema = Record<string, unknown>;
type EventCallback = (event: InferenceStreamEvent) => void;
type Validator = (value: unknown) => boolean;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function resolveRef(ref: string, root: JsonSchema): JsonSchema | undefined {
  if (!ref.startsWith("#/")) return undefined;
  let value: unknown = root;
  for (const segment of ref.slice(2).split("/")) {
    const key = segment.replace(/~1/g, "/").replace(/~0/g, "~");
    if (!isObject(value) || !Object.hasOwn(value, key)) return undefined;
    value = value[key];
  }
  return isObject(value) ? value : undefined;
}

function schemaToZod(schema: JsonSchema, root: JsonSchema, depth = 0): z.ZodType {
  if (depth > 24) return z.unknown();
  if (typeof schema.$ref === "string") {
    const ref = resolveRef(schema.$ref, root);
    return ref ? schemaToZod(ref, root, depth + 1) : z.unknown();
  }
  for (const keyword of ["anyOf", "oneOf"] as const) {
    const variants = schema[keyword];
    if (Array.isArray(variants) && variants.every(isObject) && variants.length > 0) {
      const mapped = variants.map((variant) => schemaToZod(variant, root, depth + 1));
      if (mapped.length === 1) return mapped[0]!;
      return z.union(mapped as [z.ZodType, z.ZodType, ...z.ZodType[]]);
    }
  }
  if (Array.isArray(schema.allOf) && schema.allOf.every(isObject)) {
    const mapped = schema.allOf.map((part) => schemaToZod(part, root, depth + 1));
    if (mapped.length > 0) return z.intersection(mapped[0]!, mapped[1] ?? z.unknown());
  }

  if (Object.hasOwn(schema, "const")) return z.literal(schema.const as never);
  if (Array.isArray(schema.enum) && schema.enum.length > 0) {
    const values = schema.enum;
    if (values.every((value) => typeof value === "string")) return z.enum(values as [string, ...string[]]);
    const choices = values.map((value) => z.literal(value as never));
    if (choices.length === 1) return choices[0]!;
    return z.union(choices as unknown as [z.ZodType, z.ZodType, ...z.ZodType[]]);
  }

  const types = Array.isArray(schema.type) ? schema.type.filter((value): value is string => typeof value === "string") : [];
  const type = typeof schema.type === "string" ? schema.type : types.length === 1 ? types[0] : undefined;
  if (type === "object" || isObject(schema.properties)) {
    const properties = isObject(schema.properties) ? schema.properties : {};
    const required = new Set(Array.isArray(schema.required) ? schema.required.filter((item): item is string => typeof item === "string") : []);
    const shape: Record<string, z.ZodType> = {};
    for (const [key, value] of Object.entries(properties)) {
      if (!isObject(value)) continue;
      const field = schemaToZod(value, root, depth + 1);
      shape[key] = required.has(key) ? field : field.optional();
    }
    const object = z.object(shape);
    return schema.additionalProperties === false ? object.strict() : object.passthrough();
  }
  if (type === "array") {
    const items = isObject(schema.items) ? schemaToZod(schema.items, root, depth + 1) : z.unknown();
    let array = z.array(items);
    if (typeof schema.minItems === "number") array = array.min(schema.minItems);
    if (typeof schema.maxItems === "number") array = array.max(schema.maxItems);
    return array;
  }
  if (type === "string") {
    let string = z.string();
    if (typeof schema.minLength === "number") string = string.min(schema.minLength);
    if (typeof schema.maxLength === "number") string = string.max(schema.maxLength);
    if (typeof schema.pattern === "string") {
      try { string = string.regex(new RegExp(schema.pattern)); } catch { /* Ajv rejects the invalid schema below. */ }
    }
    return string;
  }
  if (type === "integer" || type === "number") {
    let number = z.number();
    if (type === "integer") number = number.int();
    if (typeof schema.minimum === "number") number = number.min(schema.minimum);
    if (typeof schema.maximum === "number") number = number.max(schema.maximum);
    if (typeof schema.exclusiveMinimum === "number") number = number.gt(schema.exclusiveMinimum);
    if (typeof schema.exclusiveMaximum === "number") number = number.lt(schema.exclusiveMaximum);
    return number;
  }
  if (type === "boolean") return z.boolean();
  if (type === "null") return z.null();
  if (types.length > 1) {
    const mapped = types.map((item) => schemaToZod({ ...schema, type: item }, root, depth + 1));
    if (mapped.length === 1) return mapped[0]!;
    return z.union(mapped as [z.ZodType, z.ZodType, ...z.ZodType[]]);
  }
  return z.unknown();
}

function inputShape(schema: JsonSchema): z.ZodRawShape {
  const properties = isObject(schema.properties) ? schema.properties : {};
  const required = new Set(Array.isArray(schema.required) ? schema.required.filter((item): item is string => typeof item === "string") : []);
  const shape: Record<string, z.ZodType> = {};
  for (const [name, propertySchema] of Object.entries(properties)) {
    if (!isObject(propertySchema)) continue;
    const property = schemaToZod(propertySchema, schema);
    shape[name] = required.has(name) ? property : property.optional();
  }
  return shape;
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

export function makeToolServer(
  bridge: InferenceToolBridge | undefined,
  callback: EventCallback | undefined,
  signal: AbortSignal,
  providedSpecs?: readonly InferenceToolSpec[],
): ReturnType<typeof createSdkMcpServer> | undefined {
  if (!bridge) return undefined;
  const specs = providedSpecs ?? bridge.list();
  if (!specs.length) return undefined;

  const names = new Set<string>();
  const usedCallIds = new Set<string>();
  const tools = specs.map((spec) => {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(spec.name) || names.has(spec.name)) {
      throw new ClaudeCodeError("invalid_request", "Windline tool names must be unique and use letters, digits, underscores, or hyphens.");
    }
    names.add(spec.name);
    if (!isObject(spec.inputSchema)) throw new ClaudeCodeError("invalid_request", `Tool ${spec.name} must have an object JSON Schema.`);
    const validator = compileValidator(spec.inputSchema);
    return tool(spec.name, spec.description, inputShape(spec.inputSchema), async (args, extra) => {
      const callId = callIdFrom(extra, usedCallIds);
      const input = args as unknown;
      safeEvent(callback, { type: "tool_call_start", callId, name: spec.name, input, mediation: "windline" });
      let result: ToolResult;
      if (!validator(input)) {
        result = { content: [{ type: "text", text: "Tool arguments do not match the declared schema." }], isError: true, errorCode: "TOOL_INVALID_INPUT" };
      } else if (signal.aborted) {
        result = { content: [{ type: "text", text: "The inference turn was cancelled." }], isError: true, errorCode: "TOOL_RUN_CANCELLED", cancelled: true };
      } else {
        try {
          result = await bridge.call(callId, spec.name, input, signal);
        } catch {
          result = signal.aborted
            ? { content: [{ type: "text", text: "The inference turn was cancelled." }], isError: true, errorCode: "TOOL_RUN_CANCELLED", cancelled: true }
            : { content: [{ type: "text", text: "Tool execution failed." }], isError: true, errorCode: "TOOL_EXECUTION_ERROR" };
        }
      }
      safeEvent(callback, { type: "tool_call_end", callId, name: spec.name, mediation: "windline", result });
      return toMcpResult(result);
    }, { alwaysLoad: true });
  });

  return createSdkMcpServer({ name: "windline", version: "0.1.0", tools, alwaysLoad: true });
}

export function windlineToolNames(specs: readonly InferenceToolSpec[] | undefined): string[] {
  if (!specs?.length) return [];
  return specs.map((spec) => `mcp__windline__${spec.name}`);
}
