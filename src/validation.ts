import Ajv2020 from "ajv/dist/2020.js";
import type {
  HandoffEntryPart,
  InferenceMessageRole,
  InferenceRunOptions,
  InferenceRunRequest,
  InferenceToolSpec,
} from "@windline/sdk";
import { ClaudeCodeError } from "./errors.js";

const EFFORTS = ["low", "medium", "high", "xhigh", "max"] as const;
const ROLES = new Set<InferenceMessageRole>(["user", "assistant", "system", "tool"]);
const UNSUPPORTED_DRAFT_2020_KEYWORDS = new Set([
  "contentSchema",
  "dependentSchemas",
  "maxContains",
  "minContains",
  "prefixItems",
  "unevaluatedItems",
  "unevaluatedProperties",
]);
const MIME_TYPE = /^[\w.+-]+\/[\w.+-]+$/;
const BASE64_CHARS = /^[A-Za-z0-9+/]*={0,2}$/;
const TOOL_NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;
const VALIDATOR_CACHE_MAX = 256;

const sharedAjv = new Ajv2020({ allErrors: false, strict: false, validateFormats: false });
const validatorCache = new Map<string, (value: unknown) => boolean>();

export type ValidatedRequestArtifacts = {
  toolSpecs: InferenceToolSpec[];
  toolValidators: Map<string, (value: unknown) => boolean>;
  outputValidator?: (value: unknown) => boolean;
  normalizedOutputSchema?: Record<string, unknown>;
};

function invalidRequest(): never {
  throw new ClaudeCodeError("invalid_request", "The inference request is malformed.");
}

export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isString(value: unknown): value is string {
  return typeof value === "string" && value.length > 0;
}

export function isValidBase64(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const len = value.length;
  if (len === 0) return true;
  if ((len & 3) !== 0) return false;
  return BASE64_CHARS.test(value);
}

function isBase64(value: unknown): value is string {
  return isValidBase64(value);
}

function isMimeType(value: unknown): value is string {
  return typeof value === "string" && MIME_TYPE.test(value);
}

function requireString(value: unknown): asserts value is string {
  if (!isString(value)) invalidRequest();
}

function requireBoolean(value: unknown): void {
  if (typeof value !== "boolean") invalidRequest();
}

function validateToolResultPart(value: unknown): void {
  if (!isObject(value) || typeof value.type !== "string") invalidRequest();
  if (value.type === "text") {
    if (typeof value.text !== "string") invalidRequest();
  } else if (value.type === "image") {
    if (!isBase64(value.data) || !isMimeType(value.mimeType)) invalidRequest();
  } else if (value.type === "resource") {
    if (!isString(value.uri)) invalidRequest();
    if (value.text !== undefined && typeof value.text !== "string") invalidRequest();
    if (value.mimeType !== undefined && !isMimeType(value.mimeType)) invalidRequest();
  } else invalidRequest();
}

function validateCompactionPart(value: Record<string, unknown>): void {
  if (value.owner !== "plugin" && value.owner !== "harness") invalidRequest();
  if (value.owner === "harness") requireString(value.provider);
  if (value.ownerPluginId !== undefined) requireString(value.ownerPluginId);
  if (value.summary !== undefined && value.summary !== null && typeof value.summary !== "string") invalidRequest();
  requireString(value.coversThroughMessageId);
}

function validateMessagePart(value: unknown, handoff: boolean): void {
  if (!isObject(value) || typeof value.type !== "string") invalidRequest();
  switch (value.type) {
    case "text":
    case "reasoning":
      if (typeof value.text !== "string") invalidRequest();
      return;
    case "image":
    case "file":
      if (handoff || !isBase64(value.data) || !isMimeType(value.mimeType)) invalidRequest();
      if (value.name !== undefined && typeof value.name !== "string") invalidRequest();
      return;
    case "attachment_ref":
      if (!handoff || !isString(value.attachmentId) || (value.kind !== "image" && value.kind !== "file") ||
          !isMimeType(value.mimeType) || typeof value.sizeBytes !== "number" || !Number.isFinite(value.sizeBytes) || value.sizeBytes < 0) invalidRequest();
      if (value.name !== undefined && typeof value.name !== "string") invalidRequest();
      if ((value.kind === "image") !== (value.mimeType as string).toLowerCase().startsWith("image/")) invalidRequest();
      return;
    case "tool_call":
      requireString(value.callId);
      requireString(value.name);
      if (value.mediation !== undefined && value.mediation !== "windline" && value.mediation !== "native") invalidRequest();
      return;
    case "tool_result":
      requireString(value.callId);
      requireString(value.name);
      if (!Array.isArray(value.content)) invalidRequest();
      for (const part of value.content) validateToolResultPart(part);
      if (value.isError !== undefined) requireBoolean(value.isError);
      if (value.cancelled !== undefined) requireBoolean(value.cancelled);
      if (value.errorCode !== undefined && !isString(value.errorCode)) invalidRequest();
      return;
    case "compaction":
      validateCompactionPart(value);
      return;
    default:
      invalidRequest();
  }
}

function validateToolSpecs(value: unknown, collectValidators?: Map<string, (value: unknown) => boolean>): asserts value is InferenceToolSpec[] {
  if (!Array.isArray(value)) invalidRequest();
  const names = new Set<string>();
  for (const spec of value) {
    if (!isObject(spec) || !isString(spec.name) || names.has(spec.name) || typeof spec.description !== "string" || !isObject(spec.inputSchema)) invalidRequest();
    if (!TOOL_NAME_RE.test(spec.name)) invalidRequest();
    names.add(spec.name);
    const validator = compileSchema(spec.inputSchema);
    collectValidators?.set(spec.name, validator);
  }
}

/** Read and validate a caller supplied tool registry before invoking it elsewhere. */
export function readToolSpecs(value: unknown): InferenceToolSpec[] {
  if (value === undefined) return [];
  if (!isObject(value) || typeof value.list !== "function" || typeof value.call !== "function") invalidRequest();
  let specs: unknown;
  try {
    specs = value.list.call(value);
  } catch {
    invalidRequest();
  }
  if (!Array.isArray(specs)) invalidRequest();
  return specs as InferenceToolSpec[];
}

function validateHandoffPart(part: unknown): part is HandoffEntryPart {
  validateMessagePart(part, true);
  return true;
}

function validateHandoff(value: unknown, options: InferenceRunOptions, toolSpecs: InferenceToolSpec[]): void {
  if (!isObject(value) || value.version !== 1 || !isString(value.sessionId) || !Array.isArray(value.entries) || !Array.isArray(value.tools)) invalidRequest();
  if (!isObject(value.target) || !isString(value.target.provider) || !isString(value.target.model)) invalidRequest();
  if (value.target.effort !== undefined && !EFFORTS.includes(value.target.effort as (typeof EFFORTS)[number])) invalidRequest();
  if (value.target.fast !== undefined && typeof value.target.fast !== "boolean") invalidRequest();
  if (value.runId !== undefined && !isString(value.runId)) invalidRequest();
  if (value.systemPromptHash !== undefined && typeof value.systemPromptHash !== "string") invalidRequest();
  if (value.previous !== undefined) {
    if (!isObject(value.previous) || !isString(value.previous.provider) || !isString(value.previous.model) ||
        !isString(value.previous.lastEntryId) || typeof value.previous.providerChanged !== "boolean" || typeof value.previous.modelChanged !== "boolean") invalidRequest();
    if (value.previous.runId !== undefined && !isString(value.previous.runId)) invalidRequest();
  }
  if (value.estimates !== undefined) {
    if (!isObject(value.estimates) || Object.values(value.estimates).some((estimate) => typeof estimate !== "number" || !Number.isFinite(estimate) || estimate < 0)) invalidRequest();
  }
  validateToolSpecs(value.tools);

  if (!isObject(value.input) || !isString(value.input.fromEntryId) || value.entries.length === 0) invalidRequest();
  const ids = new Set<string>();
  let previousSeq = -Infinity;
  let compactionSeen = false;
  let attachmentRefs = false;
  let inputIndex = -1;
  for (const [index, entry] of value.entries.entries()) {
    if (!isObject(entry) || !isString(entry.id) || ids.has(entry.id) || !Number.isSafeInteger(entry.seq) || (entry.seq as number) < 0 || (entry.seq as number) <= previousSeq ||
        typeof entry.role !== "string" || !ROLES.has(entry.role as InferenceMessageRole) ||
        (entry.kind !== "message" && entry.kind !== "compaction") ||
        (entry.status !== "completed" && entry.status !== "interrupted" && entry.status !== "cancelled") ||
        !Array.isArray(entry.parts) || !isString(entry.hash) || typeof entry.createdAt !== "number" || !Number.isFinite(entry.createdAt) || entry.createdAt < 0) invalidRequest();
    if (entry.untrusted !== undefined && typeof entry.untrusted !== "boolean") invalidRequest();
    if (entry.origin !== undefined) {
      if (!isObject(entry.origin) || !isString(entry.origin.provider) || !isString(entry.origin.model)) invalidRequest();
      if (entry.origin.runId !== undefined && !isString(entry.origin.runId)) invalidRequest();
    }
    if (entry.kind === "compaction") {
      if (index !== 0 || compactionSeen) invalidRequest();
      compactionSeen = true;
    }
    for (const part of entry.parts) {
      validateHandoffPart(part);
      if (isObject(part) && part.type === "attachment_ref") attachmentRefs = true;
    }
    if (entry.id === value.input.fromEntryId) inputIndex = index;
    ids.add(entry.id);
    previousSeq = entry.seq as number;
  }
  if (inputIndex < 0) invalidRequest();
  if (attachmentRefs && typeof options.attachments?.read !== "function") invalidRequest();
  if (value.tools.length > 0 && (!options.tools || typeof options.tools.call !== "function" || toolSpecs.length === 0)) invalidRequest();
}

function validatePlainMessages(value: unknown): void {
  if (!Array.isArray(value) || value.length === 0) invalidRequest();
  const ids = new Set<string>();
  for (const message of value) {
    if (!isObject(message) || !isString(message.id) || ids.has(message.id) || typeof message.role !== "string" || !ROLES.has(message.role as InferenceMessageRole) || !Array.isArray(message.parts)) invalidRequest();
    if (message.untrusted !== undefined && typeof message.untrusted !== "boolean") invalidRequest();
    if (message.providerHint !== undefined) {
      if (!isObject(message.providerHint) || !isString(message.providerHint.provider) || !isString(message.providerHint.model)) invalidRequest();
    }
    for (const part of message.parts) validateMessagePart(part, false);
    ids.add(message.id);
  }
}

export function validateEditableFields(value: InferenceRunRequest): void {
  if (!isObject(value) || !isString(value.model) || !value.model.trim()) invalidRequest();
  if (value.effort !== undefined && !EFFORTS.includes(value.effort as (typeof EFFORTS)[number])) invalidRequest();
  if (value.fast !== undefined && typeof value.fast !== "boolean") invalidRequest();
  if (value.maxOutputTokens !== undefined && (!Number.isSafeInteger(value.maxOutputTokens) || (value.maxOutputTokens as number) < 1)) invalidRequest();
}

export function validateRequestWithArtifacts(
  value: unknown,
  options: InferenceRunOptions = {},
  preReadToolSpecs?: InferenceToolSpec[],
): ValidatedRequestArtifacts {
  if (!isObject(value) || !isString(value.model) || !value.model.trim()) invalidRequest();
  const toolSpecs = preReadToolSpecs ?? readToolSpecs(options.tools);
  const toolValidators = new Map<string, (value: unknown) => boolean>();
  validateToolSpecs(toolSpecs, toolValidators);
  if (Boolean(value.messages) === Boolean(value.handoff)) invalidRequest();
  if (value.effort !== undefined && !EFFORTS.includes(value.effort as (typeof EFFORTS)[number])) invalidRequest();
  if (value.maxOutputTokens !== undefined && (!Number.isSafeInteger(value.maxOutputTokens) || (value.maxOutputTokens as number) < 1)) invalidRequest();
  for (const field of ["runId", "ownerUserId", "delegation", "cacheKey", "workspaceDir", "systemPrompt"] as const) {
    if (value[field] !== undefined && typeof value[field] !== "string") invalidRequest();
  }
  if (value.workspaceDir !== undefined && !(value.workspaceDir as string).trim()) invalidRequest();
  for (const field of ["fast", "allowNativeTools"] as const) {
    if (value[field] !== undefined && typeof value[field] !== "boolean") invalidRequest();
  }
  if (options.attachments !== undefined && typeof options.attachments.read !== "function") invalidRequest();
  if (value.messages !== undefined) validatePlainMessages(value.messages);
  if (value.handoff !== undefined) validateHandoff(value.handoff, options, toolSpecs);
  let outputValidator: ((value: unknown) => boolean) | undefined;
  let normalizedOutputSchema: Record<string, unknown> | undefined;
  if (value.outputSchema !== undefined) {
    if (!isObject(value.outputSchema)) invalidRequest();
    outputValidator = compileSchema(value.outputSchema);
    normalizedOutputSchema = normalizeOutputSchema(value.outputSchema);
  }
  return {
    toolSpecs,
    toolValidators,
    ...(outputValidator ? { outputValidator } : {}),
    ...(normalizedOutputSchema ? { normalizedOutputSchema } : {}),
  };
}

export function validateRequest(value: unknown, options: InferenceRunOptions = {}): asserts value is InferenceRunRequest {
  validateRequestWithArtifacts(value, options);
}

export function compileSchemaCached(
  schema: Record<string, unknown>,
  errorMessage = "The supplied JSON Schema 2020-12 document is invalid.",
): (value: unknown) => boolean {
  let cacheKey: string | undefined;
  try {
    cacheKey = JSON.stringify(schema);
  } catch {
    // Fall through to uncached compile to preserve exact error behavior.
  }
  if (cacheKey !== undefined) {
    const cached = validatorCache.get(cacheKey);
    if (cached) {
      validatorCache.delete(cacheKey);
      validatorCache.set(cacheKey, cached);
      return cached;
    }
  }
  try {
    const isolated = cacheKey === undefined || cacheKey.includes('"$id"') || cacheKey.includes('"$dynamicAnchor"');
    const ajv = isolated
      ? new Ajv2020({ allErrors: false, strict: false, validateFormats: false })
      : sharedAjv;
    const validator = ajv.compile(schema) as (value: unknown) => boolean;
    if (cacheKey !== undefined) {
      if (validatorCache.size >= VALIDATOR_CACHE_MAX) {
        const oldest = validatorCache.keys().next().value;
        if (oldest !== undefined) validatorCache.delete(oldest);
      }
      validatorCache.set(cacheKey, validator);
    }
    return validator;
  } catch {
    throw new ClaudeCodeError("invalid_request", errorMessage);
  }
}

export function compileSchema(schema: Record<string, unknown>): (value: unknown) => boolean {
  return compileSchemaCached(schema, "The supplied JSON Schema 2020-12 document is invalid.");
}

const SCHEMA_MAP_KEYWORDS = new Set(["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"]);
const SCHEMA_SINGLE_KEYWORDS = new Set([
  "items",
  "additionalProperties", "additionalItems", "propertyNames", "contains", "not", "if", "then", "else", "contentSchema",
  "unevaluatedItems", "unevaluatedProperties",
]);
const SCHEMA_ARRAY_KEYWORDS = new Set(["allOf", "anyOf", "oneOf", "prefixItems"]);

function decodePointerSegment(value: string): string {
  return value.replace(/~1/g, "/").replace(/~0/g, "~");
}

function rewriteDefinitionsRef(ref: string, root: unknown): string {
  if (!ref.startsWith("#/")) return ref;
  const segments = ref.slice(2).split("/");
  const rewritten: string[] = [];
  let current = root;
  for (let index = 0; index < segments.length;) {
    if (!isObject(current)) {
      rewritten.push(...segments.slice(index));
      break;
    }
    const keyword = decodePointerSegment(segments[index]!);
    if (SCHEMA_MAP_KEYWORDS.has(keyword)) {
      rewritten.push(keyword === "$defs" ? "definitions" : segments[index]!);
      index += 1;
      if (index >= segments.length) break;
      const map = current[keyword];
      const name = decodePointerSegment(segments[index]!);
      rewritten.push(segments[index]!);
      current = isObject(map) ? map[name] : undefined;
      index += 1;
      continue;
    }
    if (SCHEMA_SINGLE_KEYWORDS.has(keyword)) {
      rewritten.push(segments[index]!);
      current = current[keyword];
      index += 1;
      continue;
    }
    if (SCHEMA_ARRAY_KEYWORDS.has(keyword)) {
      rewritten.push(segments[index]!);
      index += 1;
      if (index >= segments.length) break;
      const itemIndex = Number(decodePointerSegment(segments[index]!));
      rewritten.push(segments[index]!);
      current = Array.isArray(current[keyword]) && Number.isSafeInteger(itemIndex) ? current[keyword][itemIndex] : undefined;
      index += 1;
      continue;
    }
    if (keyword === "dependencies") {
      rewritten.push(segments[index]!);
      index += 1;
      if (index >= segments.length) break;
      const dependency = isObject(current.dependencies) ? current.dependencies[decodePointerSegment(segments[index]!)] : undefined;
      rewritten.push(segments[index]!);
      current = isObject(dependency) ? dependency : undefined;
      index += 1;
      continue;
    }
    rewritten.push(...segments.slice(index));
    break;
  }
  return `#/${rewritten.join("/")}`;
}

function stableSchemaJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableSchemaJson).join(",")}]`;
  if (isObject(value)) {
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${stableSchemaJson(value[key])}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

function normalizeSchemaNode(value: unknown, root: unknown): unknown {
  if (Array.isArray(value)) return value.map((item) => normalizeSchemaNode(item, root));
  if (!isObject(value)) return value;
  const result: Record<string, unknown> = {};
  let dependentRequired: Record<string, unknown> | undefined;
  for (const [key, child] of Object.entries(value)) {
    if (UNSUPPORTED_DRAFT_2020_KEYWORDS.has(key)) {
      throw new ClaudeCodeError("invalid_request", `The supplied JSON Schema uses an unsupported keyword: ${key}.`);
    }
    if (key === "$schema") continue;
    if (key === "$ref" && typeof child === "string") {
      result[key] = rewriteDefinitionsRef(child, root);
      continue;
    }
    if (SCHEMA_MAP_KEYWORDS.has(key) && isObject(child)) {
      const normalizedKey = key === "$defs" ? "definitions" : key;
      const existing = result[normalizedKey];
      const normalized: Record<string, unknown> = isObject(existing) ? { ...existing } : {};
      for (const [fieldName, fieldSchema] of Object.entries(child)) {
        const normalizedFieldSchema = normalizeSchemaNode(fieldSchema, root);
        if (Object.hasOwn(normalized, fieldName) && stableSchemaJson(normalized[fieldName]) !== stableSchemaJson(normalizedFieldSchema)) {
          throw new ClaudeCodeError("invalid_request", "The supplied JSON Schema has conflicting $defs and definitions entries.");
        }
        normalized[fieldName] = normalizedFieldSchema;
      }
      result[normalizedKey] = normalized;
      continue;
    }
    if (key === "dependencies" && isObject(child)) {
      const normalized: Record<string, unknown> = {};
      for (const [fieldName, dependency] of Object.entries(child)) {
        normalized[fieldName] = isObject(dependency) ? normalizeSchemaNode(dependency, root) : dependency;
      }
      result.dependencies = normalized;
      continue;
    }
    if (key === "dependentRequired" && isObject(child)) {
      dependentRequired = child;
      continue;
    }
    if (SCHEMA_SINGLE_KEYWORDS.has(key)) {
      result[key] = normalizeSchemaNode(child, root);
      continue;
    }
    if (SCHEMA_ARRAY_KEYWORDS.has(key) && Array.isArray(child)) {
      result[key] = child.map((item) => normalizeSchemaNode(item, root));
      continue;
    }
    result[key] = child;
  }
  if (dependentRequired) {
    const dependencies = isObject(result.dependencies) ? result.dependencies : {};
    for (const [name, required] of Object.entries(dependentRequired)) {
      const prior = dependencies[name];
      if (prior !== undefined && !Array.isArray(prior)) {
        throw new ClaudeCodeError("invalid_request", "The supplied JSON Schema uses dependentRequired with an incompatible dependencies entry.");
      }
      dependencies[name] = [...new Set([...(Array.isArray(prior) ? prior : []), ...(Array.isArray(required) ? required : [])])];
    }
    result.dependencies = dependencies;
  }
  return result;
}

export function normalizeOutputSchema(schema: Record<string, unknown>): Record<string, unknown> {
  return normalizeSchemaNode(schema, schema) as Record<string, unknown>;
}
