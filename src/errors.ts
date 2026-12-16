import type { InferenceError, InferenceErrorCode } from "@windline/sdk";

export class ClaudeCodeError extends Error {
  readonly inferenceError: InferenceError;

  constructor(code: InferenceErrorCode, message: string, retryable = false, providerCode?: string) {
    super(message);
    this.name = "ClaudeCodeError";
    this.inferenceError = {
      code,
      message,
      retryable,
      ...(providerCode ? { providerCode } : {}),
    };
  }
}

const knownCodes = new Set<InferenceErrorCode>([
  "context_overflow",
  "rate_limit",
  "auth",
  "permission_denied",
  "model_not_found",
  "invalid_request",
  "cancelled",
  "provider_unavailable",
  "provider_error",
]);

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function safeMessage(code: InferenceErrorCode): string {
  switch (code) {
    case "context_overflow": return "The request exceeds the model context window.";
    case "rate_limit": return "Claude Code is rate limited. Retry the request later.";
    case "auth": return "Claude Code authentication failed or is unavailable.";
    case "permission_denied": return "Claude Code denied a tool or provider permission.";
    case "model_not_found": return "The requested Claude model is unavailable.";
    case "invalid_request": return "Claude Code rejected the inference request.";
    case "cancelled": return "The Claude Code request was cancelled.";
    case "provider_unavailable": return "The Claude Code runtime is unavailable.";
    default: return "Claude Code inference failed.";
  }
}

export function toInferenceError(error: unknown, signalAborted = false): InferenceError {
  if (signalAborted || (error instanceof Error && error.name === "AbortError")) {
    return { code: "cancelled", message: safeMessage("cancelled"), retryable: false };
  }

  if (error instanceof ClaudeCodeError) return error.inferenceError;

  if (isObject(error) && (isObject(error.inferenceError) || error.name === "InferenceError")) {
    const candidate = isObject(error.inferenceError) ? error.inferenceError : error;
    if (typeof candidate.code === "string" && knownCodes.has(candidate.code as InferenceErrorCode)) {
      const code = candidate.code as InferenceErrorCode;
      return {
        code,
        message: typeof candidate.message === "string" ? candidate.message : safeMessage(code),
        retryable: candidate.retryable === true,
        ...(typeof candidate.retryAfterMs === "number" && Number.isFinite(candidate.retryAfterMs)
          ? { retryAfterMs: candidate.retryAfterMs }
          : {}),
        ...(typeof candidate.providerCode === "string" ? { providerCode: candidate.providerCode.slice(0, 128) } : {}),
      };
    }
  }

  return { code: "provider_error", message: safeMessage("provider_error"), retryable: true };
}

export function errorForSdkFailure(input: {
  code?: unknown;
  status?: unknown;
  message?: unknown;
  signalAborted?: boolean;
}): InferenceError {
  if (input.signalAborted) return toInferenceError(undefined, true);

  const code = typeof input.code === "string" ? input.code.toLowerCase() : "";
  const message = typeof input.message === "string" ? input.message.toLowerCase() : "";
  const status = typeof input.status === "number" ? input.status : undefined;
  let mapped: InferenceErrorCode = "provider_error";
  let retryable = false;
  const explicitPolicyDenial = [
    "permission_denied", "permission denied", "provider_not_allowed", "provider not allowed",
    "org_pin_mismatch", "org_verify_failed", "gateway_access_denied", "bypass_root",
    "sideload_flags_disabled", "org_config_refused", "managed_settings_invalid", "content policy",
  ].some((item) => code.includes(item) || message.includes(item));

  if (status === 401) {
    mapped = "auth";
  } else if (explicitPolicyDenial) {
    mapped = "permission_denied";
  } else if (["authentication_failed", "oauth_org_not_allowed", "account_on_hold", "verification_required", "billing_error", "cloud_credential_error", "unauthorized"].some((item) => code.includes(item)) || status === 403) {
    mapped = "auth";
  } else if (code.includes("rate_limit") || code.includes("overloaded") || status === 429 || status === 529) {
    mapped = "rate_limit";
    retryable = true;
  } else if (
    code.includes("context_window") || code.includes("context_length") ||
    status === 413 ||
    message.includes("context window") || message.includes("context length") ||
    message.includes("prompt is too long") || message.includes("prompt is too large") ||
    message.includes("too many tokens")
  ) {
    mapped = "context_overflow";
  } else if (code.includes("model_not_found")) {
    mapped = "model_not_found";
  } else if (code.includes("invalid_request") || code.includes("bad_request")) {
    mapped = "invalid_request";
  } else if (code.includes("permission_denied") || code.includes("permission") || code.includes("policy")) {
    mapped = "permission_denied";
  } else if (code.includes("server_error") || status !== undefined && status >= 500) {
    retryable = true;
  }

  if (mapped === "provider_error" && !retryable && /spawn|executable|not found|enoent/i.test(message)) {
    mapped = "provider_unavailable";
    retryable = true;
  }

  return {
    code: mapped,
    message: safeMessage(mapped),
    retryable,
    ...(code ? { providerCode: code.slice(0, 128) } : {}),
  };
}

export function isResumeFailure(error: unknown): boolean {
  if (error instanceof ClaudeCodeError) {
    if (error.inferenceError.providerCode === "resume_fallback_unsafe") return false;
    return error.inferenceError.code === "provider_error" && (
      error.inferenceError.providerCode === "session_resume_failed" || /resume|session file|session transcript/i.test(error.message)
    );
  }
  if (!isObject(error)) return false;
  const errors = Array.isArray(error.errors) ? error.errors.filter((item): item is string => typeof item === "string") : [];
  const message = [error.message, ...errors].filter((item): item is string => typeof item === "string").join(" ");
  return /resume (?:failed|not found|rejected)|session (?:not found|does not exist|file.*(?:invalid|corrupt))|could not resume|no conversation found with session id/i.test(message);
}
