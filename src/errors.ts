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
const startupAuth = new Set([
  "org_pin_api_key_conflict", "org_verify_failed", "gateway_signin_required", "org_signin_ended",
  "consumer_terms_review_in_terminal", "consumer_terms_accept_on_web",
]);
const startupPermission = new Set([
  "provider_not_allowed", "org_pin_mismatch", "managed_settings_invalid", "remote_settings_required_unavailable",
  "gateway_access_denied", "bypass_root", "org_config_refused", "sandbox_required_unavailable", "sideload_flags_disabled",
]);
const startupInvalidRequest = new Set([
  "proxy_invalid", "cwd_unavailable", "config_file_invalid", "initialize_not_first",
  "managed_settings_not_delivered", "initialize_fields_not_delivered",
]);
const startupUnavailable = new Set([
  "temp_dir_unusable", "shell_tool_missing", "cli_version_too_old", "org_config_required_unavailable",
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

  if (isObject(error)) {
    const nativeCode = typeof error.code === "string" ? error.code : "";
    const nativeMessage = typeof error.message === "string" ? error.message : "";
    if (nativeCode === "ENOENT" || /spawn .+\benoent\b|(?:executable|command).*(?:not found|enoent)/i.test(`${nativeCode} ${nativeMessage}`)) {
      return errorForSdkFailure({ code: nativeCode || "executable_not_found", message: nativeMessage });
    }
    const rawStatus = error.api_error_status ?? error.status ?? error.statusCode;
    const status = typeof rawStatus === "number" ? rawStatus : undefined;
    const mapped = errorForSdkFailure({ code: nativeCode, status, message: nativeMessage });
    if (status !== undefined || mapped.code !== "provider_error") return mapped;
  }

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
  startupFailureReason?: unknown;
  terminalReason?: unknown;
}): InferenceError {
  if (input.signalAborted) return toInferenceError(undefined, true);

  const code = typeof input.code === "string" ? input.code.toLowerCase() : "";
  const message = typeof input.message === "string" ? input.message.toLowerCase() : "";
  const startupReason = typeof input.startupFailureReason === "string" ? input.startupFailureReason.toLowerCase() : "";
  const terminalReason = typeof input.terminalReason === "string" ? input.terminalReason.toLowerCase() : "";
  const status = typeof input.status === "number" && Number.isInteger(input.status) && input.status >= 100 && input.status <= 599
    ? input.status
    : undefined;
  let mapped: InferenceErrorCode = "provider_error";
  let retryable = false;
  const explicitPolicyDenial = [
    "permission_denied", "permission denied", "provider_not_allowed", "provider not allowed",
    "org_pin_mismatch", "org_verify_failed", "gateway_access_denied", "bypass_root",
    "sideload_flags_disabled", "org_config_refused", "managed_settings_invalid", "content policy",
    "permission_error", "access_denied", "access denied", "forbidden",
  ].some((item) => code.includes(item) || message.includes(item));
  const contextOverflow = ["context_window", "context_length", "prompt_too_long"].some((item) => code.includes(item) || terminalReason.includes(item)) ||
    status === 413 || message.includes("context window") || message.includes("context length") ||
    /prompt.{0,24}too long/.test(message) || message.includes("prompt is too large") || message.includes("too many tokens");
  const rateLimit = ["rate_limit", "overloaded", "blocking_limit", "five_hour_line_reached", "rapid_refill_breaker"]
    .some((item) => code.includes(item) || terminalReason.includes(item));

  if (status === 401) {
    mapped = "auth";
  } else if (status === 403) {
    mapped = "permission_denied";
  } else if (startupAuth.has(startupReason)) {
    mapped = "auth";
  } else if (startupPermission.has(startupReason)) {
    mapped = "permission_denied";
  } else if (startupInvalidRequest.has(startupReason)) {
    mapped = "invalid_request";
  } else if (startupUnavailable.has(startupReason)) {
    mapped = "provider_unavailable";
    retryable = startupReason !== "cli_version_too_old";
  } else if (explicitPolicyDenial) {
    mapped = "permission_denied";
  } else if (["authentication_failed", "oauth_org_not_allowed", "account_on_hold", "verification_required", "billing_error", "cloud_credential_error", "unauthorized"].some((item) => code.includes(item))) {
    mapped = "auth";
  } else if (rateLimit || status === 429 || status === 529) {
    mapped = "rate_limit";
    retryable = true;
  } else if (terminalReason === "image_error" || code.includes("image_error")) {
    mapped = "invalid_request";
  } else if (contextOverflow) {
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

  if (mapped === "provider_error" && !retryable && /spawn|executable|not found|enoent/i.test(`${code} ${message}`)) {
    mapped = "provider_unavailable";
    retryable = true;
  }

  return {
    code: mapped,
    message: safeMessage(mapped),
    retryable,
    ...((code || startupReason || terminalReason) ? { providerCode: (code || startupReason || terminalReason).slice(0, 128) } : {}),
  };
}

export function isResumeFailure(error: unknown): boolean {
  if (error instanceof ClaudeCodeError) {
    return error.inferenceError.code === "provider_error" && error.inferenceError.providerCode === "session_resume_failed";
  }
  if (!isObject(error)) return false;
  const status = typeof error.api_error_status === "number"
    ? error.api_error_status
    : typeof error.status === "number" ? error.status : typeof error.statusCode === "number" ? error.statusCode : undefined;
  if (status === 401 || status === 403 || status === 429 || status === 529) return false;
  const code = typeof error.code === "string" ? error.code.toLowerCase() : "";
  const startupReason = typeof error.startup_failure_reason === "string" ? error.startup_failure_reason.toLowerCase() : "";
  if (startupReason && startupReason !== "resume_target_not_found") return false;
  const terminalReason = typeof error.terminal_reason === "string" ? error.terminal_reason.toLowerCase() : "";
  if (terminalReason && terminalReason !== "turn_setup_failed") return false;
  const errorResult = error.is_error === true || error.subtype !== "success";
  if (!errorResult) return false;
  const errors = Array.isArray(error.errors) ? error.errors.filter((item): item is string => typeof item === "string") : [];
  const message = [error.message, error.result, ...errors].filter((item): item is string => typeof item === "string").join(" ").toLowerCase();
  if (["authentication", "unauthorized", "permission", "forbidden", "access_denied", "rate_limit", "content policy", "provider_not_allowed"].some((item) => code.includes(item) || message.includes(item))) return false;
  if (startupReason === "resume_target_not_found") return true;
  const zeroTurnSetupFailure = error.subtype === "error_during_execution" && error.num_turns === 0;
  const errorResultWithLegacySuccessSubtype = error.subtype === "success" && error.is_error === true;
  const resumeSignal = /resume.{0,32}(?:failed|not found|rejected|could not)|could not resume.{0,40}|session.{0,32}(?:not found|does not exist)|(?:jsonl|json|session transcript|session file).{0,32}(?:invalid|corrupt|malformed|rejected)|(?:invalid|corrupt|malformed|rejected).{0,32}(?:jsonl|json|session transcript|session file)|broken parentuuid|no conversation found with session id/.test(message);
  return resumeSignal && (zeroTurnSetupFailure || errorResultWithLegacySuccessSubtype || !("subtype" in error));
}
