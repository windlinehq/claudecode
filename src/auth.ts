import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { chmod, lstat, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import type { PluginContext } from "@windline/sdk";
import { ClaudeCodeError } from "./errors.js";
import { canonicalDataDir } from "./session-cache.js";

export type ClaudeCodeConfig = {
  claudePath?: string;
  oauthTokenEnv?: string;
  authTokenEnv?: string;
  apiKeyEnv?: string;
  apiKeySecret?: string;
  apiKey?: string;
  baseUrl?: string;
  systemPromptMode?: "custom" | "claude_code";
  enabled?: boolean;
  nativeTools?: string[];
  disabledTools?: string[];
  disabledNativeTools?: string[];
  disableClaudeCodeTools?: boolean;
  allowBackgroundTasks?: boolean;
  showDiscoveredSkills?: boolean;
  handoffTokenCap?: number;
  sessionCacheTtlDays?: number;
};

export type AuthResolution = {
  source: "oauth-env" | "auth-token-env" | "api-key" | "api-key-env" | "api-key-secret" | "isolated-home";
  fingerprint: string;
  configured: boolean;
  configDir: string;
  baseUrl?: string;
  environment: Record<string, string>;
  secretValues: string[];
};

export type AuthCommand = "login" | "logout";

export const AUTH_FIELDS = ["oauthTokenEnv", "authTokenEnv", "apiKeyEnv", "apiKeySecret", "apiKey"] as const;

const ENV_NAME_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const AUTH_STATUS_TIMEOUT_MS = 15_000;
const AUTH_STATUS_KILL_GRACE_MS = 1_000;
const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);
const FINGERPRINT_CACHE_MAX = 64;

type FileStatSig = { exists: boolean; ino: number; mtimeMs: number; ctimeMs: number; size: number };
type FingerprintCacheEntry = {
  claudeJson: FileStatSig;
  credentialsJson: FileStatSig;
  fingerprint: string;
};
const isolatedFingerprintCache = new Map<string, FingerprintCacheEntry>();

function sameStatSig(a: FileStatSig, b: FileStatSig): boolean {
  return a.exists === b.exists && a.ino === b.ino && a.mtimeMs === b.mtimeMs && a.ctimeMs === b.ctimeMs && a.size === b.size;
}

async function statRegularFile(path: string): Promise<FileStatSig> {
  try {
    const st = await lstat(path);
    if (st.isFile() && !st.isSymbolicLink() && st.size <= 1_000_000) {
      return { exists: true, ino: st.ino, mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, size: st.size };
    }
  } catch {
    // Missing or unreadable file.
  }
  return { exists: false, ino: 0, mtimeMs: 0, ctimeMs: 0, size: 0 };
}

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function sourceCount(config: ClaudeCodeConfig): number {
  return AUTH_FIELDS.filter(field => {
    const value = config[field];
    return typeof value === "string" && value.length > 0;
  }).length;
}

export function validateBaseUrl(value: string | undefined): string | undefined {
  if (value === undefined) return undefined;
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new ClaudeCodeError("invalid_request", "baseUrl must be a valid URL.");
  }
  if (url.protocol !== "https:" && !(url.protocol === "http:" && LOCAL_HOSTS.has(url.hostname.toLowerCase()))) {
    throw new ClaudeCodeError("invalid_request", "baseUrl must use HTTPS, or HTTP on localhost for a local test server.");
  }
  if (url.username || url.password || url.search || url.hash) {
    throw new ClaudeCodeError("invalid_request", "baseUrl must not contain credentials, a query, or a fragment.");
  }
  return url.toString().replace(/\/$/, "");
}

function parseSecretReference(value: string): { id: string; provider?: string } {
  const match = /^secret:([^:]+)(?::([^:]+))?$/.exec(value);
  if (match) return { id: match[1]!, ...(match[2] ? { provider: match[2] } : {}) };
  if (!value.trim()) throw new ClaudeCodeError("invalid_request", "apiKeySecret must name a configured secret.");
  return { id: value };
}

async function readSecret(context: PluginContext, reference: string): Promise<string> {
  const selector = parseSecretReference(reference);
  const providers = selector.provider
    ? [selector.provider]
    : context.scopes.providers("secret@1");
  for (const provider of providers) {
    try {
      const result = await context.scopes.call("secret@1", provider, "get", { id: selector.id }) as { value?: unknown };
      if (typeof result?.value === "string" && result.value.length > 0) return result.value;
    } catch {
      // Try other providers without carrying their error text into inference errors.
    }
  }
  throw new ClaudeCodeError("auth", "The configured Claude API key secret could not be read.");
}

async function isolatedLoginFingerprint(configDir: string): Promise<string> {
  const credentialFile = join(configDir, ".claude.json");
  const credentialPath = join(configDir, ".credentials.json");
  const [claudeSig, credSig] = await Promise.all([
    statRegularFile(credentialFile),
    statRegularFile(credentialPath),
  ]);
  const cached = isolatedFingerprintCache.get(configDir);
  if (cached && sameStatSig(cached.claudeJson, claudeSig) && sameStatSig(cached.credentialsJson, credSig)) {
    return cached.fingerprint;
  }

  let accountIdentity: Record<string, string> = {};
  if (claudeSig.exists) {
    try {
      const parsed = JSON.parse(await readFile(credentialFile, "utf8")) as Record<string, unknown>;
      const oauth = typeof parsed.oauthAccount === "object" && parsed.oauthAccount !== null
        ? parsed.oauthAccount as Record<string, unknown>
        : {};
      for (const key of ["accountUuid", "userID", "userId", "emailAddress", "organizationUuid", "orgUuid"]) {
        if (typeof oauth[key] === "string" && oauth[key]) accountIdentity[key] = oauth[key] as string;
      }
    } catch {
      // A signed-in isolated profile may use keychain storage without account metadata here.
    }
  }

  let credentialDigest = "";
  if (credSig.exists) {
    try {
      credentialDigest = sha256(await readFile(credentialPath, "utf8"));
    } catch {
      // Keychain-backed credentials have no credentials file.
    }
  }

  const fingerprint = !Object.keys(accountIdentity).length && !credentialDigest
    ? "isolated-home"
    : sha256(JSON.stringify({ accountIdentity, credentialDigest }));

  if (isolatedFingerprintCache.size >= FINGERPRINT_CACHE_MAX && !isolatedFingerprintCache.has(configDir)) {
    const oldest = isolatedFingerprintCache.keys().next().value;
    if (oldest !== undefined) isolatedFingerprintCache.delete(oldest);
  }
  isolatedFingerprintCache.set(configDir, { claudeJson: claudeSig, credentialsJson: credSig, fingerprint });
  return fingerprint;
}

export async function resolveAuth(
  context: PluginContext,
  config: ClaudeCodeConfig,
  sourceEnv: NodeJS.ProcessEnv = process.env,
): Promise<AuthResolution> {
  if (sourceCount(config) > 1) {
    throw new ClaudeCodeError("invalid_request", "Choose one Claude authentication source: oauthTokenEnv, authTokenEnv, apiKeyEnv, apiKeySecret, or apiKey.");
  }
  const configDir = join(context.dataDir, "sessions", "claude-home");
  const baseUrl = validateBaseUrl(config.baseUrl);
  let source: AuthResolution["source"] = "isolated-home";
  let fingerprintSource: string;
  const environment: Record<string, string> = {};
  const secretValues: string[] = [];

  if (config.oauthTokenEnv) {
    if (!ENV_NAME_RE.test(config.oauthTokenEnv)) throw new ClaudeCodeError("invalid_request", "oauthTokenEnv must be a valid environment variable name.");
    const token = sourceEnv[config.oauthTokenEnv];
    if (!token) throw new ClaudeCodeError("auth", "The configured OAuth token environment variable is unavailable.");
    source = "oauth-env";
    environment.CLAUDE_CODE_OAUTH_TOKEN = token;
    secretValues.push(token);
    fingerprintSource = `oauth-env:${config.oauthTokenEnv}:${sha256(token)}`;
  } else if (config.authTokenEnv) {
    if (!ENV_NAME_RE.test(config.authTokenEnv)) throw new ClaudeCodeError("invalid_request", "authTokenEnv must be a valid environment variable name.");
    const token = sourceEnv[config.authTokenEnv];
    if (!token) throw new ClaudeCodeError("auth", "The configured gateway auth-token environment variable is unavailable.");
    source = "auth-token-env";
    environment.ANTHROPIC_AUTH_TOKEN = token;
    secretValues.push(token);
    fingerprintSource = `auth-token-env:${config.authTokenEnv}:${sha256(token)}`;
  } else if (config.apiKeyEnv) {
    if (!ENV_NAME_RE.test(config.apiKeyEnv)) throw new ClaudeCodeError("invalid_request", "apiKeyEnv must be a valid environment variable name.");
    const key = sourceEnv[config.apiKeyEnv];
    if (!key) throw new ClaudeCodeError("auth", "The configured API key environment variable is unavailable.");
    source = "api-key-env";
    environment.ANTHROPIC_API_KEY = key;
    secretValues.push(key);
    fingerprintSource = `api-key-env:${config.apiKeyEnv}:${sha256(key)}`;
  } else if (config.apiKeySecret) {
    const key = await readSecret(context, config.apiKeySecret);
    source = "api-key-secret";
    environment.ANTHROPIC_API_KEY = key;
    secretValues.push(key);
    fingerprintSource = `api-key-secret:${sha256(config.apiKeySecret)}:${sha256(key)}`;
  } else if (config.apiKey) {
    source = "api-key";
    environment.ANTHROPIC_API_KEY = config.apiKey;
    secretValues.push(config.apiKey);
    fingerprintSource = `api-key:${sha256(config.apiKey)}`;
  } else {
    fingerprintSource = await isolatedLoginFingerprint(configDir);
  }

  if (baseUrl) environment.ANTHROPIC_BASE_URL = baseUrl;
  return {
    source,
    fingerprint: sha256(JSON.stringify({ source, baseUrl: baseUrl ?? "", credential: fingerprintSource })),
    configured: source !== "isolated-home",
    configDir,
    ...(baseUrl ? { baseUrl } : {}),
    environment,
    secretValues,
  };
}

export function minimalEnvironment(
  configDir: string,
  scratchDir: string,
  extra: Record<string, string> = {},
  sourceEnv: NodeJS.ProcessEnv = process.env,
): Record<string, string> {
  const env: Record<string, string> = {
    HOME: configDir,
    CLAUDE_CONFIG_DIR: configDir,
    CLAUDE_CODE_PROJECT_DIR_NAME: "windline",
    CLAUDE_CODE_DISABLE_AUTO_MEMORY: "1",
    ENABLE_CLAUDEAI_MCP_SERVERS: "false",
    CLAUDE_CODE_DISABLE_TERMINAL_TITLE: "1",
    CLAUDE_CODE_STARTUP_FAILURE_RESULTS: "1",
    DISABLE_AUTO_COMPACT: "1",
    TMPDIR: scratchDir,
    TEMP: scratchDir,
    TMP: scratchDir,
  };
  for (const name of ["PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "ComSpec", "PATHEXT"]) {
    const value = sourceEnv[name];
    if (value) env[name] = value;
  }
  return Object.assign(env, extra);
}

async function ensurePrivateDirectory(path: string): Promise<void> {
  await mkdir(path, { recursive: true, mode: 0o700 });
  const stat = await lstat(path);
  if (!stat.isDirectory() || stat.isSymbolicLink()) throw new ClaudeCodeError("provider_unavailable", "Claude isolation directories must be real directories.");
  await chmod(path, 0o700);
}

export async function copyClaudeConfig(dataDir: string, source?: string, force = false): Promise<void> {
  const from = source ?? join(process.env.CLAUDE_CONFIG_DIR || homedir(), ".claude.json");
  const contents = await readFile(from, "utf8");
  try {
    const parsed = JSON.parse(contents);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
  } catch {
    throw new Error("Claude config must be a JSON object.");
  }

  const dir = join(dataDir, "sessions", "claude-home");
  await ensurePrivateDirectory(dir);
  const target = join(dir, ".claude.json");
  if (force) {
    const staging = await mkdtemp(join(dir, ".import-"));
    try {
      const file = join(staging, ".claude.json");
      await writeFile(file, contents, { mode: 0o600 });
      await rename(file, target);
    } finally {
      await rm(staging, { recursive: true, force: true });
    }
    return;
  }
  try {
    await writeFile(target, contents, { flag: "wx", mode: 0o600 });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") {
      throw new Error("The isolated .claude.json already exists. Use --force to replace it.");
    }
    throw error;
  }
}

async function readAuthStatus(
  executable: string,
  cwd: string,
  env: Record<string, string>,
  timeoutMs: number,
): Promise<Record<string, unknown>> {
  return await new Promise<Record<string, unknown>>((resolve, reject) => {
    const child = spawn(executable, ["auth", "status"], { cwd, env, stdio: ["ignore", "pipe", "ignore"] });
    let stdout = "";
    let tooLarge = false;
    let closed = false;
    let settled = false;
    let terminationStarted = false;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    let killTimer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timeout) clearTimeout(timeout);
      if (killTimer) clearTimeout(killTimer);
    };
    const fail = (error: ClaudeCodeError) => {
      if (settled) return;
      settled = true;
      if (timeout) clearTimeout(timeout);
      reject(error);
    };
    const terminate = () => {
      if (closed || terminationStarted) return;
      terminationStarted = true;
      try { child.kill("SIGTERM"); } catch { /* The child may already have exited. */ }
      killTimer = setTimeout(() => {
        if (!closed) {
          try { child.kill("SIGKILL"); } catch { /* The child may already have exited. */ }
        }
      }, AUTH_STATUS_KILL_GRACE_MS);
    };

    child.stdout?.on("data", (chunk: Buffer | string) => {
      if (tooLarge) return;
      stdout += chunk.toString();
      if (stdout.length > 64_000) {
        tooLarge = true;
        stdout = "";
        terminate();
      }
    });
    child.once("error", () => {
      cleanup();
      fail(new ClaudeCodeError("provider_unavailable", "Could not start the Claude authentication status command."));
    });
    child.once("close", (code) => {
      closed = true;
      cleanup();
      if (settled) return;
      if (tooLarge) {
        fail(new ClaudeCodeError("provider_error", "Claude authentication status returned invalid output."));
        return;
      }
      let parsed: unknown;
      try { parsed = JSON.parse(stdout); }
      catch {
        fail(new ClaudeCodeError("provider_error", "Claude authentication status returned invalid output."));
        return;
      }
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        fail(new ClaudeCodeError("provider_error", "Claude authentication status returned invalid output."));
        return;
      }
      if (code !== 0 && code !== 1) {
        fail(new ClaudeCodeError("provider_error", "Claude authentication status command failed."));
        return;
      }
      settled = true;
      resolve(parsed as Record<string, unknown>);
    });
    timeout = setTimeout(() => {
      fail(new ClaudeCodeError("provider_error", "Claude authentication status command timed out."));
      terminate();
    }, timeoutMs);
  });
}

export async function authStatus(
  context: PluginContext,
  config: ClaudeCodeConfig,
  statusTimeoutMs = AUTH_STATUS_TIMEOUT_MS,
): Promise<Record<string, unknown>> {
  const baseUrl = validateBaseUrl(config.baseUrl);
  const explicitAuth = sourceCount(config) > 0;
  if (explicitAuth) {
    try {
      const auth = await resolveAuth(context, config);
      return {
        configured: true,
        source: auth.source,
        credentialAvailable: true,
        baseUrlConfigured: baseUrl !== undefined,
        isolatedLogin: false,
      };
    } catch {
      return {
        configured: false,
        source: "unavailable-configured-source",
        credentialAvailable: false,
        baseUrlConfigured: baseUrl !== undefined,
        isolatedLogin: false,
      };
    }
  }

  const auth = await resolveAuth(context, config);
  await ensurePrivateDirectory(auth.configDir);
  const scratchDir = join(context.dataDir, "scratch", "tmp");
  await ensurePrivateDirectory(scratchDir);
  const env = minimalEnvironment(auth.configDir, scratchDir, auth.environment);
  const executable = config.claudePath || "claude";
  const status = await readAuthStatus(executable, context.dataDir, env, statusTimeoutMs);
  const configDirectory = typeof status.configDirectory === "string" ? status.configDirectory : undefined;
  const expectedDirectory = canonicalDataDir(auth.configDir);
  let reportsExpectedDirectory = !configDirectory;
  if (configDirectory) {
    try { reportsExpectedDirectory = canonicalDataDir(configDirectory) === expectedDirectory; }
    catch { reportsExpectedDirectory = false; }
  }
  const isolatedLogin = status.loggedIn === true && reportsExpectedDirectory;
  return {
    configured: isolatedLogin,
    source: isolatedLogin ? "isolated-home" : "none",
    credentialAvailable: isolatedLogin,
    baseUrlConfigured: baseUrl !== undefined,
    isolatedLogin,
    ...(typeof status.authMethod === "string" ? { authMethod: status.authMethod } : {}),
    ...(typeof status.loginExpiresAt === "string" || status.loginExpiresAt === null ? { loginExpiresAt: status.loginExpiresAt } : {}),
  };
}

export async function runAuthCommand(context: PluginContext, config: ClaudeCodeConfig, command: AuthCommand): Promise<void> {
  if (sourceCount(config) > 0) {
    throw new ClaudeCodeError("permission_denied", "Interactive Claude login and logout are disabled while explicit credentials are configured.");
  }
  const auth = await resolveAuth(context, config);
  await ensurePrivateDirectory(auth.configDir);
  const scratchDir = join(context.dataDir, "scratch", "tmp");
  await ensurePrivateDirectory(scratchDir);
  const env = minimalEnvironment(auth.configDir, scratchDir, auth.environment);
  const executable = config.claudePath || "claude";
  await new Promise<void>((resolve, reject) => {
    const child = spawn(executable, ["auth", command], {
      cwd: context.dataDir,
      env,
      stdio: command === "login" ? "inherit" : ["ignore", "ignore", "inherit"],
    });
    let interrupted = false;
    let killTimer: ReturnType<typeof setTimeout> | undefined;
    const interrupt = () => {
      if (interrupted) return;
      interrupted = true;
      child.kill("SIGINT");
      killTimer = setTimeout(() => child.kill("SIGKILL"), AUTH_STATUS_KILL_GRACE_MS);
    };
    const cleanup = () => {
      process.removeListener("SIGINT", interrupt);
      if (killTimer) clearTimeout(killTimer);
    };
    if (command === "login") process.on("SIGINT", interrupt);
    child.once("error", () => {
      cleanup();
      reject(new ClaudeCodeError("provider_unavailable", "Could not start the Claude authentication command."));
    });
    child.once("close", (code, signal) => {
      cleanup();
      if (command === "login" && (interrupted || signal === "SIGINT")) {
        reject(new ClaudeCodeError("cancelled", "Claude Code login was cancelled."));
      } else if (code === 0) resolve();
      else reject(new ClaudeCodeError("provider_error", `Claude authentication command exited with code ${String(code)}.`));
    });
  });
}
