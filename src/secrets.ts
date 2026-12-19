import type { PluginContext } from "@windline/sdk";

export type SecretLink = { provider: string; id: string };

export function isLink(value: unknown): value is SecretLink {
  const ref = value as SecretLink | undefined;
  return typeof ref?.provider === "string" && !!ref.provider && typeof ref.id === "string" && !!ref.id;
}

// Pin managed credentials to their original provider, even if discovery changes.
export function destination(ctx: PluginContext, previous?: SecretLink, required = false) {
  const names = ctx.scopes?.providers("secret@1") ?? [];
  if (previous && names.includes(previous.provider)) return previous.provider;
  if (!previous) {
    if (names.includes("windline-localsecret")) return "windline-localsecret";
    if (names.length === 1) return names[0];
    if (!names.length && !required) return undefined;
  }
  throw new Error("No unambiguous secret provider is available.");
}

export async function readSecretValue(ctx: PluginContext, ref: SecretLink): Promise<string> {
  try {
    const result = await ctx.scopes.call("secret@1", destination(ctx, ref)!, "get", { id: ref.id }) as { value: unknown };
    if (typeof result.value === "string" && result.value) return result.value;
  } catch { /* Provider errors may contain sensitive details. */ }
  throw new Error("Could not read the saved credential.");
}

export async function removeSecret(ctx: PluginContext, ref: SecretLink) {
  try {
    await ctx.scopes.call("secret@1", destination(ctx, ref)!, "delete", { id: ref.id });
  } catch { throw new Error("Could not remove the saved credential."); }
}

// Stage and verify a fresh value before atomically replacing the local record.
export async function stageSecret(ctx: PluginContext, provider: string, label: string, value: string) {
  let ref: SecretLink | undefined;
  try {
    const name = label + "-" + crypto.randomUUID();
    const result = await ctx.scopes.call("secret@1", provider, "put", { name, value, ifNotExists: true }) as { id: string };
    if (!result?.id || typeof result.id !== "string") throw new Error();
    ref = { provider, id: result.id };
    if (await readSecretValue(ctx, ref) !== value) throw new Error();
    return ref;
  } catch {
    if (ref) await removeSecret(ctx, ref).catch(() => {});
    throw new Error("Could not verify the new credential. Check secret provider access.");
  }
}
