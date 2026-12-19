import type { PluginContext } from "@windline/sdk";

export function vault() {
  const values = new Map<string, string>();
  const providers = ["vault"];
  let broken = false;
  const scopes = {
    providers: () => providers,
    async call(scope: string, provider: string, method: string, input: { id: string; name: string; value: string; ifNotExists: boolean }) {
      if (scope !== "secret@1" || provider !== "vault" || !providers.includes(provider)) throw new Error("Wrong provider");
      if (method === "put" && input.ifNotExists) {
        const id = crypto.randomUUID();
        values.set(id, input.value);
        return { id };
      }
      if (method === "get" && values.has(input.id)) return { value: broken ? "truncated" : values.get(input.id) };
      if (method === "delete") return { deleted: values.delete(input.id) };
      throw new Error("Unexpected credential operation.");
    },
  } as unknown as PluginContext["scopes"];
  return { values, providers, scopes, failVerification() { broken = true; } };
}
