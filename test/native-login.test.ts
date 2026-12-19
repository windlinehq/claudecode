import { expect, test } from "bun:test";
import { mkdtempDisposable, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PluginContext } from "@windline/sdk";
import { NativeLogin } from "../src/native-login.js";
import { vault } from "./vault.js";

test("isolated login, concurrent use, refresh, provider outage and logout", async () => {
  await using tmp = await mkdtempDisposable(join(tmpdir(), "login-"));
  const store = vault();
  const context = { dataDir: tmp.path, scopes: store.scopes } as PluginContext;
  const file = join(tmp.path, "home", "credentials");
  const login = new NativeLogin(context, ["home", "credentials"], false);
  await login.cli(["login"], async () => {
    await writeFile(file, "fixture-token");
    return 0;
  });
  expect(await Bun.file(file).exists()).toBeFalse();
  expect([...store.values.values()]).toEqual(["fixture-token"]);
  const next = new NativeLogin(context, ["home", "credentials"], false);
  await next.use(async () => {
    expect(await readFile(file, "utf8")).toBe("fixture-token");
    await next.use(async () => expect(await readFile(file, "utf8")).toBe("fixture-token"));
    await writeFile(file, "refreshed-token");
  });
  expect(await Bun.file(file).exists()).toBeFalse();
  expect([...store.values.values()]).toEqual(["refreshed-token"]);
  store.providers.pop();
  await expect(next.use(async () => 0)).rejects.toThrow();
  expect(await Bun.file(file).exists()).toBeFalse();
  store.providers.push("vault");
  await next.cli(["logout"], async () => 0);
  expect(store.values.size).toBe(0);
  expect(await Bun.file(file).exists()).toBeFalse();
});

test("local fallback and explicit migration verify the copy before removing the file", async () => {
  await using tmp = await mkdtempDisposable(join(tmpdir(), "login-"));
  const store = vault();
  const context = { dataDir: tmp.path, scopes: store.scopes } as PluginContext;
  const file = join(tmp.path, "home", "credentials");
  const login = new NativeLogin(context, ["home", "credentials"], false);
  store.providers.pop();
  await login.cli(["login"], async () => { await writeFile(file, "fixture-token"); return 0; });
  expect(await readFile(file, "utf8")).toBe("fixture-token");
  store.providers.push("vault");
  store.failVerification();
  await expect(login.cli(["migrate-secrets"], async () => 1)).rejects.toThrow();
  expect(await readFile(file, "utf8")).toBe("fixture-token");
  expect(store.values.size).toBe(0);
  const other = vault();
  Object.assign(context, { scopes: other.scopes });
  await login.cli(["migrate-secrets"], async () => 1);
  expect(await Bun.file(file).exists()).toBeFalse();
  expect([...other.values.values()]).toEqual(["fixture-token"]);
});
