import { Database } from "bun:sqlite";
import { chmodSync, closeSync, constants, fstatSync, lstatSync, mkdirSync, openSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { PluginContext } from "@windline/sdk";
import { destination, readSecretValue, removeSecret, stageSecret, type SecretLink } from "./secrets.js";

// Native CLIs own and refresh a file in the isolated profile. Share one
// materialization across concurrent calls. A separate process must wait until
// the profile is idle to migrate it, sign in, or sign out.
export class NativeLogin {
  private active?: Promise<Session>;
  private users = 0;
  private closing?: Promise<void>;

  constructor(private ctx: PluginContext, private parts: string[], private explicit: boolean) {}

  async use<T>(work: () => Promise<T>, command = "inference"): Promise<T> {
    if (this.explicit && command !== "migrate-secrets") return work();
    while (this.closing) await this.closing;
    const exclusive = ["login", "logout", "migrate-secrets"].includes(command);
    if (this.users && (exclusive || this.exclusive)) throw new Error("The login profile is busy.");
    this.exclusive = exclusive;
    this.users++;
    const active = this.active ??= this.open(command);
    let session: Session | undefined;
    let success = false;
    try {
      session = await active;
      const result = await work();
      success = result === 0;
      return result;
    } finally {
      if (--this.users === 0) {
        this.active = undefined;
        if (session) {
          this.closing = session.finish(command === "logout" && success);
          try { await this.closing; } finally { this.closing = undefined; }
        }
      }
    }
  }

  private exclusive = false;

  async cli(args: readonly string[], work: () => Promise<number>) {
    const command = args[0];
    if (command === "migrate-secrets") {
      if (args.length !== 1) return 2;
      await this.use(async () => 0, command);
      console.log("Isolated login migration complete.");
      return 0;
    }
    if (!["login", "logout", "status", "models"].includes(command) || args.includes("--help")) return work();
    return this.use(work, command);
  }

  private async open(command: string): Promise<Session> {
    const ctx = this.ctx;
    const marker = join(ctx.dataDir, "login.sqlite");
    const migrate = command === "migrate-secrets";
    if (!migrate && command !== "login" && !Bun.file(marker).size) return idle;
    let folder = ctx.dataDir;
    for (const part of this.parts.slice(0, -1)) {
      folder = join(folder, part);
      mkdirSync(folder, { recursive: true, mode: 0o700 });
      if (!lstatSync(folder).isDirectory()) throw new Error("Invalid isolated login directory.");
      chmodSync(folder, 0o700);
    }
    const path = join(folder, this.parts.at(-1)!);
    const fd = openSync(marker, constants.O_RDWR | constants.O_CREAT | constants.O_NOFOLLOW, 0o600);
    closeSync(fd);
    const db = new Database(marker);
    const close = () => {
      if (db.inTransaction) db.exec("ROLLBACK");
      db.close();
    };
    try {
      db.exec("CREATE TABLE IF NOT EXISTS login (provider TEXT NOT NULL, id TEXT NOT NULL); BEGIN IMMEDIATE");
      const old = db.query<SecretLink, []>("SELECT provider, id FROM login").get() ?? undefined;
      const target = destination(ctx, old, migrate);
      if (!target || (!old && !migrate && command !== "login")) {
        close();
        return idle;
      }
      const local = read(path);
      const original = old && await readSecretValue(ctx, old);
      if (original && local !== undefined && original !== local && !migrate) {
        throw new Error("The isolated login changed outside Windline. Review it before running migrate-secrets.");
      }
      if (original && local === undefined && !migrate) {
        writeFileSync(path, original, { flag: "wx", mode: 0o600 });
      }
      return {
        async finish(logout) {
          try {
            const current = read(path);
            if (logout) {
              if (old) await removeSecret(ctx, old);
              db.exec("DELETE FROM login; COMMIT");
              if (current !== undefined) unlinkSync(path);
              return;
            }
            if (current === undefined) return;
            chmodSync(path, 0o600);
            if (!current) throw new Error("The isolated login is empty.");
            if (current !== original) {
              const next = await stageSecret(ctx, target, "native-login", current);
              try {
                db.exec("DELETE FROM login");
                db.run("INSERT INTO login VALUES (?, ?)", [next.provider, next.id]);
                db.exec("COMMIT");
              } catch (error) {
                await removeSecret(ctx, next).catch(() => {});
                throw error;
              }
              if (old) await removeSecret(ctx, old).catch(() => ctx.log("Previous login needs manual cleanup."));
            }
            if (read(path) !== current) throw new Error("The isolated login changed while saving.");
            unlinkSync(path);
          } catch (error) {
            ctx.log?.("Could not finish saving the isolated login. Check the private credential file and retry migrate-secrets.");
            throw error;
          } finally {
            close();
          }
        },
      };
    } catch (error) {
      close();
      throw error;
    }
  }
}

type Session = { finish(logout: boolean): Promise<void> };
const idle: Session = { async finish() {} };

function read(path: string) {
  let fd: number;
  try { fd = openSync(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw new Error("Could not open the isolated login.");
  }
  try {
    const stat = fstatSync(fd);
    if (!stat.isFile() || stat.size > 65536 || stat.nlink !== 1) throw new Error("Invalid isolated login file.");
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(readFileSync(fd));
  } finally { closeSync(fd); }
}
