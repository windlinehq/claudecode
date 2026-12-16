import { afterEach, describe, expect, it } from "bun:test";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import type { InferenceStreamEvent, InferenceToolBridge, InferenceToolSpec, ToolResult } from "@windline/sdk";
import { makeToolServer } from "../src/tools.js";

const active: Array<{ client: Client; server: NonNullable<ReturnType<typeof makeToolServer>> }> = [];

afterEach(async () => {
  for (const connection of active.splice(0)) {
    await connection.client.close();
    await connection.server.instance.close();
  }
});

async function connectTools(
  specs: InferenceToolSpec[],
  call: InferenceToolBridge["call"],
  signal = new AbortController().signal,
  events: InferenceStreamEvent[] = [],
) {
  const bridge: InferenceToolBridge = { list: () => specs, call };
  const server = makeToolServer(bridge, (event) => events.push(event), signal, specs);
  if (!server) throw new Error("Expected an MCP server for the provided tool specs.");
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const client = new Client({ name: "windline-tools-test", version: "1.0.0" });
  await server.instance.connect(serverTransport);
  await client.connect(clientTransport);
  active.push({ client, server });
  return { client, events };
}

const result: ToolResult = { content: [{ type: "text", text: "ok" }] };

describe("Windline MCP tool bridge", () => {
  it("lists each raw schema, description, and combinator without converting it to Zod", async () => {
    const inputSchema = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      type: "object",
      description: "Top-level schema description.",
      properties: {
        code: { $ref: "#/$defs/code", description: "A code to validate." },
      },
      required: ["code"],
      $defs: { code: { type: "string", pattern: "^[A-Z]{2}$" } },
      allOf: [
        { properties: { code: { minLength: 2 } } },
        { properties: { code: { maxLength: 2 } } },
        { properties: { code: { pattern: "^[A-Z]" } } },
        { required: ["code"] },
      ],
      additionalProperties: false,
    };
    const spec: InferenceToolSpec = {
      name: "inspect",
      description: "A tool description that must be retained.",
      inputSchema,
    };
    const { client } = await connectTools([spec], async () => result);

    const listed = await client.listTools();
    expect(listed.tools).toHaveLength(1);
    expect(listed.tools[0]).toMatchObject({
      name: "inspect",
      description: "A tool description that must be retained.",
      inputSchema,
      _meta: { "anthropic/alwaysLoad": true },
    });
  });

  it("passes unknown arguments through when additionalProperties is true", async () => {
    let calledInput: unknown;
    const { client } = await connectTools([{
      name: "passthrough",
      description: "Keep extra fields.",
      inputSchema: {
        type: "object",
        properties: { value: { type: "string" } },
        required: ["value"],
        additionalProperties: true,
      },
    }], async (_callId, _name, input) => { calledInput = input; return result; });
    const input = { value: "known", extra: { retained: true } };

    const response = await client.callTool({ name: "passthrough", arguments: input });
    expect(response.isError).toBeUndefined();
    expect(calledInput).toEqual(input);
  });

  it("applies additionalProperties false before calling the tool", async () => {
    let calls = 0;
    const { client } = await connectTools([{
      name: "closed",
      description: "Reject extra fields.",
      inputSchema: {
        type: "object",
        properties: { value: { type: "string" } },
        required: ["value"],
        additionalProperties: false,
      },
    }], async () => { calls++; return result; });

    const response = await client.callTool({ name: "closed", arguments: { value: "ok", extra: 7 } });
    expect(response.isError).toBe(true);
    expect(response.content).toContainEqual({ type: "text", text: "Tool arguments do not match the declared schema." });
    expect(calls).toBe(0);
  });

  it("validates extra fields against an additionalProperties schema and retains valid values", async () => {
    let calledInput: unknown;
    const { client } = await connectTools([{
      name: "typed-extra",
      description: "Validate extra fields.",
      inputSchema: {
        type: "object",
        properties: { value: { type: "string" } },
        required: ["value"],
        additionalProperties: { type: "integer", minimum: 0 },
      },
    }], async (_callId, _name, input) => { calledInput = input; return result; });
    const input = { value: "ok", count: 3 };

    expect((await client.callTool({ name: "typed-extra", arguments: input })).isError).toBeUndefined();
    expect(calledInput).toEqual(input);
    expect((await client.callTool({ name: "typed-extra", arguments: { ...input, invalid: "no" } })).isError).toBe(true);
    expect(calledInput).toEqual(input);
  });

  it("validates local refs and all four allOf branches", async () => {
    let calls = 0;
    const { client } = await connectTools([{
      name: "combined",
      description: "Use references and allOf.",
      inputSchema: {
        type: "object",
        properties: { code: { $ref: "#/$defs/code" } },
        required: ["code"],
        additionalProperties: false,
        $defs: { code: { type: "string" } },
        allOf: [
          { properties: { code: { minLength: 2 } } },
          { properties: { code: { maxLength: 4 } } },
          { properties: { code: { pattern: "^[A-Z]" } } },
          { properties: { code: { pattern: "[0-9]$" } } },
        ],
      },
    }], async () => { calls++; return result; });

    expect((await client.callTool({ name: "combined", arguments: { code: "A2" } })).isError).toBeUndefined();
    expect((await client.callTool({ name: "combined", arguments: { code: "a2" } })).isError).toBe(true);
    expect((await client.callTool({ name: "combined", arguments: { code: "ABCDE2" } })).isError).toBe(true);
    expect(calls).toBe(1);
  });

  it("returns one cancelled result and ignores a late bridge settlement", async () => {
    const controller = new AbortController();
    let markStarted!: () => void;
    let settleLate!: (value: ToolResult) => void;
    const started = new Promise<void>((resolve) => { markStarted = resolve; });
    const events: InferenceStreamEvent[] = [];
    const { client } = await connectTools([{
      name: "wait",
      description: "Wait for a deferred result.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
    }], async () => {
      markStarted();
      return await new Promise<ToolResult>((resolve) => { settleLate = resolve; });
    }, controller.signal, events);

    const pending = client.callTool({ name: "wait", arguments: {} });
    await started;
    controller.abort();
    const response = await pending;
    settleLate(result);
    await Promise.resolve();

    expect(response.isError).toBe(true);
    expect(response.content).toContainEqual({ type: "text", text: "The inference turn was cancelled." });
    expect(events.filter((event) => event.type === "tool_call_start")).toHaveLength(1);
    const ended = events.filter((event) => event.type === "tool_call_end");
    expect(ended).toHaveLength(1);
    expect(ended[0]).toMatchObject({ result: { cancelled: true, errorCode: "TOOL_RUN_CANCELLED" } });
  });
});
