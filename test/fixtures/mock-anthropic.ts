import { createServer, type IncomingMessage, type Server } from "node:http";

export interface CapturedAnthropicRequest {
  method?: string;
  path?: string;
  headers: Record<string, string | string[] | undefined>;
  body: Record<string, unknown>;
}

export interface MockAnthropicApi {
  baseUrl: string;
  requests: CapturedAnthropicRequest[];
  close(): Promise<void>;
}

function readJson(request: IncomingMessage): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer | string) => chunks.push(Buffer.from(chunk)));
    request.on("error", reject);
    request.on("end", () => {
      try {
        const parsed: unknown = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          reject(new Error("Mock Anthropic API expected a JSON object."));
          return;
        }
        resolve(parsed as Record<string, unknown>);
      } catch (error) {
        reject(error);
      }
    });
  });
}

function messageText(messages: unknown): string {
  if (!Array.isArray(messages)) return "";
  return messages.flatMap((message) => {
    if (!message || typeof message !== "object") return [];
    const content = (message as Record<string, unknown>).content;
    if (typeof content === "string") return [content];
    if (!Array.isArray(content)) return [];
    return content.flatMap((block) => {
      if (!block || typeof block !== "object") return [];
      const item = block as Record<string, unknown>;
      if (item.type === "text" && typeof item.text === "string") return [item.text];
      return [];
    });
  }).join("\n");
}

function hasToolResult(messages: unknown): boolean {
  if (!Array.isArray(messages)) return false;
  return messages.some((message) => {
    if (!message || typeof message !== "object") return false;
    const content = (message as Record<string, unknown>).content;
    return Array.isArray(content) && content.some((block) =>
      block && typeof block === "object" && (block as Record<string, unknown>).type === "tool_result");
  });
}

function requestedReadPath(messages: unknown): string | undefined {
  const match = messageText(messages).match(/NATIVE_READ_PATH:([^\n]+)/);
  return match?.[1]?.trim();
}

function hasErrorToolResult(messages: unknown): boolean {
  if (!Array.isArray(messages)) return false;
  return messages.some((message) => {
    if (!message || typeof message !== "object") return false;
    const content = (message as Record<string, unknown>).content;
    return Array.isArray(content) && content.some((block) =>
      block && typeof block === "object" &&
      (block as Record<string, unknown>).type === "tool_result" &&
      (block as Record<string, unknown>).is_error === true);
  });
}

function replyText(messages: unknown): string {
  if (hasErrorToolResult(messages)) return "mock safely handled tool failure";
  return hasToolResult(messages) ? "mock tool completed" : "mock reply";
}

function sseEvent(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

function responseFrames(request: Record<string, unknown>, id: string): string[] {
  const messages = request.messages;
  const nativeReadPath = requestedReadPath(messages);
  const shouldCallNativeRead = Boolean(nativeReadPath) && !hasToolResult(messages);
  const shouldCallTool = !nativeReadPath && messageText(messages).toLowerCase().includes("call the windline tool") && !hasToolResult(messages);
  const block = shouldCallNativeRead
    ? { type: "tool_use", id: `toolu_${id}`, name: "Read", input: { file_path: nativeReadPath } }
    : shouldCallTool
    ? { type: "tool_use", id: `toolu_${id}`, name: "mcp__windline__echo", input: { value: "from mock API" } }
    : { type: "text", text: replyText(messages) };
  const isTool = block.type === "tool_use";
  const frames = [
    sseEvent("message_start", {
      type: "message_start",
      message: {
        id,
        type: "message",
        role: "assistant",
        model: typeof request.model === "string" ? request.model : "claude-haiku-5-5",
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 12, output_tokens: 1 },
      },
    }),
    sseEvent("content_block_start", {
      type: "content_block_start",
      index: 0,
      content_block: isTool
        ? { type: "tool_use", id: block.id, name: block.name, input: {} }
        : { type: "text", text: "" },
    }),
  ];
  if (isTool) {
    frames.push(sseEvent("content_block_delta", {
      type: "content_block_delta",
      index: 0,
      delta: { type: "input_json_delta", partial_json: JSON.stringify(block.input) },
    }));
  } else {
    frames.push(sseEvent("content_block_delta", {
      type: "content_block_delta",
      index: 0,
      delta: { type: "text_delta", text: block.text },
    }));
  }
  frames.push(
    sseEvent("content_block_stop", { type: "content_block_stop", index: 0 }),
    sseEvent("message_delta", {
      type: "message_delta",
      delta: { stop_reason: isTool ? "tool_use" : "end_turn", stop_sequence: null },
      usage: { output_tokens: 3 },
    }),
    sseEvent("message_stop", { type: "message_stop" }),
  );
  return frames;
}

export async function createMockAnthropicApi(): Promise<MockAnthropicApi> {
  const requests: CapturedAnthropicRequest[] = [];
  let sequence = 0;
  const server: Server = createServer(async (incoming, response) => {
    if (incoming.method !== "POST" || incoming.url?.split("?")[0] !== "/v1/messages") {
      response.writeHead(404, { "content-type": "application/json" });
      response.end(JSON.stringify({ error: { type: "not_found", message: "Unknown mock endpoint" } }));
      return;
    }

    let body: Record<string, unknown>;
    try {
      body = await readJson(incoming);
    } catch {
      response.writeHead(400, { "content-type": "application/json" });
      response.end(JSON.stringify({ error: { type: "invalid_request_error", message: "Invalid JSON" } }));
      return;
    }
    requests.push({
      method: incoming.method,
      path: incoming.url,
      headers: incoming.headers,
      body,
    });
    const id = `msg_${++sequence}`;
    const frames = responseFrames(body, id);
    if (body.stream === false) {
      const nativeReadPath = requestedReadPath(body.messages);
      const nativeRead = Boolean(nativeReadPath) && !hasToolResult(body.messages);
      const tool = !nativeReadPath && messageText(body.messages).toLowerCase().includes("call the windline tool") && !hasToolResult(body.messages);
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({
        id,
        type: "message",
        role: "assistant",
        model: body.model,
        content: nativeRead
          ? [{ type: "tool_use", id: `toolu_${id}`, name: "Read", input: { file_path: nativeReadPath } }]
          : tool
          ? [{ type: "tool_use", id: `toolu_${id}`, name: "mcp__windline__echo", input: { value: "from mock API" } }]
          : [{ type: "text", text: replyText(body.messages) }],
        stop_reason: nativeRead || tool ? "tool_use" : "end_turn",
        stop_sequence: null,
        usage: { input_tokens: 12, output_tokens: 3 },
      }));
      return;
    }
    response.writeHead(200, {
      "content-type": "text/event-stream",
      "cache-control": "no-cache",
      connection: "keep-alive",
    });
    response.end(frames.join(""));
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", reject);
      resolve();
    });
  });
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Mock Anthropic API failed to bind a TCP port.");

  return {
    baseUrl: `http://127.0.0.1:${address.port}`,
    requests,
    async close() {
      await new Promise<void>((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
    },
  };
}
