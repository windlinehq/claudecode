# @windline/claudecode

`windline-claudecode` provides Windline's `inference@1` scope through the Claude Agent SDK. It keeps Claude Code session files in the plugin's data directory and disables Claude Code's built-in tools by default.

## Local setup

This checkout expects the sibling `../core` and `../agent` repositories. Build the SDK and install the plugin dependencies:

```sh
(cd ../core && bun install && bun run build:sdk)
(cd ../agent && bun install)
bun install
```

Copy the provider and Agent plugins into a local Windline home. The dependency links let the copied plugins use the packages installed in these checkouts:

```sh
export WINDLINE_HOME="$(mktemp -d)"
mkdir -p "$WINDLINE_HOME/plugins/windline-agent" "$WINDLINE_HOME/plugins/windline-claudecode"
cp -R ../agent/windline.json ../agent/src "$WINDLINE_HOME/plugins/windline-agent/"
cp -R windline.json src "$WINDLINE_HOME/plugins/windline-claudecode/"
ln -s "$(cd ../agent && pwd)/node_modules" "$WINDLINE_HOME/plugins/windline-agent/node_modules"
ln -s "$(pwd)/node_modules" "$WINDLINE_HOME/plugins/windline-claudecode/node_modules"
```

Configure an API key environment variable or a subscription token environment variable in `$WINDLINE_HOME/config.toml`. Claude Code runs with an isolated config directory owned by the plugin.

```toml
[windline-claudecode]
claudePath = "claude" # Optional override; the SDK includes a bundled CLI binary.
apiKeyEnv = "ANTHROPIC_API_KEY"
# For OAuth token auth, use this instead of apiKeyEnv:
# oauthTokenEnv = "CLAUDE_CODE_OAUTH_TOKEN"
```

For a compatible Anthropic gateway, set `baseUrl` in the same table. The API key and OAuth token values belong in the named environment variables, not in `config.toml`. When using OAuth, the interactive `login` command also stores credentials under the isolated Claude config directory rather than the host Claude Code home.

The `login` and `logout` commands start `claude auth` through `claudePath` (or `claude` on `PATH`) and need an installed Claude Code CLI. Inference can use the SDK's bundled binary when `claudePath` is omitted.

Check Core's plugin loading and the available models:

```sh
bun ../core/bin/windline.ts config validate
bun ../core/bin/windline.ts plugin list
bun ../core/bin/windline.ts plugin claudecode models
```

## Authentication commands

```sh
bun ../core/bin/windline.ts plugin claudecode login
bun ../core/bin/windline.ts plugin claudecode status
bun ../core/bin/windline.ts plugin claudecode logout
bun ../core/bin/windline.ts plugin claudecode models --json
```

`login` and `logout` operate on the provider's isolated Claude config directory. `status --json` and `models --json` print JSON. API key and OAuth token environment variables are read by the provider when it starts a Claude Code process.

## Run through the Agent CLI

Core checks permissions at call time. The Agent CLI uses the Core `root` user for commands and the `plugin:windline-agent` principal for delegated Agent and inference calls. Attach the Agent principal to a service user and grant the Agent and provider permissions to that user and `root`:

```ts
import { startCore } from "@windline/core";

const core = await startCore({ home: process.env.WINDLINE_HOME });
try {
  const serviceId = "windline-agent-service";
  const service = core.permissions.getUser(serviceId) ?? core.permissions.createUser(serviceId);
  core.permissions.attachPrincipal("plugin:windline-agent", service.id);
  const grants = [
    "agent.projects.read",
    "agent.projects.write",
    "agent.sessions.create",
    "agent.sessions.*",
    "inference.models.read",
    "inference.run",
    "inference.providers.windline-claudecode.run",
  ];
  for (const permission of grants) {
    core.permissions.grantUserPermission(service.id, permission);
    core.permissions.grantUserPermission("root", permission);
  }
} finally {
  await core.stop();
}
```

Select the provider and model when creating a project or session:

```sh
bun ../core/bin/windline.ts plugin agent project create \
  --name demo --workspace "$PWD" \
  --provider windline-claudecode --model claude-haiku-5-5 --json
bun ../core/bin/windline.ts plugin agent session create --project PROJECT_ID --title "Claude conversation" --json
bun ../core/bin/windline.ts plugin agent session send SESSION_ID "Summarize this workspace"
bun ../core/bin/windline.ts plugin agent session resume SESSION_ID
```

`session resume` reads one follow-up message per line and exits on EOF. Press Ctrl-D in an interactive terminal when finished. The default provider configuration disables Claude Code's native tools. Windline tool calls use the `tools@1` bridge.

## Tests

Build the Core SDK before running the tests:

```sh
(cd ../core && bun run build:sdk)
bun test
bun run typecheck
```

The integration tests use the installed Claude Code command and the real Agent SDK with a local mock Anthropic API. They verify model listing, the Windline MCP tool bridge, native tool disabling, handoff history import, native session resume, and Agent CLI send/resume across separate Core processes. The tests that need the installed command skip when it is unavailable. They make no paid API calls and do not use an account credential.

## Optional live Haiku smoke test

The live test is skipped unless explicitly enabled. It creates a temporary Windline home, sets `oauthTokenEnv` to `CLAUDE_CODE_OAUTH_TOKEN`, creates an Agent session for `claude-haiku-5-5`, sends two turns through Core's Agent CLI in separate processes, checks random-token recall and the same Claude session UUID, and verifies that the transcript has no tool calls. Set the token in your shell, then run:

```sh
WINDLINE_CLAUDE_LIVE=1 bun test test/live.test.ts
```

The test removes its temporary Windline home when it finishes. Do not run it unless you intend to make a live Haiku request with the OAuth token available to the test process.
