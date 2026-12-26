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

Configure one authentication source in `$WINDLINE_HOME/config.toml`. Claude Code runs with an isolated config directory owned by the plugin.

```toml
[windline-claudecode]
claudePath = "/path/to/claude" # Optional executable override; otherwise claude must be on PATH.
apiKeyEnv = "ANTHROPIC_API_KEY"
# For Anthropic auth-token auth, use this instead of apiKeyEnv:
# authTokenEnv = "ANTHROPIC_AUTH_TOKEN"
# For Claude Code OAuth, use this instead of apiKeyEnv:
# oauthTokenEnv = "CLAUDE_CODE_OAUTH_TOKEN"
# For a compatible Anthropic gateway, add its base URL here:
# baseUrl = "https://gateway.example" # Do not add /v1; Claude Code appends /v1/messages.
# systemPromptMode = "custom" # Default. Use "claude_code" to retain Claude Code's built-in prompt.
```

`apiKeyEnv`, `authTokenEnv`, and `oauthTokenEnv` name environment variables. Put their values in the process environment, not in `config.toml`. Set exactly one authentication field from `oauthTokenEnv`, `authTokenEnv`, `apiKeyEnv`, `apiKeySecret`, or `apiKey`; the provider rejects configurations that set more than one. Prefer `apiKeySecret`, which names a Windline secret. `apiKey` stores the key in `config.toml`; the configuration client never returns it. `baseUrl` is passed to Claude Code as `ANTHROPIC_BASE_URL`. Use the gateway's base URL without its Anthropic `/v1` API path so requests go to `/v1/messages` once.

The optional `systemPromptMode` setting accepts `custom` or `claude_code` and defaults to `custom`. In `custom` mode, Windline's system prompt replaces Claude Code's built-in prompt. To use the built-in prompt with a gateway, configure `authTokenEnv`, `baseUrl`, and `systemPromptMode = "claude_code"`. Claude Code's prompt remains active and Windline's instructions are appended; the built-in prompt can include workspace context.

```toml
[windline-claudecode]
authTokenEnv = "ANTHROPIC_AUTH_TOKEN"
baseUrl = "https://gateway.example"
systemPromptMode = "claude_code"
```

Run `windline plugin claudecode copy-config [--force] [source-path]` to copy `~/.claude.json` into the isolated profile once. If set, `CLAUDE_CONFIG_DIR` supplies the default source directory. Use `--force` to replace an existing isolated file. By default the command leaves it untouched. The copy can include project trust and account metadata. It does not copy separate credentials or keychain entries, so you may still need to log in.

Claude Code CLI version 2.1.327 or newer is required for inference and for `login` or `logout`. The provider runs `claudePath` when set, or `claude` from `PATH` otherwise; it does not fall back to a bundled CLI. Login state is stored under `$WINDLINE_HOME/data/windline-claudecode/sessions/claude-home`, separate from the host Claude Code home. The live smoke below uses environment-token auth and never runs either command.

Each inference call sends its new input and optional `systemPrompt` to the SDK. In the default `custom` mode, the provider uses Windline's prompt. It keeps host settings, `CLAUDE.md` instructions, plugins and host MCP configuration isolated. Skill discovery is separately configurable. In `claude_code` mode, it keeps Claude Code's built-in prompt and appends Windline's instructions. For Windline sessions, prior conversation history is rebuilt from the canonical handoff and selected to fit the prompt budget. The default `handoffTokenCap` is 16,000 tokens; older entries may be omitted when the history does not fit.

Claude Code's native automatic and idle compaction are disabled, and this provider does not expose Claude Code's native `/compact` operation. Windline's agent can summarize canonical conversation history for later handoffs, but this does not shrink Claude Code's active native transcript. Long native sessions can still reach the model's context limit.

## Configuration and runtime options

`config.toml` is the configuration store. Core owns writes and live reloads. Config clients can edit only fields marked editable in the plugin schema, and those changes apply to new inference runs after they are committed. Each run keeps the values it started with. The provider does not write a separate `settings.json` file.

The editable fields are **System prompt**, **Disable Claude Code tools**, **Disabled Claude Code tools**, **Handoff history token cap**, and **Session cache lifetime**. The token cap defaults to 16,000 and accepts 1,024 to 64,000. Cache lifetime defaults to 30 days and accepts 1 to 365. Clearing a field restores the provider's fallback. Defaults in the schema are UI hints; Core does not insert them into `config.toml`.

Config clients need `config.plugins.windline-claudecode.read` and `config.plugins.windline-claudecode.write`. The editable tool list is populated from the active `nativeTools` allowlist and `disabledTools` exclusions. It can further disable tools, but cannot add tools outside that operator policy.

The operator-only `enabled` field pauses new inference calls when set to `false`; model discovery and existing runs continue. It can be changed through `config.toml` or Core's config CLI and applies on live reload. Authentication, executable path, native tool allowlists, background execution and skill sharing are also controlled by operator config. Those fields are not exposed for client editing. In particular, `allowBackgroundTasks = false` and `showDiscoveredSkills = false` remain restrictions that clients cannot relax.

## Native tools and skills

Set **Disable Claude Code tools** to hide built-ins, including Claude's own `ToolSearch`, while keeping Windline tools available. Turning it off or clearing it restores the tools not listed in `disabledNativeTools`. When config removes a tool from the allowlist, the client cannot add it back.

Merge the relevant options into the existing sections in `$WINDLINE_HOME/config.toml`.

```toml
[windline-agent]
allowUnmediatedNativeTools = true

[windline-claudecode]
enabled = true
systemPromptMode = "custom"
handoffTokenCap = 16000
sessionCacheTtlDays = 30
disableClaudeCodeTools = false
disabledNativeTools = []
disabledTools = [] # Optional operator exclusions from nativeTools.
allowBackgroundTasks = true
showDiscoveredSkills = false
```

- `nativeTools` sets the operator allowlist; omitting it uses the SDK catalog, while an empty list excludes all built-ins. `disabledTools` then excludes exact SDK names such as `Bash` or `ToolSearch`. Use these fields for restrictions that client config permissions must not override.
- `disabledNativeTools` is a client-editable list that adds further exclusions. It cannot include tools outside the active operator allowlist.
- `enabled = false` pauses new inference calls. Set it to `true` to resume them. This operator-only field is live-reloaded.
- Tool search is enabled on authorized runs when `ToolSearch` is eligible. Claude may omit it if there are no tools to discover.
- `allowBackgroundTasks` defaults to `true` on authorized native runs. Set it to `false` to remove Claude's background execution option. Client config cannot relax this restriction. The SDK query still ends when the turn finishes.
- `showDiscoveredSkills` defaults to `false`. Set it to `true` with `Skill` enabled to show Claude's built-in skills and discover skills under the workspace's `.claude/skills`, the service user's `$CLAUDE_CONFIG_DIR/skills` or `~/.claude/skills`, and Windline's isolated Claude profile. The skill directories appear under `project-skills`, `user-skills` and `windline-skills` respectively. Claude sees their names and descriptions and can request their instructions. Enable this only for skills you intend to share with the model. Client config cannot enable skill sharing. Windline does not load the surrounding project or user settings, hooks or MCP configuration.

The caller must set `allowNativeTools`, hold `inference.native_tools.use`, and supply `requestApproval` for native tools to be exposed in a run. Every eligible native tool call is forced through the callback, including tools the SDK would normally auto-approve, and is denied unless the callback explicitly returns `true`. Without that callback, native tools are omitted and denied. The approval metadata includes `nativeTool`, the exact raw Claude SDK tool name, for Agent's manual, auto, bypass, and restricted policies. The prompt includes the SDK operation title and operation parameters such as the command, file path, or URL. Common inline credential values are redacted, long commands retain their suffix, and raw tool input is not sent in metadata. Approval is per call and does not add persistent permissions. The adapter has no separate `requestUserInput` bridge for ordinary questions, and an approval never supplies or guesses an answer. Windline tools supplied through `tools@1` use the MCP bridge and receive one Agent approval prompt at dispatch.

Check Core's plugin loading and the available models:

```sh
bun ../core/bin/windline.ts config validate
bun ../core/bin/windline.ts plugin list
bun ../core/bin/windline.ts plugin claudecode models
```

## Authentication commands

Run `windline plugin claudecode setup` in a terminal. Choose the existing executable, `claude` on `PATH`, or a trusted absolute path. Setup checks for Claude Code 2.1.327 or newer and can start the Claude subscription sign-in flow. An existing Windline login is reused. If you already use Claude Code outside Windline, sign in again with the same account in Windline's isolated profile.

For API access, choose a variable name such as `ANTHROPIC_API_KEY` in the Windline runtime's environment or an existing `secret:<id>:<provider>` reference. Setup saves binary and credential-source changes together after confirmation. With a configured legacy `apiKey`, keep the existing source or remove it explicitly before switching. If setup saves settings for a subscription, run setup again to sign in with those settings.

Use `windline plugin claudecode status` and `windline plugin claudecode models` to verify the provider. Run `windline plugin reload claudecode` if the runtime is running. If you changed a service environment variable, restart the service so it receives the new value. `setup --json` prints guidance for automation. Piped setup prints guidance without prompting. Saving from setup requires a Core version with CLI setup configuration support.

```sh
bun ../core/bin/windline.ts plugin claudecode login
bun ../core/bin/windline.ts plugin claudecode status
bun ../core/bin/windline.ts plugin claudecode logout
bun ../core/bin/windline.ts plugin claudecode models --json
```

For isolated Claude login, leave `oauthTokenEnv`, `authTokenEnv`, `apiKeyEnv`, `apiKeySecret`, and `apiKey` unset. Run `login` and complete Claude Code's interactive authentication. The credentials are stored in the provider's isolated config directory. Run `status --json` to check whether that profile is logged in and see its auth method and expiry. Run `logout` to clear that isolated login.

When an explicit credential source is configured, the provider uses it and disables `login` and `logout`. In that mode, `status --json` reports whether the selected environment variable or Windline secret is available; it does not make an inference request to check whether the credential is accepted. `models --json` requests the model list using the configured credential. API key, Anthropic auth-token, and OAuth token environment variables are read by the provider when it starts a Claude Code process.

## Windline secret storage

New file-based logins use Windline secrets when available. The native CLI still needs `sessions/claude-home/.credentials.json` under the plugin data directory during use. Windline restores it with mode 0600 for the operation, saves any refreshed credentials and removes the working copy after the last concurrent call. A crash or failed save can leave the private file behind. Check the file before retrying migration, which imports the local copy if it differs. Native OS keychain entries remain with the CLI.

The plugin prefers `windline-localsecret`. Otherwise it uses the sole active `secret@1` provider. With no provider, new credentials use the existing local storage. A saved reference stays pinned to its provider. If access fails, restore the provider or its permissions and retry.

Grant the Core user attached to `plugin:windline-claudecode` the three permissions below. Set `user` to that user ID. If this principal has no user yet, create a dedicated one and attach it first.

```sh
windline permission grant "$user" secret.plugin.windline-claudecode.read secret.plugin.windline-claudecode.write secret.plugin.windline-claudecode.delete
windline plugin claudecode migrate-secrets
```

Run the migration with the runtime stopped, then start it again. The command verifies each plugin-managed credential before removing its local value. It is safe to repeat. It leaves environment variables, explicit config and host logins alone.

## Run through the Agent CLI

The Agent CLI runs as Core’s `root` user, which already has all permissions. Delegated calls also check the account attached to `plugin:windline-agent`. Manifest declarations do not grant access.

In a new home, create a dedicated Agent account once. Skip this step if the principal is already attached.

```sh
export WINDLINE_HOME="${WINDLINE_HOME:?Set WINDLINE_HOME to the intended home}" &&
  bun ../core/bin/windline.ts user create windline-agent-service &&
  bun ../core/bin/windline.ts principal attach plugin:windline-agent windline-agent-service
```

Confirm the binding with `bun ../core/bin/windline.ts principal resolve plugin:windline-agent`. If it points to the intended service account, grant the permissions for this example.

```sh
export WINDLINE_HOME="${WINDLINE_HOME:?Set WINDLINE_HOME to the intended home}" &&
  service="$(bun ../core/bin/windline.ts principal resolve plugin:windline-agent)" &&
  bun ../core/bin/windline.ts permission grant "$service" \
    agent.projects.read agent.projects.write agent.sessions.create 'agent.sessions.*' \
    inference.models.read inference.run inference.providers.windline-claudecode.run &&
  bun ../core/bin/windline.ts permission check "$service" inference.providers.windline-claudecode.run
```

For native tools, review the operator allowlist in `config.toml` and grant `inference.native_tools.use` separately with `bun ../core/bin/windline.ts permission grant "$service" inference.native_tools.use`.

Select the provider and model when creating a project or session:

```sh
bun ../core/bin/windline.ts plugin agent project create \
  --name demo --workspace "$PWD" \
  --provider windline-claudecode --model claude-haiku-5-5 --json
bun ../core/bin/windline.ts plugin agent session create --project PROJECT_ID --title "Claude conversation" --json
bun ../core/bin/windline.ts plugin agent session send SESSION_ID "Summarize this workspace"
bun ../core/bin/windline.ts plugin agent session resume SESSION_ID
```

`session resume` reads one follow-up message per line and exits on EOF. Press Ctrl-D in an interactive terminal when finished. Agent requires explicit native tool opt-in and permission grants. Windline tool calls use the `tools@1` bridge.

## Tests

Build the Core SDK before running the tests:

```sh
(cd ../core && bun run build:sdk)
bun test
bun run typecheck
```

A project move keeps the native Claude UUID when the transcript, model, account, tools and prompt still match. Claude resumes in the new directory. Changed instructions or incompatible history trigger a fresh import from Agent.

The integration tests require Claude Code CLI 2.1.327 or newer on `PATH` and use the real Agent SDK with a local mock Anthropic API. They verify model listing through Core's root plugin command, the Windline MCP tool bridge including its final assistant reply, native tool disabling, handoff history import, native session resume, and Agent CLI send/resume across separate Core processes. These tests make no paid API calls and do not use an account credential. Tests that need Claude Code skip when the command is unavailable.

## Optional live Haiku smoke test

The live test is skipped unless explicitly enabled. It requires an installed `claude` command on `PATH` and both `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL` in the test process environment. The test writes a temporary plugin config using `authTokenEnv = "ANTHROPIC_AUTH_TOKEN"` and the supplied `baseUrl`; it does not configure or use `CLAUDE_CODE_OAUTH_TOKEN`, and it never runs `login` or `logout`. It creates an Agent session for `claude-haiku-5-5`, sends two turns through Core's Agent CLI in separate processes, checks recall and the same native Claude session UUID, confirms the assistant model recorded in the transcript is Haiku, and verifies that there are no tool calls. It prints only the model confirmation and two replies on success. CLI commands have a 90-second timeout and the test has an eight-minute overall timeout.

Set both variables in your shell, then run:

```sh
WINDLINE_CLAUDE_LIVE=1 bun test test/live.test.ts
```

Set `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL` in your shell from your credential and gateway configuration before running the command. The test removes its temporary Windline home when it finishes, and its captured CLI output redacts the supplied token and endpoint on failure. It makes live Haiku requests billed or rate-limited according to your gateway account. It does not read host Claude Code credentials or alter account login state.
