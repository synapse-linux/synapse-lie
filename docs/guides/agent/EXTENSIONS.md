<!-- SPDX-License-Identifier: MIT -->
# TypeScript plugins, MCP and CodeMode

[lie-agent guide](../LIE-AGENT.md) · [Alpha support and artifacts](../LIE-AGENT-ALPHA1.md)

## Trusted TypeScript plugins (development)

The [SDK and runner](../../../agent-extensions/README.md) now have a strict TypeScript
reference plugin and two component fixtures. The C supervisor owns the Node
process, bounded duplex protocol, nested SDK calls and actual retirement.
The development CLI now loads an explicit --plugins profile. C validates
registrations/schemas and before_tool output, reapplies authorization afterwards
and journals top-level and SDK child calls through the same C effect path. Persistent owners
retain plugin module state across runs and terminal closure. See the
[profile and text-statistics example](../../../agent-extensions/README.md#development-product-profile)
for real commands and the exact current product subset. SDK calls support native
tools and plugin aliases, including the same instance, with per-child policy,
shared deadlines/call limits and artifact envelopes. All four hooks,
prompt/context contributions and session observations now have bounded C data
paths; workspace-audit is loadable. The four hooks and prompt/context callbacks
can call the SDK through typed C-owned effect groups. Each child still requires
its own policy authorization. Pure callbacks add no effect group. Session
notifications and cleanup do not receive managed tool dispatch.

```sh
cmake -S . -B build/agent \
  -DLIE_AGENT_NODE_TEST_BINARY=/absolute/node-22.23.0 \
  -DLIE_AGENT_TYPESCRIPT_COMPILER=/absolute/typescript-5.9.3/lib/tsc.js
cmake --build build/agent
ctest --test-dir build/agent -R '^agent-(runner-protocol|plugin-runner)$' --output-on-failure
```

The tests compile and execute actual JavaScript, refuse incompatible manifests,
missing/mismatched dependencies and SDK type errors, and cover hooks, nested-call
scope, unchanged loaded registrations, crash, timeout and cleanup failure.
They use only private CPU fixtures; no runtime dependency download occurs.

Three product fixtures add HTTP, direct-core synthetic and tmux paths; the native
fixture is present only in the shared-core composition. They verify approval
after a read-to-command hook, pinned preparation, changed-code rejection,
terminal errors versus missing results, oversized IPC admission, self-reported
uncertainty and crash/reconciliation without replay. A C schema fixture checks
the declared vocabulary and bounds. These do not qualify real-model inference.

## MCP client (development)

`--mcp /absolute/profile.json` loads explicitly configured servers and tool
policy. The same profile is saved for foreground recovery and persistent tmux
sessions. It is not discovered from project files. For example:

```json
{
  "schema": 1,
  "timeout_ms": 5000,
  "servers": [{
    "id": "docs",
    "transport": "http",
    "protocol": "auto",
    "url": "http://127.0.0.1:8001/mcp",
    "tools": [{"name": "search", "effect": "read"}]
  }]
}
```

Use tool names actually exported by the configured server. Effects are `read`,
`write` or `command`; the last two still require the corresponding ordinary
agent authorization. Server hints do not grant permission. Stdout/stdin servers
use `transport: "stdio"` and an `argv` array whose executable is absolute, in
place of `url`. Protocols are `auto`, `2025-11-25` and `2026-07-28`.

```sh
lie-agent run --mcp /absolute/profile.json --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model --prompt 'Search the configured documentation'
lie-agent new --mcp /absolute/profile.json --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model
```

HTTP peers may add `bearer_env` with an environment variable name and `ca_file`
with an absolute trust-bundle path. Tokens stay outside the saved profile and
journal. An idle attach transfers current named credentials over private,
nonce-checked IPC, including when the existing tmux server has an older
environment. An attach during active work retains the current credentials.
Changed credentials reopen MCP peers on the next explicit run. Reopening an
authenticated peer invalidates saved tool proposals, even if its schema is
unchanged; review a fresh proposal before dispatch. No token digest is stored.

If a dispatched tool receives HTTP401/403, its peer and old local notification
stream become unavailable. The operation remains uncertain until explicitly
reconciled; changing credentials or reconnecting never repeats it. Set the new
named credential, attach while idle and explicitly continue to reopen the peer.
Use `effects` and `reconcile` to record the observed outcome separately. A fresh
request then uses the new peer. See the
[credential recovery contract](../../reference/agent/MCP.md#mcp-credential-rejection-and-recovery).

Native, TypeScript and MCP tools share the C registry, before_tool validation,
effect policy, journal, SDK tree/deadlines and artifact handling. MCP aliases
start with `m_` and distinguish identical names from different configured peers.
Schemas outside the declared validation subset are excluded and reported in
`mcp.catalog`; other admitted tools remain usable. Catalog identity changes
reject old prepared proposals without executing them. An interrupted RPC,
incomplete result or invalid output keeps an explicit unknown effect requiring
reconciliation, without repeating the remote call.

The development C components support both planned MCP profiles over stdio and
Streamable HTTP. `agent-mcp-stdio` checks actual owned processes, framing,
cancellation and lease/retirement faults. `agent-mcp-http` checks JSON/SSE,
mirrored headers, legacy sessions, cancellation, redirects and TLS verification.
Its temporary CA/certificate fixture uses the existing OpenSSL executable and
does not install certificates or change the system trust store. Both servers
are independent CPU oracles. Product fixtures add policy/recovery, compiled SDK,
direct-core synthetic and real tmux paths, including idle credential refresh.
The product activates notification streams for advertised catalogs and pumps
them while idle or running, including after terminal detach. A server entry may
add `watch_resources` with at most 32 explicit resource URIs. Notifications
invalidate the snapshot; they never fetch reference content or grant tools.
Catalogs refresh together at the next safe access, retaining the existing peer.
A failed refresh publishes no partial catalog. Old preparations are rejected;
a model response using a superseded catalog is audited without executing its
tools, then the model can continue within its existing request/token budget.

Catalog TTLs avoid repeated enumeration while fresh; expiration is checked on
access and starts no background reads. `sessions --jsonl` includes compact MCP
readiness, invalidation counters and subscription state. Work/terminal states
retain their existing meaning. See the [live catalog contract](../../reference/agent/MCP.md#mcp-live-catalogs-and-freshness)
and [transport component](../../reference/agent/MCP-TRANSPORTS.md#mcp-notification-stream-component).
Explicit resource/prompt selection is described below. The declared schema
subset and configured-credential fault/recovery path have CPU qualification.
Actual upstream SDK matrices now cover both revisions; sustained cost and
real-model/target qualification remain in progress.
See the [product registry contract](../../reference/agent/MCP.md#mcp-product-registry-and-policy),
[stdio contract](../../reference/agent/MCP-TRANSPORTS.md#mcp-stdio-client-component) and
[HTTP contract](../../reference/agent/MCP-TRANSPORTS.md#mcp-streamable-http-client-component).

## Select MCP resources and prompts

List the configured peers' resources, URI templates and prompts without running
a model:

```sh
lie-agent mcp-catalog --mcp /absolute/profile.json --jsonl
```

Peers used only for resources/prompts can have an empty `tools` array in their
profile. Select data explicitly in a separate JSON file, using names/URIs from
the catalog and string arguments declared by the chosen prompt:

```json
{
  "schema": 1,
  "resources": [{"server": "docs", "uri": "reference://project/schema"}],
  "prompts": [{"server": "docs", "name": "review", "arguments": {"code": "selected source"}}]
}
```

```sh
lie-agent run --mcp /absolute/profile.json --mcp-context /absolute/selection.json \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model \
  --prompt 'Review the selected material'
```

`--mcp-context` requires a new `--prompt` and also works with `new`. A persistent
session snapshots that initial selection once. Its terminal commands are
`/mcp-catalog` and `/mcp-context /absolute/selection.json`. The latter imports
data without starting inference; submit a user message afterwards. Session
resume and later runs keep the committed reference message and do not fetch it
again. To refresh it, select it explicitly again.

The core validates the complete selection before reading any item. After the
whole batch succeeds, one labelled user-data message and its provenance receipt
commit atomically. Remote prompt roles stay inside that data; they do not add
system instructions, assistant turns or authorization. Text and binary resources
are preserved with result hashes. Links are not followed automatically, and URI
template expansion is left to the explicit concrete URI selection.

Limits are 64 KiB per selection file, eight resources plus eight prompts, a
shared batch deadline and 1 MiB of incoming result data. The batch remains
inline under the structured-message ceiling and the ordinary estimated token
budget. A large selection can reach `waiting_context` before any model request.
Malformed, incomplete, cancelled or partially failed imports add no partial
reference message and are not retried automatically. Read-only context imports
have `mcp.context.*` audit IDs; model/SDK tool effects retain their separate
journal and reconciliation rules. See the
[context contract](../../reference/agent/MCP.md#mcp-resource-and-prompt-context).

Repeated explicit resource selections can reuse a validated result while its
TTL is fresh. The cache belongs to the current owner and its credential context,
has sixteen entries and a 1 MiB encoded-data limit, and disappears on shutdown.
Notifications, catalog refresh and dispatched tools invalidate it; expiration
never triggers a background read. Stored reference data records peer/cache
provenance. Prompt retrieval and tool execution always send their own requests.
See the [resource-cache contract](../../reference/agent/MCP.md#resource-result-cache).

Modern discovery also honors receipt-time freshness on metadata access. Expired
capabilities and catalogs publish together; withdrawn capabilities remove their
registrations and update notification filters on the same peer. Status/idle ticks
do not refetch metadata. Legacy initialization lasts for its connection. No
metadata error retries a tool or changes its selected protocol. See the
[discovery lifecycle](../../reference/agent/MCP.md#discovery-freshness-and-capability-changes).

The optional [codemode host](../../../agent-codemode/README.md) uses pinned
Pi/QuickJS workers through the C runner. Activate the registered tool explicitly
with `--codemode /absolute/codemode.json` in `new` or `run`; the linked runtime
guide gives the exact five-field profile and existing-runtime qualification.
Saved sessions retain the profile path. Native, TypeScript and MCP child calls
use the common C registry, policy, budgets and effect graph. The wrapper grants
no write/command authority, and JavaScript cannot clear a child's uncertainty.
Each script uses a fresh bounded worker; an attached tmux session retains its
Node owner across runs. Worker exit and transmitted C calls retire before a
result is returned. Profile/host/pin changes require explicit reopening rather
than execution under an obsolete registration. No dependency installation is
performed. Product CPU fixtures cover all three providers, authorization,
cancellation, changed profiles and owner recovery without script replay.
LA09 has CPU qualification; the alpha1 record separately qualifies finite
resources, installed components and two original-weight C17 tasks. These
component fixtures alone establish no general model quality or cost saving.

Codemode owner-loss fixtures also terminate the actual C owner with a script
waiting for an owned command. The writer lock outlives the owner until its
Node/command trees retire; interrupted effects then require separate operator
reconciliation. The tmux fixture checks the new owner nonce after crash recovery
and a fresh read without repeating the old command. An accepted unknown script
remains explicitly labelled uncertain in its reconciled result.

## CodeMode

The optional CodeMode component exposes JavaScript composition of the same
C-owned tools. Install the matching component and create a private profile
using the [package instructions](../../../packaging/agent/CODEMODE.md).
Node 22.23.0 is external; no dependency is downloaded during a turn.

Pass `--codemode /absolute/profile/codemode.json` to `new` or `run`. Adding
`"root_tools": "codemode"` to that profile before a new invocation exposes
only the gateway to the model. Nested native, TypeScript and MCP calls retain
their own C permissions, quotas and durable effects. Native result objects
keep their documented fields; inspect `run_command.exit_code` explicitly.
See the [CodeMode contract](../../reference/agent/CODEMODE.md).

Workers have a 32 MiB VM heap, a 60 second deadline and 64 attempted calls.
Node/WASM overhead is additional. Stop waits for actual owned process
retirement; scripts are never replayed automatically after a crash.
