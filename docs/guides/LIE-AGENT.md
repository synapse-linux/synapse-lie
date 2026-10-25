<!-- SPDX-License-Identifier: MIT -->
# lie-agent terminal CLI

The C17 agent supports native LIE and HTTP inference, durable conversation
history and persistent tmux sessions. The private `0.1.0-alpha.1` candidate
includes trusted TypeScript plugins, MCP client, codemode, finite discovery
and optional local SSE observation. See the [qualified candidate](LIE-AGENT-ALPHA1.md)
for exact artifacts, tested runtime/model scope and installation limits.
A completed private qualification does not publish or install the package.

## Build and verify

Dependencies are a C17 compiler, CMake, pkg-config, json-c >=0.16, SQLite >=3.35,
libcurl >=7.85 and OpenSSL Crypto. Git and ripgrep provide their native tools.
Python drives CPU fixtures when tests are enabled.
The Linux build also creates lie-agent-child beside lie-agent. Keep both
executables together when staging or installing; managed jobs require this
first-party helper. It retains the session lease until its owned tree retires.

```sh
cmake -S . -B build/agent -G Ninja -DLIE_AGENT_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/agent
ctest --test-dir build/agent --output-on-failure
```

Use `-DLIE_AGENT_SANITIZERS=ON` in a separate build directory for ASan/UBSan.
The CPU fixtures cover storage/abrupt exit, artifacts and storage faults,
project guidance and context budgets, compaction/recovery, operator reconciliation,
HTTP parsing/event loans, native tools/processes and the complete agent loop.
Configure an actual tmux executable to include the optional session fixtures:

```sh
cmake -S . -B build/agent -DLIE_AGENT_TMUX_TEST_BINARY=/absolute/path/to/tmux
cmake --build build/agent
ctest --test-dir build/agent --output-on-failure
```

`agent-tmux` uses real PTYs and a private tmux server. `agent-tmux-environment`
also covers a personal tmux server, nested attachment, PTY resize, redirected
input, missing/incompatible tmux and recovery after loss of the managed server.
`agent-reconcile-tmux` also covers operator reports through IPC and terminal
commands, stale nonces, busy/unverified owners and approval scope after recovery.
`agent-context-tmux` verifies a live owner waiting for a context-budget decision,
with no model request sent. `agent-compact-tmux` verifies terminal compaction,
same-owner continuity and restart without effect replay. `agent-artifact-tmux`
checks live inspection, missing-object recovery and orphan cleanup. Three lifecycle
fixtures check deletion/recovery, retention and protected live/dead tmux terminals.
An input fixture adds concurrent first-client election and managed navigation.
A quota allocator unit fixture checks durable cross-process reservations and
SQLite ceilings. Three product storage fixtures cover common writes, incomplete
creation cleanup, admission refusal/recovery, explicit draft adoption and tmux.
With the pinned Node/TypeScript, upstream MCP, codemode and finite SDK discovery qualifications below
enabled, the seventy-four-test agent suite passes
normally and with ASan/UBSan, using tmux 3.8 built locally from official source.
The 25 existing tmux-dependent shared-core fixtures are additionally qualified
on actual upstream tmux 3.2, normally and with Clang ASan/UBSan/leaks. The
[minimum-version audit](../development/validation/agent-tmux-minimum-audit-2026-10-25.json)
maps each passing case to its receipt, retaining earlier fixture failures.
The owner-loss fixture checks the numeric signal in tmux 3.2's native death
message because that version lacks the newer pane_dead_signal format; newer
tmux retains the structured check. Owned terminal/SSH closure and TERM=linux PTYs are qualified; physical VT
and last-global-SSH logout are outside the owner-confirmed acceptance scope.
No package installation is needed for that test-binary composition. All
HTTP fixtures use
private ephemeral loopback ports and perform no model inference. Restricted
environments must permit local sockets to run them.

The optional shared-core composition also builds `lie_agent_native` and the
direct adapter/host fixtures:

```sh
cmake -S . -B build/agent-native-cpu -G Ninja \
  -DLIE_BUILD_AGENT=ON -DLIE_SYSTEM_LIBUV=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/agent-native-cpu --target lie-agent test-agent-native test-agent-native-cli
ctest --test-dir build/agent-native-cpu -R '^agent-(native-|compact-native$|artifact-native$)' --output-on-failure
```

This composition uses the repository's normal C core dependencies, including
ICU, libuv, llhttp, libyaml and image libraries. All GPU providers remain disabled
with the default options. Add both `LIE_SANITIZERS=ON` and
`LIE_AGENT_SANITIZERS=ON` in a separate Clang build to instrument the shared core
and agent. The direct fixture runs synthetic text/reasoning/tool turns, refuses
malformed output, waits for actual job retirement after cancellation and checks
retained model-close failure/retry. It also runs read_file through the common
journal/tool loop and reuses the same owner for a follow-up message. Its events
explicitly report `backend=native-fixture` and `native_inference=false`.

The direct adapter borrows the core from a session-owned host. The host keeps
one model across runs and handles its separate shutdown/retirement. The CLI
links the provider selected by the existing LIE composition. A build without a
model provider refuses native mode explicitly; it never substitutes a fixture.
`test-agent-native-cli` links the same launcher/owner sources to a separate,
test-only executor. With tmux, pinned Node/TypeScript, upstream MCP, codemode and finite SDK discovery
qualification configured, the shared-core composition has ninety-one
passing agent tests, including foreground shutdown, held prefill through terminal
closure, native owner reuse, lease contention across workspaces and explicit
retry after a retained model close. Both normal and ASan/UBSan builds pass.
The additional direct compaction fixture uses the same core/host/request path,
checks job/model retirement and reconstructs a committed projection in a new host.
The native artifact fixture reads a large result through the same tool loop,
retrieves a registered range and retires the host before reconstructing history.
GPU provider builds and real-model behavior are not established by those tests.

## Development archives and isolated install

The base component now installs both executables, a provisional English manual,
standalone usage/recovery notes, an inert MCP example, build/dependency metadata
and the first-party/Ryu notices. It writes no configuration, session or credential
into the installed tree and starts no service.

```sh
cmake -S . -B build/agent-package -G Ninja \
  -DLIE_AGENT_ONLY=ON -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/agent-package --target lie-agent lie-agent-child
cmake --install build/agent-package --prefix /absolute/private/stage \
  --component lie-agent-base
cpack --config build/agent-package/CPackConfig.cmake -B /absolute/private/archives
```

CPack produces a TGZ component archive and a SHA256 sidecar. Its paths are
relative to a chosen version prefix. It does not bundle shared libraries or
provision tmux, Git, ripgrep, Node, models or GPU providers. Metadata describes
the actual composition; it explicitly leaves release qualification false.

For a separate first-party extensions archive, configure
`-DLIE_AGENT_PACKAGE_EXTENSIONS=ON`,
`-DLIE_AGENT_NODE_BINARY=/absolute/node-22.23.0` and
`-DLIE_AGENT_TYPESCRIPT_COMPILER=/absolute/typescript-5.9.3/lib/tsc.js`.
Build `lie-agent-extensions` before installing that component or running CPack.
It contains the runner, typed SDK and strictly compiled reference plugins.
The compiler and Node are external; compilation downloads nothing. Edit the
installed inert profile into private canonical absolute paths before use.
For codemode, add `-DLIE_AGENT_PACKAGE_CODEMODE=ON` and
`-DLIE_AGENT_CODEMODE_RUNTIME_MANIFEST=/absolute/verified-runtime-sources.json`.
Build `lie-agent-codemode` before installing that component or running CPack.
It copies unchanged qualified Pi/QuickJS-WASI payloads and reviewed notices;
Python is a build-only tool for that offline stage. No cache root is stored in
the component. After extraction, use pinned Node with the installed
`share/lie-agent/codemode/configure.mjs /canonical/new-private-directory`.
It verifies the installed bytes and creates private profile/manifest files;
it never overwrites an existing directory. Pass the printed profile to
`--codemode`. See the [package instructions](../../packaging/agent/CODEMODE.md).

`agent-package` checks CPack checksums, actual component extraction, DESTDIR,
installed tool dispatch, missing helper/runtime, tmux and journal continuation
between installed directories. Additional Release/ASan witnesses execute the
compiled plugin and replace/return to a retained older development binary with
the same journal schema. The complete three-component witnesses also execute
actual QuickJS with C/TypeScript children and recover a saved tmux profile
between installed prefixes without effect replay. Altered runtime or missing
Node refuses before inference; partial component staging refuses installation.
They do not establish published-version migration or
downgrade, system package integration, real-model inference or deployment.
Follow the [offline backup and version-directory procedure](../../packaging/agent/INSTALL.md)
before updates. A binary switch never downgrades a migrated database.

## Trusted TypeScript plugins (development)

The [SDK and runner](../../agent-extensions/README.md) now have a strict TypeScript
reference plugin and two component fixtures. The C supervisor owns the Node
process, bounded duplex protocol, nested SDK calls and actual retirement.
The development CLI now loads an explicit --plugins profile. C validates
registrations/schemas and before_tool output, reapplies authorization afterwards
and journals top-level and SDK child calls through the same C effect path. Persistent owners
retain plugin module state across runs and terminal closure. See the
[profile and text-statistics example](../../agent-extensions/README.md#development-product-profile)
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
[credential recovery contract](../reference/AGENT.md#mcp-credential-rejection-and-recovery).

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
retain their existing meaning. See the [live catalog contract](../reference/AGENT.md#mcp-live-catalogs-and-freshness)
and [transport component](../reference/AGENT.md#mcp-notification-stream-component).
Explicit resource/prompt selection is described below. The declared schema
subset and configured-credential fault/recovery path have CPU qualification.
Actual upstream SDK matrices now cover both revisions; sustained cost and
real-model/target qualification remain in progress.
See the [product registry contract](../reference/AGENT.md#mcp-product-registry-and-policy),
[stdio contract](../reference/AGENT.md#mcp-stdio-client-component) and
[HTTP contract](../reference/AGENT.md#mcp-streamable-http-client-component).

### Optional upstream SDK qualification

The independent fixtures are supplemented by actual MCP Python SDK 1.26.0
servers, using unmodified upstream protocol/transport code and owned domain
handlers. The 2025 matrix covers stdio, Streamable HTTP JSON/SSE, explicit and
automatic negotiation, selected context, progress, interrupted writes and real
tmux continuity. The direct-core variant still uses a synthetic executor.

This optional test setup requires already available isolated payload roots and
a Python interpreter satisfying their requirements. The
[verification helper](../../tools/agent-mcp-qualification.py) compares those
roots with the pinned official archives; it installs nothing and changes no
cache files. Supply all five roots:

```sh
python3.14 tools/agent-mcp-qualification.py \
  --cached-root mcp=/absolute/mcp-payload \
  --cached-root httpx-sse=/absolute/httpx-sse-payload \
  --cached-root PyJWT=/absolute/pyjwt-payload \
  --cached-root sse-starlette=/absolute/sse-starlette-payload \
  --cached-root python-multipart=/absolute/multipart-payload \
  --output /absolute/verified-sdk-payloads.json
cmake -S . -B build/agent \
  -DLIE_AGENT_MCP_UPSTREAM_MANIFEST=/absolute/verified-sdk-payloads.json \
  -DLIE_AGENT_MCP_UPSTREAM_PYTHON=/absolute/python3.14
cmake --build build/agent
ctest --test-dir build/agent -R '^agent-mcp-upstream' --output-on-failure
```

The SDK interpreter is separate from CTest's Python. This adds two standalone
tests and a third shared-core test. SDK code is used
only by these test servers; the C product gains no Python dependency.

The 2026 matrix uses the official TypeScript server/core SDK 2.3.1 with already
present Node 22.23.0, zod 4.4.3 and semver 7.8.5. The separate pinned verifier
downloads reference archives only and compares every existing payload byte;
it performs no extraction, package installation or cache mutation:

```sh
python3 tools/agent-mcp-node-qualification.py \
  --cached-node-modules /absolute/existing/node_modules \
  --output /absolute/verified-mcp-node-payloads.json
cmake -S . -B build/agent \
  -DLIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST=/absolute/verified-mcp-node-payloads.json \
  -DLIE_AGENT_MCP_NODE_UPSTREAM_NODE=/absolute/node22.23.0
cmake --build build/agent
ctest --test-dir build/agent -R '^agent-mcp-node-upstream' --output-on-failure
```

These are two additional standalone tests and a third shared-core test. They
cover explicit/auto discovery, real stdio/HTTP JSON/SSE, selected resources and
prompts, progress/results, strict headers, HTTP401/403 before model dispatch,
lost-result no-replay recovery and subscriptions after PTY closure and during
a held tool call. The SDK owns protocol and transport behavior; the owned HTTP
glue bridges Node sockets to standard Request/Response streams. Before import,
all package bytes and actual dependency resolution/ranges are checked.

Acquired Python SDK 2.3.0 source remains unqualified because its declared
dependencies are unmet. That does not describe the separate qualified
TypeScript composition. Sustained cost and the full MCP release gate remain
open; neither SDK is a runtime dependency of the C product.

## Finite CPU resource qualification

The [recorded resource audit](../development/validation/agent-resource-qualification-audit-2026-10-25.json)
covers 128 measured cycles after 16 warmup cycles for six routes on persistent
HTTP and synthetic native owners. It verifies stable idle process identities
and FD counts, bounded qualification RSS, once-only tools, worker retirement
and measured cancellation/exit. The C-owner idle RSS maximum is about 23 MiB;
the largest sampled composition RSS sum is about 334 MiB, counting shared pages
per process. These figures exclude real model weights and do not define an
enforced production memory cap. Timings include PTY/poll/journal and scripted
native behavior on a host without controlled external load.

The driver needs a Release shared-core test build containing lie-agent,
lie-agent-child and test-agent-native-cli; numerical providers stay disabled.
It uses existing pinned Node/TypeScript/tmux and the separately verified MCP
and codemode source manifests. It installs nothing:

```sh
python3 -B tools/agent-resource-qualification.py \
  --build-dir /absolute/release-build \
  --node /absolute/node22.23.0 --compiler /absolute/typescript5.9.3/lib/tsc.js \
  --tmux /absolute/tmux3.8 \
  --codemode-manifest /absolute/verified-codemode-payloads.json \
  --mcp-manifest /absolute/verified-mcp-node-payloads.json \
  --output /absolute/existing-directory/resource-report.json
```

The [policy](../../tests/agent/resource_qualification.json) records context,
explicit run reservation, memory envelopes, FD/process bounds and stop deadlines
before measurement. Command permission is approved separately for each new
request. Automatic compaction remains opt-in; its requests count against the
same run/request/token budgets. Synthetic summaries exercise source integrity
and lifecycle, with real-model quality/usefulness still unqualified.

tools/agent-stop-qualification.py accepts the same path arguments for held HTTP
responses, a synthetic prefill barrier and excessive owned command output.
It checks actual truncated artifact bytes/hashes and writer/native retirement.
The long campaign's late held/quiescent samples are separate from its idle soak
samples; see the raw report and CSV linked by the audit.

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
[context contract](../reference/AGENT.md#mcp-resource-and-prompt-context).

Repeated explicit resource selections can reuse a validated result while its
TTL is fresh. The cache belongs to the current owner and its credential context,
has sixteen entries and a 1 MiB encoded-data limit, and disappears on shutdown.
Notifications, catalog refresh and dispatched tools invalidate it; expiration
never triggers a background read. Stored reference data records peer/cache
provenance. Prompt retrieval and tool execution always send their own requests.
See the [resource-cache contract](../reference/AGENT.md#resource-result-cache).

Modern discovery also honors receipt-time freshness on metadata access. Expired
capabilities and catalogs publish together; withdrawn capabilities remove their
registrations and update notification filters on the same peer. Status/idle ticks
do not refetch metadata. Legacy initialization lasts for its connection. No
metadata error retries a tool or changes its selected protocol. See the
[discovery lifecycle](../reference/AGENT.md#discovery-freshness-and-capability-changes).

The optional [codemode host](../../agent-codemode/README.md) uses pinned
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

## Finite LIE discovery

Build with `-DLIE_AGENT_MDNS=ON` and an already available libsynapse-mdns
`0.1.0-alpha.1` or later SDK exposing API/ABI 1 through pkg-config. A build
without that feature refuses discovery explicitly; manual HTTP endpoints remain
usable. The agent neither starts nor configures Avahi.

```sh
lie-agent discover --window-ms 1000 --jsonl
lie-agent discover --window-ms 1000 --peer PEER_ID_PREFIX --probe-timeout-ms 2000 --jsonl
```

The first command observes `_synapse-lie._tcp` records with `api=1` and
`protocol=http`, without HTTP requests or session/state files. The second
explicitly selects an unambiguous peer ID prefix of at least 12 hex digits from
the current scan. It probes `/health/ready` and `/v1/models` with one shared
network deadline, without credentials, proxies or redirects. Use its returned
Chat Completions URL with `new --endpoint URL --model MODEL`, or select the
observed peer directly for a new HTTP session:

```sh
lie-agent new --peer PEER_ID_PREFIX --model MODEL
lie-agent run --peer PEER_ID_PREFIX --model MODEL --prompt "Inspect this project" --jsonl
lie-agent new --peer PEER_ID_PREFIX --model MODEL --api-key-env LIE_API_KEY
```

The launcher makes a fresh finite scan and requires verified readiness and an
exact match for MODEL in the valid catalog. It does not select the first model,
fall back to another peer or infer server identity. Metadata routes must be
available without credentials for this discovery path. A partial scan can
select an observed peer; its receipt retains `scan_partial`.

Peer selection overrides the endpoint environment default; an explicit
`--endpoint`, native model or existing `--session` cannot be combined with it.
With no subcommand, `--peer` applies only when choosing New in the project
selector. Selecting an existing row with that flag refuses retargeting.

For a discovered peer, the default sends no API key, including an ambient
`LIE_API_KEY`. Explicit `--api-key-env NAME` binds that named environment
reference to the chosen endpoint. The value stays outside the journal. The
discovered connection bypasses proxy environment settings and redirects.

The endpoint, model and credential binding are persisted before the first model
request, with a `discovery.selected` journal receipt in the same transaction.
Attach, tmux resume and foreground `run --session ID` use that saved numeric
endpoint without another scan or metadata probe. Observation loss does not
change a live connection. A new destination requires a new session; invalid or
inconsistent saved selection data refuses before a model request.

Observation, connection, identity, readiness and model serving have separate
meanings. An `UP` response or an empty valid model catalog does not qualify
inference. The directory retains at most 128 records and processes at most 512
observations per pass. Complete raw TXT has 16 KiB/256-entry consumer bounds;
unknown TXT values are not copied into output. IPv4/IPv6 and link-local interface
scopes remain distinct. `partial` reports known failures/bounds, not complete
LAN visibility; `stale` means unobserved in the latest pass, not unreachable.
The CLI starts a fresh directory per invocation. The SDK poll window excludes
client setup, and this standalone command runs outside inference.

CPU tests link the actual SDK and check its side-effect-free ABI entry point.
Separate directory/CLI fixtures supply controlled observations and private
ephemeral HTTP peers. They cover invalid data, unavailable/wrong ABI, bounds,
stale records, missing IDs, deadlines and HTTP/header/body refusals. Ordinary
tests contact neither Avahi nor the LAN. The [server publisher](../MDNS-DISCOVERY.md)
now integrates with the current listeners/shutdown and exposes public readiness.
Its optional full-build flag is `-DLIE_MDNS=ON`; publication additionally needs
explicit `--host :: --advertise-api`. Normal/sanitizer fixtures qualify its
fault handling and the C probe against the owned IPv6 server. Selection fixtures
cover a real HTTP tool loop, explicit credentials, foreground and tmux recovery,
and the project selector. Physical LAN/withdrawal remains release work.

## Authenticated local SSE observation

Enable observation explicitly when creating a session or starting a foreground
run. It is disabled by default. The port is ephemeral unless
`--observer-port 1..65535` is supplied alongside `--observe`; zero also selects
an ephemeral port. Observation binds only to `127.0.0.1`.

```sh
lie-agent new --name observed --observe \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
lie-agent observer SESSION_ID --jsonl
```

`observer` verifies the live session owner through private IPC and returns
`events_url`, `snapshot_url`, `headers_file`, its epoch and bounded-queue counters.
Use the returned URLs and authorization file with a local HTTP client. For
example, replace the path and port below with those returned by `observer`:

```sh
curl --no-buffer --header @/absolute/path/from/headers_file \
  http://127.0.0.1:SELECTED_PORT/v1/session/events
```

The mode-0600 file supplies an independent Bearer credential. The CLI returns
its path, never the token value. Treat the file as private. Normal shutdown
removes it; owner replacement generates a new credential and epoch. Restart
also attempts bounded cleanup of matching stale files. A crash can leave a
stale file until cleanup, and the token from it cannot authorize the new owner.
Model API keys are independent of this credential.

Without `Last-Event-ID`, SSE starts with `agent.snapshot`, a committed session
state and cursor. Later records use `agent.event`; the data includes the
durable journal sequence and event type. Reconnect with the last cursor in
`Last-Event-ID`. An expired, future or previous-owner cursor returns HTTP409
with `resync_required`; retrieve a fresh snapshot instead. This bounded replay
window starts at the current journal frontier when the observer opens.
Heartbeat comments occur after 15 seconds without output and do not advance
the cursor. SSE is an observation projection, not an acknowledgement that a
model or tool has retired.

Replay retains at most 8 MiB of serialized frames and 4096 records. A client
that falls behind must resynchronize; a stalled client is disconnected after
5 seconds without output progress. At most eight clients are admitted.
Large event data is explicitly omitted from the projection and can be read
from `/v1/session/event/SEQUENCE?offset=0&limit=4096` using the same authorization.
The response carries base64-encoded raw JSON bytes and the next offset.

`run --observe` provides the same service while its foreground owner remains
alive, including retained native shutdown. Persistent tmux owners continue
serving after the terminal closes. Resume restores the saved observation
configuration and creates a new epoch. The local service offers read-only
GET routes for events, snapshot and event ranges. Session control continues
through the CLI and private IPC.

Component and product fixtures cover authorization and malformed requests,
snapshot/replay boundaries, uncommitted writes, oversized data, queue bounds,
heartbeats, slow/incomplete clients, disconnects and epoch replacement. Real
foreground/tmux owners and a synthetic direct core are exercised normally and
with ASan/UBSan/leak checks. These tests establish no real-model performance,
physical LAN or deployment result.

## Persistent interactive sessions

Run `lie-agent` in a project to see its session selector. During development,
use the absolute path to `build/agent/src/agent/lie-agent` when the executable
is not on PATH. tmux >=3.2 is required for interactive persistence;
`LIE_AGENT_TMUX` can name an alternative tmux executable.

```sh
lie-agent new --name parser \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
lie-agent sessions
lie-agent attach SESSION_ID
lie-agent resume SESSION_ID
lie-agent stop SESSION_ID
```

`new` creates and attaches to a session. `--detach` starts it without attaching;
`--prompt` queues the first user request. When creating through the selector,
provide endpoint/model defaults with `LIE_AGENT_ENDPOINT` and `LIE_AGENT_MODEL`,
or use the explicit `new` command. The selector lists live and historical
sessions and chooses attach or resume according to verified process state.
IDs accept an unambiguous prefix of at least six hexadecimal characters.

Closing the terminal or using `Ctrl-b d` detaches the client. The running
process, tool and conversation remain in tmux. Launching again in the same
worktree or a subfolder shows the same list; another Git worktree has a separate
list. State such as `running`, `waiting_approval` or `idle` is independent of
the attached client count. A retained dead tmux pane is not a live agent.
Use detach or close the outer terminal to leave work running. The explicit
agent commands `/exit` and `stop` request shutdown instead.

For example, reopening the project and running `lie-agent` displays a selector
like this; the IDs and states come from the current project:

```text
  #  ID        Name                 State              Terminal
  1  92e4a071  parser               running            detached
  2  3413b1d8  tests                waiting_approval   attached (1)
  3  d8e53c70  old-review           stopped            detached
Select a session number, [n] New session, or [q] Quit:
```

Selecting a verified live session attaches to its existing process. Selecting a
stopped session starts a new owner from durable history. Merely changing to the
folder does not invoke the launcher; no shell startup hook is required.
When launched from a personal tmux server, a dedicated window hosts the managed
client. Closing the outer terminal leaves that inner client attached in personal
tmux; its presence is included in the managed client count. Reopening the
personal session returns to the same window.

The first attached client receives input control. Additional clients are
read-only. `attach --take-control` explicitly detaches the other clients and
takes input control. The interactive commands include `/continue`, `/compact`, `/approve write`,
`/approve command` and `/exit`. Approval applies to the current work; detach
does not grant permission. `Ctrl-C` cancels the current run. `stop` asks the
verified owner to cancel and retire its work before shutting down. Exit 4 means
the request was accepted but terminal ownership could not yet be confirmed.

`resume` requires an absent owner and starts a new process from the journal.
It does not automatically rerun the prior prompt. A stale snapshot, an occupied
owner lock without a responding control endpoint or a nonce from an earlier
process is never treated as proof of a live session. The current PTY tests
cover close/reattach, selection, observers/control transfer, competing resumes,
stale state, partial IPC clients and stop during an owned command. The environment
fixture also covers personal tmux nesting, resize, dependency diagnostics,
redirected input and recovery after loss of the managed server. A separate input
fixture releases four concurrent first attachments behind one barrier and checks
exactly one writable client. It verifies next/previous/last navigation, the tmux
session chooser and launcher switches with existing observers and explicit
takeover. These paths retain agent PID/nonce and never replay prompts or tools.
The actual owned terminal/SSH is qualified; unrelated SSH activities remain
running by owner direction. Physical VT and last-global-SSH logout are not claimed.

When the input client leaves, existing observers stay read-only. If only
observers remain, use `attach --take-control` from another terminal to acquire
input explicitly. Navigation in the managed server uses the product's private
bindings; moving into an occupied destination keeps the arriving client
read-only. `attach` launched from an enclosing managed pane selects its sole
writable client; an absent or ambiguous controller is refused. Personal tmux
servers retain their own configuration and dedicated nested window.

The generated `tmux-v2.conf` removes the old deferred attach hook. Attach and
its input decision share one synchronous tmux command queue. The supported
navigation bindings follow the same policy. Editing this private configuration
or issuing arbitrary tmux administration commands changes that cooperative
policy; it is not an OS access-control boundary. tmux 3.8 is the tested binary;
the declared minimum3.2 has the separate compatibility and actual-target proofs linked above.

## Remove sessions and configure retention

Closing the shell detaches; `stop` retires the agent but keeps its history.
To delete that history and all of its artifacts explicitly, return to the
session's workspace and use:

```sh
lie-agent stop SESSION_ID
lie-agent remove SESSION_ID --jsonl
lie-agent removals --jsonl
```

`remove` requires an absent owner, a private writer lock and no prepared,
dispatched or unresolved effects. Reconcile uncertainty and finish pending
proposals before deletion. `retirement_blocked` still has an owner and refuses
removal. The retained managed tmux terminal must be dead with its original pane
identity, one window and one pane; extra windows or a live replacement process
refuse deletion. Other sessions and personal tmux servers stay intact.

Data is removed without archiving. A durable removal job first withdraws the
session from the index, then moves its directory into private removal staging
and deletes it. If interrupted, inspect `removals` and repeat `remove` with the
same ID. Launch/resume cannot recreate a removed or pending-removal journal.
The index keeps at most 128 small completion receipts per workspace, without
conversation content. Repeating removal returns the same retained receipt.

Retention is disabled by default (`days=0`, `keep=5`). It runs only on explicit
`--apply`, without a background timer:

```sh
lie-agent retention --days 30 --keep 5 --jsonl
lie-agent retention --apply --jsonl
lie-agent retention --days 0 --jsonl
```

The first command saves the policy and previews eligible sessions. Age uses
last durable activity; the newest `keep` sessions by creation time are protected.
Owners, pending effects and unverifiable state are protected too. Each deletion
rechecks policy and eligibility under the lifecycle guard; `refused` entries
remain for inspection. Pending removal jobs require their own explicit retry.
Days accept 0..3650 and keep accepts 0..8192. Session inventories are bounded to
8192 entries; an oversized or invalid inventory fails explicitly. This is
application-managed cleanup, paired with the workspace reservations below.

## Workspace storage quota

New managed state uses a default **1 GiB reservation budget per workspace** for
all of its sessions. Inspect or configure it without starting a model:

```sh
lie-agent storage --jsonl
lie-agent storage --quota-bytes 2147483648 --jsonl
```

`charged_bytes` describes reservations, including journal capacity and recovery
allowances; it is greater than the sum of visible conversation file sizes.
The accounting uses 32 MiB control allowance plus four times each journal cap
plus its blob cap. Limits accept 64 MiB..1 TiB. A limit cannot be lowered below
committed reservations. The 80% warning is exposed in the snapshot and model
request events; interactive runs print it in English. Small custom limits may
refuse a response reservation even with little history on disk.

The common writer enforces its SQLite page cap. Model admission reserves bounded
response room; ordinary tool admission also reserves space for a maximum captured
artifact. Refusal returns `needs_storage` with exit 3, before that admission.
Persistent sessions keep their owner and show `waiting_storage`. Increase quota
or stop/remove settled sessions, then use `/continue` explicitly. The pending
tool is retained and never runs automatically after a quota change.

While space remains unavailable, repeated `/continue` attempts verify capacity
before starting another run. A refusal appends no journal event and keeps the
prepared tool and its existing authorization. The fixture sends 256 refused
attempts before model admission and another 256 with a prepared command, checking
unchanged journal bytes, reservations and owner identity before recovery.

Writer close trims unused reservations when there are no pending effects.
Pending/uncertain work retains recovery headroom; live owners can also retain
unused capacity between messages. Artifact prune refunds only durably removed
orphans, and full removal releases its allocation only after data removal is
durable. Inspection and explicit removal remain available when normal admission
refuses space. The root index has a bounded main file and a reserved cleanup tail.

`storage` lists allocation IDs with `active`, `removing`, `incomplete` or
`unpublished` registration. An interrupted creator remains charged. Use the full
ID with `remove` to discard a tracked creation; incomplete data containing
conversation/execution history or unexpected files is preserved for inspection.
No copy or archive is made.

Older draft sessions without allocation records remain readable, while new
writer admission refuses unaccounted state. Stop every owner in that workspace,
then explicitly account its existing files:

```sh
lie-agent storage --adopt --jsonl
```

Adoption preserves journal bytes and performs no inference or tool replay. It
can retain allocations committed before a later refusal; inspect the snapshot
and retry after resolving the cause. This is draft schema-1 accounting adoption,
not released-schema upgrade/rollback qualification. Quotas cover cooperative
managed writes; they reserve no filesystem blocks and cannot constrain external
programs or manual edits. Physical ENOSPC, power loss and sustained resource cost
remain release qualifications. Repeated explicit continuation under quota refusal
is covered by the bounded fixture above.

## Foreground HTTP usage

Supply the complete Chat Completions URL and a provider/model profile with tool
support. Credentials come from `LIE_API_KEY`, or the variable named by
`--api-key-env`; their values are not command arguments or journal contents.

```sh
build/agent/src/agent/lie-agent run \
  --workspace /absolute/project \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model \
  --prompt 'Inspect the parser and propose a correction' \
  --jsonl
```

`LIE_AGENT_ENDPOINT` and `LIE_AGENT_MODEL` provide defaults. `--max-turns` bounds
all model requests, including summaries, and `--max-tokens` bounds output per request. `--context` declares
the model's context capacity; `--max-total-tokens` limits estimated prompt/output
reservations per run. History also has a byte ceiling. The planner refuses an
over-budget request before backend admission; explicit and opt-in automatic
compaction can reduce older history.
Endpoint compatibility alone does not qualify model-specific
reasoning/template behavior.

## Project guidance and context budgets

The C owner reads `AGENTS.md` from filesystem ancestors through the workspace,
the launch directory within that workspace and remembered file-tool scopes.
More specific paths are ordered after their ancestors. Documents must be regular
UTF-8 files without NUL or symlink traversal. Limits are 32 KiB per document,
64 documents and 256 KiB of source text; an invalid or unreadable document fails
explicitly instead of being silently truncated. Directory walks and remembered
scopes each have a limit of 64. Changes observed while reading a document are
refused.

Before a generation request, a versioned `context.instructions` event preserves
the ordered documents, source text, per-file hashes and snapshot fingerprint.
An unchanged snapshot reuses its fingerprint. Project text cannot authorize
commands or patches. Native proposals retain the instructions fingerprint that
was visible when they were generated. Before dispatch, the owner rereads the
guidance and discovers scopes for `read_file`, `list_files` and `apply_patch`.
A changed fingerprint or newly discovered instruction file completes the
prepared proposal with `project_instructions_changed` and
`execution_started=false`, then supplies refreshed guidance for model review.
An invalid scoped path produces `instruction_scope_unavailable`. No tool is run
by that rejection. A globally invalid instruction document stops the run before
dispatch so it can be corrected. External editors are outside cooperative
workspace locking; this check is an observation, not filesystem isolation.

The context planner uses this explicit heuristic:

```text
prompt estimate = ceil(encoded request UTF-8 JSON bytes / 3)
                  + 64 * message count + 128 * tool count + 256
request reservation = prompt estimate + max output tokens
```

This is not exact tokenization or a proven upper bound. `context.budget` reports
`prompt_tokens_exact=null`; `--context` defaults to 8192 and must match a qualified
model profile. `--max-total-tokens` defaults to 262144 estimated reservations per
run and accepts at most 16777216. Admitted requests retain their reservations
even after error or cancellation. The direct core still owns its exact prepared
request admission. Observed usage is separately labelled as a provider report,
core observation or synthetic fixture observation.

A context or run-budget refusal yields exit 3, `run.finished.status=needs_context`
and persistent state `waiting_context`, without submitting that request. Original
messages remain in the journal, with references to large captured results in
session artifacts. Model-specific exact preflight tokenization remains to implement; real-model
context fit and compaction quality remain to qualify.

## Compact older conversation history

In a persistent session, `/compact` summarizes older history without executing
tools or requesting an ordinary agent answer. In foreground mode, use the full
session ID and its provider profile:

```sh
lie-agent run --session SESSION_ID --compact \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
```

`--compact` requires an existing session and no new prompt. Pending proposals
or uncertain effects must be completed/reconciled first; compaction cannot
dispatch them, even when tool authorization flags are present. Use `/continue`
or a separate foreground run explicitly after compaction. Creating a session
with `--auto-compact` persists opt-in automatic compaction when history exceeds
the declared context or projected-history byte limit. Without that option,
an over-budget request waits for an explicit decision.

The compactor keeps two recent complete bundles, preserves raw system/developer
messages and current user intent, and summarizes only an older complete prefix.
An assistant call and every correlated tool result form one indivisible bundle.
Current scoped project instructions are included verbatim outside compression.
Original messages/results remain in the journal; the summary is labelled data
and cannot authorize tools. A versioned projection links source/summary hashes,
covered sequence/count, model and prior projection. Source streaming can exceed
the old raw-history byte ceiling without loading the full source at once.

Summary requests use the same backend, monotonic operation counter and per-run
request/reservation budgets. Each request has at most 1024 output tokens, or the
lower configured output limit, and each retained summary is at most 32 KiB.
The model receives bounded UTF-8 source fragments and the preceding rolling
summary, with no tool catalog. A valid stop-finished text response and adapter
retirement are required. Summary text is not printed as the agent's answer.
JSONL budget, usage and retirement events distinguish `purpose=compaction`
from `purpose=agent`; `run.finished.model_requests` counts both.

Only the completed prefix projection commits. Cancellation, malformed summaries,
budget exhaustion or a transaction failure preserve the prior projection and
all originals. A new owner checks source hashes and the committed audit; missing
or damaged source/projection data is an explicit error. A lost partial summary
may require model computation again, never repetition of an external tool.
Compaction can still refuse when mandatory instructions/current intent/recent
bundles do not fit, no older complete prefix exists or the run budgets run out.
There is no silent truncation or guaranteed token saving. Real-model summary
quality, factual retention, cost and usefulness remain release qualifications.

## Native tools and permissions

Read-only tools are available by default. `--allow-write` authorizes native
patches for the invocation; `--allow-command` authorizes arbitrary commands with
the user's ordinary filesystem/network permissions. Commands use an argument
vector, no interactive stdin, a timeout and bounded combined output. A per-job
C supervisor retires the owned process tree, including adopted descendants
which create another process session, and keeps the writer lease through that
retirement after an agent crash. An interrupted dispatched tool requires
explicit reconciliation. This is not an OS sandbox. See the
[owned-job contract](../reference/AGENT.md#owned-job-tree-and-writer-lease).

Missing authorization produces exit 3 and a prepared operation. Resume the
conversation using the session ID from JSONL events or human stderr output:

```sh
build/agent/src/agent/lie-agent run \
  --workspace /absolute/project \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model \
  --session SESSION_ID --allow-write --jsonl
```

Prepared calls complete before the next model request. A dispatched call whose
result was not durably committed becomes `outcome_unknown` and is never rerun
automatically. Its workspace latch blocks other managed dispatch until explicit
reconciliation. Use the operator-report interface below to record a resolution;
the original operation is never dispatched again.

`lie-agent tools` prints native schemas. File tools use workspace-relative paths
and refuse symlinks. Reads accept UTF-8 text up to 1 MiB. Patches require the
SHA256 returned by a read, one exact match and an atomic replacement; creation
requires an absent destination. Other managed writers serialize through the
workspace latch. The content precondition is rechecked before publication;
unrelated editors do not participate in that cooperative locking protocol.
Binary command output uses base64 with an explicit encoding field.

## Large tool results and artifacts

A captured result larger than 8192 encoded JSON bytes is stored as a private
session artifact. The tool reply preserves bounded metadata such as exit code
or file SHA256 and supplies `external_result=true`, an artifact descriptor and
an explicitly incomplete preview. The descriptor's SHA256 hashes the entire
captured result JSON. A read_file reply's top-level SHA256 still identifies the
workspace file for patch preconditions; these are different hashes.

The read-only `read_artifact` tool accepts `sha256`, byte `offset` and `limit`
(1..4096). It verifies the complete object before returning the selected bytes.
Follow `next_offset`, respect `eof` and decode each page according to `encoding`
(`utf8` or `base64`), then concatenate bytes. An individual page or preview can
end within JSON syntax. Original capture ceilings still apply: file reads are
at most 1 MiB and commands retain at most 64 KiB combined output, with an
explicit truncation flag. Artifacts preserve that captured result, not unlimited
process output. Bounded artifact pages are not recursively externalized.

Inspect results without calling a model, including while the owner is alive:

```sh
lie-agent artifacts SESSION_ID --jsonl
lie-agent artifact SESSION_ID --sha256 ARTIFACT_SHA256 --offset 0 --limit 4096 --jsonl
```

The inventory reports metadata and limits; it does not claim integrity has been
checked. Range reads verify the whole file, including bytes outside the range.
Registered blobs are checked on owner recovery and before a new run. Missing
or corrupt data refuses new prompt/tool/model admission with exit 3,
`needs_storage` and `waiting_storage`. Restore the exact object and continue
explicitly. A completed tool is never rerun to recreate a lost result.

If publication/result commit fails, a durable object may remain unregistered.
An operator can inspect it explicitly; the model tool cannot use this exception:

```sh
lie-agent artifacts SESSION_ID --unregistered --jsonl
lie-agent artifact SESSION_ID --sha256 ARTIFACT_SHA256 --unregistered --jsonl
```

A reconciliation report can include optional top-level `artifact` with the
exact schema-1 descriptor from inspection. This attaches the captured data to
that operation in the same resolution transaction. The file must belong to
the session and pass full hash/size verification; a mismatch leaves the effect
unresolved. An attachment is source data, not proof that an external effect
occurred, and cannot change the report's uncertainty decision.

After stopping the session and resolving any pending/uncertain operations,
`lie-agent artifacts SESSION_ID --prune --jsonl` removes only unregistered blobs
and staging files. It does not archive them, remove registered objects or alter
original journal messages/results. The writer lock prevents pruning a live owner;
even offline, uncertain effects block cleanup. A successful receipt is also
journalled. An interrupted cleanup or failed audit may already have removed
some orphans: inspect inventory before retrying. Registered data is retained
until explicit session removal, which deletes the full settled session.

Development limits are 8 MiB per encoded result object, 8192 blob/staging files
and 1 GiB logical blob bytes per session. Ordinary tool dispatch checks room for
one maximum-size result; artifact reads remain available for retrieval. These
checks are paired with the workspace reservations above and are not filesystem
block reservations. A post-execution persistence failure
keeps dispatch uncertain and the workspace latch held. CPU qualification covers
an owned EFBIG fault and process crash, not physical disk-full or power loss.

## Reconcile an interrupted effect

Inspect the operation in its original workspace. Session IDs accept an
unambiguous prefix; reports and operation selection use full IDs:

```sh
lie-agent effects SESSION_ID --jsonl
lie-agent effects SESSION_ID --operation OPERATION_ID --jsonl
```

Without `--operation`, the command lists pending operations. Selecting an
operation also shows its completed result, including any prior resolution.
Inspection reads the journal without acquiring or replacing its writer. The
selector marks sessions that require reconciliation, including stopped owners
whose dispatched work has no durable result.

After checking the external outcome, create a JSON report using the actual
full IDs from inspection:

```json
{
  "schema": 1,
  "session": "SESSION_ID",
  "operation": "OPERATION_ID",
  "decision": "observed",
  "note": "Inspected the command output and resulting files.",
  "result": {"exit_code": 0}
}
```

| Decision | Meaning | Report result |
| --- | --- | --- |
| `observed` | Record the operator's observed outcome | Required JSON object |
| `not_applied` | Operator reports that the operation was not applied | Omit `result` |
| `accept_unknown` | Operator explicitly accepts proceeding while the external outcome stays unknown | Omit `result`; the unknown marker is retained |

The note is required, nonblank and at most 2048 UTF-8 bytes. Optional `artifact`
preserves a published captured result through the verified attachment path
described above. Reports have a
maximum of 8192 raw and encoded bytes and must be regular, non-symlink files.
Unknown fields, duplicate keys, invalid UTF-8/NUL, mismatched identities and
contradictory observed/unknown results are refused. The report is an operator
statement; lie-agent checks its contract without independently verifying the
external effect or executing its contents.

```sh
lie-agent reconcile SESSION_ID --report /absolute/path/report.json --jsonl
lie-agent effects SESSION_ID --operation OPERATION_ID --jsonl
```

The resolution, tool result correlated to the original call, audit event and
release of that operation's workspace latch commit atomically. An audit failure
rolls all of them back. The resolved row is terminal for dispatch even with
`accept_unknown`; its result preserves `outcome_unknown=true` and operator
provenance. The original intent/history remains in the journal. Repeating the
resolution is refused, and it never grants new tool permissions.

For a verified idle live owner, the CLI sends the report through its private
nonce-validated control endpoint. An unverified owner or busy session refuses
mutation. Without an owner, the CLI acquires the session writer and performs
recovery/resolution locally. A missing response may follow a committed
transaction: inspect the selected operation before retrying. Reconciliation
does not submit a model request or replay the effect. Continue the live session
with `/continue`, or resume the stopped session explicitly when ready.

The interactive equivalents are `/effects`, `/effects OPERATION_ID` and
`/reconcile REPORT_PATH`; the path after the space is consumed as data, including
embedded spaces. `/continue` can retain approval for the interrupted work. A
new user request starts a fresh invocation policy scope and cannot inherit
approval left behind by an uncertain operation.

The development journal now uses schema 3 for C-owned parent/child effects and
callback groups. An exclusive writer migrates draft-1/2 journals; read-only
inspection does not change them. Older development binaries refuse schema 3. The index,
quota database, CLI reports and JSONL envelopes keep their own schema 1.
Nested journal rows expose relation with root, parent, depth, ordinal, kind and
root_kind. Callback rows also identify their origin, callback and observed tool.
Resolve uncertain children before their parent: child resolution preserves
the workspace latch and adds no model tool message. Only the root releases
that latch. Prepared interrupted children are recorded as unexecuted failures.
Callback groups never add model tool replies; prepared callback roots are
recorded unexecuted on recovery. The product dispatcher now uses those groups
for hook/contribution SDK calls, including nested post-tool observations.
The C component and product SDK now use the same path. Missing SDK authorization
records an unexecuted child failure and ends the current root; authorize a fresh
proposal instead of replaying partially completed JavaScript. Large SDK results
use artifact envelopes and read_artifact retrieves a verified range. Proposal
hooks can call the SDK with independent C authorization and bounded callback
groups; a prepared proposal resumes without running those hooks again. See the
[journal contract](../reference/AGENT.md#nested-effect-journal-schema-3).

## Direct LIE usage

Use a composition that links a supported model provider, and provide an absolute
model path. Both persistent sessions and the explicit foreground command use
the same C backend function table:

```sh
lie-agent new --backend native --model configured-model \
  --model-path /absolute/models/model.gguf --context 8192 --chunk 2048
lie-agent run --backend native --model configured-model \
  --model-path /absolute/models/model.gguf --context 8192 --chunk 2048 \
  --prompt 'Inspect the parser' --jsonl
```

`LIE_AGENT_BACKEND` and `LIE_AGENT_MODEL_PATH` provide defaults. The native host
loads lazily when work starts, on the existing core owner thread. The selector
and an idle resumed session do not load a model. Native mode does not require
an HTTP endpoint or API key. The model stays resident between messages and
while tmux is detached. Context/chunk/output limits are checked before loading;
the core applies model-specific admission after loading.

One private per-user lease serializes native owners among lie-agent processes,
including other workspaces and state roots. It does not coordinate unrelated
inference servers, other users or repository GPU qualification leases. The
existing host/device coordination requirements still apply to development GPU
runs. Synthetic tests use a separate state-root-scoped lease and no device.

`stop` cancels/retire jobs and then closes the model. A failed close that retains
resources leaves the owner and lease alive, reports `retirement_blocked`, and
keeps its control endpoint responsive. Repeating `stop` explicitly authorizes
one retirement retry; stale process nonces cannot authorize it. The original
close error remains in the journal even when retry succeeds. Foreground native
mode also stays alive if shutdown blocks: send SIGINT or SIGTERM again to
authorize one retry. Neither path destroys a core before STOPPED or claims that
job completion unloaded the model. The terminal `native.retirement` journal
event includes `model_retired`, lease state and the eventual process exit code;
foreground JSONL emits it with `run=null` after the logical run events.

## State and results

`--state-dir` selects an absolute private directory. Defaults are
`$XDG_STATE_HOME/synapse/lie-agent` or `$HOME/.local/state/synapse/lie-agent`.
Git worktrees have separate identities; outside Git the launch directory is the
workspace. A session cannot be resumed from a different workspace.

The session journal uses development schema 3; project index and quota use
schema 1. Files are private and owned, with one writer lock per session.
This is not yet an upgrade compatibility promise.
See [ABI, state and event contracts](../reference/AGENT.md).

Exit codes: 0 completion, 1 failure, 2 invalid CLI input,
3 approval/reconciliation/context/storage decision,
130 cancellation; persistent-session stop may return 4 while retirement remains
pending. JSONL distinguishes provisional tool fragments, durable tool
results and local transport closure. HTTP closure does not prove numerical
retirement on the server.

The [actual target audit](../development/validation/agent-target161-qualification-audit-2026-10-25.json)
records exact-archive execution on Pop!_OS with private Node22.23.0/tmux3.2,
real SSH PTY disconnect/reconnect and actual private tmpfs ENOSPC recovery,
normally and with ASan/UBSan/leaks. The effect runs once across disconnect and
explicit uncertainty reconciliation. These CPU proofs do not establish original
weight inference, persistent-disk fault coverage or last-live-shell logout.

The [current CPU candidate audit](../development/validation/agent-target161-current-cpu-audit-2026-10-25.json)
adds84 normal and84 Clang sanitizer cases through recorded aggregates and
focused reruns, with mDNS disabled. Updated base/TypeScript/codemode archives
also pass exact native Pop!_OS private-prefix tests, including actual runtime
execution, tmux continuation and return to the previous development binary.
These development packages provide HTTP mode; they contain no native provider
or mDNS support. No system installation or publication has occurred.

The prepared candidate always includes system instructions, even in a project
without AGENTS.md. It requests at most one tool call per assistant response,
matching parallel_tool_calls=false, and workspace-relative file paths. The C
core continues to reject nonconforming proposals before execution. These
instructions improve clarity; model compliance still needs real-model testing.
The [native target audit](../development/validation/agent-target161-native-build-audit-2026-10-25.json)
records actual GPU generation and its failed task separately from the successful
CPU contract tests.

The development [controlled task driver](../../tools/agent-usefulness-qualification.py)
compares two C17 patch/test fixtures using individual tools and codemode.
Its original-weight entry point requires the existing lease-owning .161
coordinator's live receipt, matching nonce, binary and profile. It does not
start services or acquire GPU leases. The host supervisor retains the live
lease/device ownership checks; receipt validation does not replace them.
Separate CPU tests use a synthetic
endpoint and do not qualify model quality or savings. Every successful task
needs actual tool effects, the expected patch and an independent compiler/test
check. Timings distinguish observed backend and root-tool spans from remaining
process wall time; pure model compute and transport-only time are unavailable.
See the [driver audit](../development/validation/agent-usefulness-driver-audit-2026-10-25.json).

The [approved target followup](../development/validation/agent-target161-approved-followup-audit-2026-10-25.json)
adds a successful finite physical mDNS pilot on `.161`, observed by the C agent
and an external Wi-Fi peer. It verifies API/TXT data, no-model readiness
refusal, bounded metadata timeout and announcement withdrawal; six normal and
six sanitizer discovery/publisher tests also pass. Original-weight attempts
perform real file/compiler work and a native test, but finish at request or
time limits. They do not qualify complete task success or codemode savings.
The service is restored and all owned test work retired. Final native/SDK
packaging was still open at that earlier snapshot. The alpha1 record below
supersedes its gate status while preserving those failures.


## Alpha1 candidate acceptance

The [candidate record](LIE-AGENT-ALPHA1.md) identifies the exact versioned archives,
normal/sanitizer package consumers, eight successful strict original-weight
tasks and independent C/journal replay. The source18 real-model tmux pilot
qualifies continued work after terminal closure and same-owner reattachment.
The final version changes version/package metadata, without changing that C
execution logic; actual final native/HTTP tasks and PTY consumers pass separately.
Support is bounded to the recorded runtime-image ABI and original model profile.
