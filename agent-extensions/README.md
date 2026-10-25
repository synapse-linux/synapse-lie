<!-- SPDX-License-Identifier: MIT -->
# Trusted plugin runner component

This directory contains the typed SDK, Node runner and TypeScript examples for
the first lie-agent alpha. The development CLI now loads explicit trusted
profiles, validates registrations and arguments in C, applies before_tool hooks
and dispatches top-level plugin tools through the common policy/journal. A tmux
owner keeps its plugin instances across runs and terminal closure. SDK nesting
now uses C-owned child effects. All hook/contribution/session data paths are
integrated. Hook/contribution SDK scopes now use typed C effect groups; finite lifecycle/resource and package acceptance is recorded in the
[alpha1 candidate matrix](../docs/guides/LIE-AGENT-ALPHA1.md).

The SDK exposes tool definitions, four ordered request/tool hooks, prompt and
context contributions, session events and cleanup. The C owner chooses operation
order and deadlines. A runner instance captures tool/hook callback identities at
load, so a later mutation of the plugin export cannot replace a registration.
The reference plugin reads through context.tools.call rather than accessing the
filesystem itself. The component test callback records calls without executing
them. Separate product fixtures execute native and plugin tools through C
authorization and durable parent/child effects, including same-instance calls.

## Offline build

The development profile pins Node 22.23.0 and TypeScript 5.9.3. The package lock
records the official compiler archive integrity. The runner itself uses Node
built-ins and has no third-party runtime package dependencies. Build with an
already provisioned compiler; this command installs and downloads nothing:

```sh
node agent-extensions/build.mjs /absolute/typescript/lib/tsc.js /absolute/output
```

The output contains JavaScript, SDK declarations and both example manifests.
The build refuses a mismatched compiler or Node version. Source TypeScript is
never executed with type stripping as a substitute for strict compilation.
The runner reads only compiled .js/.mjs entries. Manifest dependencies use exact
versions and must already resolve beside the plugin package; missing or
mismatched packages fail before registration. No dependency is downloaded during
an operation. The alpha1 candidate retains these pins and its package/qualification record
identifies the final artifacts and external runtime support.

## Development product profile

The text-statistics example uses the currently integrated product API. Create an
explicit profile with absolute paths:

```json
{
  "schema": 1,
  "node": "/absolute/node-22.23.0",
  "runner": "/absolute/agent-extensions/runner.mjs",
  "plugins": ["/absolute/output/examples/text-statistics/manifest.json"],
  "timeout_ms": 5000
}
```

```sh
lie-agent run --plugins /absolute/plugins.json \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model \
  --prompt 'Measure the text: one two'
```

Use the same --plugins option with new for a persistent session. The profile is
saved with the session; foreground --session continuation inherits it unless
another profile is explicitly supplied. Registration completes before model
admission. C independently hashes manifest/entry files, verifies hello identity
and accepts only its declared schema profile. Tool names are
`p_<first 12 hex SHA256 of plugin id>_<local name>`, at most 63 ASCII bytes.
Alias collisions and duplicate plugin IDs refuse loading.

before_tool runs once before the transformed intent is committed beside the
original assistant turn. C validates each returned proposal, derives read/write/
command policy from the final registration and checks user authorization.
Approval does not rerun hooks. A changed pipeline/registration rejects prepared
work without dispatch and returns it to model review. A failed runner retires
before an owner can accept reconciliation.

The product now invokes all four hooks, prompt/context contributions, session
observations and cleanup. The compiled workspace-audit example is qualified in
the actual C CLI. All four hooks and prompt/context callbacks can use managed
SDK calls. C creates a group lazily on the first call, validates and authorizes
every child and preserves uncertainty across interruption. Pure callbacks need
no group. Session notifications and cleanup keep their SDK-free lifecycle.

before_request projects messages through C syntax/bundle validation before token
reservation. after_request projects the retired response, keeping the original
provider result in the journal; transformed tool proposals still require C
schema checks and authorization. prompt runs once per run and context before
each normal/compaction request. Contributions are labelled data and count
toward the request budget.

after_tool runs after the observed result/artifact commit. Its name is immutable;
its result becomes an annotated view, never a replacement for the observed
effect. A durable queue publishes changed views only after the complete tool
bundle settles. Continuation flushes the queue without replaying a callback or
tool. Identity hooks add no annotation message. Session events are
session.started, run.started, run.finishing and session.stopping; detach/attach
preserves the same loaded instance. See the
[callback profile](../docs/reference/AGENT.md#callback-data-and-lifecycle-profile)
for byte/count bounds, audit/stream events and current scope limits.

The [C nested journal component](../docs/reference/AGENT.md#nested-effect-journal-schema-3)
now owns parent/child transactions, a shared root latch and bottom-up crash
reconciliation. Product tool bodies, hooks and prompt/context contributions now
pass context.tools.call to this path. Callback groups never add model tool
messages; an after_tool group observes its completed tool through a separate
link and leaves the original result intact.
C checks schemas/registrations, runs before_tool, checks final policy/project
guidance and admits storage before dispatch. Calls address native names or
stable plugin aliases, including the caller's own instance. Parent classes
grant no child permission. The root shares its deadline, maximum 64 descendants
and depth 8 across instances.

SDK returns native result objects or plugin value envelopes. Large results
return artifact envelopes; read_artifact retrieves a verified registered range.
A core refusal stops further SDK admission even when JavaScript catches it.
Authorize a fresh proposal; the runtime does not replay partially executed
JavaScript for an SDK approval. Child uncertainty forces root uncertainty and
bottom-up operator reconciliation after actual retirement.

## Process contract

The C supervisor in [runner.h](../src/agent/runner.h) starts an explicitly named
absolute executable in an absolute workspace through the first-party
lie-agent-child executable beside the host binary, without a shell. A private
socketpair on child fd 3 carries newline-delimited JSON; stdout/stderr are bounded
diagnostics. [The protocol reference](../docs/reference/AGENT.md#trusted-plugin-runner-component)
defines frames, limits and retirement. Spawn is distinct from readiness. The
hello operation returns plugin identity/version, entry/manifest hashes, tool
metadata, hooks and required nested_operations=1. A runner lacking that
capability is refused before model submission. Those two hashes identify the files observed
during loading, not a verified immutable dependency graph.

SDK calls have the current parent operation ID and a lifetime-monotonic nested
ID. They are rejected after their scope ends and settle before the operation's
final response even when the plugin omitted await. Errors poison further C
admission; operations are never replayed automatically. Plugin failure or a
deadline does not by itself prove process retirement: C requests tree retirement,
waits for the actual supervisor exit and preserves a handle if observation is pending.
The helper mirrors the primary exit after reaping adopted descendants. It keeps
the inherited session writer lease while retiring the tree even after the C
owner dies, independently of a busy JavaScript event loop. fd 4 holds that lease;
it carries no database connection or model/device handle. See the
[lifetime contract](../docs/reference/AGENT.md#owned-job-tree-and-writer-lease).
Cleanup errors and the actual exit code are reported separately.

Initial plugins are trusted. The Node process can access the operating system
directly, so process separation is fault management, not a security sandbox.
Top-level and nested SDK product dispatch use C policy and the journal.
SDK types and the Node
metadata checks do not replace C validation. No MCP server or model inference
runs in the runner itself.

## Qualification

Configure the pinned tools explicitly:

```sh
cmake -S . -B build/agent -DLIE_AGENT_ONLY=ON \
  -DLIE_AGENT_NODE_TEST_BINARY=/absolute/node \
  -DLIE_AGENT_TYPESCRIPT_COMPILER=/absolute/typescript/lib/tsc.js
cmake --build build/agent
ctest --test-dir build/agent -R '^agent-(runner-protocol$|plugin-runner$|schema$|extensions-|sdk-|callback)' --output-on-failure
```

The protocol fixture starts actual owned children and covers malformed/fragmented
frames, response identity, nesting correlation/limits, log floods, cancellation,
ignored SIGTERM, descendant cleanup and actual exit/reap. The plugin fixture
strictly compiles TypeScript, runs the resulting JavaScript through C/Node, checks
type errors, dependencies, callbacks, contributions, registration identity,
stale contexts, unawaited SDK work, runner crash, CPU-busy timeout and cleanup
failure. These checks pass with C ASan/UBSan/leak detection as well. They establish
neither complete product SDK integration nor real-model behavior. Product
fixtures additionally cover C schema checks, post-proposal policy, pinned intent
recovery, terminal failure versus uncertainty, the native CPU fixture path and
module state across terminal closure and multiple runs. SDK product fixtures
also execute same/cross-instance children through C policy/journalling, shared
deadlines/budgets, artifacts and bottom-up reconciliation without replay.
