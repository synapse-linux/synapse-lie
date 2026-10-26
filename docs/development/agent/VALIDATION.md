<!-- SPDX-License-Identifier: MIT -->
# Qualification and historical test compositions

[Current alpha acceptance](../../guides/LIE-AGENT-ALPHA1.md) is authoritative
for supported artifacts. This page preserves development compositions and
failed attempts; their test counts refer to their recorded source, not a
fresh full-suite run on every later revision. No new tests were run for the
documentation reorganization. See the [audit index](../validation/README.md)
and the [dated implementation history](HISTORY.md).

## Optional upstream SDK qualification

The independent fixtures are supplemented by actual MCP Python SDK 1.26.0
servers, using unmodified upstream protocol/transport code and owned domain
handlers. The 2025 matrix covers stdio, Streamable HTTP JSON/SSE, explicit and
automatic negotiation, selected context, progress, interrupted writes and real
tmux continuity. The direct-core variant still uses a synthetic executor.

This optional test setup requires already available isolated payload roots and
a Python interpreter satisfying their requirements. The
[verification helper](../../../tools/agent-mcp-qualification.py) compares those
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

The [recorded resource audit](../validation/agent-resource-qualification-audit-2026-10-25.json)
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

The [policy](../../../tests/agent/resource_qualification.json) records context,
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

## Target qualification history

The [actual target audit](../validation/agent-target161-qualification-audit-2026-10-25.json)
records exact-archive execution on Pop!_OS with private Node22.23.0/tmux3.2,
real SSH PTY disconnect/reconnect and actual private tmpfs ENOSPC recovery,
normally and with ASan/UBSan/leaks. The effect runs once across disconnect and
explicit uncertainty reconciliation. These CPU proofs do not establish original
weight inference, persistent-disk fault coverage or last-live-shell logout.

The [current CPU candidate audit](../validation/agent-target161-current-cpu-audit-2026-10-25.json)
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
The [native target audit](../validation/agent-target161-native-build-audit-2026-10-25.json)
records actual GPU generation and its failed task separately from the successful
CPU contract tests.

The development [controlled task driver](../../../tools/agent-usefulness-qualification.py)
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
See the [driver audit](../validation/agent-usefulness-driver-audit-2026-10-25.json).

The [approved target followup](../validation/agent-target161-approved-followup-audit-2026-10-25.json)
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

The [candidate record](../../guides/LIE-AGENT-ALPHA1.md) identifies the exact versioned archives,
normal/sanitizer package consumers, eight successful strict original-weight
tasks and independent C/journal replay. The source18 real-model tmux pilot
qualifies continued work after terminal closure and same-owner reattachment.
The final version changes version/package metadata, without changing that C
execution logic; actual final native/HTTP tasks and PTY consumers pass separately.
Support is bounded to the recorded runtime-image ABI and original model profile.

## Target CPU and task measurement history

The [current CPU target qualification](../validation/agent-target161-current-cpu-audit-2026-10-25.json)
records84 normal and84 sanitizer cases across aggregates and focused reruns,
plus exact native Pop!_OS tests of the updated CPU-only component archives.
This adds no original-weight, physical LAN or published-schema compatibility
claim and changes no ABI or durable-state version.

The G09 qualification wrapper separately timestamps received JSONL lines with
a monotonic clock. Those timestamps are not new product event fields.
Its context.budget-to-backend.closed interval includes transport, protocol and
journal work. Its tool.started-to-tool.finished interval includes nested
codemode work; nested intervals are retained as journal evidence and are not
added twice. Residual process wall includes startup and shutdown and is not
pure C agent overhead. Provider usage retains its provenance; reasoning/cache
counts are not added again to prompt/completion totals. Synthetic-controller
results never establish original-weight task quality or numerical speedup.

The [subsequent target followup](../validation/agent-target161-approved-followup-audit-2026-10-25.json)
closes finite physical discovery/withdrawal G06. Its real-model task failures
retain raw streams, usage and journals: a successful patch/compiler/test
sequence without completed run status remains a failed task. Deadline cases
with no final provider observation retain unavailable usage/exit fields;
partial observations are not zero-cost completions. The measuring fixture now
requests only read/patch/compile/test/final, preserving the same eight-request
cap and effect oracle. No product ABI, durable-state or metrics version changes.
