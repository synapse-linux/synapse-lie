<!-- SPDX-License-Identifier: MIT -->
# Backend ABI and ownership

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

## Build composition

`LIE_AGENT_BACKEND=REMOTE|NATIVE` is a CMake cache setting, fixed for the binary.
REMOTE contains `http_backend.c` and does not link the inference core/provider.
NATIVE contains `native_backend.c` and never constructs an HTTP inference fallback.
Network support for MCP, discovery and local observation is independent.
The C function table stays common. `--backend` and the old environment override
are rejected. Installed metadata and `--build-info` expose the actual composition.

## Backend ABI 1

[`lie/agent/backend.h`](../../../include/lie/agent/backend.h) defines ABI version,
struct size, opaque adapter context and C function pointers. Admission is
asynchronous. The owner progresses the backend, borrows an event with `next`
and releases it exactly once. `close` refuses active operations, pending events
or loans. Wrong-operation cancellation cannot cancel a later operation.
Pointers and struct layouts never cross the wire.
Accepted operation IDs are nonzero and strictly increase within an adapter
lifetime. Reusing an ID is rejected. A session-owned adapter keeps its counter
across runs; the agent loop borrows it without closing the host's transport.

HTTP uses the [libcurl multi API](https://curl.se/libcurl/c/libcurl-multi.html).
Its capability flags cover text, tools, reasoning and usage. It does not
advertise numerical retirement. `RETIRED` reports `scope=local_transport` and
`remote_retired=null`. A direct adapter must expose only capabilities established
by the LIE core/provider and retain their retirement semantics.

The internal `la_native_backend` binds a borrowed `lie_core` to this function
table. JSON is validated and normalized with the existing LIE chat parser;
successful core admission owns an independent copy. Loading and queue admission
are progressed without calling a numerical provider on the agent thread. At
most one agent event is pending or borrowed; a semantic core loan stays held
until the agent releases its corresponding event. Progress never grants output
credits while that event remains borrowed. Text, reasoning and validated whole
calls are bounded to 4 MiB in aggregate; provisional calls are never executable.

The native adapter emits usage and an executable turn only after `TURN_END`
confirms `info.retired`. Cancellation drains to the same boundary. `RETIRED`
uses `scope=native_job`, `job_retired=true`, `model_retired=false`: the model
belongs to the host and is outside this adapter's retirement scope. Cancellation
before core submission reports `scope=native_admission`, `job_submitted=false`.
Closing the adapter never stops or destroys the core. The host must observe
core retirement, handle retained-close failures and wait for STOPPED before
destroying it. Current CPU fixtures prove these contracts and a read-tool loop;
the model-owning host/CLI paths are separately covered by synthetic fixtures.

The host binds the function table once and retains its operation counter across
messages. Its model startup and numeric operations stay on the existing owner.
The private `/tmp/lie-agent-UID/native-device.lock` lease is shared by native
agent hosts for that user across workspaces/state roots; it does not reserve a
device against other programs or users. Test executors have an isolated,
state-root-scoped fixture lease. No product runtime option selects a fixture.
A REMOTE composition rejects native model paths. A NATIVE composition without a
linked provider reports unavailable and never substitutes remote or synthetic output.

Native session profiles add `backend=native`, `model_path`, `context_tokens` and
`prefill_chunk` to development config schema 1. Profiles must explicitly record
`http` or `native` matching the compiled variant. A stored identity cannot switch
adapters; a mismatch is refused before running or changing the profile. Model creation is lazy at the first run, not session inspection or
resume. The live control response exposes a `native` projection of core state,
operation count, lease and retirement observations. Its retained-model/sequence
fields describe failed owner retirement, not a count of ordinary loaded models.
On shutdown the adapter is closed after its final job/event loan is released;
the host requests stop and waits for the actual core state. Retained handles
keep both ownership locks and the control endpoint. Repeating a nonce-validated
stop admits one owner-thread retirement retry. Foreground ownership instead
accepts an additional SIGINT/SIGTERM to authorize one retry. No timer retries a
failed model close. Original lifecycle errors survive successful retirement,
which produces a failure process exit code even after resources are released.

The HTTP input buffer is 256 KiB with pause/resume. At most eight semantic events
are queued; progression stops while an event is borrowed. JSON/SSE lines,
frames, aggregate output and individual messages have a 4 MiB ceiling. The
shared C17 JSON parser validates decoded duplicate keys, UTF-8, escapes, depth
and work budgets before json-c materialization. Executable calls require a
valid turn boundary and `[DONE]`; incomplete calls fail. Every native call in
a turn is schema-checked before any call is dispatched.

The native schema profile supports closed objects, arrays, strings and integers
with required, size and range constraints. External plugin/MCP schema
registration remains to implement and qualify; unknown schemas are not
silently accepted by the native-only validator.
