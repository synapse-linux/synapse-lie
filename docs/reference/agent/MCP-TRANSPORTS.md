<!-- SPDX-License-Identifier: MIT -->
# MCP transports and interoperability

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

## MCP stdio client component

The first-party C17 component in mcp.h/mcp.c/mcp_stdio.c implements a bounded
stdio client with the planned 2025-11-25 and 2026-07-28 profiles. Legacy mode
performs initialize/capability checks and notifications/initialized. Modern
mode discovers capabilities and supplies version/client metadata on every
request. Automatic selection probes server/discover; recognized modern errors
never trigger a legacy fallback. Only that control probe can time out or return
a legacy error and fall back to initialize. Explicit profiles never fall back.
See [2025 lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)
and [2026 versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning).

The transport maps a private duplex socket to the owned server's stdin/stdout
and captures stderr separately. Stdout is newline-delimited UTF-8 JSON-RPC,
not a diagnostics stream. Limits are 256 KiB including the delimiter per frame,
2 MiB incoming protocol data per request, 256 notifications and eight legacy
server requests per exchange. Diagnostics retain at most 64 KiB, with a
truncation flag; excess bytes are drained rather than blocking the server.
See the [stdio binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio).

One ordinary request is in flight at a time. C-generated positive request IDs
increase monotonically through the JSON-safe integer range. Partial frames,
unexpected/duplicate IDs, malformed envelopes, progress token/value errors,
flooding and unexpected EOF stop admission. A legacy server ping receives an
empty result; unsupported legacy client methods receive -32601. Modern
server-initiated JSON-RPC requests are rejected. No sampling, roots, elicitation,
Tasks or UI capability is advertised. Peer identities/instructions remain data.

The client owns protocolVersion/clientInfo/clientCapabilities and progressToken;
caller metadata cannot change profiles or advertise capabilities. Valid peer
JSON-RPC errors are terminal observations and retain a numeric error code for
normal diagnostics. Peer error text is available through explicit structured
inspection, not automatically echoed. Modern input_required is returned as
incomplete data; the component does not provide input or retry it. Unsupported
result types fail explicitly. NOT_SENT/SENT/TERMINAL describe local framing and
correlated response observation, not proof that a tool's external effect is
complete. A product wrapper must distinguish a valid complete result from an
incomplete or invalid result even after observing a terminal envelope.

Cancellation/deadline sends a best-effort notifications/cancelled and stops
admission, except for legacy initialize, which must not be cancelled. The
absolute deadline never resets on progress. Only an abandoned
initial discovery probe may be followed by legacy initialization; its late
response/progress is ignored by that recorded ID. No effectful request is
automatically retried, replayed, re-profiled or sent to a restarted process.
[Cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/cancellation),
[legacy initialize exception](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/cancellation),
[progress](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/progress).

Closing first half-closes server stdin, drains both outputs and observes the
owned supervisor. It requests TERM after 100 ms and worker escalation through
USR2 after 400 ms. An observation lasting 1800 ms returns a retained handle;
actual exit/reap is required before freeing it. The supervisor retains fd 4's
borrowed writer lease after owner death, until its complete adopted tree retires.
It closes its own stdin/stdout/fd-3 copies after starting the worker, preserving
real protocol EOF. stderr stays available for supervisor/sanitizer diagnostics.
Receipt PID identifies the supervisor; exit status mirrors the primary server.
An observed 143 following this client's non-forced SIGTERM is an expected
shutdown and returns clean retirement while retaining exit_code=143 and
termination_expected=true. A spontaneous 143 or exit 23 remains an error; no
exit code is rewritten to zero. Registry retirement events retain these flags.

agent-mcp-stdio uses an independent Python protocol oracle and actual owned
processes. It qualifies both eras/explicit profiles, non-specific legacy errors,
timed probe/late response, metadata forgery, fragmented frames, progress and
reentry refusal, diagnostics pressure, malformed/oversized traffic, cancellation,
actual exit 23, retained close and escaped descendants. An actual C-owner
SIGKILL with its supervisor frozen keeps the writer lease; resuming that owned
supervisor retires/reaps the tree before releasing it.

This raw API itself grants no tool policy. The product wrapper above supplies
explicit profiles, common registry/policy/journalling and paginated tools/list.
These component fixtures do not establish product integration, full schema or
upstream-server interoperability, inference or a completed MCP release gate.

## MCP Streamable HTTP client component

mcp_http.c implements the same raw component API using the existing libcurl
multi dependency. Each peer admits one ordinary RPC at a time. Both planned
profiles accept JSON or request-scoped SSE responses. The 2026 profile supplies
Mcp-Method and applicable Mcp-Name headers; it uses neither legacy sessions nor
GET streams. See the [2026 transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http).

Before a modern HTTP tools/call, la_mcp_tool_schema snapshots its admitted input
schema. This is header binding, not tool registration, authorization or full
JSON Schema validation. mcp_headers.c accepts x-mcp-header only on statically
reachable properties with string, safe integer or boolean values. It rejects
ambiguous paths, case-insensitive duplicate header names and invalid replacements;
a rejected replacement removes that tool's old binding. Other tools remain
bound. Unicode, control characters, surrounding whitespace and sentinel-looking
strings use the protocol's base64 envelope. Null/absent values omit the header;
an empty string emits an empty header. Bounds are 128 bound tools, 32 annotations
per tool, depth 16, 2048 visited schema nodes, 8192 bytes per value and 64 KiB
aggregate outgoing headers. Schema traversal depth is at most 32. See the
[tool annotation contract](https://modelcontextprotocol.io/specification/2026-07-28/server/tools).

The 2025 profile retains a validated session identifier, sends initialized and
acknowledges legacy server requests through separate POSTs. At most eight such
responses are pending per exchange; ping receives an empty result and unsupported
client methods receive -32601. Notification/response POSTs require empty 202
acknowledgements. An expired session stops admission without reinitialization.
Close attempts one DELETE and accepts 2xx, 404 or 405. A retry of local cleanup
does not repeat that DELETE. See the [legacy transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports).

The C URL parser admits verified HTTPS or explicit loopback HTTP, rejects URL
userinfo/fragments and disables proxying for loopback. A named environment
reference supplies an optional bounded bearer token. An absolute CA bundle path
can select private trust while hostname and certificate verification stay enabled.
Private credential/session/header copies are wiped on release; normal diagnostics
do not echo them or peer error text. Product credential provisioning, refresh
and saved profile configuration are not provided by this constructor.

Incoming frames are limited to 256 KiB and aggregate response data to 2 MiB.
Each response has at most 64 KiB of headers, 256 header lines and 8192 bytes per
line. SSE handles fragmented UTF-8 data, BOM, comments, CR/LF/CRLF and multiline
data. Wrong/duplicate IDs, malformed JSON, unsupported/ambiguous media types,
flooding and incomplete terminal responses stop admission. No redirect is
followed, no effectful request is replayed, and no Last-Event-ID resume is
attempted. Connections are fresh/non-reusable HTTP/1.1 to prevent libcurl's
stale-connection or HTTP/2 stream retry paths from replaying a tool POST.
Automatic legacy fallback is confined to a discovery control probe;
authentication failures and recognized modern errors never trigger it.

Absolute deadlines include all auxiliary response POSTs. Modern cancellation
closes the response stream; legacy cancellation additionally attempts a bounded
notifications/cancelled POST, except during initialize. Neither proves remote
work stopped. A close receipt sets remote and transport_closed, leaves exited
false and exit_code -1, and makes no remote-process retirement claim.

Legacy progress on a GET notification stream is correlated with the live
ordinary RPC, sharing its progress validation and deadline. The borrowed
ordinary pointer is cleared before retirement. Positive tokens for already
retired requests are ignored on GET because the two HTTP streams can deliver
in different orders; zero or unrelated tokens are refused. No late callback
changes an ordinary result or keeps a borrowed request alive.

agent-mcp-http uses owned loopback HTTP/TLS servers and both profiles with
JSON/SSE. It checks encoded/empty headers, per-tool binding replacement,
pre-send refusal without poisoning, server requests/acknowledgements, session
expiry, cancellation observed as an actual disconnect, malformed traffic and
redirect refusal. Temporary certificates distinguish untrusted, trusted and
wrong-host failures without changing global trust. These are independent CPU
oracles, not official-server interoperability or product registry/journal
integration. The separately qualified product wrapper supplies that integration
and tools/list pagination, data catalogs and explicit resource/prompt context.
The notification component below is separately qualified and integrated through
the live catalog path above. The declared schema/lifecycle contracts and
upstream matrix below qualify the LA08 implementation criteria. Longer
sustained-cost studies are separate from the finite real-model/target
acceptance in the alpha1 matrix.

## MCP notification stream component

The raw C API adds la_mcp_listen, la_mcp_poll, la_mcp_unlisten and
la_mcp_listen_info. One notification stream can coexist with the one ordinary
RPC. A second active listen is refused. The product registry now activates and
pumps it through the live catalog path above. Raw transport qualification and
product behavior remain separately tested; the alpha1 matrix combines the qualified profile evidence.

For 2026, subscriptions/listen owns a distinct monotonically allocated ID.
The first acknowledgement must accept a subset of the requested list-change
flags and at most 32 distinct absolute resource URIs. Subsequent messages must
carry that ID and match the accepted filter. Completion requires a complete
result with the same integer ID and subscription metadata. An initial -32601
is explicitly unsupported; malformed acknowledgements, unrelated IDs and
unrequested data fail. Peer error text is not automatically echoed. See the
[subscription pattern](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions).

Stdio multiplexes this stream on its existing owned channel; HTTP owns a
separate libcurl multi handle/transfer. Ordinary HTTP responses cannot carry
subscription data. No C thread is added. Ordinary exchanges service the live
notification channel too. Legacy stdio can receive idle notifications; legacy
HTTP opens a session-bound GET stream, with 405 recorded as unsupported.
Legacy resource URI subscriptions use subscribe/unsubscribe control RPCs.
Pings and unsupported legacy server requests retain their existing replies.
HTTP reply slots are recycled after actual acknowledgements, with at most
eight pending and a one-second acknowledgement deadline.

Poll accepts 0–50 ms of requested waiting, followed by bounded parsing: at most
2 MiB and 256 notifications per pump; stdio also limits its receive chunks.
ACK startup has one absolute deadline and optional cancellation tick. No
borrowed ordinary-request tick/context survives its return. Control activity
preserves the ordinary RPC phase and error observation. A bad stdio frame
stops channel admission; an HTTP notification-only failure closes that local
stream while leaving an otherwise valid ordinary response observable.
Authorization/session failures stop ordinary admission too.

Unlisten closes the modern HTTP stream or sends a bounded stdio cancellation.
A failed stdio cancellation write stops admission because it can leave a
partial frame. One most recently retired subscription ID is ignored for late
traffic. Legacy unsubscribe attempts allow 100 ms per accepted URI; failure
does not prove remote cleanup. Close still requires actual owned-process
retirement or local HTTP transport closure. There is no automatic reconnect,
tool replay, profile change or stream resumption.

agent-mcp-subscription qualifies both eras/transports with independent owned
CPU peers: idle delivery, delivery before a held ordinary RPC completes,
reentry refusal, ACK/filter/ID faults, graceful/abrupt endings, cancellation,
actual HTTP disconnect, late stdio data and more than eight sequential legacy
server requests. It also checks unchanged ordinary phases, auth/session loss
and request-stream rejection. These fixtures do not establish upstream-server
interoperability, product cache freshness or real-model behavior.

## Upstream MCP SDK interoperability qualification

The optional upstream tests run unmodified MCP Python SDK 1.26.0 and official
TypeScript SDK 2.3.1 protocol, codec, stdio and HTTP implementations. First-party test code
supplies domain handlers, fixed test credentials and ephemeral listeners; it
does not serialize mock MCP replies. See the
[pinned SDK](https://github.com/modelcontextprotocol/python-sdk/tree/v1.26.0).

| Profile | SDK transport | Qualified operations |
| --- | --- | --- |
| 2025-11-25 | stdio | Explicit/auto negotiation, catalogs, selected resources/prompts, progress, tool policy/results and actual process retirement. |
| 2025-11-25 | Streamable HTTP, JSON responses | Explicit/auto negotiation, catalogs/context, fixed bearer requests, progress and lost-result recovery. |
| 2025-11-25 | Streamable HTTP, SSE responses | The same paths plus actual idle notifications through GET and same-session tmux refresh. |
| 2026-07-28 | stdio, TypeScript SDK 2.3.1 | Explicit/auto discovery, catalogs, selected context, progress/results, subscriptions and actual process retirement. |
| 2026-07-28 | HTTP JSON, TypeScript SDK 2.3.1 | The same operations with actual JSON results, strict mirrored headers, SSE subscriptions, bearer requests and 401/403 refusal before inference. JSON mode deliberately drops mid-call progress, as documented by the SDK. |
| 2026-07-28 | HTTP SSE, TypeScript SDK 2.3.1 | Actual SSE results/progress, subscription delivery while idle or during a held tool call after PTY closure, and same-owner catalog refresh. |

The tests use SDK/domain code in Python 3.14 with already present dependency
payloads verified against pinned official archives. Payload file hashes and
recursive dependency requirements are checked before import. Bytecode lookup
uses a private unused prefix and writes are disabled. The qualification helper
changes no cache, installs no package and does not add Python to the C product.
Tests deliberately use a separate SDK interpreter from CTest's own Python.

agent-mcp-upstream-cli checks selected data and model-visible results, and an
actual server exit 23 after one fsynced mark. After explicit peer restart, the
unknown effect remains unknown, with one mark and no additional model request.
agent-mcp-upstream-tmux verifies idle notification delivery after PTY closure,
unchanged PID/nonce and reuse of the actual SDK session after catalog refresh.
agent-mcp-upstream-native ingests actual SDK resource data through the common
loop with the synthetic core executor. The corresponding agent-mcp-node-upstream
tests use the same product matrix against the official 2026 SDK. They also
verify actual response MIME types, required protocol/method headers and complete
result markers. HTTP401/403 at the owned credential gate sends no model/tool
request; a new explicitly corrected connection executes one tool, without
persisting the credentials. Both revisions retain an actual fsynced mutation
as unknown after server exit23, with no replay or new model request on resume.
None qualifies model inference.

The TypeScript fixture validates the full pinned server/core/zod/semver file
inventories before importing any package. Verified semver checks the actual
resolved dependency graph and Node engine requirements. NODE_OPTIONS,
NODE_PATH and NODE_COMPILE_CACHE are absent in these owned peers; no cache is
changed. The SDK's serveStdio entry owns the connection and subscription router.
Its createMcpHandler owns HTTP classification, codecs, dispatch, response streams
and the notification bus; the owned socket glue only bridges standard streams.
Modern HTTP creates a fresh SDK instance for each exchange. The test verifies
that distinction while preserving the peer process and LIE PID/nonce; stdio
keeps the same SDK instance. Qualification dependencies are test-only and are
absent from installed agent components.

These runs reproduced and repaired the requested-SIGTERM classification and
legacy progress-stream correlation described above. Detailed output retains
actual SDK process retirements alongside CTest exit codes. Raw regressions
separately distinguish requested shutdown, spontaneous 143, crash 23, live and
late progress, and invalid zero tokens under ASan/UBSan/leak detection.

SDK 2.3.0 source was acquired and hashed, but its declared httpx2>=2.10.0,
mcp-types==2.3.0 and opentelemetry-api>=1.28.0 requirements are not satisfied by
the inspected environment. That Python composition remains unqualified;
the 2026 evidence comes from the separate official TypeScript composition.
The [upstream audit](../../development/validation/agent-mcp-upstream-audit-2026-10-25.json)
records the implementation criteria separately from sustained connection and
accounting cost, real-model/target qualification and the still-open G04/G05/G09
release gates. No compatibility shim supplies either protocol matrix.
