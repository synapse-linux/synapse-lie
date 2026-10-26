<!-- SPDX-License-Identifier: MIT -->
# MCP catalog, policy and context

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

## MCP product registry and policy

The development --mcp profile is explicit, versioned and at most 64 KiB; its
path is absolute and names a regular non-symlink file. Schema 1 admits at most
eight unique configured peer IDs and 32 explicitly listed tools per peer. Each
tool policy has a remote name and read/write/command class selected by that
trusted local profile, independently of server annotations. Stdio uses an
absolute executable and at most 64 argv items/16 KiB. HTTP uses a validated
endpoint, optional named bearer reference and optional absolute CA bundle.
Profile and tool policy syntax are closed; no shell, automatic discovery or
implicit registration grants are added by opening a server.

mcp_registry.c negotiates the selected profile and enumerates tools/list and
advertised resource/template/prompt catalogs using
opaque cursors, including empty strings. It refuses cycles, duplicate names,
incomplete/malformed pages and more than 32 pages/256 descriptors per list.
All lists share a 1 MiB response budget per peer. Startup uses a shared deadline for negotiation and
enumeration. Only explicitly listed tools are considered. Invalid/unsupported
input/output schemas, task-only tools and invalid HTTP header annotations are
excluded individually; mcp.catalog records bounded rejection reasons. Other
valid registrations remain usable. The schema validator remains the declared
subset; x-mcp-header annotations are stripped only from its validation copy,
preserved in the descriptor and independently checked by the HTTP header codec.
The rules follow the official [tool](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
and [pagination contracts](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/pagination).

Aliases are m_ plus 12 SHA256 hex characters from configured peer ID/newline/tool
name, plus a bounded ASCII suffix. Alias collisions fail explicitly. ServerInfo
is not an identity authority. A pinned generation hashes profile bytes, selected
protocols, admitted descriptor hashes and rejection records. Prepared operations
retain origin, peer/name/alias, effect class, descriptor/schema-profile identity
and common MCP generation. The common registry view in registry.c combines
native, TypeScript and MCP catalogs and validates after each before_tool hook.
Model calls and managed SDK descendants use the same C effect graph, explicit
policy, project guidance, artifact admission and shared deadline/call limits.
Changing a registration rejects its prepared intent before dispatch and requires
a fresh model proposal. It never repeats a dispatched operation.

MCP replies stay inside a C-owned result envelope. Peer keys cannot forge its
outcome_unknown flag. Valid complete results, including tool execution errors,
are observed reports; supported structured outputs are checked against the
admitted output schema for successful calls. Media/resource payloads stay data
and are not fetched or rendered automatically. JSON-RPC errors, input_required,
invalid result/output contracts and missing responses after send retain unknown
outcomes conservatively. A known pre-send refusal is not an external execution.
Even an observed complete result does not independently verify an external
effect or roll it back. Large results use the common artifact path.

The session retains peers across runs and terminal detach. Notifications
invalidate catalog admission while the current response remains observable.
The live catalog path below refreshes at a safe boundary with the same peers.
A new explicit invocation/run can reopen an unavailable transport; pending
unknown effects still require reconciliation first. No server is restarted to
retry an interrupted tool.

HTTP credentials are resolved from named environment references in foreground.
Persistent launch/idle attach sends a bounded private map over nonce-checked
control IPC, not through tmux argv, a changed global environment or the journal.
An active owner refuses credential replacement. Changed maps cause a fresh peer
open at the next explicit run. Every authenticated peer open gets an opaque
credential epoch in its identity, so prior proposals cannot assume the same
account/scope after reopening. This deliberately rejects old preparations even
when a token happens to be unchanged; no bearer hash is persisted. Owner maps
and request credential strings are wiped before release. Interactive OAuth is
outside the alpha scope. The configured-credential product fault and recovery
path is qualified below.

### MCP credential rejection and recovery

An ordinary HTTP401/403 poisons its peer. Before returning, the C transport
retires its existing local notification stream and marks that watch failed.
Idle status observation cannot reconnect it. Local closure does not prove the
remote tool stopped or rolled back: a dispatched call without a valid tool
result remains outcome_unknown, including when the peer returns a valid
JSON-RPC error envelope. A successful result inside a denial HTTP status is
refused; peer error text and reflected credentials stay outside diagnostics and
the journal.

An explicit invocation, or idle attach followed by an explicit run, can supply
updated named credentials and open a new peer. That changes the opaque
credential epoch. It does not clear an uncertain effect or repeat its tool.
The operator must reconcile the existing operation separately; reconciliation
alone sends no model/tool request. A fresh user request can then use the new
peer under the normal effect policy.

agent-mcp-auth-cli and agent-mcp-auth-native check both declared protocol profiles
and both denial statuses with an already applied mutation and active watch.
The native executor is synthetic. agent-mcp-auth-tmux closes the terminal during
the held call, observes watch closure while the owner remains alive, refreshes
credentials through idle attach and verifies unchanged PID/nonce through
explicit recovery. The old mutation is observed once; the subsequent read has
a new credential epoch. State files and normal diagnostics contain neither
credential nor reflected denial text. These are independent CPU protocol
oracles, not upstream interoperability or a sustained-cost qualification.

agent-mcp-registry-cli qualifies both transports/profiles, legacy auto selection,
empty cursors, duplicate peer tool names, partial catalog rejection, independent
write/command approval, changed registrations/authenticated reopen, malformed
results, artifacts and retained uncertainty without replay. The HTTP/1.1 oracle
reproduced a hidden libcurl resend on a reused connection closing without response;
the transport now opens fresh, non-reusable HTTP/1.1 connections. The regression
requires exactly one remote mutation before and after recovery. This adds
connection/TLS overhead whose sustained cost is not qualified. See libcurl's
[fresh connection](https://curl.se/libcurl/c/CURLOPT_FRESH_CONNECT.html) and
[reuse control](https://curl.se/libcurl/c/CURLOPT_FORBID_REUSE.html).

The compiled SDK fixtures mix native file reads, TypeScript and MCP child calls;
catching a refusal/unknown outcome in JavaScript does not erase C state. The
native variant uses a synthetic executor and makes no inference claim. The tmux
fixture closes a real PTY during a remote call, retains owner PID/nonce, reuses
the peer on a second run and refreshes credentials from a third attachment while
the tmux server keeps its original environment. No token appears in its journal.
These independent CPU oracles do not close LA08/G04 or replace upstream-server
and sustained-cost qualification. The declared C
schema subset is qualified by the tests listed in the
[contract audit](../../development/validation/agent-mcp-contract-audit-2026-10-24.json).
Resource and
prompt context has its own product qualification below.

## MCP live catalogs and freshness

The registry starts one notification stream per peer for the advertised
catalogs, using modern accepted filters or legacy listChanged capabilities.
Optional watch_resources in a server entry supplies at most 32 distinct concrete
absolute resource URIs. Unsupported streams remain explicit in the report and
catalog access can still use ordinary metadata requests. No resource value is
automatically read, imported or added to conversation context by a notification.

The C owner pumps idle channels and run ticks, skipping a peer inside an ordinary
RPC; that transport already services its notification stream. Invalidation only
changes C counters/admission. It does not refresh while a tool/SDK/callback scope
is active. Refresh occurs before new run contributions, prepared-operation
identity checks, model catalog construction and explicit terminal catalog/context
access. Metadata requests retain existing pagination/deadline/byte limits.

A candidate owns all new tool/data descriptors, validators and report state.
Every peer must finish and the notification counters must remain unchanged
during the build. Publication swaps all catalogs and generation together. A
failure exposes no partial catalog; old generation/report data remain diagnostic,
admission stays closed and a later explicit access can try a complete snapshot
again with the same live connections. Active bindings and credential epochs
are not replaced by a metadata refresh. New remote tools still need an existing
trusted local policy entry.

Prepared operations compare their pinned common generation after refresh and
are rejected before dispatch if it differs. The resulting C preflight observation
permits a fresh proposal without replaying the old operation. If the catalog
changes during inference, mcp.response_superseded records the old assistant
proposal and both generations outside conversation messages/effects. Its tools
are not admitted. The next request uses the new catalog and consumes the same
run request/token budget. A notification during an effect preserves the current
result; refresh waits until that scope finishes.

Catalog snapshots use the earliest local expiry across all fetched pages/lists.
Missing or negative ttlMs is immediately stale; present TTLs must be integers.
cacheScope defaults to private and must be public/private and consistent within
each paginated list. Snapshots are always private to this registry/authentication
epoch, including public hints. Expiry is checked on access, not used as a
polling timer. Rebuild starts without cursors and retains no partially reusable
pages after an error. See the [caching specification](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching).

Status IPC and sessions --jsonl expose a compact MCP view with generation,
ready/alive, resource-cache entry/encoded-byte counts, per-peer invalidation
counters, freshness and stream state. URI
filters, descriptors and rejection lists stay outside that 4 KiB response.
If native diagnostics consume the response budget, peer details or the MCP
view can be omitted with explicit peers_omitted/mcp_status_omitted flags, keeping
owner verification available. Full reports remain in mcp.catalog events.

agent-mcp-live qualifies both eras/transports, held-call invalidation, reentrant
refresh refusal, snapshot failures, multi-peer rollback, TTL/page scopes and an
eight-peer maximum-ID/large-filter status case. CLI/tmux/native fixtures add
superseded proposals, prepared-write rejection, no background reads, same-owner
continuity and recovery of metadata errors without peer restart. The native
executor is synthetic. Sustained cost remains open; upstream interoperability
is qualified by the separate SDK matrix below. These fixtures alone do not
qualify real models or close the MCP release gate.

### Discovery freshness and capability changes

Modern discovery is private to the selected peer/protocol/profile/credential
owner. Its initial receipt time comes from the C transport; the shared cache
hint validator computes monotonic expiry for discovery, list pages and reads.
Metadata access checks both discovery and catalog expiry. No timer or idle
status request fetches discovery. Legacy initialize remains fixed for the live
connection and is never repeated by a freshness check.

At a quiescent access boundary, an expired modern discovery result is fetched
through la_mcp_discover. This control API validates versions, capabilities,
known boolean flags, optional identity/instructions and caching hints. It never
changes the selected era or retries against another protocol. Cancellation
before dispatch sends nothing. A present null resultType is invalid RPC data,
not an absent optional field; that connection cannot admit more work.
The raw mcp_info API retains opening diagnostics. The product registry stages
fresh discovery separately and publishes it with all candidate catalogs.

Capability withdrawal skips the corresponding lists and removes unavailable
registrations. Resource-watch URIs remain trusted profile data and are omitted
while that capability is absent. Returning capabilities only admit tools already
allowed by the local policy. Capability objects participate in the common
generation; receipt times, TTL/scope and self-reported identity/instructions do
not. Server instructions are not imported into conversation or permissions.
Full reports expose discovery freshness and bounded capability booleans.

Changed notification filters retire the old stream before starting its
replacement on the same peer. An unchanged filter does not reconnect an active
or failed stream. Each peer shares its existing deadline across discovery,
catalogs and stream replacement. These network controls occur with admission
closed: if another peer fails or a notification changes the candidate, none of
the new catalogs/capabilities is published. Already replaced stream state remains
observable, and a later explicit access can complete the metadata snapshot.
No model/tool request is replayed by this recovery.

agent-mcp-discovery qualifies modern stdio/HTTP transitions, freshness without
polling, stable generation on TTL-only refresh, malformed candidates, pre-send
cancellation, legacy initialization lifetime and multi-peer rollback. The real
tmux fixture adds zero-TTL refresh, capability withdrawal, same owner PID/nonce
after detach, no idle refetch and a model request without withdrawn MCP tools.
Independent CPU peers establish these C contracts, not modern upstream runtime
interoperability, sustained cost or real-model behavior. See the
[discovery specification](https://modelcontextprotocol.io/specification/2026-07-28/server/discover).

## MCP resource and prompt context

The application-facing catalog includes resources/list, resources/templates/list
and prompts/list when the peer advertises the corresponding capability. All
use the same bounded opaque pagination, empty-cursor handling, duplicate identity
checks, deadline and aggregate catalog budget as tools/list. A peer with no tool
capability is valid with an empty configured tool list. An initial -32601 for
the optional template-list operation is represented as an empty template list;
other required advertised list failures stop startup. Resource/template/prompt
descriptors participate in the pinned generation, including authenticated epochs
even when no tool is registered. See the official
[resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources),
[prompt contract](https://modelcontextprotocol.io/specification/2025-11-25/server/prompts)
and [modern SDK prompt semantics](https://py.sdk.modelcontextprotocol.io/servers/prompts/).

The foreground mcp-catalog command opens only explicitly configured peers and
prints those data catalogs without creating a model host/request. The regular
run/new --mcp-context option names an absolute regular non-symlink selection
file, at most 64 KiB, and requires a new user prompt. Selection schema 1 admits
at most eight resources and eight prompts. Every entry names its configured
peer and exact URI or prompt name; prompt arguments are declared, bounded strings,
with no unknown names or omitted required arguments. The core preflights the
whole batch before any resources/read or prompts/get. An explicit resource URI
can be concrete without appearing in resources/list, supporting template-derived
resources. No local file/web fallback, link dereference, URI normalization or
automatic template expansion is performed.

mcp_data.c validates descriptor/content shapes, absolute URI schemes and bounded
strings. Resource payloads contain exactly one text or blob. Binary/image/audio
base64 has a valid alphabet, length, padding and canonical unused bits. MIME
metadata is bounded and control-free. Prompt messages allow user/assistant roles
and supported text/media/resource content; other roles are refused. Those remote
roles remain labels in a C-owned JSON data bundle, never actual conversation
roles, tool calls, instructions or grants. The same content checks also apply
to MCP tool results before their effect observation can commit.

The selection uses one absolute batch deadline, capped by each peer's timeout,
and at most 1 MiB of result data. A complete bundle includes peer, requested
URI/name/arguments, selected protocol, generation and SHA256 of each result.
mcp_context.c checks pending tool effects and reserves conservative journal
headroom before publishing mcp.context.started. After all responses validate,
one labelled user-data message and mcp.context.committed receipt commit in one
SQLite transaction. The receipt binds a unique import ID, selection/bundle
hashes and message bytes. JSONL commit observation is emitted only afterwards.
Failure/rollback records mcp.context.failed where storage permits and publishes
no partial reference message. SIGINT returns 130. These are read-only application
data operations, with audit IDs separate from model/SDK effect rows; they create
no fake model tool responses or callback groups and have no automatic retry.

### Resource result cache

The registry retains at most sixteen validated resources/read results and
1 MiB of combined encoded result/URI bytes, plus bounded JSON/entry overhead.
The key is the exact requested URI and peer; method, protocol, profile and
credential context are fixed by the owning registry. No continuation inputs
are admitted by the selection contract. Nothing is shared across registries,
owners or authorization epochs, including entries marked public. Cache entries
are memory-only and retire with their owner; this adds no disk data or archive.

TTL starts when the response completes, and hits retain the original receipt
time. Missing/negative/zero TTL is immediately stale; malformed TTL/scope rejects
the response. Scope defaults to private. Lookup removes expired entries without
background reads or stale-on-error fallback. FIFO eviction enforces both bounds.
Each notification invalidates that peer's reads. Catalog rebuilds, dispatched
tool calls and failed/cancelled context batches discard cached reads. C copies
both admitted and returned JSON, so caller mutation cannot change stored data.
Cache hits still check cancellation, the batch deadline and registry admission;
the context scope prevents a reentrant refresh from replacing its bindings.

Each bundle item records observation.source as peer or owner_cache and age_ms;
result_sha256 still hashes the original peer result, with unchanged cache hints.
The journal commits this provenance with the same labelled data message. Prompts
and tools always make their own requests. agent-mcp-cache checks both protocol
eras/transports, exact keys and peer separation, owner/credential replacement,
TTL and invalidation, malformed responses, independent copies and both bounds.
The context tmux fixture verifies a cached resource and a fresh prompt after
terminal closure, with no additional model request. This is CPU interoperability
evidence; sustained memory/cost and real-model usefulness remain unqualified.

Conversation data stays inline below the existing structured-message limit.
The ordinary request projection, estimated token budget and compaction source
history include it; excess context refuses model dispatch rather than truncating
the selected data. Actual model quality, exact token preflight and cost remain
separate qualifications. A persistent new-session profile snapshots its initial
selection; the owner consumes that request alongside autostart before fetching.
Later resume never refetches it automatically. /mcp-catalog inspects the live
owner's catalog; /mcp-context FILE commits another explicit selection without
starting a model. Both require settled tools and the existing private credential
and peer lifetime rules. Terminal close preserves the owner and in-flight read.

agent-mcp-context-cli checks both protocol eras/transports, resource-only peers,
all paginated catalogs, Unicode mirrored URI headers, prompt argument preflight,
malformed/incomplete and binary payloads, role refusal, cancellation, transaction
rollback and context-budget refusal before model dispatch. Native-core synthetic
and real tmux/PTY variants cover common-loop ingestion, actual terminal closure,
explicit terminal selection and resume without refetching. These independent
CPU oracles qualify their C contracts; the separate SDK matrix below supplies
upstream interoperability evidence. Longer sustained-cost studies remain separate; G04 acceptance is recorded
against the declared profiles in the alpha1 matrix. Credential recovery and live catalog qualification are
described separately above.
