<!-- SPDX-License-Identifier: MIT -->
# Agent ABI, state and event contracts

These describe the development implementation. The
[plan](../development/SYNAPSE-LIE-AGENT-PLAN.md) retains the full first-release
scope; current CPU fixtures do not close its real-model or deployment gates.


The [alpha1 candidate matrix](../guides/LIE-AGENT-ALPHA1.md) is the current
release-acceptance record. Component fixture scopes below remain distinct from
original-weight tasks, physical LAN, finite resource and archive acceptance.

## Session-owned codemode provider

[codemode.h](../../src/agent/codemode.h) defines the C owner, admission,
registration, execution and retirement interface. The explicit --codemode profile
requires schema/node/host/runtime_manifest/timeout_ms and permits the optional
root_tools string: all (default) or codemode. The latter advertises and accepts
only codemode at the model root; nested native, plugin and MCP calls retain the
complete registry and its authorization checks. The gateway description includes
the complete nested schemas/descriptions as metadata, counted in the context
budget; native results retain their direct JSON fields. This selection is covered by
the profile's contract hash. Schema is integer 1,
timeout is integer 1000..65000 ms, and configuration files use bounded regular
canonical absolute paths. See the [runtime guide](../../agent-codemode/README.md)
for runtime pins and profile syntax. C hashes the profile, host, adjacent
runtime.json and qualification manifest and incorporates their generation into
the shared registry identity. The hello reply must agree with those hashes,
versions and limits. Changed metadata refuses pre-dispatch use until an explicit
new invocation reopens the provider. The Node host separately rechecks payload
inventories before every execution.

The registered codemode tool accepts exactly {code:string}, at most 32768 UTF-8
bytes. Its read wrapper classification does not authorize any child effect.
The C tool projection includes at most 1024 names, bounded descriptions and a
128 KiB encoded metadata budget, excluding codemode itself. Names are never
silently removed to fit. Each child uses the existing SDK dispatcher and durable
effect edges, including registration/schema checks, scoped instructions, hooks,
post-hook authorization and common budgets. VM calls serialize; nested worker
reentry is refused. No script-supplied result can clear C-owned uncertainty or
override a refusal.

One Node host belongs to the session; every script gets a fresh QuickJS worker.
The result contract requires typed retirement flags and matching positive
cumulative worker start/exit counts. The wrapper waits for transmitted C calls
and actual worker exit. A missing/invalid result after dispatch marks the
wrapper uncertain and retires the owned process tree; it does not restart the
operation. codemode.retirement records actual PID/exit/cleanup/termination data.
A cancelled native child can have an observed exit_code 143 while the wrapper
whose result was lost remains outcome_unknown. The journal retains both facts.
Known script errors permit a fresh execution after retirement. A stopped owner's
resume does not automatically execute the old script; attach preserves its
existing process. The 32 MiB limit covers QuickJS heap, with additional Node/WASM
overhead still subject to release cost qualification.

CPU product fixtures use actual pinned Pi/QuickJS, compiled TypeScript and owned
MCP/model endpoints. They qualify common registry/journal paths in HTTP,
synthetic native and real tmux compositions, not original-weight inference or
the complete first-release target/fault/cost gates.

### Installed codemode component and private profiles

The optional lie-agent-codemode component stages unchanged qualified payloads,
the first-party host/configuration utility and the reviewed upstream notices.
The build-only Python stager accepts canonical regular inputs, validates the
original two archive/file-inventory pins and every payload byte before output,
and refuses an incomplete or mismatched notice inventory. Its limits are
512 files per package, 16 MiB per payload file and 64 MiB total runtime bytes.
The installed payloads.json stores relative node_modules roots; source cache
roots and generated user profiles are absent from the distributed component.
Installation requires the owned build-completion marker; a failed/unfinished
stage cannot silently become an installable component.

The explicit Node configure.mjs utility checks the pinned Node version and
installed payloads before creating a new private directory. Paths must be
canonical and absolute; an existing directory or symlink refuses. It creates
mode 0700 directory and exclusively created mode 0600 runtime.json/codemode.json
files, each at most 64 KiB. File and directory fsync precede success output.
Failure cleanup unlinks only recorded file inodes; no existing profile is
overwritten. No payload module is imported by this configuration operation.

The generated profile retains the existing five-field C contract and fixes
actual canonical installed roots. Moving an installation does not retarget a
saved session; create a new profile explicitly. Product fixtures execute actual
QuickJS from the extracted prefix with C/compiled-TypeScript children, reject
altered payloads or missing Node before model requests, and stop/resume through
tmux between prefixes without replay. The source notice inventory records its
toolchain inference separately; these proofs do not reproduce/attest upstream
WASM builds or qualify the target's complete external runtime inventory.

Owner-loss product cases compare the Node/command/supervisor fd 4 identities
with the session writer lock and kill the actual C owner. In foreground HTTP
and synthetic native paths, frozen supervisors allow separate command and
codemode-host retirement barriers: recovery stays refused after the command
branch exits while the Node host remains stopped. The final supervisor does
not release the last lease until the host and its QuickJS worker threads exit.

The tmux case closes its PTY first and preserves the actual terminal/root and
child exit signals. Orphaned process groups may receive HUP/CONT, so this case
observes natural cleanup instead of assuming stopped groups remain stopped.
A racing resume may succeed only after every old process has exited. It
creates a new owner nonce, recovers both dispatched operations as unknown and
sends no model/tool request. Reconciliation proceeds child before parent; an
accepted unknown wrapper keeps its explicit uncertainty flag. Only a new user
request executes the subsequent read. The original command counter stays one.

## Server publication boundary

The [server publication contract](../MDNS-DISCOVERY.md) uses an optional
LIE-owned opaque publisher. SDK types stay in `mdns_publisher.c`. Both listeners
must be listening before SDK acquisition. Shutdown and worker startup failure
withdraw before generic libuv closure; the wrapper survives until its timer's
close callback. A runtime SDK failure deactivates publication without freeing
the server's retained wrapper or fabricating an API failure. The API readiness
route reads the shared core state separately from publication. The agent's
metadata probe can consume it without transferring inference credentials.

## Finite discovery directory and metadata probe

[discovery.h](../../src/agent/discovery.h) owns the observation/provider contract;
upstream types stay inside [discovery_mdns.c](../../src/agent/discovery_mdns.c).
The optional composition links libsynapse-mdns API/ABI 1 and refuses a runtime
major mismatch before browse. A disabled composition reports not_configured
rather than empty success. Neither starts or configures Avahi.

Borrowed callbacks become bounded owned copies. Text must be complete UTF-8
without NUL/control bytes. The service type, nonzero port, positive interface,
numeric address and complete TXT contract are checked. api=1 and protocol=http
must each occur exactly once. Unknown opaque entries are discarded; malformed,
truncated or over-limit TXT and multicast/unspecified endpoints are refused.
Limits are 16384 raw TXT bytes/256 entries, 512 observations and 128 directory
records. A full directory evicts only its oldest unobserved record. It stops
admission when all retained records were seen in that pass.

IDs hash the ASCII-folded DNS instance/domain, normalized address, interface,
family and port; they identify observations, not authenticated servers. Results
sort by ID. Hostnames are display data; probe URLs use numeric addresses and
numeric IPv6 link-local scopes. Snapshot schema 1 carries generation, poll
window, local timestamps, availability, partial/reason and bounded counters.
resolver_failures saturates at 512 with an explicit saturation flag. Peer
seen/stale describes the latest pass; identity_verified is false, while
connected/ready are unknown. Failed/partial scans preserve validated old data
and never alter application connections. There is no durable cross-process
directory, continuous watch, removal notification or TTL claim. SDK client
setup precedes its finite poll window.

Explicit 12..64 lowercase hexadecimal peer prefixes must resolve uniquely.
The metadata probe sends only GET /health/ready and GET /v1/models, sharing a
1..10000 ms network deadline. It sends no authorization/cookie, uses no proxy,
follows no redirect and never uses response-supplied URLs. Each response is
limited to 16 KiB headers/64 KiB body and the common strict JSON parser.
Readiness accepts HTTP200/UP or HTTP503/OUT_OF_SERVICE; otherwise it is unknown.
The catalog subset accepts at most 128 bounded nonempty model IDs. That is
metadata validation, not full protocol/inference or identity qualification.
Errors expose fixed reasons and HTTP/complete flags instead of raw bodies.

agent-discovery uses independent borrowed C vectors; agent-discovery-sdk-abi
calls the actual linked SDK's side-effect-free version entry point. The CLI
fixture uses the same launcher with a test-only link wrapper and owned HTTP
peers. The production binary has no fixture selector. SDK-disabled real
binaries are checked separately. The [guide](../guides/LIE-AGENT.md#finite-lie-discovery)
states the available commands and remaining physical LAN qualification.

## Selected discovery connection

`la_discovery_choose` performs a fresh bounded scan and metadata probe. It
requires an explicit model, readiness true and an exact valid catalog match.
It copies a `la_discovery_choice`: 64-digit observation ID, canonical numeric
HTTP endpoint, model, wall-clock observation/probe times, partial flag and
credential-authorized flag. It never promotes metadata into identity or
inference qualification. The requested model remains explicit.

The saved selection object has exactly eleven fields: schema=1, source=mdns,
peer_id, endpoint, model, observed_ms, probed_ms, scan_partial, credential_mode,
identity_verified=false and inference_qualified=false. credential_mode is
none or named_environment. Endpoint parsing admits only canonical numeric
IPv4/IPv6 URLs for /v1/chat/completions, nonzero ports and required numeric
link-local interface scopes. It rejects DNS names, credentials in URLs,
queries/fragments, unsupported schemas and embedded NULs. The saved profile's
endpoint/model/credential reference must match that choice.

The CLI associates no ambient key with a discovered peer. An explicit
--api-key-env reference is stored in the ordinary profile; empty means no key.
The HTTP run path enforces this choice even if a caller supplies an API key.
The owner rejects a nonempty credential IPC update when no reference was
bound. MCP credentials remain independently configured.

Profile and discovery.selected receipt commit in one transaction before
dispatch. Fresh selection applies only to new foreground or persistent
sessions, including New inside the project selector. Existing sessions cannot
be retargeted with --peer; foreground resume restores the saved connection and
refuses conflicting explicit overrides. Attach/resume neither browses nor
probes. A lost announcement does not close a healthy connection. The selected
HTTP adapter bypasses proxies, follows no redirects and uses fresh,
nonreusable HTTP/1.1 connections. An HTTP failure chooses no replacement peer.

agent-discovery-selection covers the saved-schema and numeric URL parser.
agent-discovery-connect and agent-discovery-connect-tmux use the actual C CLI,
controlled SDK observations, an owned ephemeral HTTP provider and real tmux.
The fixture verifies the common native-tool loop, named/absent credentials,
durable recovery, corrupted profiles, selector behavior and refusal of
unbound credential updates. This is CPU product evidence, with no Avahi/LAN
interoperability or real-model inference claim.

## Trusted plugin runner component

The C17 supervisor interface is [runner.h](../../src/agent/runner.h), with the
typed SDK and examples in [agent-extensions](../../agent-extensions/README.md).
The product connects top-level and SDK child calls to C policy and the
parent/child journal. The component callback only records invocations; separate
product fixtures execute real native tools through this C path.

Spawn takes an absolute executable argv and absolute workspace. posix_spawn
starts the first-party C17 lie-agent-child supervisor from the same binary
directory without a shell. It restores signal defaults/mask, supplies EOF on
stdin, maps a private socketpair to worker fd 3 and the session writer lease to
fd 4. Other inherited descriptors are closed. stdout/stderr share a distinct
diagnostic pipe. The parent uses nonblocking poll with a caller tick. Spawn
proves ownership, not readiness; a missing helper is an explicit spawn failure.
The Node profile pins 22.23.0; the strict SDK compiler profile pins 5.9.3.

Protocol 1 has one outstanding root operation. Root requests are exactly
`{protocol:1,id,op,params}` with object params. IDs are strictly increasing
nonzero JSON-safe integers (at most 9007199254740991) per process lifetime.
Success is exactly `{protocol:1,id,ok:true,result}`, where result is non-null
JSON; failure is `{protocol:1,id,ok:false,error}` with a string diagnostic.
Only inside an SDK callback, C may send tool/hook requests with one additional
parent_call matching that suspended SDK request. Both sides cap this stack at
16. Nested requests cannot initialize/shutdown an instance or enter an unrelated
operation. All operation IDs share the lifetime-monotonic counter. General
reentry and close while active remain refused.
Tool/hook payloads wrap their JSON value in an object. Wrong versions, IDs,
shapes, duplicate keys, invalid UTF-8/JSON, oversized or truncated frames fail
admission. An admitted call's failure poisons the C handle until close; no
operation is replayed.

The runner offers hello, tool, hook, contribute, session and shutdown. A hello
loads the manifest/module and returns API, Node, plugin identity/version,
manifest/entry SHA256, tool metadata, registered hooks and contribution/event
capabilities, including required nested_operations=1. Missing capability refuses
product loading before model admission. Those hashes cover observed files, not an immutable dependency
graph. The manifest has exactly schema/id/version/api/entry/dependencies;
schema/API are 1, entry is compiled .js/.mjs within the package, and dependency
versions must resolve exactly from its existing Node modules. Loading performs
no package-manager or network request. The Node metadata checker is not a C
schema validator or security boundary; the product also checks registrations in C.

SDK tool requests are exactly
`{protocol:1,call,parent,tool:{name,arguments}}`, with a current parent and
lifetime-increasing nested call ID. Core replies are exactly
`{protocol:1,call,ok:true,result}` or `{protocol:1,call,ok:false,error}`.
The C host supplies the dispatch callback; its existence grants no authority.
An absent callback produces an explicit refusal. Returned SDK contexts cannot
be used in a later operation. Every outstanding SDK call settles before the
parent response even if the plugin omitted await. Loaded tool and hook callback
bindings are captured once; changing an exported object cannot replace them.
Siblings transmit serially within each scope, including Promise.all/unawaited
calls. Arguments are snapshotted and IDs assigned in transmission order, so
recursive operations cannot make queued siblings violate monotonicity. Child
scopes have their own queues; completed contexts cannot be reused.

Limits are 256 KiB per newline-delimited frame (including newline), 64 KiB
retained diagnostics per runner lifetime, 64 nested calls per operation, 32 tool
registrations, 64 KiB manifest, 1 MiB entry and four hook kinds. Contributions
have at most 32 items, with labels up to 128 and text up to 32768 JavaScript
string code units, also subject to the frame byte ceiling. Diagnostics beyond the cap are drained and
discarded with a truncation flag. Incoming C frames use the common strict JSON
parser. Operation deadlines are explicit, 1..600000 ms, and checked during
reads/writes; the caller's synchronous callback must also respect its own
bounded lifetime and tick contract.

The SDK includes before_request, after_request, before_tool and after_tool,
prompt/context contributions, session events and cleanup. Hooks execute only
when requested by the C owner, in its selected order; an operation error stops
further admission. Contributions are bounded labelled text, not instructions
that grant authority. Session/cleanup cannot issue SDK tool calls. Trusted Node
plugins still have direct OS access and are not confined by this process split.

Close first attempts shutdown/cleanup for at most 500 ms when admission is
healthy. A valid acknowledgment is exactly `{closed:true}`. It then waits up to
1800 ms for actual child retirement, allowing 100 ms after successful cleanup
before requesting TERM and a further 300 ms before requesting forced worker
retirement with USR2. The live supervisor is never force-killed by this path.
WNOWAIT pins the supervisor until waitpid. The optional
retirement receipt reports supervisor PID, mirrored primary-worker exit code, completed cleanup and TERM/KILL
state. Close returns 0 without an additional close error, 1 after retirement
with cleanup/exit error, or -1 while ownership/retirement is unconfirmed. Only
confirmed retirement clears the handle; a -1 retains it for explicit retry.
Already reported operation failure is separate from close outcome. Cleanup
completion and cancellation promises never prove exit.

### Owned job tree and writer lease

[child.c](../../src/agent/child.c) and [child_main.c](../../src/agent/child_main.c)
implement the Linux per-job supervisor for plugins and native tool processes.
Infrastructure calls that launch the persistent tmux server retain their
separate lifetime. The supervisor uses PR_SET_PDEATHSIG and checks the expected
parent after installation, covering parent death before setup. Its primary
worker has a separate process group and its own parent-death KILL. These Linux
semantics are described in the [parent-death signal manual](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html).
Calls originate from the session's lifetime-owning thread; the kernel watches
the creating thread. Closing a tmux client does not terminate that owner.

The helper is a process-local child subreaper. On owner death, cancellation or
primary exit, it signals the primary and its initial group while the primary PID is pinned,
then signals and reaps its adopted direct descendants, including children that
created another process group/session. It reads only its own Linux /proc child
inventory; an incomplete inventory never establishes retirement. It escalates
workers after 300 ms and exits only after wait reports ECHILD. It mirrors the
primary exit/signal after that frontier. No host setting or foreign process is
changed. The [subreaper manual](https://man7.org/linux/man-pages/man2/PR_SET_CHILD_SUBREAPER.2const.html)
defines the adoption boundary.

The helper and primary worker inherit copies of the writer flock's open file
description. A C-owner crash therefore cannot make a new writer available
while its supervisor still owns children. An unretired tree holds the lease;
runner close retains its handle and the owner must keep servicing retirement.
After actual tree retirement, recovery marks an uncommitted dispatched effect
outcome_unknown and never replays it. The CPU product fixture kills the actual
C owner, freezes the helper to observe the retained lease, rejects a competing
resume, retires a primary moved to another group and TERM-ignoring escaped
children, then verifies recovery without
another model request or external invocation. Runtime tests also verify normal
cleanup reaps escaped descendants and startup with a stale parent executes no
worker. Both normal and Clang ASan/UBSan compositions pass.

This is trusted-job lifetime management, not hostile-code confinement. Plugins
still have ordinary OS access; external termination of the complete supervisor
chain, host power loss and uninterruptible kernel IO are not established by
these fixtures. Physical fault and cost qualifications remain open.

## Development product plugin profile

--plugins accepts an explicit absolute JSON profile with exactly schema (1),
node (absolute executable), runner (absolute entry), plugins (1..8 absolute
manifest paths) and timeout_ms (1..600000 per operation). There is no automatic
project plugin discovery or dependency download. C reads bounded regular files,
rejects duplicate identities and independently verifies the manifest/entry
SHA256 reported by hello. A pipeline digest includes the profile and all loaded
descriptors. Observed entry identity does not freeze transitive dependencies or
the agent's development binary.

The product accepts all four request/tool hooks, prompt/context contributions,
session observations and cleanup. The data paths below are integrated. Tool
bodies call native names and plugin aliases through C, including the same
instance. Hook and prompt/context SDK calls now use typed C-owned callback
groups through that same dispatcher. Full lifecycle/cost qualification and
packaging remain first-release work. Session notifications/cleanup remain SDK-free.

### Callback data and lifecycle profile

before_request receives exactly {messages}. C checks each returned text-message
projection in configured plugin order. The closed profile accepts system/user/
assistant/tool roles, function-call syntax, unique tool results within a bundle
and no orphan/incomplete bundle. It cannot change model, catalog, stream settings,
generation limits or C permissions. The original conversation remains intact;
extension.request_projection records the projection, followed by token budgeting.

after_request runs after actual backend retirement. C records model.response,
then checks each returned {message,finish_reason}, assistant/text fields and
complete call syntax. Final proposals still pass the common registry/preflight/
policy path. With this hook, provider fragments use model.output.delta,
model.reasoning.delta and model.tool.provisional; user-facing output.delta and
reasoning.delta come from the validated final projection. Observed usage and
transport retirement are never replaced by callback output.

prompt contributions run once per run; context contributions before each normal
or compaction request. C checks closed {label,text} values, records origin and
inserts labelled data after leading system messages. Per plugin: at most 32 items,
128 UTF-8 bytes per label and 32768 per text. Combined prompt/context data: 64
items/128 KiB. Request/token budgeting includes contributions and hook changes.
They grant no tool permission. Callback frames keep their 256 KiB ceiling.
Before sending before_request, C checks the actual serialized input plus a
conservative envelope with maximum legal IDs and nested-call overhead. An
oversized input emits context.extension_limit and returns needs_context without
sending that hook, advancing a runner ID or retiring the live runner. Already
completed prompt/context contributions retain their own audits and SDK effects.
Other callback outputs remain subject to the ordinary frame/schema contract.

With --auto-compact, the owner can compact the original prefix and retry the
request projection. One compaction attempt is allowed for that request boundary;
a mandatory tail or contribution that still cannot fit returns needs_context.
Compaction shares this pipeline and the run's request/token reservations.

after_tool receives {name,result} only after the observed effect/result/artifact
commit. Name is immutable and the returned result is a derived view; effects.result
never changes. Identity views add no conversation message. A changed view queues
its completed operation/run and extension.after_tool audit atomically. Metadata
extension_tool_views is bounded to 1024 items/128 KiB. C checks closed shape and
completed observation identity. Publication waits for every pending model tool in
the session to settle, then writes one labelled user data message,
extension.views.published and queue clearing in a transaction. Continuation and
explicit compaction flush it. Repeated flush adds nothing; no child model tool
message is fabricated. Post-processing failure does not change a completed tool
into an unknown effect or replay it. A crash during publication preserves the
queue for the next writer without repeating the hook or original tool.
The queue itself remains bounded metadata/audit data in journal schema 3.
SDK views created while building a request are published after callbacks settle
and appended to the validated request before token budgeting. Final-response
callback views flush before successful run completion. Only a newly committed
annotation is appended, so later history reconstruction cannot duplicate it.

Session observations are session.started once per loaded pipeline, run.started,
run.finishing and session.stopping before runner cleanup, with C-selected
session/run/nonce identities. Detach/attach keeps the pipeline. Stopping callbacks
have at most 500 ms each; cleanup/actual retirement remain separate. Notifications
are bounded attempts, not exactly-once delivery after a crash. The journal records
extension.callback.started, returned (transport response, not C acceptance) or
failed, with plugin identity and input/response hashes. A failed callback stops
admission and retires the instance as applicable. Unfinished attempts are not
automatically replayed. Finishing failure cannot overwrite existing uncertainty
or cancellation.

The four hooks and prompt/context contributions receive the common managed SDK
dispatcher. On the first SDK call, C prepares/dispatches a typed callback group
before admitting a child. Pure callbacks create no effect node. An independent
callback has a non-model root; a callback inside a live tool/SDK scope becomes a
child of that still-dispatched scope. after_tool links the completed observed
tool separately; it never uses a completed tool as an execution parent.

Groups share the root's maximum 64 descendants, depth 8, cancellation and
deadline. Nested groups consume descendant/depth capacity too. A callback's
shorter timeout also limits native descendants; it cannot reset the parent's
deadline. C snapshots current project instructions for an independent group and
rechecks scopes/policy/storage for every tool. before_tool may itself call the
SDK; recursive hooks remain subject to the same bounds. A C refusal stops the
pipeline even if JavaScript catches it. Known terminal callback failure closes
the group without changing observed descendants. Missing terminal results,
child uncertainty or a failed result commit preserve uncertainty and require
bottom-up reconciliation without JavaScript or tool replay.

Callback identities record manifest/entry/input hashes, with actual runner
PID/exit information on failure. A run borrows its invoker only until return;
session notifications/cleanup never receive that invoker. Trusted Node code
retains ordinary OS access; these contracts govern managed SDK calls.

agent-callbacks-cli qualifies data paths, byte bounds, budgets/authorization,
projections, compaction and the actual compiled workspace-audit example. It
checks bundle-safe queued views and resume without tool/hook replay.
agent-effect-graph crashes inside view publication and verifies rollback and
single queue consumption. Private tmux and synthetic native-core compositions
qualify the same paths under sanitizers; these are CPU fixtures, not model quality.

### Product SDK dispatch

run.c owns the root's shared deadline, call budget, effect run and instruction
fingerprint. C assigns a distinct operation ID to each admitted child. Its
intent records sdk_call (runner-local wire ID), sdk_caller (the C-selected caller
alias), transformed arguments and pinned registration. Wire IDs from different
instances cannot alias those journal operation IDs.

Every child passes registration/schema checks, before_tool, validation of the
final proposal, scoped project guidance and final read/write/command policy.
The parent's effect class grants no child authority. Proposal hooks are
preflight and use typed effect groups if they call the SDK. A suspended instance
can service its own hook through parent_call.
Trusted hooks still have ordinary Node OS access; this is not confinement.

Preflight refusals commit an unexecuted child failure and stop further SDK
admission in that root even when JavaScript catches the error. The root records
sdk_refused and the core reason, and ends the run without another model request.
Authorization must accompany a fresh proposal; partially executed JavaScript
is not replayed as an approval continuation. A missing parent terminal result
remains uncertain rather than becoming a known refusal.

The plugin root's timeout covers hooks, native/plugin descendants and protocol
waits. Retirement is still observed after the deadline. C enforces 64 total
descendants and depth 8 across instances, independently of Node limits. Native
top-level tools keep their own command limit. Journal/blob quota admission
precedes dispatch. Large results return durable artifact envelopes; SDK
read_artifact retrieves verified registered ranges. Native results retain their
native object shape; plugin results retain the common value envelope.

Child uncertainty stops admission and unwinds scopes. Faulted instances retire
before operator reconciliation becomes available. Retirement defers while an
instance remains on an ancestor stack, preventing a callback from waiting on
its own exit. A plugin result cannot clear core uncertainty or a descendant
refusal. Recovery/reconciliation use bottom-up journal rules without replay or
child model messages.

agent-sdk-cli checks same/cross-instance calls, ordered Promise.all/unawaited
work, post-hook authorization, scoped guidance, artifact range reads, budgets,
shared timeout and reconciliation after uncertainty or runner exit 23.
agent-sdk-tmux closes a real terminal during a held SDK command and checks
same-owner/module continuity. agent-sdk-native uses the same C path with the
synthetic core executor and native_inference=false. These are CPU fixtures.

Each tool gets a deterministic alias p_<12 hex SHA256 of plugin id>_<local name>,
at most 63 ASCII bytes. C owns the catalog and immutable schema/identity copies;
collisions refuse loading. Registration records origin, version, local/public
name, effect class, schema profile/digest and pipeline identity. The backend
receives the matching public name, description and parameters. Native tools
retain their names and derive their effect class in C.

Original assistant message and prepared transformed intents commit atomically.
Intents contain actual name/arguments, original call ID, instruction fingerprint
and registration identity. before_tool executes once in profile order, with C
schema validation after each transformation. Authorization follows the final
effect class: read, write or command. A write grant cannot authorize a command
introduced by a hook. Approval resumes the stored intent without rerunning hooks.
Changed registrations/pipelines complete a prepared proposal with
tool_registration_changed and execution_started=false, without dispatch, so the
model can review the current catalog. Missing/invalid schemas never fall through
to native execution.

Top-level dispatch uses the existing workspace latch, prepared/dispatched/
completed states, quota admission, artifact publication and result/message
transaction. Plugin values are wrapped as {value:...}. The common loop recognizes
transport uncertainty before allowing another managed effect. A failed instance
is closed and actually reaped before failure returns to an interactive owner;
the owner remains busy and polls its control endpoint while waiting. A persistent
owner retains healthy modules across runs, detach and reattach. Its saved profile
is restored on resume. Foreground --session inherits that profile unless an
explicit replacement is supplied.

The supervisor distinguishes no complete request sent, sent without terminal
receipt, and a matching terminal result/error. A refused local frame has
execution_started=false and an observed error result. A valid terminal error
completes the operation as failure; this does not assert transaction rollback.
Lost/malformed replies after sending retain outcome_unknown and the workspace
latch. Their execution_started is null: dispatch_sent is known, handler entry is
not. Failure payloads also report terminal_result_observed, actual runner exit
code and runner_retired. An object value reporting outcome_unknown=true (or an
invalid marker type) conservatively retains uncertainty and retires the instance;
false cannot override a transport uncertainty. Reconciliation remains explicit
and does not replay the plugin. A failed pipeline requires another explicit
invocation before replacement; no runner operation is retried automatically.

### C schema profile

[schema.h](../../src/agent/schema.h) declares
lie-json-schema-2020-12-subset-1, independently checked by C. Supported keywords
are type (including unions), properties, required, additionalProperties, items,
min/maxItems, min/maxProperties, min/maxLength, minimum/maximum,
exclusiveMinimum/Maximum, enum, const, anyOf/allOf/oneOf and not. Boolean
subschemas are supported. title/description/default/examples are annotations;
default does not insert arguments. Optional $schema must name draft 2020-12.
Unknown vocabulary, references, pattern, format, tuple items, multipleOf and
uniqueItems are refused. Nothing is silently converted or dropped.

The selected validation semantics follow
[JSON Schema 2020-12 validation](https://json-schema.org/draft/2020-12/json-schema-validation):
string lengths count Unicode code points, integral numbers match integer, and
numeric equality treats 1 and 1.0 equally for enum/const. The host additionally
uses finite binary64 numbers and safe integer magnitudes, 512 schema nodes/16
schema levels, 32768 value nodes/32 value levels, 256 object members, 4096 array
items, 64 enum entries and eight composition branches. IPC/frame limits apply
independently. This is a documented bounded vocabulary, not full-dialect
conformance. Unsupported schema registration fails before model admission.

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
[contract audit](../development/validation/agent-mcp-contract-audit-2026-10-24.json).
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
The [upstream audit](../development/validation/agent-mcp-upstream-audit-2026-10-25.json)
records the implementation criteria separately from sustained connection and
accounting cost, real-model/target qualification and the still-open G04/G05/G09
release gates. No compatibility shim supplies either protocol matrix.

## Backend ABI 1

[`lie/agent/backend.h`](../../include/lie/agent/backend.h) defines ABI version,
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
An HTTP-only or unavailable-provider composition rejects native mode explicitly.

Native session profiles add `backend=native`, `model_path`, `context_tokens` and
`prefill_chunk` to development config schema 1; absent backend preserves HTTP
profiles. Model creation is lazy at the first run, not session inspection or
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

## Durable frontiers

Each session owns a journal, metadata snapshot and exclusive writer lock.
`prepared` is a durable intent before dispatch. `dispatched` commits the intent
and workspace latch before tool code. `completed` commits a result and its
conversation message together, or records a terminal operator resolution.
Recovery changes remaining dispatched operations
to `outcome_unknown`; duplicate dispatch or completion of an uncertain call is
refused. Prepared calls retain their original IDs, arguments and run during
explicit resumption. Assistant turn and prepared intents commit together.

New prepared intents also retain `instructions_sha256`. Core preflight reloads
guidance and discovers native file-tool scopes before dispatch. A changed
fingerprint completes only the prepared proposal with a correlated tool result
`source=core_preflight`, `error=project_instructions_changed` and
`execution_started=false`; invalid scoped paths use
`instruction_scope_unavailable`. The result and message commit together, with
no execution or release of another operation's workspace latch. An unknown
dispatched effect remains subject to explicit reconciliation. Global guidance
read/validation failure leaves the prepared proposal pending for correction.

The journal attaches the workspace index. Both use rollback DELETE journals and
`synchronous=FULL`, meeting SQLite's documented conditions for a multi-database
atomic transaction. [Atomicity conditions](https://sqlite.org/lang_attach.html).
The workspace latch serializes the currently implemented dispatch path and
survives uncertain owner exit. Independent reads and finer effect classes remain
contract/optimization work. Unrelated editors do not use this protocol.

Tests cover abrupt process exit, competing sessions and durable message/result
consistency. Power loss, disk-full recovery, schema upgrade/rollback, model state,
GPU fit and remote retirement require separate release evidence.

### Nested effect journal schema 3

The C journal component now owns an effect_edges table with child/parent
foreign keys, a unique sibling ordinal and no self edges. JSON intent fields
cannot create relationships. Writers migrate draft-1/2 journals to schema 3 in
their exclusive setup transaction; both drafts remain readable without migration.
Workspace index and quota schemas stay at 1. Actual saved draft-1 and draft-2
CLIs refuse schema 3, preventing their pending loops from executing callback work.
This is development-state compatibility; released backup/rollback and physical
storage qualifications remain open.

la_effect_prepare_child requires a dispatched parent/ancestry, the same run and
the root's matching workspace/session/operation latch. Preparation, relational
edge and tool.nested.prepared audit commit atomically. C bounds the entire root
to 64 descendants and depth 8. Ancestry checks reject cycles, missing parents,
run changes and stale ownership. Existing uncertainty blocks further child
admission. Child dispatch uses the root latch and adds tool.nested.dispatched;
it neither acquires a second latch nor releases the first.

Child results, optional artifact references and tool.nested.result audit commit
together. Rejecting an unexecuted child uses tool.nested.rejected. Neither
creates a model tool message. Root completion, child completion and operator
resolution all require settled descendants. A normal result cannot clear a
declared unknown outcome. Calls through the top-level result API cannot settle
a child, and the top-level run loop cannot execute child intent as a model call.

Recovery first verifies ancestry and the root latch. Dispatched root/children
become outcome_unknown together with the root latch. A prepared child becomes
a known core_recovery failure, execution_started=false and
execution_replayed=false, audited as tool.nested.aborted; it is never resumed.
Prepared top-level proposals retain normal explicit resumption. A failed audit
or commit rolls back the whole recovery transaction. Repeated recovery adds
no duplicate aborted-child event.

effects/pending rows include relation with root, nullable parent, depth and
ordinal. Operator reconciliation proceeds from leaves to root. A child
resolution writes its result/artifact/audit and retains the root latch; only
model-tool root resolution writes the original model tool message and releases
the latch. A callback root releases the latch without a model tool message.
Receipts/audits carry that relation, preserving the original run/call identity.
Operator accept_unknown remains explicitly uncertain despite terminal dispatch
state, and no resolution replays an external effect.

agent-effect-graph qualifies these C transactions, bounded paths, competing
sessions, result/artifact/audit rollback, an actual writer exit 83 after a
single external write and exit 84 inside a recovery audit before commit. The
next writer verifies rollback of both journal and attached workspace latch,
then resolves the tree without repeating that write. It also verifies preserved
history/intents through draft migration and old-reader rejection. These are
CPU component fixtures. Product SDK dispatch/authorization now uses the same
component and has separate CLI/tmux/native-fixture qualification above.

### Callback group journal schema 3

The C component classifies non-model operations in effect_callbacks, with an
effect foreign key, plugin origin, callback kind and an optional observed-tool
foreign key. Neither an intent's name nor a JSON kind field can create this
classification. Origins follow the plugin ID vocabulary; callback kinds are
before_request, after_request, before_tool, after_tool, prompt and context.
An observation must identify an already completed actual tool in the same
session/run. It never changes that tool's result, dispatch state or history.

la_effect_callback_prepare creates an independent root with a NULL parent, or
a child under dispatched ancestry. Intent, typed marker, optional edge and audit
commit together. The intent receives a C-generated callback call identity.
Dispatch retains the same root latch, depth and descendant limits as SDK tools.
Normal completion and operator resolution proceed bottom-up. A callback never
adds a model tool message; root completion/resolution releases its own latch.
The model-proposal rejection API refuses callback groups. A root callback cannot
complete through an API that supplies a model message or artifact reference.

Recovery completes a prepared callback root as a known unexecuted failure,
without a model message or another root's latch. Prepared callback children
follow interrupted-child recovery. Dispatched groups and tools retain unknown
outcomes and the root latch until explicit bottom-up reconciliation. Recovery
does not resume JavaScript or dispatch a callback as a model tool. The relation
object adds kind/root_kind and, for a callback, origin/name/observed metadata.
Metadata is revalidated when inspecting or transitioning a saved journal.

agent-callback-groups checks tool-root and callback-root ancestry, JSON forgery,
immutable observations, competing sessions, audit rollback and four actual
writer exits: 86 during preparation, 87 during completion, 88 during operator
resolution and 89 during prepared-root recovery. The next writer verifies
rollback of both the journal and attached latch. Draft-2 adoption preserves
edges/history; the saved draft-2 executable rejects schema 3. These are CPU
component qualifications. agent-callback-sdk-cli/tmux/native additionally
qualify actual compiled TypeScript through the product dispatcher: all six
callback kinds, lazy groups, nested observation groups, same/cross-instance
reentry, unawaited/parallel calls, policy, artifacts, budgets, deadlines and
known/unknown failure. Actual runner exit 23 and post-tool uncertainty preserve
completed observations. Bottom-up resolution never fabricates callback model
messages. Terminal closure retains owner identity and module counters through a
follow-up run. A regression fixture proves SDK views reach the very next model
request and the final queue is empty. These use CPU/synthetic providers;
the alpha1 matrix records separate finite lifecycle/resource and package acceptance.

### Operator reconciliation

Report schema 1 requires exact full session/operation IDs, `decision`, and a
nonblank `note` of at most 2048 UTF-8 bytes. `observed` requires an object
`result`; `not_applied` and `accept_unknown` prohibit that field. An observed
result cannot simultaneously declare `outcome_unknown=true`. Both raw file and
encoded report are limited to 8192 bytes. Closed-field validation uses the
shared strict JSON parser; files must be regular and cannot be symlinks.
An optional top-level `artifact` uses the closed schema-1 artifact descriptor.
All three decisions may retain that source data. The enclosing resolution
verifies the current session's complete file and registers its reference;
invalid/missing data rolls back resolution/message/audit/latch changes. An
attachment cannot independently establish a known external outcome.

Only an `outcome_unknown` row with the matching root workspace/session/operation
latch and settled descendants is eligible. For a model-tool root, the transaction writes a completed row, a tool message with
the original `tool_call_id` and run, and an `effect.reconciled` audit containing
the original state, operation/call/name, uid, timestamp and resolution. It then
releases exactly that latch in the same attached-database transaction. A child
writes only its result and audit, leaving the root latch and model history intact.
A callback root also leaves model history intact and releases its own latch. Missing
or mismatched ownership, an invalid audit insert or commit failure cannot
publish a partially reconciled result. Repeated reconciliation is refused.

The result identifies `source=operator_reconciliation`, decision, note,
reported result and `execution_replayed=false`. For `accept_unknown`, terminal
dispatch state does not claim a known external outcome:
`outcome_unknown=true` remains in the durable result and, for a root, its tool message.
Reports are operator statements, not independent verification or commands.
The original intent/conversation remains available. Resolving an operation
never redispatches it, submits inference or changes invocation grants.
`/continue` may retain grants for interrupted work; a new prompt resets those
grants before admission.

`effects` reads pending rows or one full operation ID through a read-only
connection without a writer lock. CLI `reconcile` routes to a verified live
owner or acquires the writer for an ownerless session; unverified ownership is
refused. Its small receipt includes schema, session, operation, audit sequence,
decision, completed state and the no-replay flag. The caller validates binding
and sequence before presenting success. Lost acknowledgement can follow commit;
inspection of the selected operation resolves that client uncertainty.

Focused normal and sanitizer fixtures exercise a child command completed before
the owner exits without its result, operator recovery without a second command
execution, correlated HTTP continuation, live IPC/TTY recovery, stale nonces,
busy/unverified owner refusal, duplicate resolution, lost/mismatched latch,
audit-insert rollback, all three decisions and approval scope after recovery.

## JSONL schema 1

Events contain `schema`, `session`, `run`, `sequence`, `type` and `data`. Session
and run IDs are independent random 128-bit hexadecimal identifiers. Sequence is
the session journal sequence and can have gaps in a filtered stream. Human CLI
text is English; machine contracts are locale-neutral.

Implemented families: `run.started`, `output.delta`, `reasoning.delta`,
`tool.provisional`, `usage.observed`, `backend.error`, `backend.closed`,
`tool.started`, `tool.finished`, `tool.needs_approval`, `tool.outcome_unknown`,
`effect.reconciled`, `tool.preflight_rejected`, `context.instructions`,
`context.budget`, `context.extension_limit`, `context.compaction.started`, `context.compaction.finished`
and `run.finished`. Native host lifecycle uses `native.retirement` with `run=null`,
separate from job-scoped `backend.closed`; terminal data contains
`process_exit_code` and observed `model_retired`. Session state is journalled
separately. Completion, failure,
cancellation and approval/reconciliation are distinct run outcomes.
The nested journal component also records tool.nested.prepared,
tool.nested.dispatched, tool.nested.result, tool.nested.rejected and
tool.nested.aborted. They are journal audits; they do not fabricate a model
tool-call/message pair. Product SDK dispatch also records tool.sdk.refused when
root admission limits prevent a further child intent.
Object-valued model events include `purpose=agent` or `purpose=compaction`;
provisional HTTP tool arrays retain their original shape. Summary output is
not an ordinary `output.delta`. `run.finished.model_requests` counts accepted
ordinary and summary requests together.
`tool.storage_blocked` identifies a prepared proposal refused for artifact
headroom. `artifact.pruned` is a session-scoped cleanup audit with `run=null`.

## Local observation schema 1

`--observe` opts a foreground or tmux session owner into a nonblocking HTTP/1.1
listener on `127.0.0.1`. `--observer-port` accepts 0..65535 only with that flag;
zero requests an ephemeral port. The saved profile has paired
`observer_enabled` and `observer_port` fields. Legacy profiles without either
field keep observation disabled. Requested listener startup failure refuses
before model dispatch. No separate daemon or inference thread is created.

`observer SESSION_ID` uses the verified PID/lease/nonce control path to obtain
URLs, epoch, a private authorization-file path and counters. The HTTP surface
accepts only authenticated GET requests with an exact local Host. It rejects
request bodies, transfer encoding, pipelining, duplicate identity headers,
control/NUL bytes and oversized headers. Routes are:

| Route | Result |
| --- | --- |
| `/v1/session/events` | SSE snapshot followed by committed journal projections, or cursor replay. |
| `/v1/session/snapshot` | Consistent committed session state and cursor. |
| `/v1/session/event/SEQ?offset=N&limit=N` | Bounded range of the durable event's raw JSON data, base64 encoded. |

The 256-bit Bearer credential is independent of inference credentials and
regenerated for each owner epoch. It lives in memory and one nonce-named
mode-0600 header file under the private runtime directory. The file is created
exclusively without following symlinks; removal checks its recorded inode.
The token is absent from CLI output and journal state. Restart attempts
cleanup of matching private files from old epochs, scanning at most 4096
directory entries; crash-file cleanup is best effort. No CORS or HTTP control
operations are exposed.

The C observation source opens an independent read-only SQLite connection,
with zero busy timeout, bounded cache, no mmap and no journal-mode change.
The existing journal uses DELETE mode. Every read statement/transaction ends
inside its source call, before socket output; a slow client retains no read
transaction or model event loan. Polling skips uncommitted writer work and
reads at most 32 events per pass. Transient busy readers defer; a permanent
source error makes observation unavailable without cancelling the run.

The snapshot reads the session metadata and journal frontier in one read
transaction and verifies the current owner nonce. It projects session state,
not the whole conversation. Fixed credential-free connection metadata reports
configured backend/model and `identity_verified=false`; it does not assert
readiness or inference qualification. The cold replay window begins at the
durable frontier when the source opens, rather than loading historical data.

Schema 1 envelopes bind `source=lie-agent`, `scope=session`, `epoch`, `session`,
`sequence` and `cursor=EPOCH:SEQUENCE`. Epoch is the owner's 32 lowercase hex
nonce; sequence is canonical decimal and at most 9007199254740991. Event
projections include `type`, `at_ms`, `run`, `operation`, `data_bytes`,
`data_omitted` and `data`. SSE names are `agent.snapshot` and `agent.event`;
the original journal kind remains in the envelope's `type`.

A request without a cursor starts with a snapshot. A valid `Last-Event-ID` replays subsequent
retained records without another snapshot. Malformed cursors return HTTP400;
foreign epochs, future sequences and expired windows return HTTP409 with
`resync_required` and the snapshot path. Connected lagging clients receive
`agent.resync` when possible, then close. Clients must discard stale state and
resynchronize explicitly. Cursors never authorize command replay. EOF alone
does not confirm job/model retirement.

| Bound | Value |
| --- | --- |
| Replay serialized bytes / records | 8 MiB / 4096; metadata, SQLite and client memory are additional. |
| Serialized frame / projected data | 64 KiB / 32 KiB. |
| Clients / request headers | 8 / 8 KiB per client. |
| Per-client output work per poll | At most 64 KiB and 32 iterations. |
| Incomplete-request / stalled-output deadline | 5 seconds. |
| Idle SSE heartbeat | 15 seconds; comment only, without cursor advancement. |
| Durable event range | Offset 0..4 MiB, chunk 1..4096 bytes. |

Oversized or invalid projected data has an explicit omission reason and
`retrieval=event_range`. Range output preserves raw JSON bytes using
`data_base64`, `offset`, `total_bytes`, `bytes`, `next_offset` and `complete`.
It does not enqueue the whole durable payload. Missing records return404,
invalid ranges400 and unavailable sources503. Authorization failures return401.

Counters expose clients, pending bytes, unauthorized requests, full admission,
slow/resync disconnects and replay retention. The owner pumps observation
while idle, during runs and throughout managed retirement. Native blocked
retirement retains the listener and lease until explicit retry; observed final
events preserve the actual process exit code. Foreground service ends with
its owner; tmux observation continues after terminal detach. Shutdown removes
owned files and sockets before closing journal storage.

The observer component and foreground/tmux/native product fixtures qualify
these CPU contracts with actual sockets and owned processes, including
uncommitted writes, replay gaps, stalled readers, real heartbeat timing, owner
SIGKILL/replacement and retained synthetic native model close. Real-model acceptance is separate in the alpha1 matrix; longer sustained-cost
studies remain outside these component fixtures.

## Context contract version 1

The immutable `context.instructions` event and current `instruction_snapshot`
metadata contain `version`, `sha256`, `source_bytes` and ordered `documents`.
Each document contains absolute `path`, `scope`, `sha256`, byte count and source
`text`. The snapshot fingerprint hashes the plain json-c serialization of that
ordered document array. Events are appended only when the fingerprint changes;
updating the current metadata does not replace older journal events.

Source discovery walks ancestor `AGENTS.md` files, the workspace and launch
scope, then remembered native file-tool scopes. It orders documents by scope
depth and path. Files are regular, nonsymlink UTF-8 without NUL, limited to
32768 bytes each, 64 documents and 262144 aggregate source bytes. Directory
depth and remembered scopes are bounded to 64. Stat observations before/after
reading detect observed concurrent changes. Invalid paths do not poison the
remembered scope set. Project guidance is labelled model context and conveys
no tool authorization. Current instructions remain outside compaction.

Profiles persist `context_tokens`, `max_total_tokens` and `instruction_cwd` for
both adapters. Missing/zero development fields use defaults of 8192 context
tokens and 262144 estimated run reservations. `context.budget` contains:

| Field | Meaning |
| --- | --- |
| `version` | 1 |
| `estimate_method` | `utf8_json_div3_plus_framing_v1` |
| `prompt_tokens_estimate` | ceil(request JSON bytes/3) + 64 × message count + 128 × tool count + 256 |
| `prompt_tokens_exact` | null; no exact tokenizer claim |
| `request_bytes` | Encoded UTF-8 JSON request size |
| `declared_context_tokens` | Profile capacity supplied by the operator |
| `output_reserved_tokens` | Output limit for this request |
| `reservation_tokens` | Prompt estimate plus output reservation |
| `run_reserved_before` | Reservations charged in this run before this request |
| `run_budget_tokens` | Estimated reservation ceiling for the run |
| `admitted` | Both capacity and run-budget checks passed |
| `instructions_sha256` | Current immutable guidance fingerprint |
| `purpose` | `agent` or `compaction` |

The estimator is a heuristic, not a tokenizer result or proven upper bound.
Refused requests are not admitted to the backend; accepted reservations remain
charged after failure/cancellation. `run.finished.token_reservations` records
the total. `usage.observed.count_provenance` is independently
`remote_provider_report`, `lie_core_observation` or
`synthetic_core_observation`; these are not interchangeable with estimates.
The direct core retains authoritative prepared-token admission.

Planner refusal uses exit 3, `run.finished.status=needs_context` and persistent
state `waiting_context`. It never truncates original messages/results or
replays effects. Large-output results use artifact references. Exact preflight
tokenization remains unimplemented; model-specific fit remains unqualified.

## Context projection version 1

The private `context_projection` metadata is byte-identical to the latest
durable `context.compacted` audit. Both commit in one transaction. The closed
object contains `version=1`, random `id`, `through_seq`, `source_messages`,
`source_sha256`, `summary`, `summary_sha256`, nullable `previous_id` and `model`.
The summary is nonblank UTF-8 assistant text of at most 32768 bytes, accepted
only after a stop-finished, tool-free response and actual adapter retirement.
Its hash covers its exact UTF-8 bytes. Partial rolling summaries are transient;
failed or cancelled compaction cannot replace the committed projection.

The source fingerprint covers every original `kind=message` row through the
inclusive covered sequence, in order. Each row contributes its unsigned 64-bit
sequence and raw JSON byte length, both big endian, followed by exact stored
UTF-8 JSON bytes. Recovery requires matching source hash/count, a real terminal
source sequence and consistent metadata/audit. A missing half, unknown version,
invalid summary hash or damaged source fails explicitly. The exclusive writer
caches only verified original prefixes; message APIs append, and a new owner
revalidates the prefix. This cache is not protection against concurrent manual
database editing while a writer holds the session.

The cut leaves two recent complete bundles. A standalone message is a bundle;
an assistant tool call plus all uniquely correlated results is one bundle.
Orphan, repeated or incomplete tool results and pending effect rows refuse
compaction before generation. Original system/developer messages and, when
needed, the latest covered user anchor remain verbatim alongside the tail.
The summary is a labelled user-data message with an explicit no-authorization
marker. Scoped guidance is separately prepended in full; no original journal
message or effect result is deleted or rewritten.

Source generation streams ordered UTF-8-safe fragments with sequence, message
hash, byte offset/total and prior rolling summary. Batches contain at most 64
fragments and 262144 source bytes; with before_request hooks the source-byte cap
is 65536. A one-fragment batch retains the original single-fragment data shape;
otherwise the labelled data contains a fragments array. Each fragment may split
serialized JSON syntax. The planner checks the complete estimated request budget
before generation, shrinking a fragment or flushing an already fitting batch.
The actual hook envelope is independently checked before callback dispatch.
Hash/count/frontier verification and the durable projection schema stay intact.
Summary requests have no tools and
reserve at most min(configured max output,1024) output tokens. All requests
share backend IDs, `--max-turns` and `--max-total-tokens` with the ordinary run.
No summary can dispatch a proposed tool, grant permissions or satisfy an
uncertain external effect. The source is checked again before publication.

`--compact` and `/compact` request only compaction; `--auto-compact` persists
opt-in token/byte-context-triggered compaction in config schema 1 (missing means false).
`context.compaction.started` precedes work;
`context.compaction.finished` publishes the committed projection afterward.
The separate `context.compacted` row is its transactional storage audit.
Synthetic CPU qualification includes rollback after audit failure and actual
writer exit between audit insertion and commit, not physical power-loss or
disk-full durability. Real-model factual retention and cost remain unqualified.

## Artifact contract version 1

Artifacts store exact captured tool-result JSON at
`sessions/SESSION_ID/artifacts/SHA256` outside the workspace's versioned source.
Directories are private/owned 0700; published objects are private, owned regular
0400 files with one link. A unique staging file is written and fsynced, published
with no-replace rename and followed by a directory fsync. Existing matching
objects are verified and reused; a corrupt object is never silently overwritten.
Per-object size is at most 8388608 bytes.

Results over 8192 encoded bytes are replaced in the committed tool message by
`external_result=true`, descriptor `artifact`, selected bounded metadata,
`preview`, `preview_complete=false` and a retrieval hint. The preview is at most
1024 source UTF-8 bytes and can end within JSON syntax. The descriptor is a
closed object: `schema=1`, lowercase 64-digit `sha256`, integer `bytes` and
`media_type=application/json`. The hash covers full encoded captured-result
bytes; it is distinct from any top-level workspace-file precondition hash.

The original draft schema 1 introduced `artifacts` and `artifact_refs`; current
journal schemas 2 and 3 retain them. A reference
binds a registered hash to the original effect operation through foreign keys.
Effect result, its matching correlated tool message, artifact metadata/reference
and exact workspace-latch release commit together. Core registration requires
an enclosing result or reconciliation transaction and a completed operation
within it. Blob durability precedes registration, so a failed
commit can leave an unregistered object while preserving uncertain dispatch.
There is no completed result with a separately committed artifact reference.
Published-but-unregistered data is retained while pending effects can need it.

`read_artifact` is read-only, current-session and registered-reference only.
Arguments require SHA256, offset 0..8388608 and limit 1..4096. Range result schema
1 contains session, registered flag, SHA256, total bytes, offset, next_offset,
eof, encoding and data. Verification hashes the entire object with before/after
file observations; returned range bytes are captured in that same hashing pass,
without a second unverified read. Non-UTF-8 page boundaries use base64. Each
page is bounded and deliberately stays inline rather than making another
artifact. Captured file/process limits and truncation remain independent.

Run and persistent-owner recovery verify registered artifacts before new work.
Missing/corrupt data uses `run.finished.status=needs_storage`, exit 3 and
`waiting_storage`, retaining the journal. No tool is replayed to rebuild it.
An output-publication failure after execution instead retains/recovers the
uncertain effect and its workspace latch; no successful completion is fabricated.
If reference/result commit itself fails, the live writer attempts immediate
uncertain-state recovery and emits `tool.outcome_unknown` with
`phase=result_commit` and the published descriptor when available. It never
redispatches the operation. A reconciliation attachment can retain that object
while settling the uncertainty according to the operator's explicit decision.

`artifacts ID` and `artifact ID --sha256 HASH` use read-only journal connections
and return schema-1 snapshots/ranges, not run-event envelopes. Inventories state
that integrity is unverified; actual range reads verify it. Explicit operator
`--unregistered` inspection admits verified published objects absent a binding;
model tools never use that exception. `artifacts ID --prune` requires the
exclusive offline writer and zero pending effects. It preserves all registered
objects and journal rows, removing only orphan/staging regular files. Its
schema-1 receipt binds session and removed counts and is recorded in
`artifact.pruned`. Filesystem removal and that later audit are not one atomic
transaction: failure/interruption requires inventory inspection before retry.

Session blob ceilings are 1073741824 logical bytes and 8192 files, including
staging/orphans. Pre-dispatch headroom checks reserve no OS blocks. The planned
combined workspace admission budget defaults to 1 GiB, with conservative
journal/control allowances described below. Inventories report
`workspace_journal_quota_enforced=true` for tracked managed state. Tests use sparse private files for
logical ceilings, owned RLIMIT_FSIZE/EFBIG for a post-command failure and actual
writer exit during result/reference commit. These are not physical ENOSPC,
power-loss, real-model or performance evidence.

## Session removal and retention schema 1

The draft index adds `session_removals`, `removal_receipts` and
`workspace_retention`. Existing owner admission takes a short shared
`lifecycle.lock` before acquiring the per-session writer. New journal creation
and index publication hold that guard together. Persistent launch/resume holds
it until verified startup. Removal holds the exclusive guard; a running owner
does not hold the namespace guard but retains its writer for its lifetime.
Public writer open requires a registered, non-removing ID and existing private
owner/journal files; only session creation can initialize a new database.

Removal acquires the absent owner's writer, verifies zero pending effects and
no matching workspace latch, and validates the bounded private tree. A tmux
callback verifies a retained terminal's exact session/pane identity, death and
single-window/single-pane shape. Its apply path checks those properties again
inside a synchronous tmux command queue before killing only that dead session.
Live owners, retained model retirement, extra terminal content, unexpected files,
links and changed directory identities refuse deletion.

One index transaction records the removal nonce, original directory device/inode,
pane identity and planned logical bytes, and withdraws the session row. Directory
rename uses no-replace semantics and fsync on both parents. Bounded no-follow
deletion removes artifacts, journal files and owner.lock last. A completion
receipt commits with job removal only after filesystem removal and directory
fsync. This is a recoverable sequence, not one filesystem/database transaction.
Actual child exits at marked/renamed/file-removed/data-removed/committed frontiers
verify retry. A failed final receipt commit leaves a visible job despite data
already being absent; retry finishes the receipt without recreating history.

`removals` returns schema/workspace/jobs; `remove` returns exactly schema,
session, workspace, removal nonce, data_removed, planned_logical_bytes and at_ms.
At most 128 completion receipts per workspace remain. Retained receipts make
repeated removal idempotent and diagnose reappearing original/staging data.
No conversation or artifact is copied into an archive.

Retention policy defaults to days=0/keep=5/revision=0. Explicit updates increment
revision. Preview/apply returns schema/workspace/policy/apply/at_ms/sessions and
pending_removals. It preserves the newest keep IDs by creation time, requires
last durable event/snapshot activity older than the cutoff and protects owned,
pending or unverifiable sessions. Apply revalidates revision, rank and activity
under guard and writer; a raced refusal is returned per row. It never silently
resumes a pending removal. There is no timer or automatic startup deletion.
Inventories have finite entry/byte ceilings and fail rather than truncate.
Removal releases storage only after data/directory fsync, before the completion
receipt transaction. A crash there leaves a visible removal job with no charge;
retry finishes its receipt without recreating data. Explicit removal also covers
tracked unpublished creations, refusing unexpected history or execution rows.
Physical power-loss/ENOSPC and released-schema migration remain open qualifications.

## Session control protocol 1

The persistent C owner runs in its managed tmux pane and retains the session
writer lock. Its private AF_UNIX stream endpoint has a user-owned 0700 parent,
a 0600 socket, SO_PEERCRED uid verification and a namespace derived from the
canonical state root and session UUID. The event loop handles up to eight
control connections, each with a 64 KiB request ceiling, 4 KiB response ceiling
and a five-second deadline. Partial clients do not block model/tool progress.

Requests contain `schema=1`, `op` and `session`. Operations are `status`,
`credentials`, `cancel`, `stop` and `reconcile`. State mutations additionally require the
current process `nonce`. The nonce remains stable across runs in that process
and changes on resume. Status inspection verifies the responding session/nonce
against the durable snapshot and owner lock. Missing or unresponsive ownership
is explicit; PID reuse or a saved running state cannot establish liveness.

credentials accepts api_key and an optional mcp_credentials object of at most
eight named bearer values, each at most 4096 bytes. No status reply or durable
profile returns those values. Replacement is accepted only while idle; the next
explicit run reopens changed MCP peers and repins their catalog/credential epoch.

`reconcile` carries a nested report and is accepted only while the owner is
idle and not stopping. It uses the same transaction as offline resolution.
Busy owners and old nonces cannot resolve work. The response is a bound command
receipt rather than a session snapshot; no model/tool work starts as a result.
An ownerless snapshot derives `needs_reconciliation` from pending effect rows
without treating them as proof of a live process.

`sessions --jsonl` emits session snapshot objects rather than run journal events:
identity, name, workspace, state, `live_verified`, `owner_present`, optional
pid/nonce, update time and attached client count. Null ownership/client values
mean observation unavailable. `needs_reconciliation` distinguishes unresolved
effects from an ordinary approval wait. A process whose owner lock is absent is
shown stopped or failed according to its last durable state, even if tmux keeps
its dead pane visible.

The launcher uses a dedicated socket/configuration per state namespace, passes
working directory and executable arguments separately and never uses destructive
respawn `-k`. Credential values reach an idle owner over private IPC, stay outside
the profile/journal and are not passed in argv. Busy credential replacement is
refused. The C owner remains alive through client detach; normal detach does not
cancel a run or change its authorizations. A second input client is read-only by
default; explicit control transfer detaches previous clients.

The tmux 3.8 PTY oracle proves these paths with a synthetic model and an actual
owned command whose completion barrier is released only after terminal closure.
Normal and ASan/UBSan suites also verify competing resume, stale nonce/snapshot,
partial IPC and stop during child execution. A second fixture verifies a
personal tmux server, nested attach and reattach, resize, redirected input,
dependency errors and journal recovery after loss of the managed server. Its
inner client remains attached while the outer terminal is closed. Switching
between sessions within the managed server is covered by the input fixture
below. The alpha1 matrix adds original-weight tasks, tmux3.2 compatibility, owned
terminal/SSH persistence and installed-archive recovery. Physical VT, reboot,
last-global-SSH logout and published-version migrations are not qualified.

## Terminal input policy 2

The launcher loads its private tmux-v2 configuration before attaching. A normal
attach starts read-only, then promotes that same client only when it is alone.
Attach and conditional promotion are consecutive synchronous commands on one
tmux client queue; the former asynchronous client-attached hook is removed.
`switch-client -r` performs the read-only transition after its precondition is
established in that queue. No shell job, helper process or delayed hook separates
the first-client decision from promotion. Explicit external takeover uses tmux
detach semantics to replace destination clients.

From an enclosing managed pane, the C launcher identifies the source session
and exactly one writable Linux terminal client. Missing/ambiguous ownership,
unexpected terminal names and a bounded-list overflow refuse the switch. It
demotes that selected client before moving it, then promotes only into an empty
destination or after explicit takeover. Takeover affects only the destination;
same-session takeover preserves the controller and detaches its observers.
Additional clients arriving later remain observers. Source observers retain their
read-only state when their controller leaves, until explicit new takeover.

Private next/previous/last and chooser bindings apply the same policy. Their
non-waiting command sequence completes before another client queue can submit
pane input; the count must describe the client's reached session, not a stale
source command target. The tmux format loop resolves that session for directional
navigation. The chooser uses read-only attach plus conditional promotion.
Arbitrary user tmux commands or edited configuration are outside the cooperative
policy, not a claimed security sandbox.

The real tmux 3.8/PTY fixture uses a shared barrier for four first clients in
three rounds, checks one writer, and attempts actual observer terminal input.
It exercises next/previous/last, a real session chooser, occupied/empty launcher
switches, destination-only takeover, same-session takeover and zero-controller
refusal. Journals remain without user messages and the same agent PID/nonce
survives navigation. Linux console name validation is implemented, while physical
TTY and minimum tmux 3.2 compatibility remain unqualified.

## Workspace quota admission 1

[`quota.h`](../../src/agent/quota.h),
[`storage.c`](../../src/agent/storage.c) and the common store implement the
managed workspace admission budget. Private quota.sqlite has application ID
LAQT, schema 1, 4096-byte pages, DELETE journaling, synchronous FULL and an
8 MiB main-file ceiling. It rejects unrelated/unsupported state before changing
file pragmas. Workspace policy defaults to 1 GiB, bounded to 64 MiB..1 TiB.
Allocations bind session, workspace and a fresh nonce to journal/blob caps;
stale handles cannot change a replacement. Inventories admit at most 8192 rows.

Charged bytes are 32 MiB control allowance plus the sum of four times each
journal cap plus its blob cap. Journal caps round up to 128 KiB and blob caps
to 64 KiB. Warning starts at 80%. These are conservative admission reservations,
not exact allocated-block measurements or a proven physical rollback-file bound.
The root index has an 8 MiB main-file ceiling. Its normal identity/creator
admission reserves 32 KiB per outstanding creator plus a 128 KiB cleanup tail;
published rows replace creator records within one transaction.

Allocator BEGIN IMMEDIATE transactions commit independently of the conversation.
All common journal events, metadata, effect transitions and recovery paths call
the same capacity planner before writing. A conversation rollback cannot refund
an already committed allocation. The SQLite helper verifies the accepted
[max_page_count](https://www.sqlite.org/pragma.html#pragma_max_page_count), which
cannot be lowered below existing database size. Planning uses occupied pages,
a fourfold payload estimate and 64 KiB margin; the verified page ceiling remains
the actual database-file growth limit. Planner margin is not proof that every
possible future statement will fit.

A model request reserves room for bounded response records before backend
admission. Tool preflight reserves intent/result room and, except for bounded
artifact reads, a maximum-size captured blob. Publication funds its actual
staging bytes before creating the file; deduplication reuses its existing charge.
A fresh run accounts observed artifact bytes, including operator-restored data,
before model/tool admission. Quota refusal returns needs_storage/exit 3 and a
persistent waiting_storage state; no timer automatically retries it. Model
requests emit storage.budget without the full allocation list. Its warning is
also printed for interactive runs.

An explicit /continue in waiting_storage first verifies registered artifacts and
reserves model-response space plus output headroom for a prepared ordinary tool.
This probe precedes run creation and native-host admission. A refusal changes no
conversation row, retains prepared work/authorization and leaves the owner in
waiting_storage. Uncertain effects return to normal reconciliation handling.
The CPU tmux fixture exercises 256 refusals before model admission and 256 with a
prepared command: journal hash/event sequence, charged capacity and owner identity
remain unchanged; increasing quota followed by explicit continuation executes the
retained command once.

An idle exclusive writer can trim its SQLite cap before refunding unused
reservations. Close performs this best effort only without pending effects.
Pending work retains its headroom, and persistent owners may retain unused
capacity between messages. Prune refunds only after file/directory fsync.
Removal refunds only after the complete data-removal frontier, before its index
receipt. Failed receipt commit leaves a resumable job; coverage permits that
released job only after verifying both original and staging directories absent.

session_creations records startup identity before first file creation and is
cleared atomically with session publication. Incomplete creators remain charged.
Explicit removal accepts a tracked creation only after namespace/writer checks,
private bounded-tree validation and absence of conversation, runtime, execution
or registered-artifact rows. An allocation committed before its creation mark
can be released when its data is verified absent. Replacement directory and
unexpected-file protections remain in force. Full-ID removal avoids dependency
on a listable inventory.

storage returns schema/workspace, policy capacity fields, warning, allocations
with registration state, coverage_complete, unaccounted_sessions and
os_blocks_reserved=false. --quota-bytes configures that workspace; a lower limit
cannot undercut committed reservations. --adopt requires absent owners and
accounts actual files in draft schema-1 sessions without changing journal bytes
or replaying work. Partial adoption can leave conservative committed allocations;
inspection/retry is explicit. Released-schema migration/rollback is a separate
open gate. Unaccounted state blocks normal writer admission but remains available
for read-only inspection and explicit removal.

Component and product CPU fixtures cover real SQLite FULL refusal without a
partial mutation, reservation persistence across rollback, concurrent allocator
processes, stale identities and two allocator crash frontiers. Product fixtures
also cover model refusal before HTTP admission, tool refusal before a real
owned command, explicit continuation exactly once, draft adoption, persistent
waiting/recovery, creator crashes before/after data creation, incomplete cleanup,
index pressure and the refund-to-receipt removal crash boundary. Both standalone
and shared-core compositions pass normal and ASan/UBSan suites.

These establish cooperative managed admission and recovery. Arbitrary external
writers, physical filesystem blocks, ENOSPC/power loss and sustained cost are
not qualified by these tests. CPU fixtures
are not real-model inference or numerical/performance evidence.

System policy precedes conversation history even when the instruction snapshot
has no project documents. Scoped source guidance is added only when present.
The request retains parallel_tool_calls=false; the model is explicitly asked
for one call per response. Native file tools accept workspace-relative paths.
A completed journal effect may contain a core_preflight error with
execution_started=false: this records a settled refusal, not successful file
access or mutation.

The [current CPU target qualification](../development/validation/agent-target161-current-cpu-audit-2026-10-25.json)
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

The [subsequent target followup](../development/validation/agent-target161-approved-followup-audit-2026-10-25.json)
closes finite physical discovery/withdrawal G06. Its real-model task failures
retain raw streams, usage and journals: a successful patch/compiler/test
sequence without completed run status remains a failed task. Deadline cases
with no final provider observation retain unavailable usage/exit fields;
partial observations are not zero-cost completions. The measuring fixture now
requests only read/patch/compile/test/final, preserving the same eight-request
cap and effect oracle. No product ABI, durable-state or metrics version changes.

### Native results consumed by codemode

Native tool results expose their fields directly to await tools.NAME(...).
read_file returns path, content and sha256; apply_patch returns path, sha256
and bytes. Neither successful result adds an ok flag. Native failures expose
error and may include outcome/dispatch information from the common C scope.
run_command returns output, encoding, exit_code, truncated, timed_out and
cancelled; a returned result alone does not establish a successful command.
Check the actual exit code and timeout/cancellation flags. Plugin and MCP
result contracts remain distinct; their results are not converted to a
universal success wrapper.

The C system instruction asks the model to preserve unrelated source and
behavior and avoid unsolicited guards/refactoring in a focused correction.
This instruction guides generated changes; it is not a semantic sandbox or a
proof that every generated patch follows the requested scope. The expected
patch and independent compiler/test oracle remain separate qualification.
