<!-- SPDX-License-Identifier: MIT -->
# TypeScript runner and C policy

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

## Trusted plugin runner component

The C17 supervisor interface is [runner.h](../../../src/agent/runner.h), with the
typed SDK and examples in [agent-extensions](../../../agent-extensions/README.md).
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

[child.c](../../../src/agent/child.c) and [child_main.c](../../../src/agent/child_main.c)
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

[schema.h](../../../src/agent/schema.h) declares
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
