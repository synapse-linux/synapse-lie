<!-- SPDX-License-Identifier: MIT -->
# Durable state and effects

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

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
