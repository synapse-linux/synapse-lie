<!-- SPDX-License-Identifier: MIT -->
# Session control, removal and quota

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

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

[`quota.h`](../../../src/agent/quota.h),
[`storage.c`](../../../src/agent/storage.c) and the common store implement the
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
