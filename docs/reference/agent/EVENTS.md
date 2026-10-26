<!-- SPDX-License-Identifier: MIT -->
# JSONL and local SSE contracts

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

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
