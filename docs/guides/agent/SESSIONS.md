<!-- SPDX-License-Identifier: MIT -->
# Project sessions and storage

[lie-agent guide](../LIE-AGENT.md) · [Alpha support and artifacts](../LIE-AGENT-ALPHA1.md)

## Persistent interactive sessions

Run `lie-agent` in a project to see its session selector. During development,
use the absolute path to `build/agent/src/agent/lie-agent` when the executable
is not on PATH. tmux >=3.2 is required for interactive persistence;
`LIE_AGENT_TMUX` can name an alternative tmux executable.

```sh
lie-agent new --name parser \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
lie-agent sessions
lie-agent attach SESSION_ID
lie-agent resume SESSION_ID
lie-agent stop SESSION_ID
```

`new` creates and attaches to a session. `--detach` starts it without attaching;
`--prompt` queues the first user request. When creating through the selector,
provide endpoint/model defaults with `LIE_AGENT_ENDPOINT` and `LIE_AGENT_MODEL`,
or use the explicit `new` command. The selector lists live and historical
sessions and chooses attach or resume according to verified process state.
IDs accept an unambiguous prefix of at least six hexadecimal characters.

Closing the terminal or using `Ctrl-b d` detaches the client. The running
process, tool and conversation remain in tmux. Launching again in the same
worktree or a subfolder shows the same list; another Git worktree has a separate
list. State such as `running`, `waiting_approval` or `idle` is independent of
the attached client count. A retained dead tmux pane is not a live agent.
Use detach or close the outer terminal to leave work running. The explicit
agent commands `/exit` and `stop` request shutdown instead.

For example, reopening the project and running `lie-agent` displays a selector
like this; the IDs and states come from the current project:

```text
  #  ID        Name                 State              Terminal
  1  92e4a071  parser               running            detached
  2  3413b1d8  tests                waiting_approval   attached (1)
  3  d8e53c70  old-review           stopped            detached
Select a session number, [n] New session, or [q] Quit:
```

Selecting a verified live session attaches to its existing process. Selecting a
stopped session starts a new owner from durable history. Merely changing to the
folder does not invoke the launcher; no shell startup hook is required.
When launched from a personal tmux server, a dedicated window hosts the managed
client. Closing the outer terminal leaves that inner client attached in personal
tmux; its presence is included in the managed client count. Reopening the
personal session returns to the same window.

The first attached client receives input control. Additional clients are
read-only. `attach --take-control` explicitly detaches the other clients and
takes input control. The interactive commands include `/continue`, `/compact`, `/approve write`,
`/approve command` and `/exit`. Approval applies to the current work; detach
does not grant permission. `Ctrl-C` cancels the current run. `stop` asks the
verified owner to cancel and retire its work before shutting down. Exit 4 means
the request was accepted but terminal ownership could not yet be confirmed.

`resume` requires an absent owner and starts a new process from the journal.
It does not automatically rerun the prior prompt. A stale snapshot, an occupied
owner lock without a responding control endpoint or a nonce from an earlier
process is never treated as proof of a live session. The current PTY tests
cover close/reattach, selection, observers/control transfer, competing resumes,
stale state, partial IPC clients and stop during an owned command. The environment
fixture also covers personal tmux nesting, resize, dependency diagnostics,
redirected input and recovery after loss of the managed server. A separate input
fixture releases four concurrent first attachments behind one barrier and checks
exactly one writable client. It verifies next/previous/last navigation, the tmux
session chooser and launcher switches with existing observers and explicit
takeover. These paths retain agent PID/nonce and never replay prompts or tools.
The actual owned terminal/SSH is qualified; unrelated SSH activities remain
running by owner direction. Physical VT and last-global-SSH logout are not claimed.

When the input client leaves, existing observers stay read-only. If only
observers remain, use `attach --take-control` from another terminal to acquire
input explicitly. Navigation in the managed server uses the product's private
bindings; moving into an occupied destination keeps the arriving client
read-only. `attach` launched from an enclosing managed pane selects its sole
writable client; an absent or ambiguous controller is refused. Personal tmux
servers retain their own configuration and dedicated nested window.

The generated `tmux-v2.conf` removes the old deferred attach hook. Attach and
its input decision share one synchronous tmux command queue. The supported
navigation bindings follow the same policy. Editing this private configuration
or issuing arbitrary tmux administration commands changes that cooperative
policy; it is not an OS access-control boundary. tmux 3.8 is the tested binary;
the declared minimum3.2 has the separate compatibility and actual-target proofs linked above.

## Remove sessions and configure retention

Closing the shell detaches; `stop` retires the agent but keeps its history.
To delete that history and all of its artifacts explicitly, return to the
session's workspace and use:

```sh
lie-agent stop SESSION_ID
lie-agent remove SESSION_ID --jsonl
lie-agent removals --jsonl
```

`remove` requires an absent owner, a private writer lock and no prepared,
dispatched or unresolved effects. Reconcile uncertainty and finish pending
proposals before deletion. `retirement_blocked` still has an owner and refuses
removal. The retained managed tmux terminal must be dead with its original pane
identity, one window and one pane; extra windows or a live replacement process
refuse deletion. Other sessions and personal tmux servers stay intact.

Data is removed without archiving. A durable removal job first withdraws the
session from the index, then moves its directory into private removal staging
and deletes it. If interrupted, inspect `removals` and repeat `remove` with the
same ID. Launch/resume cannot recreate a removed or pending-removal journal.
The index keeps at most 128 small completion receipts per workspace, without
conversation content. Repeating removal returns the same retained receipt.

Retention is disabled by default (`days=0`, `keep=5`). It runs only on explicit
`--apply`, without a background timer:

```sh
lie-agent retention --days 30 --keep 5 --jsonl
lie-agent retention --apply --jsonl
lie-agent retention --days 0 --jsonl
```

The first command saves the policy and previews eligible sessions. Age uses
last durable activity; the newest `keep` sessions by creation time are protected.
Owners, pending effects and unverifiable state are protected too. Each deletion
rechecks policy and eligibility under the lifecycle guard; `refused` entries
remain for inspection. Pending removal jobs require their own explicit retry.
Days accept 0..3650 and keep accepts 0..8192. Session inventories are bounded to
8192 entries; an oversized or invalid inventory fails explicitly. This is
application-managed cleanup, paired with the workspace reservations below.

## Workspace storage quota

New managed state uses a default **1 GiB reservation budget per workspace** for
all of its sessions. Inspect or configure it without starting a model:

```sh
lie-agent storage --jsonl
lie-agent storage --quota-bytes 2147483648 --jsonl
```

`charged_bytes` describes reservations, including journal capacity and recovery
allowances; it is greater than the sum of visible conversation file sizes.
The accounting uses 32 MiB control allowance plus four times each journal cap
plus its blob cap. Limits accept 64 MiB..1 TiB. A limit cannot be lowered below
committed reservations. The 80% warning is exposed in the snapshot and model
request events; interactive runs print it in English. Small custom limits may
refuse a response reservation even with little history on disk.

The common writer enforces its SQLite page cap. Model admission reserves bounded
response room; ordinary tool admission also reserves space for a maximum captured
artifact. Refusal returns `needs_storage` with exit 3, before that admission.
Persistent sessions keep their owner and show `waiting_storage`. Increase quota
or stop/remove settled sessions, then use `/continue` explicitly. The pending
tool is retained and never runs automatically after a quota change.

While space remains unavailable, repeated `/continue` attempts verify capacity
before starting another run. A refusal appends no journal event and keeps the
prepared tool and its existing authorization. The fixture sends 256 refused
attempts before model admission and another 256 with a prepared command, checking
unchanged journal bytes, reservations and owner identity before recovery.

Writer close trims unused reservations when there are no pending effects.
Pending/uncertain work retains recovery headroom; live owners can also retain
unused capacity between messages. Artifact prune refunds only durably removed
orphans, and full removal releases its allocation only after data removal is
durable. Inspection and explicit removal remain available when normal admission
refuses space. The root index has a bounded main file and a reserved cleanup tail.

`storage` lists allocation IDs with `active`, `removing`, `incomplete` or
`unpublished` registration. An interrupted creator remains charged. Use the full
ID with `remove` to discard a tracked creation; incomplete data containing
conversation/execution history or unexpected files is preserved for inspection.
No copy or archive is made.

Older draft sessions without allocation records remain readable, while new
writer admission refuses unaccounted state. Stop every owner in that workspace,
then explicitly account its existing files:

```sh
lie-agent storage --adopt --jsonl
```

Adoption preserves journal bytes and performs no inference or tool replay. It
can retain allocations committed before a later refusal; inspect the snapshot
and retry after resolving the cause. This is draft schema-1 accounting adoption,
not released-schema upgrade/rollback qualification. Quotas cover cooperative
managed writes; they reserve no filesystem blocks and cannot constrain external
programs or manual edits. Physical ENOSPC, power loss and sustained resource cost
remain release qualifications. Repeated explicit continuation under quota refusal
is covered by the bounded fixture above.

## State and results

`--state-dir` selects an absolute private directory. Defaults are
`$XDG_STATE_HOME/synapse/lie-agent` or `$HOME/.local/state/synapse/lie-agent`.
Git worktrees have separate identities; outside Git the launch directory is the
workspace. A session cannot be resumed from a different workspace.

The session journal uses development schema 3; project index and quota use
schema 1. Files are private and owned, with one writer lock per session.
This is not yet an upgrade compatibility promise.
See [ABI, state and event contracts](../../reference/AGENT.md).

Exit codes: 0 completion, 1 failure, 2 invalid CLI input,
3 approval/reconciliation/context/storage decision,
130 cancellation; persistent-session stop may return 4 while retirement remains
pending. JSONL distinguishes provisional tool fragments, durable tool
results and local transport closure. HTTP closure does not prove numerical
retirement on the server.
