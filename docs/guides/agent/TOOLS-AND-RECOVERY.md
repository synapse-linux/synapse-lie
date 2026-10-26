<!-- SPDX-License-Identifier: MIT -->
# Tools, permissions and recovery

[lie-agent guide](../LIE-AGENT.md) · [Alpha support and artifacts](../LIE-AGENT-ALPHA1.md)

## Native tools and permissions

Read-only tools are available by default. `--allow-write` authorizes native
patches for the invocation; `--allow-command` authorizes arbitrary commands with
the user's ordinary filesystem/network permissions. Commands use an argument
vector, no interactive stdin, a timeout and bounded combined output. A per-job
C supervisor retires the owned process tree, including adopted descendants
which create another process session, and keeps the writer lease through that
retirement after an agent crash. An interrupted dispatched tool requires
explicit reconciliation. This is not an OS sandbox. See the
[owned-job contract](../../reference/agent/EXTENSIONS.md#owned-job-tree-and-writer-lease).

Missing authorization produces exit 3 and a prepared operation. Resume the
conversation using the session ID from JSONL events or human stderr output:

```sh
build/agent/src/agent/lie-agent run \
  --workspace /absolute/project \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model \
  --session SESSION_ID --allow-write --jsonl
```

Prepared calls complete before the next model request. A dispatched call whose
result was not durably committed becomes `outcome_unknown` and is never rerun
automatically. Its workspace latch blocks other managed dispatch until explicit
reconciliation. Use the operator-report interface below to record a resolution;
the original operation is never dispatched again.

`lie-agent tools` prints native schemas. File tools use workspace-relative paths
and refuse symlinks. Reads accept UTF-8 text up to 1 MiB. Patches require the
SHA256 returned by a read, one exact match and an atomic replacement; creation
requires an absent destination. Other managed writers serialize through the
workspace latch. The content precondition is rechecked before publication;
unrelated editors do not participate in that cooperative locking protocol.
A successful patch preserves all bytes outside the literal replacement. Its
`sha256` and `bytes` fields are computed by C from the resulting UTF-8 file,
including line endings. Use these observed metadata directly; displayed
character counts can differ from file bytes. Binary command output uses base64
with an explicit encoding field.

## Large tool results and artifacts

A captured result larger than 8192 encoded JSON bytes is stored as a private
session artifact. The tool reply preserves bounded metadata such as exit code
or file SHA256 and supplies `external_result=true`, an artifact descriptor and
an explicitly incomplete preview. The descriptor's SHA256 hashes the entire
captured result JSON. A read_file reply's top-level SHA256 still identifies the
workspace file for patch preconditions; these are different hashes.

The read-only `read_artifact` tool accepts `sha256`, byte `offset` and `limit`
(1..4096). It verifies the complete object before returning the selected bytes.
Follow `next_offset`, respect `eof` and decode each page according to `encoding`
(`utf8` or `base64`), then concatenate bytes. An individual page or preview can
end within JSON syntax. Original capture ceilings still apply: file reads are
at most 1 MiB and commands retain at most 64 KiB combined output, with an
explicit truncation flag. Artifacts preserve that captured result, not unlimited
process output. Bounded artifact pages are not recursively externalized.

Inspect results without calling a model, including while the owner is alive:

```sh
lie-agent artifacts SESSION_ID --jsonl
lie-agent artifact SESSION_ID --sha256 ARTIFACT_SHA256 --offset 0 --limit 4096 --jsonl
```

The inventory reports metadata and limits; it does not claim integrity has been
checked. Range reads verify the whole file, including bytes outside the range.
Registered blobs are checked on owner recovery and before a new run. Missing
or corrupt data refuses new prompt/tool/model admission with exit 3,
`needs_storage` and `waiting_storage`. Restore the exact object and continue
explicitly. A completed tool is never rerun to recreate a lost result.

If publication/result commit fails, a durable object may remain unregistered.
An operator can inspect it explicitly; the model tool cannot use this exception:

```sh
lie-agent artifacts SESSION_ID --unregistered --jsonl
lie-agent artifact SESSION_ID --sha256 ARTIFACT_SHA256 --unregistered --jsonl
```

A reconciliation report can include optional top-level `artifact` with the
exact schema-1 descriptor from inspection. This attaches the captured data to
that operation in the same resolution transaction. The file must belong to
the session and pass full hash/size verification; a mismatch leaves the effect
unresolved. An attachment is source data, not proof that an external effect
occurred, and cannot change the report's uncertainty decision.

After stopping the session and resolving any pending/uncertain operations,
`lie-agent artifacts SESSION_ID --prune --jsonl` removes only unregistered blobs
and staging files. It does not archive them, remove registered objects or alter
original journal messages/results. The writer lock prevents pruning a live owner;
even offline, uncertain effects block cleanup. A successful receipt is also
journalled. An interrupted cleanup or failed audit may already have removed
some orphans: inspect inventory before retrying. Registered data is retained
until explicit session removal, which deletes the full settled session.

Development limits are 8 MiB per encoded result object, 8192 blob/staging files
and 1 GiB logical blob bytes per session. Ordinary tool dispatch checks room for
one maximum-size result; artifact reads remain available for retrieval. These
checks are paired with the workspace reservations above and are not filesystem
block reservations. A post-execution persistence failure
keeps dispatch uncertain and the workspace latch held. CPU qualification covers
an owned EFBIG fault and process crash, not physical disk-full or power loss.

## Reconcile an interrupted effect

Inspect the operation in its original workspace. Session IDs accept an
unambiguous prefix; reports and operation selection use full IDs:

```sh
lie-agent effects SESSION_ID --jsonl
lie-agent effects SESSION_ID --operation OPERATION_ID --jsonl
```

Without `--operation`, the command lists pending operations. Selecting an
operation also shows its completed result, including any prior resolution.
Inspection reads the journal without acquiring or replacing its writer. The
selector marks sessions that require reconciliation, including stopped owners
whose dispatched work has no durable result.

After checking the external outcome, create a JSON report using the actual
full IDs from inspection:

```json
{
  "schema": 1,
  "session": "SESSION_ID",
  "operation": "OPERATION_ID",
  "decision": "observed",
  "note": "Inspected the command output and resulting files.",
  "result": {"exit_code": 0}
}
```

| Decision | Meaning | Report result |
| --- | --- | --- |
| `observed` | Record the operator's observed outcome | Required JSON object |
| `not_applied` | Operator reports that the operation was not applied | Omit `result` |
| `accept_unknown` | Operator explicitly accepts proceeding while the external outcome stays unknown | Omit `result`; the unknown marker is retained |

The note is required, nonblank and at most 2048 UTF-8 bytes. Optional `artifact`
preserves a published captured result through the verified attachment path
described above. Reports have a
maximum of 8192 raw and encoded bytes and must be regular, non-symlink files.
Unknown fields, duplicate keys, invalid UTF-8/NUL, mismatched identities and
contradictory observed/unknown results are refused. The report is an operator
statement; lie-agent checks its contract without independently verifying the
external effect or executing its contents.

```sh
lie-agent reconcile SESSION_ID --report /absolute/path/report.json --jsonl
lie-agent effects SESSION_ID --operation OPERATION_ID --jsonl
```

The resolution, tool result correlated to the original call, audit event and
release of that operation's workspace latch commit atomically. An audit failure
rolls all of them back. The resolved row is terminal for dispatch even with
`accept_unknown`; its result preserves `outcome_unknown=true` and operator
provenance. The original intent/history remains in the journal. Repeating the
resolution is refused, and it never grants new tool permissions.

For a verified idle live owner, the CLI sends the report through its private
nonce-validated control endpoint. An unverified owner or busy session refuses
mutation. Without an owner, the CLI acquires the session writer and performs
recovery/resolution locally. A missing response may follow a committed
transaction: inspect the selected operation before retrying. Reconciliation
does not submit a model request or replay the effect. Continue the live session
with `/continue`, or resume the stopped session explicitly when ready.

The interactive equivalents are `/effects`, `/effects OPERATION_ID` and
`/reconcile REPORT_PATH`; the path after the space is consumed as data, including
embedded spaces. `/continue` can retain approval for the interrupted work. A
new user request starts a fresh invocation policy scope and cannot inherit
approval left behind by an uncertain operation.

The development journal now uses schema 3 for C-owned parent/child effects and
callback groups. An exclusive writer migrates draft-1/2 journals; read-only
inspection does not change them. Older development binaries refuse schema 3. The index,
quota database, CLI reports and JSONL envelopes keep their own schema 1.
Nested journal rows expose relation with root, parent, depth, ordinal, kind and
root_kind. Callback rows also identify their origin, callback and observed tool.
Resolve uncertain children before their parent: child resolution preserves
the workspace latch and adds no model tool message. Only the root releases
that latch. Prepared interrupted children are recorded as unexecuted failures.
Callback groups never add model tool replies; prepared callback roots are
recorded unexecuted on recovery. The product dispatcher now uses those groups
for hook/contribution SDK calls, including nested post-tool observations.
The C component and product SDK now use the same path. Missing SDK authorization
records an unexecuted child failure and ends the current root; authorize a fresh
proposal instead of replaying partially completed JavaScript. Large SDK results
use artifact envelopes and read_artifact retrieves a verified range. Proposal
hooks can call the SDK with independent C authorization and bounded callback
groups; a prepared proposal resumes without running those hooks again. See the
[journal contract](../../reference/agent/STATE.md#nested-effect-journal-schema-3).
