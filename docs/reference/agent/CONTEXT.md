<!-- SPDX-License-Identifier: MIT -->
# Context and artifact contracts

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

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
