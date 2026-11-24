<!-- SPDX-License-Identifier: MIT -->
# Private shared-core sampling trace

This owner diagnostic observes ordinary C17 inference dispatch. It changes no
sampler policy, model operation, accepted token, RNG transition, credit or HTTP
publication rule. Enabled capture adds CPU/memory/I/O overhead, so its timings
cannot qualify throughput. Real-header HOST cross-linking and an independently
admitted original-model trace remain separate gates. HOST fixtures are not
model inference or a Terminal Bench quality result.

`--debug-sampling-dir /absolute/private-directory` installs the writer before
the first server job. The existing directory must belong to the server user
and grant no group/other access. The server creates `sampling.trace` exclusively
with mode 0600, including under a restrictive umask. Existing files and symlinks
are refused. HTTP fields cannot enable it; there is no trace-download route.
The library interface in `lie/sampling_trace.h` also serves other C core clients.

Defaults are 2 GiB total, 4096 events and an 8 MiB preallocated record buffer.
Library options support at most 64 GiB total, 4194304 events and a 64 MiB record.
Startup-only `--debug-sampling-max-mb 1..65536` and
`--debug-sampling-max-events 1..4194304` select those existing byte/event bounds.
Both require `--debug-sampling-dir`; duplicates, invalid values and oversize
limits are refused. MB means binary MiB. Defaults and the 8 MiB record buffer
are unchanged. The limits cap actual writes and callbacks; they do not reserve
disk space, alter generation or make a capped file complete. Freeze explicit
limits in a diagnostic plan: the default4096events cannot cover a14114-token
sampled response. HTTP clients cannot enable or resize capture.
BEGIN and END also consume events. Arrays are bounded to 1048576 entries and
breaker records to 65536, with at most 20 tail IDs each. No callback allocation,
model read, tokenizer call, extra draw or retry is performed by the writer.
It serializes borrowed data synchronously before those loans expire.
These memory bounds cover the writer, not the numerical provider's existing
row/mask/penalty projection workspace or other core resources.

Caps, invalid metadata and write faults make capture incomplete while ordinary
inference continues. The server retains the writer until the stopped core
owner is joined. It then finalizes the trace and reports counts/completeness
and final I/O status. Explicit diagnostics exit nonzero for incomplete capture.
A retained owner-release failure retains both contexts until process exit and
does not create a false terminal trace. No raw IDs, rows or request content are
printed by the count-only reader or added to management endpoints.

## Selected-decision capture (HOST qualified, not model qualified)

R1084 implements an explicit startup-only selected-token diagnostic.
[R1082](validation/mini-length4-empty-stops-r1082-2026-11-14.json) proves three
retired empty replies are genuine model STOPs, without cache reuse or exhausted
limits; their actual terminal target rows/RNG were not recorded. Capturing an
entire long original conversation exceeds practical full-trace byte bounds.

Repeat `--debug-sampling-token ID` for 1..16 unique uint32 IDs, alongside
`--debug-sampling-dir`. Zero and UINT32_MAX are valid numeric IDs; actual model
metadata determines their meaning. There is no hardcoded model EOS or automatic
selection. Invalid, duplicate, overflow and excess values refuse startup; HTTP
clients cannot select or enable capture. Omitting this option preserves full mode.

`lie_sampling_trace_open_selectedat` copies the immutable policy and exclusively
creates private `sampling-selection.json` plus the existing framed trace. The
versioned sidecar declares `mode=selected-decisions`, selected IDs,
`full_inference_coverage=false` and all limits. R1084 used a 4194304 source
callback cap. R1180 separates that resource from serialized records: rebuilt
selected writers default to 16777216 source callbacks; `max_events` still permits
at most 4194304 stored records and `max_bytes` bounds actual writes.
`lie_sampling_trace_open_selected_boundedat` accepts an explicit source budget
from 1 through 16777216 without changing record, byte or scratch limits. The
sidecar records that exact budget; readers enforce the recorded value, including
the old 4194304 limit. Raising the current ceiling cannot repair an old failed
capture. The ordinary selected opener remains source compatible.
The writer counts and validates all delivered callbacks, but stores only matching
DECISION records, including unchanged proposal/verification/deferred flags,
raw Float32 rows, masks, penalties, DRY history/breakers and causal RNG. Intentional
filtering is not a dropped record. No per-callback allocation or inference occurs.

Use `lie_sampling_trace_close_selected`, not full close. The wrong close API
refuses without consuming its handle. Global `info.complete` ALWAYS stays false;
the separate boolean reports selection completeness from actual core counts and
final writer I/O. Source gaps, caps, invalid/missed events, selected limits and
write/fsync/close failures remain failures with a nonzero server exit. Zero
selected records may be a complete selection but establish no inference. A failed
owner retirement still retains both contexts and never creates a false closure.

The separate `tools/qualification/sampling_selection_reader.py` requires the
sidecar, checks selected kinds/IDs, matching header limits and real counters.
Its count-only output keeps full coverage and qualified inference false. A
selection-complete claim additionally needs `--server-log` and `--server-exit`:
the actual exit receipt schema `synapse-lie.sampling-selection-server-exit.v1`
binds successful exit, server hash and the trace/selection/log SHA256 values.
The exact server lines must report `complete=no final_io=ok` for the full trace
and `Sampling selection: complete=yes full_inference_coverage=no`. Bind these
artifacts and their source with the qualification inventory; a footer alone
cannot prove successful fsync/close. The original full reader stays strict.

Four focused normal and four native ASan/UBSan/default LSan CTests pass, including
actual synthetic HTTP/core off/full/selected output identity and strict failure
exits. All 16 retained full-mode files remain byte-identical; selected rows/RNG
match their full counterparts after borrowed data poisoning and across interleaved
jobs. Privacy, source/record/byte caps, faulty I/O, startup refusal and false close
bindings are tested. HOST peak is 89.375 C. No model or original-task quality claim
follows. Actual terminal association still requires a retired physical witness.
R1086 now rebuilds 58 coherent C17 archives and links the real-provider candidate
with all six numerical archives unchanged. Masked HOST no-model startup passes;
its 21 dynamic libraries, 475 imported interfaces and 41 version names match the
retired target-qualified baseline. This is HOST/static readiness. Actual target
loading and fresh bounded model equivalence/capture remain pending. R1081 has
fully retired and collected; this preparation creates no GPU admission.
[Source-bound HOST qualification](validation/mini-selected-sampling-capture-host-r1084-2026-11-14.json).
[Coherent provider link](validation/mini-selected-sampling-provider-link-host-r1086-2026-11-14.json).

R1087 subsequently completes actual target qualification: eight sequential real
servers, 16 derived requests over an identical 32707-token input, cold and exact
RAM repeat, AR and embedded MTP. The old/full server and new off/full/selected
variants emit identical IDs and terminal metadata. New full decision states
match the retained control; selected records match the exact subset of full
states, including raw rows, history, masks, penalties, RNG and proposal/deferred
fields. Source callback counts agree. Actual MTP draft counters are positive
for all eight MTP requests and zero for AR; mapped libc/libm pairs match the
frozen runtime in all eight servers. All 200 inventory hashes and six traces are
collected; unchanged local review is identical. HOST replay peak95.125 C.

The native external checker exits1 because both ports are not freely bindable;
its two owned scans/KFD/boot/model/receipt checks pass. The unchanged later
read-only checker exits0 with both ports free. Both actual receipts are retained;
explicit reconciliation collects them without rewriting a native failure or
restarting inference. TCP state at the initial failure was not recorded, so no
specific TCP cause is asserted. This qualification establishes nonintrusion in
the bounded cases, not a canonical speed gain, original Mini result, arbitrary
live-state equivalence or actual original terminal-distribution replay. Next:
capture and bind actual original-task decisions and inspect history/law.
[Collected original-weight diagnostic](validation/mini-selected-sampling-original-result-r1087-2026-11-14.json).

## Optional first-target anchors

`--debug-sampling-initial-targets` adds the C17 initial-anchor consumer to either
full or selected capture. It requires `--debug-sampling-dir`, remains off by
default and is refused as a client-supplied HTTP field. It creates an exclusive
0600 `sampling-initial-targets.jsonl` under the same owner-only directory. The
file records one first TARGET per job, actual RNG words, configured seed,
conditions/position and raw-bit fingerprints. No RNG draw, sampler policy,
model/KV operation, response repair or trace-schema change is introduced.

For first-target capture alone, use `--debug-sampling-initial-only` with
`--debug-sampling-dir DIR`. Only the private JSONL file is created by the
sampling observer. It uses the standalone writer bounds of 32 MiB, 65,536
jobs and 16,777,216 source callbacks. The CLI rejects trace-only token filters
and trace size/event options in this mode. The core observes a decode batch
when a selected job has yet to publish its first output. All selected rows
in that batch keep their original order and sampling callbacks. Continuing
jobs alone use ordinary decode. Source counters in this mode cover only the
observed batches. Use the
separate request witnesses to associate the first draw with physical IDs.

In combined mode the wrapper forwards all callbacks to the existing writer, even on its own
failure. The server retains both contexts until the source owner stops/joins,
then closes the wrapper before the downstream trace. Retained-owner failures
do not finalize either writer. Source caps, missing/late/deferred/forced initial
targets and final I/O remain diagnostic failures; check both actual close
returns, producer exit and final SHA256 inventory. A good footer alone cannot
prove final I/O. Selected tokens can omit the first draw while the separate
anchor still records it; full entropy and neural state remain unrecorded.

Defaults:32MiB,65536jobs and, after the R1180 rebuild, at most16777216source callbacks, tightened by the
downstream observer's source cap. A full trace's smaller default4096source cap
still applies; selected mode uses its independent source bound. No memory/file
is allocated for the disabled consumer. Bound the diagnostic in a frozen plan.
Bind each usable initial anchor to the actual physical prompt and first-target
conditions before any replay claim. The private reader exports counts only and
never claims final I/O, prompt binding, inference or task quality on its own.

R1180's normal and ASan/UBSan/default-LSan HOST checks exercise 4687635 source
callbacks with four selected records and unchanged trace size. Lower source
caps, record/byte caps and final I/O faults still fail. Twelve focused CTests
pass; the complete HTTP fixture is not rerun because root configuration requires
the unavailable `yaml-0.1` dependency. Its actual configure exit1 is retained.
The unchanged original high-suite trace still has invalid source coverage and
server exit1 under the updated reader. No original-model server is rebuilt or
requalified by these checks; no Mini task, sampler or numerical path is changed.
[Source-budget qualification](validation/mini-sampling-source-budget-r1180-2026-11-16.json).

R1124 qualifies13normal and13ASan/UBSan/default-LSan HOST CTests, including
synthetic HTTP full/selected/MTP forwarding, omitted first draws, source caps,
startup privacy/exclusivity, forced final-I/O failures and retained-owner
shutdown. All sampled fields/counters match; independent cores have distinct
random output namespaces, checked separately. Same-source native writer tests
also retain byte-identical selected trace/policy output. These are synthetic
HOST results. The current original suite remains on its immutable earlier
binary; a new original-model scope is required after its complete release.
[Initial-anchor API and limits](../../tools/qualification/sampling_initial_anchors/README.md).
[Server integration and retained failed checks](validation/mini-initial-target-anchors-server-r1124-2026-11-15.json).

R1125then rebuilds59C17archives in a fresh tree and links the new consumer to
the same six retained numerical archives. No numerical object is recompiled.
The link contains the actual provider and no unavailable/fake executor. Masked
no-model startup and static requirements match the retired qualified control:
21DSOs,475imports and41required version names. A refused initial validator
included the intentionally replaced stub in its expected HTTP object set; the
corrected exact replacement check and actual exit are retained. This is HOST
readiness, not fresh target loading, model-state equivalence or original Mini
quality. The currently admitted server stays unchanged. Actual off/on AR/MTP
anchor equivalence must follow its complete release under a new frozen plan.
[Provider link, snapshots and remaining gates](validation/mini-initial-target-anchors-provider-link-host-r1125-2026-11-15.json).

## Effective state and API versions

Scope ABI 2 extends the unqualified R1041 scope ABI 1 with a separate borrowed
DRY-history view. Legacy single-row observation ABI 1 and core observation ABI 1
remain unchanged. Rebuild source-pinned provider/consumers together; old scope
layouts refuse admission rather than silently losing fields.

`lie_dry_history` returns the actual chronological effective window as two spans
at the ring boundary. It does not prepare penalties, allocate, change dirty
state, policy or RNG. The selected sampler supplies it separately from ordinary
repeat/frequency history. Those windows can differ or the latter can be empty
when `repeat_last_n=0`. This closes a diagnostic completeness gap for such
configurations; it is not evidence that it caused a running task failure.
HOST checks cover wrapped/reset/cloned rings and unchanged penalty values,
plus nine observed selected-sampler decisions with unchanged tokens and RNG.

## Wire version 1

All integer fields are little endian, without native structure padding.
Float32 fields store their IEEE binary32 bits, including NaN payloads, infinity
and negative zero. Signed seed/token fields retain their two's-complement bits.
No text normalization, rounding, clipping or lossy representation is used.

The 48-byte file header is:

| Offset | Type | Value |
| --- | --- | --- |
| 0 | 8 bytes | `LIESMP1` followed by NUL |
| 8 | u32 | Wire version 1 |
| 12 | u32 | Header bytes, 48 |
| 16 | u64 | Maximum total bytes |
| 24 | u64 | Maximum event count |
| 32 | u64 | Maximum record payload bytes |
| 40 | u32 | Scope ABI 2 |
| 44 | u32 | Legacy observation ABI 1 |

Each frame has an 8-byte `LSREC1`/two-NUL marker, u64 payload length and u64
one-based ordinal, followed by the payload and a u64 FNV-1a checksum over that
24-byte prefix plus payload. The offset basis is 14695981039346656037 and the
multiplier is 1099511628211, modulo 2^64. This detects framing/truncation errors;
it is not authentication. Bind collected files to the normal cryptographic
source/runtime/artifact inventory before treating them as evidence.

Every ordinary payload begins with kind/flags u32, job identity u64,
position/reserved/status/identity-length u32, then fewer than 64 private identity
bytes. Flags bit 0 records initial reasoning state and bit 1 forced generation.
Kinds 1/2/3/4 mean BEGIN/DECISION/MISSED/END. END is a numerical executor cycle,
not request retirement, successful UTF-8 publication or a task-quality outcome.

A DECISION appends:

1. Decision kind/token/accepted/deferred u32; RNG before/after u64; proposal token
   u32 and proposal-probability bits u32.
2. Nine u64 counts: logits, optional logit-ID mapping, mask bytes, ordinary
   history, penalty records, proposal entries, bias entries, breakers, DRY IDs.
3. Policy fields in order: temperature/top-k/top-p/min-p u32 bits, min-keep/seed
   u64, repeat-penalty u32 bits, repeat-window u64, frequency/presence u32 bits.
4. Dry-present u32; when present, multiplier/base bits and allowed-length/window
   u32. Then raw logits, mapping, mask bytes, ordinary history, three-u32 penalty
   records, proposal IDs/probability bits, bias bits and chronological DRY IDs.
   Each breaker ends the payload with head/tail-count u32 and its tail IDs.

An END appends status/emitted/stop/position u32, drafted/accepted u64 and the
emitted token bits. BEGIN and MISSED have no further fields. An unmapped MISSED
may have zero job identity and empty output identity; missing data cannot
qualify those predictions.

The terminal payload kind 255 contains its complete claim u32; bytes before
footer, seen/written/decision/dropped counts u64; failed/limit/system-error u32;
core revision/delivered/missed/scope/incomplete counts u64; and core enabled,
capture-failed, last-scope/last-operation status u32. It has the same framing.
No trailing bytes are permitted.

A complete claim requires decisions, matching callback counts and no lost,
capped, failed or incomplete scope. Healthy empty files remain unqualified.
This is completeness of observer delivery. GPU-only greedy predictions may
still lack host rows; independently reconcile reached numerical paths,
proposal/verification coverage and committed outputs before numerical claims.
The footer can already exist before a later fsync/close error, so **also require
the successful final writer/server exit and its retained receipt**. Footer
framing alone cannot prove final I/O, inference or quality. Failed/incomplete
files and actual exits are retained; no prefix is relabeled a full capture.

`tools/qualification/sampling_trace_reader.py` streams frames under the same
bounds. Its CLI emits closed numeric counts only. Programmatic borrowed views
remain private for later probability/RNG replay. It rejects truncated,
reordered, corrupt, overlong, trailing, symlinked, hard-linked or non-private
inputs, and explicitly reports that final I/O and inference are not qualified.

## Qualification

R1042 adds private wire/fault controls and a synthetic actual-core/HTTP lifetime
fixture; existing generation, MTP, loop, completion and retirement tests remain
separate. The original Mini/Harbor/task/parser/verifier and saved live server
are unchanged. Real HIP/provider linkage, original HTTP/MTP capture, canonical
trajectory reconstruction and any resulting generation correction remain open
under the existing TB-A01/TB-A02 register.
[Source-bound HOST checks](validation/mini-sampling-trace-writer-r1042-2026-11-13.json).

R1043 compiles the actual selected adapter/engine with genuine installed HIP
headers and cross-links the current C17 server/core/writer/sampler owner with
the retained numerical archives. All56non-engine model members and every HIP
object remain byte-identical. The link selects no older embedded sampler
members, resolves the seven required C17 entry points exactly once and shares
the GNU-unique TLS observer between adapter and engine. No fake SDK is used.

This local cross-link uses real direct SDK DSOs but permits their unresolved
transitive SDK dependencies with `--allow-shlib-undefined`. It is not target
loader qualification; no server is executed or installed and no actual trace
is claimed. Feature macros, reached dispatch and numerical cache identity also
need comparison with the selected target recipe before a GPU plan; unchanged
kernel bytes alone do not close that gate. The existing original suite keeps
its saved production binary.
After its strong closure/release, target loading, actual HTTP/MTP capture,
coverage and final-I/O receipts still need separate qualification.
[HOST link and retained limits](validation/mini-live-provider-host-r1043-2026-11-13.json).

R1044 completes the previously open profile comparison. R1043's unexecuted
HOST candidate omitted the live HC panel define and selected a different MTP
source variant; it remains unqualified and is not a replay candidate. R1044
instead uses the independently pinned actual engine source unchanged, with its
recorded defines, cached-vector MTP route and adapter numerical cache identity.
The engine header is byte-identical. The current adapter differs from the live
source only by the passive scope and its two nesting checks. Across all43C17
sampler units, exact source normalization removes only the diagnostic tag and
borrowed DRY-history getter; normal policy/math/RNG source matches. All104Qwen
C17 model-owner units also match. Selected numerical archives remain preserved.

Twenty-four normal/ASan/UBSan/default-LSan HOST checks pass after exposing the
startup bounds. Actual HTTP fixtures verify maximum values in the wire header,
unchanged outputs/counts after event-cap exhaustion, incomplete capture with
nonzero diagnostic exit, and rejection of client-supplied diagnostic fields.
The original integer parser's supported plus/leading-space spelling is retained.

Target loading and actual HTTP/MTP observation are still open. The local link
still permits unresolved transitive SDK DSOs. An optional current canonical
native/cached source recipe fails its exact patch-count check; the retained
qualified source is used without claiming that producer repaired. Two complete
original request bodies and physical input/output witnesses are now privately
bound for a later diagnostic. They contain no seed, so a fresh replay must not
be called exact original RNG/trajectory reproduction. No new GPU run, task
retry, EOS mask, reasoning cap, answer repair or quality fix is claimed.
[Matched profile, bounded startup and remaining gates](validation/mini-live-profile-match-r1044-2026-11-13.json).
