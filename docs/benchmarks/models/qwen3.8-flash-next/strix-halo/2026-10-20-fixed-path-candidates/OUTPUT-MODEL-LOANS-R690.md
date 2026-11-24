<!-- SPDX-License-Identifier: MIT -->
# R690: actual model output-projection pointer origins

All72 opaque W/X/Y/stream records from the actual model have payload residues
`[0,0,0]` modulo256. Both R685 native/full-tile arms match R688's aligned
component envelope, rather than the original guarded fixture's32/32/64 tuple.
This closes the missing runtime-origin observation for this plain-output
family. No new PP/TG, numerical/model-quality or hardware-cause claim.

| Actual model arm | Records | W/X/Y mod256 | Weight pointers | Input pointers | Output pointers | Streams |
|---|---:|---|---:|---:|---:|---:|
| loan-control | 36 | [0, 0, 0] | 36 | 1 | 1 | 1 |
| loan-candidate | 36 | [0, 0, 0] | 36 | 1 | 1 | 1 |

Each record is an opaque borrowed pointer after one original C17 API enqueue.
The observer reads no GPU value and queries no allocation base or tensor name.
Ordinals are not named-tensor identities. All records and extent checks are
published in the CSV, including full addresses. This is C1-only host metadata,
not a production concurrency contract or a fresh per-dispatch kernel trace.

## What the observation resolves

R688 changes only device allocation views, preserving all source values,
complete outputs, numerical image and event protocol. Guarded origins give
native/full-tile latency−2.507202%; aligned origins give+0.634872%, with both
replicates and both inner orders agreeing. R690 now observes the latter
tuple in all36 calls of each actual model arm.

The R683 positive remains a valid measurement of its guarded fixture; it
does not establish a gain at the model's observed origins. R685's unprofiled
model PP regression−0.173863% remains unchanged. The results match in sign,
but component events and model phases have different timing scopes: do not
equate their percentages or attribute all of R685's loss solely to alignment.
Cache/coalescing, physical DRAM bandwidth and a hardware mechanism remain
unmeasured. No old numerical output, raw sample or failure is discarded.

Future plain-output performance qualifiers must use the observed origin
envelope while retaining the guarded numerical/corner cases. This is not a
blanket alignment claim about other tensors, regimes, shapes or models.
Other families need their own source/runtime evidence. Normal R654 remains
selected; the private complete-tile model path stays OFF. No unchanged256K
retry or post-hoc context cutoff is justified.

Use the observed allocation envelope in future plain-output performance qualifiers while preserving guarded numerical cases and all old evidence. Return to the larger current SSM/Q8 stage: audit named-register lookahead readiness and actual machine-code waits before a distinct same-arithmetic candidate. No unchanged full-tile model retry or fitted context cutoff.

## Actual build and original-model scope

R689 compiles a bounded C17 formatter and link wrapper. The actual current
DenseF16Gemm caller invokes the wrapper exactly once, preserving the borrowed
arguments and stream; it calls the real entry once before emitting metadata.
Native failures, short/failed writes and record overflow fail the diagnostic
without another enqueue. Twelve normal/sanitizer CTests pass, including
36864 valid formatting combinations per mode, all small-capacity refusals,
native/stream forwarding and sticky failures. The independent Python reader
passes40 wrong-record controls and accepts arbitrary nonzero origins.

The initial normal observer build retains all37 normal images. A second
host-only link attaches those same observer objects to the exact R684/R685
composition, retaining all38 complete GPU images and all original archive
inputs. No numerical or executor source is rebuilt, no original binary or
provider archive is modified. This is an incremental diagnostic link, not a
new clean-product build or default delivery.

Two original-Qwen-Q2 requests, one per OFF/ON arm, use identical physical2048
IDs, C1 ordinary AR/chunk2048/TG1/cache0/noMTP, capacity262273/Yarn2 and the
existing shared-core frontend. Their sole variant delta is the existing
complete-tile OFF/ON switch; both include the same observer. All36 records
per arm, complete physical prefixes, native first token11, storage policy,
source metadata, and both selected whole-image prefixes pass. The prior R685
trace remains launch-selection evidence for the unchanged composition; no
new dispatch trace or all-module runtime census is claimed.

Logging invalidates throughput. The recorded raw bench timing fields are
diagnostic only and are not a new PP2048/TG128 benchmark, cache/concurrency/
HTTP/MTP or task-quality qualification.

## Test failures and complete retirement

R690 passes90 scope/stage/failure controls,19 whole-review mutation controls,
20 simulated fresh-state controls and both actual successful-child CPU flows.
Synthetic method fixtures are separate from the two real GPU model requests.
Two initial CPU checks exit1: an incorrect expected changed-function set and
a staged source fingerprint made stale while fixing the per-arm review call.
Their original outputs/draft/source reconstruction are retained. Regeneration
restores exact source binding and strengthens the unchanged-preflight check;
the actual successful-child tests exercise both arm-specific review calls.
All corrections precede plan freezing and GPU admission. No failed GPU attempt
or observation-timeout restart occurred in R690.

Both actual model commands, masked preflight, frozen independent reviewer
and original driver exit0. All48 artifact hashes, exact saved CPU replay and
two independent external retirement scans pass. Original driver elapsed
37.826s; sampled CPU/GPU peaks58.375/66C under100C.
The exact registry links, unchanged boot/model metadata, empty owned PID/start/
groups and empty KFD pass. External scans precede CPU replay; no later scan or
waived-lock/port operation is claimed. Waived leases=[]/ports=[]; no owned GPU
job, lease, waiter, reservation or future grant. No remote build, install,
tuning, heavyweight model hash, conversion, foreign cleanup or deployment.

The existing independently pinned MIT Gufo numerical port and notices remain
at f783fedb9bea2ec7de941f6da4e02f4a4596b29e. New C17 observer/reader glue is
first-party MIT. Original Q8 codes/F16 scales, activations and F32 publication
are unchanged; no new quantization or precision narrowing.

Plan `c76bfdff8937bc760fa4f22ed45c574fc199f50f3934c87ea5ebeee0f8c76859`.
Strong `76f6d106844b705a0e981ff4c09e41b95d4f2a6791a63506275b9f4399776e02`.
Release `020fce366af8a196e14fd51d9a76d0732970dc905a18c1d3e9ce243cfb07989c` at `2026-10-31T21:45:02.429646+00:00`.

[All72 actual pointer records](OUTPUT-MODEL-LOANS-R690.csv).
[R688 controlled origin experiment](OUTPUT-ALLOCATION-ORIGIN-R688.md).
[R685 actual PP2048/TG128 result](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md).
