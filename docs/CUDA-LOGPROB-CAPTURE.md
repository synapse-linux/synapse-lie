<!-- SPDX-License-Identifier: MIT -->
# Original logprob capture in the shared core — source WIP

The later [selected-row gather source](CUDA-LOGPROB-ROW-GATHER.md) connects the
original vectorized/general fallback and removes the16-row/profile cap described
at this78708f2b checkpoint. Its historical receipt remains unchanged and
unqualified; the three HOST frontiers and original chunk sizes are preserved.

This checkpoint connects the numerical source from9de49759 and collector/I64
selection from87aacbe8 into the original TensorFold17c73e18
cuda/logprobs.capture control path. The source is **uncompiled and untested**.
No original LSE artifact is generated or qualified, no SDK/GPU/model run occurs,
and neither whole-engine algorithm parity nor performance is established.

## Concrete owner and original order

lie_cuda_logprob_capture is a C17 owner on the existing allocator queue and
reusable completion. It admits one top value, exact original128MiB chunk width,
finite DEVICE/pinned/metadata ceilings and every possible admitted row-count
profile for the original typed-I64 top-k scan and sorted result. There is no
additional completion event, worker, queue, runtime Python/ATen, CPU model
forward or CPU logits/reduction/sorting. Immutable original LSE binaries and
symbols remain borrowed through close; module/context resources must also enter
eventual native memory-fit measurement.

One startup DEVICE arena contains the selected BF16 rows, I64 indices, original
FP32 LSE parts/result, gather/cast/subtract output, integer-key roles and original
selection/sort SDK scratch. Same-queue temporary role reuse respects original
last consumers; named values/bits/ordered/token_ids/keys remain protected.
Pinned output and bounded private HOST token/position/index metadata are owned.
There is no hot allocation, SDK query or synchronous wait.

For each chunk, the selected-row path uses the FULL source matrix and original
index_select, including a contiguous accepted prefix. The direct prompt path
uses its one masked target row. Submission/readback order is:

1. Select accepted rows, original LSE parts then finish, I64 accepted-token
   upload, BF16 gather, separate F32 cast and LSE subtraction. Read chosen
   values to pinned HOST storage; retire the existing completion.
2. For nonzero alternatives, submit the fourteen original key operations,
   signed-I64 original sorted top-k, BF16 gather, F32 cast/subtract. Read scores
   and retire a SEPARATE existing completion.
3. Only after scores complete, read alternative I64 IDs and retire the third
   completion. Add rows to the shared collector in original order. Zero
   alternatives skips stages2/3. Finish each chunk before the next one.

Completed numerical guard failures poison ownership and preserve loans. Out of
collector range positions retain the original skip-before-finiteness behavior;
earlier successful add effects survive a later row's failure. READY means the
collector has completed, without accepted model State publication or emission.
take releases its collector/source loans; checked abort drains only this queue,
retires only its own ticket and does not roll back earlier collector rows.

## Core request binding and commit frontier

The shared collective owns a bounded16-profile registry. Equal top and bundle
share a prepared owner; distinct tops need independent finite admission. Slots
borrow and retain collectors/bundles. Binding requires FREE/RESERVED or a newly
admitted FILLING request at its cached starting position, before any new prompt
rows execute. reset/forget retire bindings, including remembered physical States.
Prepared idle profiles survive resident trials. Partial holds and failed owners
remain reachable for checked close; a failed profile is reported as incomplete.

Acceptance retains the actual original path's global DEVICE row indices and
absolute positions, with their metadata counted in the collective plan. Decode
requests capture serially in original selected-stream order. EVERY concrete
collector completes ALL its HOST frontiers before GDN keep/State commit begins.
Grammar advance, MTP chaining and Stream.take follow the existing checked commit
frontier. Prompt joining similarly waits for capture before advance/start/take
and initial drafting. Public sampling/join/verification/accept cannot bypass an
active request. A typed collector and legacy capture hook cannot coexist; an
optional hook returning does not establish concrete numerical capture parity.

No collector creates no profile/module/DEVICE/pinned allocation. The completion
is reused: intermediate nonblocking steps express the original HOST dependency,
without a new event, queue or inference thread.

## Actual benchmark client

The collective/device client accepts --logprobs N:0 captures the chosen raw
target logprob only; positive N adds min(N,vocabulary) alternatives. This is
independent of sampling temperature/top-k/top-p and uses the original raw logits.
Collectors start at the full prompt length and use the admitted output count.
Every emission checks its complete prefix against collector.emitted before the
client records successful outputs. JSONL probabilities records expose absolute
positions, physical IDs, round-trip F32 chosen logprobs and ordered I64/F32 pairs.

The client polls the existing notice/completion descriptors during capture as
well as model/sampling work. It does not implement numerical inference. A build
without LIE_CUDA_LOGPROB_LSE_BUNDLE_C refuses execution before weight loading;
there is no approximate fallback. Metadata-only plans explicitly identify raw
capture resources as admitted during the run, rather than claiming native fit.
The actual run reports prepared/incomplete profiles, active bindings, admitted
bytes, separately owned collector metadata and checked capture/chunk/frontier
counters. Counters cover currently retained profiles, which may be replaced
only when unbound; they are not monotonic lifetime totals across replacement.

Existing HOST collective fixtures link refusing, unselected capture endpoints.
They do not execute this owner or establish numerical/lifetime acceptance for
it. New source and all preceding unqualified blocks still need their coherent
grouped build/control/parser/metrics/ASan/UBSan verification.

## Remaining blocks and qualification

Selected rows currently admit original SmallIndex batches<=16 and32-bit source
element ranges. Wider original chunks REFUSE; the original first-dimension
gather fast/general branches must be connected for broader shapes. The default
Qwen depth6 has at most7 accepted rows per Stream. Direct original chunk source
pointers must preserve the installed artifact's admitted16-byte alignment.

Concrete grammar/xgrammar/window pruning/masking, remaining configuration/head
and single-engine branches remain before grouped verification. Installed
reference Triton version, original LSE compilation artifacts, typed SDK/device
order, complete original-weight intermediate State/logits/tokens, stochastic/
mixed/long/fault/pressure/native-fit checks and matched repeated original/native
startup/warmup/performance remain. Terminal Bench follows those gates.

Only source edits, reads, identity/format/archive and a local checkpoint are in
scope here. No remote job/build/client/handle/lease/window/waiter/reservation is
owned or planned. Failed path reads and truncated outputs are retained under
evidence/logprob-capture-dev-r1; no individual exit code is invented where only
the compound shell exit was observed. Frozen vendor bytes are unchanged.
[Source receipt](benchmarks/2026-10-07/logprob-capture-source/verification.json).
