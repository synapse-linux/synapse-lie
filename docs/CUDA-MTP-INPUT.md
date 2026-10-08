<!-- SPDX-License-Identifier: MIT -->
# Original MTP input stage in C17 and CUDA

The [current shared RMS/add source increment](CUDA-HC-RMS-PRODUCERS-SOURCE.md)
adds complete producers, paired F32 normalization and original packed BF16
addition from retained compiler text. It is uncompiled/unrun. The input-stage
composition and the other fork's MTP integration are unchanged; historical
receipts below do not qualify this subsequent numerical source.

The selected affine4 Flash Next port now has a complete C17 MTP input-stage
submission and binding to pinned resident weights and original held buffers.
It follows frozen TensorFold v0.6.1 `qwen4_exp/cuda/mtp.py`:

1. Embed next-token IDs with one copy into `MTP_E`.
2. Normalize the embedding into `MIXED`/`XS_MIXED`, then apply FC embedding.
3. Normalize the entire hidden-stream row into `MTP_HN`/`MTP_XH`, reshape
   as `rows*streams` rows of `hidden`, then apply FC hidden.
4. Add the embedding projection to every hidden stream and round to BF16.

This stage does not advance `mtp_len`, append attention entries, run the MTP
attention/MoE/HC mixer/head, sample drafts or apply cut/acceptance. The actual
collective request path still uses AR; its previous GPU rates retain their old
source identities. CUDA compilation and original equal-input numerical
acceptance of these new kernels remain open. A HOST-only source-bound receipt
is [retained here](benchmarks/2026-10-06/mtp-input/verification.json).

## Original numerical evidence

A read-only .158 snapshot captures all76 `language_model.mtp.*` tensor headers
from the already-downloaded checkpoint. The embedding norm is BF16[2560];
the hidden norm is BF16[10240]. The latter normalizes all four streams together,
before the FC's reshape. Per-stream normalization would change the algorithm.

The original baseline's existing Triton cache provides TTIR/TTGIR/LLVM/PTX,
metadata and independently disassembled cubins for the two RMS variants and
stream add. The cached source location's `glue.py` hash matches the local frozen
source exactly. Four/eight warps own eight adjacent values per lane in the
RMS variants; the local square reduction, warp/cross-warp tree, output BF16
boundary and adjacent-eight/four-lane group32 sums guide the translation.
Original SASS explicitly fuses the dimension reciprocal and epsilon into FFMA,
followed by SQRT; the retained PTX specifies sqrt.approx/div.full. The existing
attributed inverse-RMS helper matches this sequence. Stream add retains the
original256-element/two-warp/four-elements-per-lane layout.

These artifacts describe original arithmetic; they do not prove the new CUDA
translation's result, compilation or performance. Generic RMS geometry extends
beyond the two captured shapes and requires its own numerical qualification.
No CPU model forward, dependency installation, GPU use or service restart
occurs during collection. Device-free CPU containers mount the original cache
read-only, use an ephemeral RAM temporary directory and are removed after use.
Failed preparation is retained: a multi-file cuobjdump invocation exited0 but
printed usage, a remote string failed parsing, and one container exited1 when
the read-only temporary directory prevented disassembly. Acceptance checks the
actual SASS content as well as exit codes; the final attempt exits0 and removes
its container. The original cache is never rewritten.

## Submission and ownership

Separate ABI1 RMS/stream-add and MTP-input descriptors add no changes to
existing executor, State or numerical operator layouts. The MTP binder borrows
the store's already-pinned typed embedding, FC and norm loans and a held
buffer view. Four disjoint U32 statuses form the guarded chain; final stream-add
status inherits preceding errors. Complete connection/geometry/canonical-alias
validation precedes the first enqueue. Missing residency, geometry drift or
alias errors leave the output descriptor unchanged and submit nothing.

Submission creates no threads, allocations, event waits or State commits.
It uses the caller's ordered CUDA queue, existing embedding/QMM primitives
and the new RMS/stream-add numerical ports. Failure after a partial submission
stops the chain; every loan must survive the caller's completed event or checked
drain. Only completed final status0 permits further numerical consumption.
Working `H` output is not an accepted token, model-State frontier or HTTP event.

The focused HOST test compiles actual C17 validation, binding and submission
against descriptor-only numerical stubs. Debug and ASan/UBSan/LeakSanitizer pass.
Both prefill/decode preserve all six submissions, whole-wide normalization and
the FC reshape. Tests refuse wrong per-stream normalization, wrong row count,
cross-stage/weight alias, stale guard links, missing pins and short loans before
submission; each of the six enqueue failure boundaries stops immediately.
These controls do not dereference model data or execute device arithmetic.
