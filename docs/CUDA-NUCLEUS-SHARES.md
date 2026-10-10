<!-- SPDX-License-Identifier: MIT -->
# Original one-rank nucleus shares in the shared C17 core

`cuda_nucleus_shares.h` ABI1 composes the frozen TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788 `_shares` producer for the one-rank,
unmapped main-sampling branch. It uses the original shared numerical components
and has no HTTP/client dependency. Model input, scaled F64 logits and I64 mass
remain retained for the subsequent HOST draw and any whole-shard retry.

The original operation sequence remains:

1. Sorted F64 top-k with `k=min(count,width)`, including whole-width top-k
   followed by its original backup sort, ID permutation and separate copies.
2. Separate I64 column-plus-offset operation, including offset0.
3. When count exceeds width, original F64 -infinity fill/value cat, then I64
   -1 fill/ID cat. Original columns stay available for the mass gather.
4. I64 mass gather with original columns, then original zero fill/mass cat
   when padded. CUDA `new_zeros` follows `zero_ -> fill_(0)` at the recorded pin.
5. HOST creation and8-byte H2D copy of I64 width, then its original completion
   frontier. Expanded rows use the original broadcast view without materializing
   one width value per row.
6. Original I64 mass sum, then five-input opaque-I64 cat of value bits, IDs,
   kept mass, sums and expanded shard widths.
7. One whole-packet D2H and its completion frontier. The one-rank stacked
   operation is a word-bit view and introduces no collective copy.
8. Original contiguous HOST value preparation: rows1 borrows the packet,
   rows>1 copies each value row. Rows1 also retains original packed strides on
   the unit axes. IDs/masses/sums/widths remain strided packed
   views, supplied as `lie_nucleus_args` to the separately implemented HOST draw.

The original `torch.tensor(...device=CUDA)` constructor uses blocking-copy
semantics: its NVIDIA implementation issues `cudaMemcpyAsync` and then
`cudaStreamSynchronize`. The shared reactive contract preserves that boundary
with two ordered queue entries. `begin` stops after the width copy;
`after_shard_retired` may only submit after its checked completion. The HOST
view may only run after the second completion and checked guard success. Caller
uses the existing inference completion mechanism; this component creates no
event, worker, allocation, runtime query or blocking wait. These entries require
caller serialization and do not themselves certify retirement. Main engine
selection remains open; the [nucleus flow owner](CUDA-NUCLEUS-FLOW.md) now
binds these phases to the existing completion.

All component bindings, future stages and cross-stage consumed loans validate
before prefix submission. Offset, count/k, dtype, sort direction, device, SDK
metadata, geometry, alignment and private extents retain their original checks.
The sole padding loan is reused in stream order after each separate cat. All
other consumed roles remain disjoint, including the existing selection/sort
scratch, HOST width/packet/value loans and immutable guard. Empty unused loans
are required. A late packet/loan refusal cannot launch an earlier stage or write
HOST width. GPU submission failure leaves private outputs uncertain; caller
retains every loan until completion or failed drain. No State or token publishes.

One focused Debug and one ASan/UBSan/LeakSanitizer CTest pass outside ptrace.
The actual C17 composition is tested across every submission-failure boundary,
padding/whole-width cases, all consumed loan types, readonly producer retention,
late metadata/alias refusal and21 synthetic retired HOST bit-copy/view cases.
Unchanged original `_shares`, `_stacked` and `one_rank` AST methods over inert
shape/dtype/stride endpoints match360 cohorts and3384 operation traces:
144 padded cohorts,228 whole-width top-k cohorts and120 zero-offset cohorts.
The unchanged original return expression additionally runs with real NumPy
on21 synthetic HOST packets; all bit patterns, strides, offsets and copy/alias
decisions match. This identifies and corrects initial singleton stride
canonicalization before GPU compilation; initial passing sources/binaries and
their narrower control evidence remain preserved.
Cases include rows1/2/7/35, actual79591/248320 vocabularies, count1024 and entire
width, with zero/positive/negative original offset metadata. No tensor arithmetic
or neural CPU/GPU forward is evaluated by these controls.

Four untouched official PyTorch files extend the same9186a08b2c12b534aa935ca92e3f94834939c06a
URL/bytes/SHA inventory for original constructor, zero/fill and copy frontiers.
Existing numerical CUDA files remain unchanged. All controls are HOST-only;
this increment introduces no CUDA compilation, installed-vendor/math, model,
GPU fault, main sampling, memory-fit or performance acceptance.
[Source-bound receipt](benchmarks/2026-10-07/nucleus-shares/verification.json).

The [nucleus flow owner](CUDA-NUCLEUS-FLOW.md) now connects mass/shares/draw/
retry in shared C17. Next, select it in the actual main grouped producer/request
path. Mapped-ID advanced
indexing and multi-rank gathers remain separate original branches to preserve;
this one-rank entry does not substitute other kernels for them. Original warm/
cut, remembered-prefix State/snapshot/restore and waiting-stream memory pressure
remain. Current coherent SDK, equal-input GPU State/logit/stochastic/mixed/long/
fault checks precede matched repeated performance acceptance. Bench remains AR.
