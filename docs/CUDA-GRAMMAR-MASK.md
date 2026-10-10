<!-- SPDX-License-Identifier: MIT -->
# Original CUDA grammar mask — source WIP

This earlier checkpoint's operators are connected to the shared collective/
controller and actual benchmark in subsequent unqualified source.
[Current binding and remaining gates](GRAMMAR-CONTROLLER.md). Neither checkpoint
has new build/test/SDK/GPU/model/performance acceptance.

This checkpoint supplies the concrete shared C17 owner for retained TensorFold
`engine/grammar.py Constraint.allowed/_mask_torch`, with the **separate original
Torch operations**, immutable source/materialization hashes and original CUDA
dispatch. It covers current BF16 logits, little-endian I32 grammar words and
nonnegative vocabulary offsets. It does not select a fused XGrammar apply
kernel, CPU logits operation, index_select substitute or ScatterGather kernel
for the original advanced indexing. Controller/request/bench wiring remains.

All new sources, preceding grammar constraint sources and prepared controls
are **uncompiled/unrun/unqualified**. No SDK, model, GPU or performance campaign
occurs. Source materialization/format/identity/archive/checkpoint checks cannot
prove numerical, lifetime, original tokenizer, native memory-fit or full-path
acceptance. The objective still requires complete functional blocks, grouped
checks, original-weight parity and matched repeated performance.

## Exact source/provenance

All numerical source is PyTorch
`9186a08b2c12b534aa935ca92e3f94834939c06a`, matching the recorded Torch build.
The existing80 candidate,10 logprob and2 vector-gather original files remain
unchanged. The new grammar-mask capsule independently fetches original LICENSE,
[TensorAdvancedIndexing.cpp](https://github.com/pytorch/pytorch/blob/9186a08b2c12b534aa935ca92e3f94834939c06a/aten/src/ATen/native/TensorAdvancedIndexing.cpp),
[PadNd.cpp](https://github.com/pytorch/pytorch/blob/9186a08b2c12b534aa935ca92e3f94834939c06a/aten/src/ATen/native/PadNd.cpp)
and [AccumulateType.h](https://github.com/pytorch/pytorch/blob/9186a08b2c12b534aa935ca92e3f94834939c06a/aten/src/ATen/AccumulateType.h),
with URL/bytes/SHA256 receipts. Frozen XGrammar/DLPack and TensorFold sources
also remain unchanged. First-party control stays MIT; attributed numerical
materializations retain MIT AND BSD-3-Clause and the original BSD3 notice.

The additive generator retains63 existing original pointwise definitions,
adds the original Byte=0/U8 dynamic-cast facade domain and16 selected grammar
definitions. Original worklet/IndexKernel/range bodies are unchanged; two new
execution kernels gain only the uniform immutable U32 guard. Existing source
capsules/materializations are not rewritten. The failed first index-kernel
whitespace/macro anchor materialization exits1 and is retained; the exact
original anchor is inspected/corrected, and the next materialization exits0.
Neither invocation is a compile, arithmetic test or SDK acceptance.

## Original operation order

| Original expression | Current source path |
|---|---|
| First mask's cached `arange(8,U8)` | Original64-thread/index kernel, int64 CUDA accumulation, lazy once per constraint/device mask owner |
| I32 bits `.to(device).view(U8)` | Exact private HOST copy/H2D, same checked ordered transfer frontier; view changes metadata only |
| Byte `unsqueeze >> shifts` | Original unsigned right-shift worklet, broadcast iterator `[8,packed_bytes]`, original128x4 nocast legacy |
| `&1` | Separate original U8 AND/scalar functor and original vector/alignment dispatch |
| Reshape/slice `.bool()` | Metadata reshape/slice; separate original Byte→BOOL Copy/DynamicCast, contiguous128x4 or strided original128x4 dynamic legacy |
| Optional false right padding | Original fill(False), then separate narrow destination bool copy; empty source does no copy; same-dtype contiguous copies preserve cudaMemcpyAsync |
| All rows constrained | Separate original BOOL inversion, then original BF16 masked_fill_ in place; no clone or index tensor |
| Some rows constrained | Original I64 row-index H2D frontier, **advanced gather → inversion → contiguous clone → masked_fill_ → advanced scatter**, preserving Python RHS evaluation order |
| Advanced gather | Original first-dimension vectorized16 eligibility and negative-index behavior where eligible; otherwise original IndexKernel128x4 opaque BF16 |
| Advanced scatter | Original nonaccumulating IndexKernel128x4 opaque BF16, original I64 index normalization and assertions; owner indices are unique ascending rows |

Masked fill's original scalar is BF16 negative infinity, and its original
worklet returns self unchanged for allowed tokens. It permits exactly the
original self/output alias. Other used operands/guard are disjoint. Same-dtype
contiguous clones/copies retain original CUDA memcpy selection rather than
inventing a copy kernel. C17 computes original fastest-first rectangular
strides, singleton removal/coalescing, byte32 eligibility and alignment.
BOOL fill has original vector thread work16 (`io_size==1`); other vectorized
grammar worklets have8. Nocast U8/BOOL/BF16 legacy work and dynamic cast legacy
have4; range work has1. These distinctions were derived from retained source,
not claimed from an unexecuted benchmark.

The partial index path deliberately uses the original advanced-index kernel,
which differs from the previously ported selected-row index_select fallback.
The eligible original vector kernel is shared with its original negative-index
flag enabled. Scatter is the original default nonaccumulating path; explicit
alternate Torch deterministic-algorithm policies need separate admission and
qualification, not an assumed equivalent launch.

Current contracts explicitly refuse unsupported split64-bit TensorIterator
byte-offset shapes; source dimensions/row-index offset themselves retain I64.
Other logits dtypes/platform paths are not claimed by this BF16 CUDA checkpoint.

## Reactive ownership and checked handoff

The owner borrows the inference allocator's nondefault queue and **existing**
completion bridge. It prepares finite private DEVICE/pinned/metadata storage
once, copies HOST bit/row metadata before returning from begin, caches hardware
maxGridY at creation and allocates no C storage in begin/observe/take. It creates
no queue, event, inference worker or runtime Python dependency. Original
XGrammar's opaque CPU matching/compilation storage remains separately scoped.

`BITS` waits nonblockingly for the original bits-to-device frontier. After that
checked retirement it submits unpack/cast/pad. A partial mask then enters
`ROWS` for the separate original row-index-to-device frontier; only after
checked retirement does it submit advanced gather/invert/clone/fill/scatter.
Full masks submit invert/fill after BITS directly. This preserves the original
implicit synchronous transfers' operation order using reactive notification;
it is not evidence of an acceleration.

`SUBMITTED` means final operators are enqueued, **not GPU-complete**. Parent
sampling can follow on the same queue. Take refuses until this SAME bridge is
IDLE after a strictly newer successfully checked/retired generation, proving
all preceding mask work retired. Thus no extra final-mask event/frontier is
introduced and no caller assertion substitutes for device completion. Empty
row masks submit nothing and can be taken without a parent generation.

All operator descriptors validate before submission. Structural refusal
restores externally visible status/borrows. Partial runtime failure retains
poisoned storage/DEVICE loans and its own transfer ticket. Abort drains only
this queue, retires only the mask's own ticket and never retires a parent's
sampling ticket or rolls back already mutated logits. Failed drain preserves
ownership. Close refuses retained holds, in-flight work and active phases;
partial creation remains explicitly closable, including a failure before device
identity acquisition. The enclosing controller must close mask owners before
destroying their borrowed completion/allocator.

## Resource/verification boundaries

Plans disclose complete admitted private arena/pinned/C metadata bytes; status
discloses actual successful arena/pinned allocation handles and allocator pin,
so partial creation is not reported as full allocation. The allocator's physical
segment/reservation overhead is separately authoritative. Counters distinguish
calls/skips, actual successful kernel/copy submissions, checked transfer HOST
frontiers and completed masks after parent retirement. Submissions do not
count successful neural tokens or establish model memory fit/performance.

The prepared CPU fixture validates original dispatch/stride/singleton/alias/
refusal metadata with synthetic DEVICE addresses, including BOOL fill16 versus
other work8/4 and contiguous memcpy selection. It never reads numerical payload
and is **uncompiled/unrun**. Actual owner/controller lifecycle/fault controls,
focused CTest and ASan/UBSan remain required at the grouped check phase. Original
Torch/SDK compiler, U8/BOOL/BF16/index numerical cases, partial/full/padded/off
paths and runtime faults need installed SDK/GPU qualification later.

Next connect real pre-forward grammar preparation, per-slot owners/resources,
decode/prompt masking before sampling, masked logprob capture, advance and
reply-local failures to the shared collective/controller and actual client.
Finish request-spec/refusal/model-compiler reuse and remaining configuration/
single-engine branches, then grouped checks and full original-weight State/
logits/tokens/pressure/long/stochastic parity. Matched repeated performance
follows, Terminal Bench last. Source does not establish whole-engine1:1 or
Python/native performance equivalence.

[Source-only receipt](benchmarks/2026-10-07/grammar-cuda-mask-source/verification.json)
retains actual command exits, failed materialization and verified archive identity.
