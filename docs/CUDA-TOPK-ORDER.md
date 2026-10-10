<!-- SPDX-License-Identifier: MIT -->
# Original sorted top-k and I64 gather composition

Shared C17 `cuda_topk_order.h` ABI1 now composes the original NVIDIA sorted
F32/F64 top-k for admitted contiguous cohorts, including small widths and
whole-shard fallback. `cuda_gather.h` ABI1 is independent of model, HTTP or
client and can also serve the original nucleus mass gather. No Python/Torch
production dependency is introduced.

## Original ordered submissions

The sequence follows pinned PyTorch9186a08b2c `TensorTopK.cpp`:

1. Original unsorted single/multiblock radix top-k. Even k=full vocabulary uses
   this selection; no direct full-logit sort shortcut is substituted.
2. For1..4096 columns, original inplace bitonic/warp/block radix key/I64-pair
   sort. Singleton columns have no sort device submission.
3. Above4096 columns, original backup sort returns sorted values and a column
   permutation. Original I64 gather applies that permutation to the existing
   top-k IDs, rather than interpreting it as physical vocabulary IDs.
4. Separate same-device D2D copy of gathered IDs, then separate value copy.
   Each preserves the original checked copy/last-error frontier. No fusion,
   readback, additional stream/event/worker/wait or State publication is added.

Backup sort keeps its previously preserved per-row/full/segmented CUB branches.
Prepared SDK plans and private loans replace hot temporary allocation/query;
their numerical kernel/order is retained. [Sort scope](CUDA-SORT.md).

## Gather metadata and numerical source

Contiguous I64 input rows, I64 indices and separate contiguous output preserve
original TensorIterator output/source/index operand order. Source is restrided
to zero on the gathered last axis. Reorder stays columns-before-rows; singleton
axes coalesce with the original stride replacement. The resulting byte-stride
calculator is the original25-dimension `OffsetCalculator<3>` and U32 divider.
The original first-dimension vectorized gather is ineligible: all admitted2D
index operands have fastest stride8;1D iterators fail its dimension predicate.

Numerical source mechanically retains10 original definitions, including the
opaque8 assignment, device index-range assertion, byte-offset lambda,128-thread/
eight-item kernel, OffsetCalculator and dividers. Only a uniform immutable U32
guard is added to the execution kernel. Original NVIDIA launch bounds resolve
to128/8 on SM121; the default nonverbose assertion retains its full predicate.
CUDA compilation and installed-vendor/math equivalence remain unqualified.

Rows1..65535 and positive columns<=source width are admitted within the
conservative original32-bit byte-index bound. Arbitrary strides, first-axis
fast gather, zero-length and split64-bit iterators are outside this component
scope; the default35-row/248320-vocabulary main path fits. No CPU neural
forward or tensor payload emulation exists.

## Ownership and failure

Both components must match dtype/rows/k/direction/stream/guard. Inplace sort
borrows selection values/IDs. Backup sort borrows selection values as input;
sorted values, column permutation and gathered IDs are separate private loans.
Every other consumed extent is disjoint across components, including top-k
input/scratch versus sort output/CUB storage. Unused gather loans are empty.
Metadata and compiled SDK version refusal precede every device submission.
Version preflight compares constants, never queries CUDA; private components
retain their own checks. Existing public top-k/sort layouts and medium-only
sorted entries are unchanged.

All loans remain PRIVATE sampling workspace through caller retirement, also
after partial failure. A nonzero guard suppresses the custom kernel; CUB and
final D2D copies can still access private loans. This is not atomic result or
accepted State preservation. Owner completion/status governs later publication.
No allocation/query/readback/event/worker/wait is added during submission.

## Actual qualification and remaining main integration

Four focused Debug and four ASan/UBSan/LeakSanitizer CTests pass outside ptrace:
existing top-k/sort and new gather/order owners. Controls exercise all sort
branches, F32/F64 directions, multiblock passes, singleton/no-op cases, cross-
component aliases, SDK refusal and every actual submit/copy/error frontier.
The initial Debug exit8 is preserved with actual failing binaries; its two
new fixtures compared unspecified C struct padding. Field comparisons fix the
tests without changing any production/numerical body. Corrected runs exit0.

An independent fixture compiles unchanged original TensorIterator methods,
OffsetCalculator, fast-gather predicate and sorted top-k control over inert
HOST endpoints. It matches408 metadata layouts and263 original submission
orders, with1224 original byte-offset probes. This does not evaluate GPU tensor
payload, sorting/arithmetic, model State, logits, tokens or performance.
Source regeneration passes; all55 preceding numerical files remain unchanged.
Five small original files are fetched independently at the same pin. A partial
extra-fetch exit1 after recording IndexKernelUtils is retained; the second file
was already present, and both recorded source hashes verify without refetch.
[Source-bound receipt](benchmarks/2026-10-07/topk-order/verification.json).

Main GPU sampling still needs original BF16 singleton/cat/casts, F64 scaling/
maximum/exp/floor mass, I64 sums, padded shares and all-launch-before-readback
group production, nucleus whole-stream retry and request/output selection.
This additive ordered top-k is available to that producer; bench remains AR
and has not selected the new main sampling path. Warm/cut/prefix/pressure and
the remaining full-engine branches also remain required. Owner sequencing
defers new GPU/evaluation campaigns until functional implementation is complete.
Then coherent SDK/provider/consumer compilation and current-source original/
native numerical/State/logit/token/stochastic/fault checks must precede matched
repeated performance acceptance. No whole algorithm/performance parity follows.
