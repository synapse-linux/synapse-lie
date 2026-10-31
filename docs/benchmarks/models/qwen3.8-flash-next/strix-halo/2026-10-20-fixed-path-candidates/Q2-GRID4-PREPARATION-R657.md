<!-- SPDX-License-Identifier: MIT -->
# R657: private Q2 grid traversal, implemented and host-tested

The distinct R656 hypothesis is now implemented and compiled. This is not a
GPU numerical test or a performance result. R654 remains the selected normal
build; the new entry is reachable only from the standalone operator fixture.

**Follow-up:** [R658 actual GPU qualification](Q2-GRID4-COMPONENT-R658.md)
now completes the numerical/graph/image/timing gate. The uniform regression
and skewed benefit are both retained; no global promotion. The preparation
text below records R657's earlier scope, not an additional GPU execution.

## Concrete change

The sole canonical `RoutedQ2HalfStorageKernel` body is transformed reversibly:
`RoutedQ2Grid4Kernel` permutes the same 20-feature-by-descriptor grid in groups
of at most four descriptors. Every coordinate occurs once. Last groups of
one, two or three descriptors use their actual width; arbitrary descriptor
payload ordering, masks, gathers, scatter guards and row tails are preserved.
No quantized byte, reconstruction operation, F32 accumulation, inverse-scale
product or F16 output rounding is changed. There is no extra mirror or pack.

The shared C17 routed planner and binding validator still own admission. The
private host wrapper enqueues once on the supplied stream and preserves a
failed enqueue without a native retry. No normal model dispatch, user option,
session/KV/reactive contract or public ABI changes. The first 12 numerical
arguments are unchanged; a typed uint32 descriptor count is appended privately
for the last group. The private frame is 100 bytes, with no hidden grid args.

## Actual verification

- Five CTests pass, including ASan/UBSan/LSan, the real private wrapper with
  recording numerical leaves, and reversible source/complete-fixture checks.
- Each map mode checks 10,825,160 coordinates across 1,031 complete small grids
  and uint32 boundary samples. Invalid coordinates leave output unchanged.
- Private capability absent, mixed private axes and wrong target are deliberately
  refused by actual compiler/configure commands (exit 1 as expected).
- The real gfx1151 HIP objects and complete client link pass. All 42 native
  functions and full metadata remain exact to the current selected archive.
- Candidate: 96 used/96 reserved VGPR,
  38 SGPR, 18,560 static LDS bytes, zero scratch/spills, wave32/block256.
  Complete-function byte coverage passes: 2675
  packets versus 2641; numerical static opcode
  counts and all eight block-barrier sites are unchanged. This does not measure
  dynamic instruction cost, occupancy, cache hits or bandwidth.
- Both complete numerical images are statically present in the client. Its
  GPU-masked build-info preflight passes; runtime image loading is unverified.

Artifact: `build/q2-grid4-r657/lie-q2-grid4-qualify`; SHA256 `786a5a0be374e7b75c818720df3721e65c31a4428f97c0f1c3a3503971ec9ae2`.
Peak local CPU 92.125 C; GPU visibility masked throughout.

## Preserved failures and remaining gate

The first compile failed because a standalone integer header referenced
`__forceinline__` before its runtime definition. Explicit host/device inline
attributes corrected it. The first successful candidate then failed the
96-byte frame invariant: `gridDim.y` added implicit HSA fields, giving 352 bytes.
The final explicit uint32 count avoids those fields and uses a 100-byte frame.
Both actual exit-1 records, original sources/metadata and successful later
checks are retained. The audit was not weakened to accept the hidden overhead.

Remaining: a separately frozen, bounded GPU operator comparison, including
full arrays/FP64/guards, partial groups, changed-input graph replay, typed
13th-argument binding, actual full loaded images and paired conditioned timing.
The original-model PP/AR and full-context gates follow only if warranted by
that result. No speedup, quality, MTP, default or future-window grant is claimed.

[Measured stage and source-extent motivation](SELECTED-KERNEL-COSTS-R656.md).
[Actual CPU/static receipt](../../../../../development/validation/qwen-q2-grid4-preparation-r657-2026-10-31.json).
