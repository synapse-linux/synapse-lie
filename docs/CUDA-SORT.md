<!-- SPDX-License-Identifier: MIT -->
# Original small and whole-shard backup sort

Standalone `cuda_sort.h` ABI1 brings original contiguous F32/F64 sort under
shared C17 planning, span validation and ordered enqueue, independent of model,
HTTP and client. No worker/event/readback/execution allocation/query/wait or
accepted State publication is added. Main selection and new CUDA compilation/
arithmetic remain open.

## Original algorithms and modes

INPLACE sorts supplied keys/I64 pairs for1..4096 columns. One column is a no-op;
2..32 uses original unstable bitonic,33..128 original stable warp merge, and
129..4096 original1024/2048/4096 CUB block radix. Admission queries separately
retained **unguarded original** small kernels for occupancy. Selected guarded
kernels preserve numerical bodies, padding, NaN/tie rules and invalid values.

OUT_OF_PLACE accepts>4096 columns, returning sorted input keys and their
row-column permutation. Original SortStable.cu selects:

- one segment or width>=1,000,000: fill one reverse-index row, then separate
  original CUB radix pair sorts for every segment in row order;
- 2..127 segments: fill int2(segment,column), global value/pair radix sort,
  stable radix key sort over low segment bits, original postprocess;
- 128 or more segments: fill all reverse indices, original CUB segmented pair
  sort with the original offset iterator.

The global first sort retains its otherwise-discarded keys output. Pair sorts
use original OpaqueType<8>; secondary keys and segmented pairs stay I64. Item/
segment counts remain I64 and original bit ranges are preserved. Fills use1024
threads, global postprocess512, and original U32 IntDivider. No passes are fused.

This contract accepts1..65535 rows and at most INT_MAX elements in one admitted
contiguous batch. Original larger-than-INT_MAX batching and arbitrary-stride/
dtype Torch interfaces remain outside its accepted scope; refusal precedes
submission. Five-slot/35-row model cohorts and248320-wide fallback fit. This
is not completion of every original engine branch or arbitrary Torch sort.

## Loans and failure

C17 accounts for original reverse-index, pair and discarded-key storage with
16-byte span packing. Actual occupancy/CUB queries are admission only; SDK plans
bind shape/dtype/direction/mode/compiled version. The same CUDA device/session
owns query and execution. Zero-byte CUB plans borrow one byte to avoid accidental
hot queries. Unused loans are empty; used spans are disjoint/aligned/bounded.
Refusal preserves plans/submits nothing; failure stops the actual enqueue frontier.

All keys/results/temporaries are private sampling workspace retained through
retirement after partial failure. Custom kernels obey guard; CUB can still
access private input/results/scratch. Guard does not promise atomic result
preservation; accepted State is never published here.

## Qualified boundary and remaining integration

Two Debug and two ASan/UBSan/LeakSanitizer CTests pass outside ptrace: algorithm
transitions, both dtypes/directions, every submission/failure frontier, SDK
mismatch, missing/short/unaligned/overlapping loans and zero-byte CUB plans.
Independent original-source HOST comparison matches1470 selector/geometry cases.
Small/medium original methods change CUDA launch syntax only to inert calls;
the original large selector stays unchanged. Choices, geometry and segment bits
match; scratch extents are contract-tested, outside this independent oracle.
No tensor payload, CUB sort or neural CPU forward is evaluated.

The generator retains21 original definitions, six uniform guards and two
unguarded occupancy kernels. All55 previous numerical source files, including
33 reduction/35 top-k definitions, remain byte-identical to R5. Six official
files are independently fetched at the same recorded pin/BSD3 notice; one wrong
SortKeys header URL404/exit1 is preserved.
[Source-bound HOST receipt](benchmarks/2026-10-07/sort/verification.json).

A source-only guard-declaration formatting correction preserves all21 original
definition hashes, C17/test sources and prior numerical bodies. The staged
whitespace exit2 is retained; corrected source regeneration/check exits0.
No HOST suite is repeated. [Correction receipt](benchmarks/2026-10-07/sort-format/verification.json).

An additive shared ordered entry now preserves unsorted top-k -> sort values/
column permutation -> gather existing top-k IDs -> separate ID/value copies.
It is not yet selected by the main producer. [Current scope](CUDA-TOPK-ORDER.md).
Existing sorted top-k entries still accept129..4096 only and retain their
layouts/behavior. Main BF16
singleton/cat/conversion, mass/shares/readbacks and fallback/request selection
remain. Owner sequencing defers GPU/evaluation until functional implementation
is complete. Then coherent SDK/provider/consumer compilation and original/native
GPU numerical/State/logit/token acceptance must precede matched repeated performance.
No whole algorithm/performance parity or model capability is accepted here.
