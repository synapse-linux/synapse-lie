<!-- SPDX-License-Identifier: MIT -->
# Native selected-key attention and output gate

The [KV4 source increment](ALGORITHM-PARITY.md#four-bit-kv-source-conversion)
adds packed-byte reads and the original `(q-7.5)*scale*.125` dequantization
before BF16 QK/PV inputs. It selects all scalar/storage/multistream variants;
the existing softmax, merge, guards and reactive ownership stay. The integrated
build passes, superseding earlier compilation deferrals below. KV4 execution
checks remain deferred and inherit no KV8 numerical/performance result.

The [current source conversion](CUDA-PLE-ATTN-SOURCE.md) applies the current
shared BF16 chunk operand order to the actual native serial storage entry.
KV8 and the legacy standalone entry retain their order. This is uncompiled
and unqualified; historical component receipts retain their recorded scope.
Builds and tests remain postponed.

The subsequent [matrix-input source increment](CUDA-ATTENTION-MATRIX-SOURCE.md)
restores complete Q/K/P fragments, BF16 shared matrix operations and the original
V-before-QK preparation sequence. KV8 now restores complete raw-code/scale
conversions, final-register FP32x2 dequantization and original Q/P vector reads;
P reuses retired raw shared space. These changes are uncompiled/unrun; earlier
receipts do not qualify them or the current footprint/performance.

Current serial storage and multistream now also share the complete original
merge producer: eight contiguous channels per lane, independent metadata
layout, paired accumulation, shared denominator conversion and complete KV8
H32 shared/matrix stages. Their existing four-warp grid stays; historical
standalone merge stays separate. A current merge fault suppresses its12-head
KV group. Source is uncompiled/unrun; [scope and deferred acceptance](CUDA-ATTENTION-MERGE-SOURCE.md).

The additive C17 APIs in `include/lie/cuda_attention.h` provide checked buffer
contracts for CUDA attention and gating. Numerical kernels derive from the MIT
TensorFold `families/qwen4_exp/cuda/attention.py`, `kvquant.py` and `glue.py` at
`191188075bca56a7c71074a79375eb4c1cb22e1c`; the captured specialization records
its compiled arithmetic. Required notices remain in `third_party/`. No Python,
Triton runtime or upstream serving engine is linked into the production library.

## Geometry and storage

Attention ABI 1 fixes 24 Q heads, 2 KV heads, dimension 256 and scale 1/16 for
this model slice. QSA uses budget 2048, ratio 4 and ID width 2052. Rows are
1..65535; capacity is 1..1048576; rows <= context <= capacity. Device `position`
is signed I32 and must satisfy 0 <= position and position + rows <= context.
The context bound controls launch count; it is not a model quality extension.

| Span | Element type and required shape |
| --- | --- |
| q / out | BF16 [rows,24,256] |
| k / v, bits=0 | BF16 [capacity,2,256] |
| k / v, bits=8 | I8 [capacity,2,256] |
| k / v, bits=4 | U8 [capacity,2,128], even channel in the low nibble |
| k_scales / v_scales, bits=4 or 8 | F16 [capacity,2,8] |
| ids | I32 [rows,2052] |
| counts / sparse | I32 [rows] |
| prep_status / status | U32 [1] |
| selection_status / plan_status / chunk_status | U32 [rows] |
| partial_o | F32 [rows,5,24,256] |
| partial_m / partial_l | F32 [rows,5,24] |

All used spans must be aligned to four bytes, large enough and disjoint; unused
BF16-cache scale spans must be empty. Shape/extent validation is C17 and does
not dereference device pointers. The caller owns the current device and a
non-default stream, all allocations and their lifetime.

For row r, end = position + r + 1. Dense rows have end/4 <= 512, count=end
and sparse=0; their IDs are ignored. Sparse rows have count=2048+end%4 and
sparse=1. IDs must contain 512 increasing, aligned complete four-token blocks,
then the exact unfinished causal tail. Padding and unselected cache entries
are ignored. The gate reads only projected gate channels; unused projected
channels may contain nonfinite sentinels.

## Stream, errors and state

Enqueue resets the scalar status, plans/guards each row, computes 512-key
chunks in 64-key tiles and merges their partial results. The final gate has
its own status reset and kernel. All operations use the same borrowed stream;
there is no allocation, host synchronization, worker thread or frontier commit.
The 128-thread chunk CTA uses native BF16 Tensor Core MMA for both QK and PV.

Shared Q/K/V/probability tiles use a private bank-distributing permutation.
Within K32, BF16 pairs are packed in the even/odd order consumed by kWidth4;
the column address is XORed with three folded row bits. The fold also spreads
transposed V reads. Aligned Q/K/probability pairs are loaded as one 32-bit word.
This changes only shared-memory addressing, preserving global cache layout,
all arithmetic/reduction order, guards and launch geometry. It creates no
allocation, host wait or thread and changes no C17 ABI or persistent state.
See the [original-model comparison](DGX-ATTENTION-LAYOUT.md).

K/V staging now reads sixteen adjacent channels per group and writes packed
BF16 pairs to those tiles. Sixteen-byte aligned spans use vector loads; the
public four-byte alignment remains supported through word loads. Every scale,
causal mask, selected ID and numerical fault retains its previous meaning.
See the [8K/128K vector-read comparison](DGX-ATTENTION-VECTOR.md).

The planner consumes the immutable preparation scalar and selection row
statuses before reading their dependent data. `plan_status` remains immutable
during chunk execution; chunks atomically aggregate numerical faults into
`chunk_status` and `status`. Merge reads completed row statuses, never a flag
that peer merge blocks write. Plan/chunk failures suppress that row's output;
a merge failure suppresses its own head. Other candidate heads/rows may be
dirty. Gate consumes the completed attention scalar, suppressing all its
outputs on an upstream fault.

| Attention status bit | Meaning |
| --- | --- |
| 1 | Invalid dynamic position/window |
| 2 | Upstream preparation or selection fault |
| 4 | Inconsistent counts, sparse flag, block IDs or tail |
| 8 | Nonfinite consumed values/results or invalid scale |

Gate ABI 1 accepts BF16 input [rows,6144], projected BF16 [rows,13952], scalar
upstream status, BF16 out [rows,6144], F32 sums [rows,192] and scalar status.
Bit 1 means upstream fault; bit 2 means nonfinite input/gate/result/group sum.
Each sum covers 32 consecutive BF16-rounded output values. Negative cache
scales are rejected; zero scales are valid. Cache and query spans are read-only.

Success means submission only. Publication and reuse require successful GPU
completion and zero device status. Cancellation or a partial enqueue error
still requires retaining all spans until the submitted work retires. Scratch
and status buffers are invocation-owned, not persistent model state. Graphs
borrow their fixed pointers/shapes and read the current device position.
The completed-call model executor ABI is unchanged. The owned CUDA graph and
session provide state ownership and reactive completion; binding that native
path into the production shared-client executor remains integration work.

## Arithmetic fidelity

Int8 reads dequantize midpoint codes with F16 group32 scales and round to BF16
before the dot. Q already carries H32. The tile softmax rounds probabilities to
BF16 for PV while retaining the F32 denominator. Rescaled previous output is
passed directly as the Tensor Core accumulator. Chunk merge is ordered and
applies the inverse H32 only after normalization; gate sums use rounded output.

Two initially failing comparisons identified necessary details, now explicit:

- The captured Triton kWidth4 specialization visits even BF16 pairs of each
  K32 group before odd pairs. Contiguous K16 order gives different F32 rounding.
- The captured assembler fuses the reciprocal multiply from `div.full` into
  the first H32 butterfly. The port reproduces its rounded odd lane and fused
  even-lane sum/difference; the denominator lies in the normal softmax range.

Later H32 stages retain bit-zero-first ordering. These details are not a
relaxed comparison threshold. The int8 suite requires all partial/output/gate
bytes to match the compiled reference; BF16 has an independent GPU FP64 oracle.

## Qualification scope

The campaign uses synthetic Q/cache/gate data and the real QSA selector at
1/7/33 rows, including dense/sparse and tile/chunk boundaries, 256K/1M capacity,
zero values and varied exponents. Tests check exact row partitioning, graph
replay, upstream and numerical faults, causal/selection masking, recovery,
unchanged queries/projected inputs/cache, and a graph containing selection,
attention and gate with device-side fault propagation.

The reference cubins are copied read-only from the existing pinned service's
cache, hash-recorded and loaded only by the test process through the CUDA
Driver API. They are not production dependencies. This is operator evidence,
not original-weight attention-layer inference, full-model quality, a 1M prompt
benchmark, MTP/vision qualification or throughput parity. Reference coexistence
also excludes clean performance attribution. Projection, complete original
attention-layer composition and model/state/completion ownership remain work.

## Native result — 2026-10-02

[The verification receipt](benchmarks/2026-10-02/dgx-attention/verification.json)
binds all 17 successful cases: 12 int8 comparisons require exact partial,
output and gate bytes; five BF16 cases use the independent GPU FP64 formula.
Their maximum absolute difference is 0.000122070312, within the empirical
threshold `0.015625*abs(reference)+0.0001`. This threshold is not a proven
full-model error bound. Gate and sums use the compiled oracle for all cases.

Native ARM64 Debug and ASan/UBSan/leak CTests pass **20/20** each. All small and
long memcheck/racecheck/initcheck suites pass with zero errors/warnings. The
local build was refused by thermal admission before any compiler child (94.125 C),
so no local CPU result is claimed. All raw failures remain retained: one build
include failure, two K-order comparisons including the diagnostic run, and one
merge-fusion comparison. Final r6 changes only the test harness from passing r5.

Resource dumps report chunks at 108 registers (int8) / 112 (BF16), 44480 shared
bytes and no stack/local storage; merge 40 registers, gate 23 and planner 19.
The captured reference chunks use 24576 shared bytes. That larger scratch cost
must be assessed when optimizing the complete layer; no equal performance is
inferred from arithmetic parity or lack of spills.

31 native arms finish with actual exits: 27 zero and four retained exit-2
failures. At 16:11:04.123458 UTC, all 62 recorded owned identities are absent,
six 190-file capsules are unchanged and the same lease is free. 147 collected
files verify by SHA-256. Peak GPU/platform temperatures are 54/68.3 C and minimum
sampled MemAvailable is 10521853952 bytes. The existing reference remains loaded;
ACPI is not per-core CPU telemetry and an 8192 MiB admission estimate is not a
memory cap or reservation. Source, builds and evidence remain in persistent
LIE directories. No foreign termination, install, tuning, deployment or push.
