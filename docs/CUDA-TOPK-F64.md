<!-- SPDX-License-Identifier: MIT -->
# Original F64 top-k and medium result sort

Original small/large sort now has a separate C17 component and preserved
source. Main top-k -> backup sort -> existing-ID gather/copies still needs
integration. Existing medium sorted entries/layouts remain unchanged.
[Broader sort boundary](CUDA-SORT.md).

Current F32/F64 top-k and medium-sort numerical source now compiles on the
ARM64/SM121 SDK after U32 stride deduction and constexpr compiler binding
corrections. Original35 definition hashes are unchanged; GPU/CUB arithmetic
and main/whole-engine integration remain open. [Current SDK](CUDA-SAMPLING-SDK.md).
The earlier HOST checkpoint below retains its source/qualification scope.

Additive `cuda_topk.h` ABI1 F64 entries instantiate the same preserved original
PyTorch NVIDIA numerical bodies with double values and U64 radix desires.
Input/output/kth values stay F64; output indices stay I64; rank arrays, cumsum,
within/kth counts stay U32 and digit counts stay I16. C17 owns shape planning,
scratch offsets, loan validation and submission. No Torch/Python runtime,
model/client/HTTP identity, allocation, worker, event or synchronization is added.

The public args/sizes/scan-plan layouts are unchanged. The shared limit now
admits 1..65,535 rows within the existing conservative 32-bit byte-index bound.
The entire original multiblock heuristic is preserved, including thresholds
at 20/40/80/199/799/4000 rows. A 35-row main cohort is processed together;
it is not divided into draft-sized subgroups. Original hardware-derived
items-per-thread, grid splitting and protected TensorInfo collapse remain.
Fill and kth-count launches now use original ceil(rows/512) and ceil(rows/256).

F32 retains four multiblock passes at bits24/16/8/0. F64 retains eight at
bits56/48/40/32/24/16/8/0, with U64 mask and desired ping-pong storage.
No F32 conversion replaces F64 selection. Single-block radix selection still
instantiates the same original generic definition. CUB row-key scan temporary
query remains admission-only, with the existing compiled-SDK binding.

## Original medium result sort

The additive sorted enqueue entries compose selection with original inplace
`MediumRadixSort` for 129..4096 candidates. They retain original
`radixSortKVInPlace`, block load/store transpose, CUB block radix sorting,
I64 paired values and invalid key/value padding. Original sort sizes are1024,
2048 or4096, 32 items per thread and respectively32/64/128 threads per slice.
The source's contiguous singleton KeyDims=-2 and other cohorts KeyDims=2,
with dynamic ValueDims=-1, remain. The usual nucleus1024 shortlist therefore
has the original selected top-k plus original sorted-result numerical source.

Smaller bitonic/warp sorts and the large whole-shard fallback are **not yet
ported by these entries**. Unsupported sorted widths refuse before any SDK
check, scratch clear or kernel submission; no alternate algorithm is used.
These entries do not themselves produce nucleus scaled values/mass/shares or
select the main collective sampler. F64 reductions, I64 sums, BF16 argmax,
original packet construction/readbacks and whole-shard retry remain required.

## Source preservation and qualified boundary

The independently fetched official source pin is
`9186a08b2c12b534aa935ca92e3f94834939c06a`; immutable source bytes, BSD3 notice,
raw URLs and hashes are recorded in the capsule. Four additional sort/accessor
files are fetched at that same pin. The generator retains35 original
definitions, including F64 conversion/bitfield, dynamic index calculation,
original strided iterators and original CUB type facade. Eight CUDA declarations
gain only the immutable guard argument and uniform early return. `--check`
regenerates the private header/manifest exactly. Installed NVIDIA-vendor
equivalence remains unverified; the official base is not assumed identical.

Eleven focused Debug and ASan/UBSan/LeakSanitizer controls pass outside ptrace.
Actual C17 owner checks cover four/eight passes, both selection directions,
single/multiblock cohorts, sorted final-stage order, every numerical/clear/SDK
failure boundary, disjoint/short/misaligned loans and atomic plan refusal.
The original literal allocation arguments and unchanged metadata selectors
match2088 F32/F64 geometry/layout cases; unchanged `MediumRadixSort::sort`
over inert endpoints matches208 original sort geometries.
[Source-bound receipt](benchmarks/2026-10-07/topk-f64/verification.json).

These are HOST control/geometry and numerical-source checks, not GPU sorting,
original-weight inference or performance evidence. The initial local build
target-list typo exits2 after building top-k/reduction; its log and24 actual
build artifacts remain preserved. Corrected final builds/checks exit0.
Every changed private C17/CUDA consumer requires a fresh coherent SDK rebuild
before GPU use. Main producer/request integration, warm/cut/prefix/pressure,
GPU State/logit/token/stochastic/mixed/long/fault and matched repeated
performance acceptance remain open; bench stays AR.
