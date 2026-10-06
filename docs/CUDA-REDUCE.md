<!-- SPDX-License-Identifier: MIT -->
# Original BF16/F64/I64 reductions with shared C17 control

The current typed/F32 numerical components now compile on ARM64/SM121 after
private wrapper/compiler binding corrections. Original33 definition hashes
remain unchanged. No GPU arithmetic or whole-engine integration is qualified.
[Current SDK receipt and scope](CUDA-SAMPLING-SDK.md).
The HOST checkpoint below retains its original source/qualification scope.

`cuda_reduce.h` ABI1 adds independent borrowed-span operations for the original
main sampler: direct BF16 argmax, F64 maximum with I64 indices and I64 sum.
Planning, byte-offset descriptors, resource validation and ordered submission
are C17. Numerical CUDA source shares the complete original `ReduceOp` with
existing F32 candidate maximum/amax/sum. No ATen runtime, HTTP layer, model
weights or client policy is part of this component.

## Preserved algorithms and source

Official PyTorch source is independently recorded at
`9186a08b2c12b534aa935ca92e3f94834939c06a`, with original BSD3 notices and
URL/size/SHA inventory. `extract-pytorch-reduce.py` preserves33 definitions:
traits, loads, integer dividers, offset calculators, aligned vector loads,
arg/max operators, complete `ReduceConfig`/`ReduceOp`, reduction kernel and
original sum lambda. Only the kernel declaration receives an immutable guard
and uniform early return. Upstream types remain private.

The class retains original four accumulators, alignment heads/tails, output
vectors, X-then-Y block folds and Y-then-X last-CTA folds, staging fences,
counters, projection and output-index scaling. BF16 input uses two-byte storage
and a Float/I64 pair accumulator. F64 maximum retains its F64/I64 accumulator
and both outputs, matching `scaled.max(dim=-1).values`. I64 sum retains the
original I64 accumulator/combine and output. CUDA BF16 SDK representation and
installed NVIDIA-vendor equivalence still require GPU checks.

Shared C17 geometry follows original contiguous TensorIterator coalescing,
block/CTA selectors, byte-offset dimensions/strides and temporary extents.
It admits whole1..65535-row cohorts within the original checked32-bit byte
offset bound. Input base aligns to four scalar elements; individual row
heads/tails remain original. F64/I64 singleton dimensions retain output vector
selection. BF16 argmax columns1 refuses explicitly: original `fill_(0)` is a
separate branch still to port.

The extractor uses the next pinned top-level declaration as the full class
boundary. Preprocessor alternatives contain two loop-opening declarations
sharing one closing brace; raw brace counting would include ATen launchers.
The rejected header/generator are preserved, and corrected generation checks
for forbidden runtime definitions. Existing `row_reduce.cu` selects this same
class for F32 reductions; the prior handwritten `row_reduce.cuh` is unselected.
The ten F32 stages and public ABI/layouts remain unchanged.

## Submission and reactive lifetime

Planning and validation inspect metadata only and preserve output plans on
failure. Used loans have checked size/alignment/overflow/pairwise exclusion;
unused output/scratch loans must be `{NULL,0}`. Global reduction submits one
semaphore reset then one original reduction. Partial failure returns its actual
error; the caller retains all loans through existing completion/drain.

Submission adds no allocation/query, payload read/readback, RNG change,
worker/event/explicit wait or accepted State publication. The collective owner
must select these components on its queue and retire loans at its reactive
completion. No measured speedup follows from additional control components.
New C17 libraries/private CUDA headers and extended-lambda flags require a
coherent SDK/provider/consumer rebuild.

## Qualified boundary and remaining work

Twelve focused Debug and ASan/UBSan/LeakSanitizer suites pass outside ptrace.
2060 BF16/F64/I64 geometry/byte-offset/allocation configurations match unchanged
original selectors/coalescing;960 existing F32 configurations still match.
Controls cover whole35-row main cohorts, singleton vectors, row-head/tail
shapes, loans and ordered partial failures. These are inert HOST metadata/
submission checks, not CPU model forward or GPU arithmetic.
[Source-bound receipt](benchmarks/2026-10-07/reduce-typed/verification.json).

CUDA compilation, vendor equivalence and NaN/tie/signed-zero/overflow arithmetic
remain unqualified. Main producer selection still needs BF16 cat, separate
BF16/F32/F64 casts/scaling, F64 subtract/exp/multiply/floor, I64 casts/mass sums,
original shares/padding/readbacks and whole-stream fallback. Sorted top-k
covers the1024 shortlist; small/whole-shard large sorts remain open. Request
reconfiguration/output/grammar, copy-index/single-engine, warm/cut,
prefix/pressure and integrated State/logit/token/stochastic/mixed/long/fault
checks precede matched repeated performance acceptance. Bench remains AR;
whole algorithm parity is incomplete.
