<!-- SPDX-License-Identifier: MIT -->
# Original NVIDIA concatenation under C17 control

`cuda_cat.h` ABI1 adds shared-core concatenation for the original main sampling
and packet paths: BF16/F32 and opaque8-byte F64/I64 bits, two-dimensional inputs,
axis0 or1, including empty inputs and expanded row-broadcast shard widths.
Read-only input regions may overlap. Output and immutable guard must be disjoint
from every consumed input and each other. All descriptors and loans validate
before the first submission. Main sampling has not yet selected this component.

Official PyTorch source is pinned at
`9186a08b2c12b534aa935ca92e3f94834939c06a`. Original Shape.cu kernels, opaque
types/metadata and MemoryAccess aligned/vector loads are mechanically retained:
17 definitions from two recorded original files. Four execution kernels gain
uniform guards. Original numerical source and translated C17 control retain
MIT AND BSD-3-Clause, with the capsule's original BSD3 notice. Three additional
untouched official indexing files preserve URL/bytes/SHA provenance for the
actual ELEMENT-index bound; this is not TensorIterator's byte-index bound.

The C17 driver preserves original parallel_cat dispatch and geometry:

- Contiguous input metadata uses128-input batches; noncontiguous expanded
  inputs use64-input batches with per-input strides. In the latter path, all
  metadata entries retain the original noncontiguous flag.
- Fully16-byte-aligned slices use original vectorized load/store, including
  axis0 flattening to one kernel dimension.
- Aligned input loads use16 bytes for4/8-byte scalar domains and8 bytes for
  BF16, with128-thread blocks and original capped grids.
- Scalar-contiguous and strided paths use512 threads and twice the supplied
  device multiprocessor count as grid.x.

Alignment flags, maximum input elements and concatenation offsets persist
across batches exactly as the original driver. Leading empty batches skip
submission; later empty batches preserve the original cumulative-max behavior.
These details are retained even when another policy might seem faster. Metadata
planning and execution are linear in input count. No allocation, runtime SDK
query, readback, event, worker, wait, RNG or accepted State publication is added.
Inputs are immutable through enqueue return; GPU data loans survive caller
completion or failed drain. Private output is not atomic after partial failure.

The admitted scope is2-D equal-width scalar domains2/4/8, counts2..65535 and
the original signed32 element-index domain. Other dimensions, dtypes and the
original64-bit fallback copy path are not exposed by this entry. Empty result
performs no GPU launch and is not inference evidence. Device attributes come
from caller admission; planning does not query the GPU. Optional numerical
source must join a coherent later SDK/provider/consumer build.

One focused Debug and one ASan/UBSan/LeakSanitizer CTest pass, with sanitizers
outside ptrace. Controls cover read-only aliases, empty/broadcast/alignment
cases, batch failure frontiers and refusal of a late-batch loan before any
submission. An independently compiled original parallel_cat HOST method,
original grid/alignment helpers and original element-index predicate match4431
cases/5841 batch plans over inert endpoints. These include capped grids at the
actual79591/248320 vocabularies and expanded input rows on axis0. Only launch
bindings are replaced
to record original metadata; tensor data and CUDA are never evaluated. Initial
leading-empty-batch recorder assertion1 is preserved; corrected oracle0.
HOST-only template syntax and source regeneration/check pass. New CUDA remains
uncompiled; these checks confer no GPU bit-copy, vendor, model, memory-fit,
main sampling or performance acceptance.
[Source-bound receipt](benchmarks/2026-10-07/cat/verification.json).

Next, bind original padded shares, mass sum, shard creation and packed readback,
then whole-shard retry and main group/request/output selection. Original
warm/cut/prefix/pressure branches remain before current integrated SDK/GPU
State/logit/token/stochastic/fault and matched repeated performance acceptance.
