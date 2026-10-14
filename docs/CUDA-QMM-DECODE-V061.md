<!-- SPDX-License-Identifier: MIT -->
# Original QMM decode and complete fragment helpers — source only

Following `74de8835`, the selected group32 numerical decode and shared fragment
header are aligned with frozen TensorFold v0.6.1 at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. The earlier MIT basis kept the same
selected-SM121 decode chain but omitted newer helpers and architecture branches.
The whole original helper body is now retained; decode uses its common LaneTile
and original pre-SM90 cluster guard. Source comparison is not build, SDK or
numerical verification. All preparation/build/test actions remain deferred.

## Reviewed numerical sequence

| Part | Original/native selected source correspondence |
| --- | --- |
| Inputs | BF16 input, affine4 group32 fragment words, BF16 group-major scales/biases and precomputed F32 group sums; columns padded to128. |
| Dispatch | BM16 for rows<=16, BM32 for rows<=32, otherwise BM64; BN64, WM1, WN4 and four stages. PIPE=false is the original lane-launch default. |
| Staging | Original cp16z, fragment/parameter copies, sum cp4, shared swizzle, preloaded stages and ordered asynchronous stage reuse. |
| Arithmetic | Original BF16 MMA fragments and FP32 per-group fma(xs,b,fma(P,s,acc)) order; no prefill substitution. |
| K slices | Consecutive groups per slice, F32 unreduced [parts,rows,columns]; cluster slice0 adds peers in increasing slice order before conversion. |
| Output | Original F32 writes or final BF16 rounding, with ragged row/column predicates; ordered standalone reduction body retained. |
| Grid | Original twelve-megabyte input-band formula, row tiles first within bands, grid Z for K slices and matching cluster dimension. |
| Setup | Existing C17 memory-parent registry configures first matching use; checked failure/lifetime differ from upstream static booleans. |

Whole-file original/native decode comparison leaves provenance/includes, the LIE
immutable device guard and raw C/SDK wrapper differences. The guard suppresses
operand reads/writes on nonzero upstream status. The following numerical body
has no remaining textual arithmetic difference in this comparison. This is a
manual source observation, not proof of generated code or equal values.

## Complete helper source and scope

`qmm_frag.cuh` retains all original helpers: LaneTile, asynchronous copies/
commit/wait, both ldmatrix widths, BF16 MMA/zero MMA, nibble pair extraction,
programmatic dependency helpers, block-band mapping and swizzle. SM90+ selects
the original pair subtraction; older code retains the original exact nibble
FMA branch. Dependency helpers remain unused by the selected non-pipelined
lane launch. No grouped group64 launch policy is enabled by their presence.
The local duplicate tile definition is removed without changing its constants.

Original cluster code traps before SM90, while its HOST wrapper prevents that
launch. The native selected target remains SM121 with clusters bounded at8.
Restored branches do not establish older-platform support or qualification;
native device/fallback work remains separate.

Original family split_for has fixed shape overrides and a target160 fallback
bounded at32. Native ordinary group32 calls retain target160/cluster8 and the
(2560,6144) split8 override; HC down retains its explicit32-slice consumer.
Reviewed selected projections use those same slice counts. This does not make
arbitrary narrow shapes or older-device reduced launches equivalent to the
complete original dispatcher.

Original world1 affine4 forward/MTP pass upstream sums to _mm; PLE supplies
embedding sums. EXL3 PLE passes None to its separate matrix implementation.
Selected native world1 projections borrow upstream sums. Its standalone unsummed
CUDA producer still replaces the original Triton producer and is not covered
by this correspondence. General sum algorithm/launch acceptance remains open.
BF16, EXL3, NVFP4, group64 and FP8 model paths need separate conversion/acceptance.

No tensor scratch, resource owner, queue, worker, reactive frontier, public
layout or function signature changes here. Common-header consumers require a
later coherent rebuild. Existing numerical guards/setup lifetime stay. No Spark
speedup follows from an unchanged SM121 arithmetic chain; whole-engine parity
and performance remain unproven.

## Provenance and deferred gates

Both numerical files now declare MIT AND Apache-2.0, retaining original v0.6.1
LICENSE/NOTICE and earlier MIT notices. First-party C17 controls remain MIT.
Frozen vendor files and historical evidence are unchanged.
[Current source receipt](../third_party/tensorfold-qmm-decode-v061-audit.json).

Deferred grouped acceptance covers compilation/launch, affected QMM/HC consumers,
original intermediate/guard/slice identity and whole-model state/token sequences,
then repeated matched performance. Hashes/manual review do not inherit earlier
operator test results. [Prefill](CUDA-QMM-PREFILL-V061.md),
[setup ownership](KERNEL-SETUP.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
