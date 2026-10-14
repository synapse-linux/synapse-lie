# Native original-weight attention branch

An additive text prefill storage block now binds actual KV/index/pool extents
independently from fixed scores and compact partial scratch. Its original
whole-piece pooling and 256-row windows are HOST-qualified; the compact/grouped
CUDA dispatch is uncompiled; original-profile graph selection is HOST-qualified
and GPU execution remains pending. Existing entry behavior stays
unchanged. [Contract and receipt](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

The additive C17 attention-block API connects two affine4 projections to Q/K/V
preparation, QSA pooling/scoring/selection, selected-key attention and the output
gate. CUDA/C++ stays inside numerical kernels; orchestration, weight binding,
geometry checks and resource contracts are C17. There is no Python/Triton serving
runtime dependency. The first full-attention layer in this checkpoint is layer 3.

## Loading and geometry

`lie_qwen_attn_weights_open` binds five affine4 matrices and four BF16 norm
vectors without reading tensor payloads. The handle owns affine views and borrows
the checkpoint index, which must outlive it. Matrix reads preserve checkpoint
quantization; `lie_affine4_pack` separately transforms byte layout for the GPU.

| Binding | Raw matrix shape |
| --- | --- |
| Q/gate | 12288 by hidden |
| K and V | 512 by hidden, each |
| Index Q/K | 640 by hidden |
| Output projection | hidden by 6144 |

The input stack is Q/gate, K, V, then index Q/K, totaling 13952 columns of
projected activations. The model uses hidden width 2560, 24 Q heads and two KV
heads of dimension 256. The index uses four Q heads and one K head of dimension
128, budget 2048 and ratio four. The C contract permits positive group32-aligned
hidden widths up to 1048576 with this fixed attention geometry.

Parameter staging expands four finite BF16 norm vectors to F32 with an explicit
SCALE or DELTA convention. It must use the loading owner's detected checkpoint
convention; it does not guess from an individual vector. The 32 RoPE frequencies
use `pow(theta, -i/32)` in F64, rounded once to F32, matching the pinned loader.
Norm/frequency preparation is loading, not CPU model inference. Little-endian
parameter output may be unaligned; any read/conversion failure invalidates the
entire destination. Final FD identity checks follow reads.

## Submission, errors and cache ownership

`lie_cuda_attn_block_validate` checks all stage ABIs, extents, dimensions, streams,
explicit pointer connections and pairwise disjointness of 46 canonical spans.
It validates the entire composition before any work is submitted. Both
projections use the same PP/TG mode, row count and borrowed non-default stream.
Cache capacity and context can address up to 1M slots; this does not extend the
model's positional quality or establish a 1M full-model memory fit.

`enqueue` submits eight stages on that stream:

1. Input affine4 projection.
2. Norm/RoPE, Q preparation and candidate KV/index-key append.
3. Guarded QSA pooling and scoring.
4. Guarded QSA selection.
5. Selected-key attention.
6. Output gate and group32 sums.
7. Guarded affine4 output projection, reusing gate sums.
8. Candidate status aggregation and output-finiteness check.

`tile_rows=0` retains the full-window path. A value from one through
`min(256, rows)` bounds scoring, selection and attention; scratch is reused in
stream order. The index pool runs once over the complete prepared piece before
the first window. Each score/select/attention descriptor bounds its launch by
`context - piece_rows + offset + window_rows`; model graphs bind context to
the actual piece end. Capacity-dependent strides stay unchanged.
The two-word `tile_control` contains the current tile's device position and a
sticky fault mask. Each tile accumulates the preceding tile's status before
reusing scratch, including a short final tile. The pool changes only newly
complete index blocks; its status and earlier committed blocks remain intact
across every window. Preparation and both
projections remain wide. The gate consumes the accumulated status, so an early
fault cannot disappear when later tiles overwrite row status. All spans remain
borrowed through completion; tiling neither publishes state nor waits on the
host. The text graph selects 256-row tiles automatically above that size.

`enqueue_summed` also reuses the input sums from an upstream HC/readout stage.
It must receive sums computed from exactly those BF16 input rows. The output
projection preserves the gate's reduction order; recomputing group sums can
change rounding at BF16 boundaries.

The new qmm guarded entry consumes an immutable device U32 status. If nonzero,
every CTA returns before any operand read, output write or cluster barrier.
The guard stays unchanged through completion. Valid guarded and unguarded paths
have separate template instantiations, so the existing path gains no guard load.

| Block status bit | Meaning |
| --- | --- |
| 1 | Preparation failed |
| 2 | Pool, score or selection failed |
| 4 | Attention failed |
| 8 | Gate failed |
| 16 | Final projection produced nonfinite BF16 output |

Bits accumulate and are not mutually exclusive. Upstream faults propagate on
the GPU; the final projection skips all rows when the gate status is nonzero.
A projection-only numerical fault leaves dirty output. In every case the owner
must await device completion and require scalar status zero before using or
publishing any candidate. Submission success alone is insufficient.

The committed KV/raw-index prefix and complete pooled-prefix blocks are read
only. Append rows and newly completed pooled blocks are candidate state; failed
submission or completion does not roll them back or advance a committed token
frontier. The owner must retain all inputs, scratch and cache allocations until
completion, including cancellation and partial enqueue failure.

The composition allocates nothing, waits for no host completion and creates no
threads. CUDA graph capture and replay use caller-owned storage. This supplies
an asynchronous numerical dependency chain; integration with the shared C
reactive scheduler, model state and completion owner is still required before
claiming a reactive model executor or serving throughput improvement.

## Qualification scope

The native qualification uses original layer-3 matrices/norms with synthetic
activations and cache history. Input/output projections are checked against an
independent FP64 GPU accumulation envelope over raw MLX weights. The intermediate
int8 path is compared with the six previously captured reference kernels;
selection additionally uses an independent GPU reference. No CPU model forward
is used. All **12 native cases** pass: PP/TG, 1/7/33 rows, dense position zero
with capacity 64 and sparse position 2051 with capacity 4096. Intermediate and
final bytes match exactly; row partitioning, graph replay, injected faults and
recovery preserve the specified state boundaries. The largest observed
projection error/envelope ratio is 0.00729280546 (not relative model error).
Each original arm reads 32155136 branch bytes plus 983040 calibration bytes.

**22/22 native ARM64 Debug and ASan/UBSan CTests** pass with leak detection.
GPU memcheck/racecheck/initcheck pass the 33-row dense/sparse cases in both
modes and all 30 qmm guard cases, with zero errors/warnings. Guard probes include
uninitialized operands behind a nonzero status, all PP tiles, TG cluster/split
variants and BF16/F32 output. This phase uses text RoPE and int8 KV; standalone
operator qualification covers the other rotary/cache modes separately.

The [receipt](benchmarks/2026-10-02/dgx-attn-block/verification.json) records
50 native arms: 49 pass and one retained test-oracle failure. That oracle had
recomputed the gate sums before demanding exact BF16 rounding. Reusing producer
sums corrected the test without a production change or relaxed error bound.
Three immutable source capsules and 211 evidence files are hash verified.
Postflight at 16:58:27 UTC finds all 100 recorded process identities absent and
the same lease free. GPU/platform peaks are 56/75.9 C; minimum sampled available
memory is 11162796032 bytes. ACPI and the 8192 MiB admission-estimate limitations
remain explicit, as does coexistence with the loaded reference service.

This branch excludes HC readout/writeback, MoE, PLE, embeddings/head, MTP and
vision execution. It is not full-model generation, quality or throughput evidence.
The numerical components and loading order derive from MIT TensorFold at
`191188075bca56a7c71074a79375eb4c1cb22e1c`, particularly the pinned
`families/qwen4_exp/cuda/weights.py`, attention/glue/QSA kernels and affine32
kernels. Required TensorFold and MiaAI notices remain in `third_party/` and
source identities in `third_party/tensorfold-audit.json`.

The branch is now consumed by the [complete attention layer](CUDA-ATTN-LAYER.md),
which supplies HC input sums, guards downstream HC/MoE work and treats all
appended cache/residual state as a joint candidate. The block ABI is unchanged.
