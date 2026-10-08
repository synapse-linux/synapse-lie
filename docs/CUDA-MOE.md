<!-- SPDX-License-Identifier: MIT -->
# C17 MoE block and native CUDA router

## Router warp and staging source conversion — 2026-10-08

Following `4b2b95a6`, selected native router source now restores inferred MMAv2
WM1/WN4 for BM16/32 and WM2/WN2 for BM64/128. Original stages4/3 map to three/two
cyclic shared buffers with separate operand commit groups, complete register
tiles, ordered MMA and final speculative-copy drain. BM16's 73728-byte dynamic
shared opt-in uses the existing shared C17 setup registry; actual serial,
collective and graph builders propagate its pinned loan. MoE ABI1 arguments
and containing structures grow and require coherent rebuilds.

Compiler rules come from independently retrieved official pinned text sources.
The actual original router generated swizzle/ldmatrix/waits/instruction schedule
remain open. The subsequent source now replaces row-major/scalar operand loads
with compiler-inferred vec8/perPhase1/maxPhase8 swizzle, explicit x4 matrix
loads and selected D2560/NE513 compile-time parameters. Checked guards remain
explicit additions. This is uncompiled/unrun source, not a demonstrated performance
gain or whole pipeline parity. All tests remain deferred; earlier qualifications
below retain their historical source/input scope.
[Exact mapping, ABI and remaining gates](CUDA-ROUTER-PIPELINE.md).

## Original selected top-k and combination source — 2026-10-08

Current `moe.cu` specializes NE512/TOPK10 when the plan has513 total experts
and11 slots. The original `_topk_rows` uses a compile-time iteration count;
the native selected loop now carries those constants and an explicit unroll
directive. Other admitted shapes retain runtime bounds. All kernels continue
to use128 GPU threads per selected row, stable lower-ID ties, ordered F32
exponential accumulation and the existing ex2.approx/div.full BF16 boundaries.

Independent lanes now normalize the routed weights. The ordered denominator
is published by lane0 before the existing final slot barrier; each of the
routed lanes writes exactly one disjoint weight. The shared expert remains
the final slot, with its BF16 logit and BF16 sigmoid boundary. The early
upstream guard and collective nonfinite rejection retain invalid picks/zero
weights. No extra barrier, kernel, allocation or HOST worker is added.

Standalone combination restores original512-value blocks with128 GPU threads,
four adjacent components per lane and selected constant S11. Both BF16 prompt
and F32 decode input faces keep slot-order F32 FMA and one final BF16 rounding;
partial final blocks are masked. Generic slot counts remain supported.

Actual serial/collective model bindings already use the shared guarded MoE
selection, so they select the new NE512/TOPK10 kernel automatically. They
return expert pairs and defer the blend through HC writeback; the standalone
combination change does not add a blend to that model path. C17 submission,
reactive completion/resource ownership, public ABI and mode policy stay.
At the selected top-k checkpoint, the router MMA body/pipeline and grouped-expert
bodies were unchanged; the subsequent router source conversion is described above.

This is uncompiled source work; no configuration, build, preparation, test,
sanitizer, SDK, GPU, model or remote command ran. Historical exactness and
timings below retain their original checkpoint scope. Router generated pipeline
correspondence remains open: original Triton requests stages4/3 while the
native router explicitly uses two shared staging buffers. These different
descriptions require generated-code review before any pipeline/parity claim.
Current Apache/MIT derivation and source identities are recorded in
`third_party/tensorfold-moe-source-audit.json`. Matched performance and complete
original-model numerical acceptance remain deferred by the owner.

The subsequent [router rounding qualification](DGX-ROUTER-ROUNDING.md)
restores current-original ex2.approx.f32/div.full.f32 before BF16 weight
rounding. All22528 actual-input weights/IDs match under Release, ASan/UBSan
and four CUDA sanitizers. The corrected model4K recapture matches921 observed
fields. Public operator ABI, guarded composition and C17 scheduling remain
unchanged. The standalone qualification below is historical; the native
Qwen graph now includes this block, with whole-model acceptance scoped separately.

`lie_cuda_moe` composes the complete routed/shared expert branch from BF16
input rows to BF16 combined output. The composition is C17 and has no HTTP,
PyTorch or Triton dependency. It uses the [grouped projections](CUDA-EXPERTS.md)
and a CUDA translation of the pinned TensorFold `cuda/moe.py` router, selection
and combination arithmetic. The standalone operator is also available
independently of the complete Qwen graph.

## Data and arithmetic

`lie/cuda_moe.h` defines additive operator ABI 1. `plan.experts` includes the
shared expert as its last entry; `plan.slots = top_k + 1`. The checked range is
one through 32 routed selections, with at most 1023 routed experts plus shared.
Routed and shared intermediate widths must match. N/K are multiples of 32;
input row stride is a multiple of eight BF16 values. Qwen's shape is hidden
2560, width 640, 512 routed experts, top-k 10 and one shared expert.

The caller supplies BF16 router rows `[experts,hidden]`, packed expert4 gate/up
and down tables, input, output and every intermediate/plan allocation. The
router's shared row is the BF16 dequantization of its affine4 gate weights.
`lie_cuda_moe_layout` computes capacities without touching the GPU, and
`lie_cuda_moe_validate` rejects unsupported shapes, short/misaligned/overlapping
spans and kernel index overflow before any enqueue. All spans are disjoint.

The C owner submits the following sequence on its non-default stream:

1. BF16 tensor-core router projection with FP32 accumulation in K order.
2. Descending top-k logits, ties to the lower expert ID. Renormalized softmax
   weights round to BF16 and are stored in FP32. The shared weight is
   BF16-rounded sigmoid of the BF16-rounded shared logit.
3. Stable GPU grouping, reused for gate/up and down.
4. BF16 gate/up SwiGLU and down projections. Decode down is FP32; prefill down
   is BF16, matching the source model branch.
5. FP32 fused multiply-add combination in slot order, rounded once to BF16.

The native router uses four warps, row tiles 16/32/64/128 and three shared
buffers for BM16 or two for larger tiles. Decode-sized tiles use 32 columns/K256;
larger tiles use 64 columns/K64. Each output's MMA sequence is independent
of other rows. This is a translated numerical kernel, not the upstream Triton
binary, and source resemblance is not numerical or performance acceptance.

`plan.prefill` selects expert arithmetic and pair-output dtype independently
of the surrounding decoder's prompt/decode mode. The complete v0.6.1
multi-decoder uses grouped experts with BF16 pair output for base-model
decode windows too. The native Qwen graph now preserves that dispatch policy;
HC, QMM, attention and DeltaNet retain their separate decode modes. Direct
operator callers can still select FP32 decode pairs. Layer validators check
each mode, its required spans and writeback dtype without requiring the two
mode flags to be equal. This does not define a native MTP policy.

## Completion, faults and ownership

Preparation of the underlying expert launch descriptor occurs before graph
capture. Submission allocates no memory, synchronizes no stream and creates no
worker or device context. It is a real C composition of numerical operations,
not a model-forward call into the upstream runtime.

The same inference owner retains all buffers until completion, including after
a partially submitted failure. Cancellation must drain pending work; returning
`LIE_OK` only confirms enqueue. Nonfinite router logits write invalid picks,
which fault the grouped plan. Both projections and final combination then
suppress output. The owner **must inspect `counts[2]` after device completion**
before publishing any result. This flag does not certify that arbitrary corrupt
expert weights cannot produce nonfinite outputs; model-wide numerical fault
handling remains part of graph integration.

Static pointers/shapes permit CUDA Graph capture and replay. This does not add
model-level overlap, demand credits, MTP rollback or preemptive cancellation.
The shared C core must supply those lifetimes when it owns the full model graph.
No new HTTP metric or executor capability is advertised by this library.

## Tests and remaining acceptance

`moe-contract-cpu` exercises shape/span rejection, enqueue order and every
submission-failure position with mocked numerical calls, never device access.
The GPU binary `test-cuda-moe` is an explicit leased invocation, not CTest.
It checks router dot products against independent scalar FP64 GPU sums with
input-dependent FP32 error bounds; selected IDs against an independent scalar
GPU top-k; BF16 probabilities; each projection; and exact ordered combination.
Zero-input rows exercise ties. It also checks selected-row batch/C1 output,
CUDA Graph replay and unchanged final output on nonfinite router input.

The explicit original-weight arm reads layer zero's complete 513-entry expert
table and real router/shared gate, with synthetic BF16 activations. It is a
complete MoE branch test, not a transformer layer, model logits/generation,
quality result or matched benchmark. Original weights remain read-only.
Hyper-connection normalization/injection, DeltaNet/attention/QSA, PLE, KV,
MTP, vision and complete model lifetime/performance acceptance remain open.

## Native qualification — 2026-10-02

The final GB10 build passes twelve synthetic cases (rows 1/17/33/65/129/2049, both
modes), including wide grouped planning inside graph capture/replay. Two
original-weight cases (17 rows, both modes) pass on the preceding capsule;
the final capsule changes only the synthetic test's row list, and all production
source hashes are identical. Each original arm
reads 1578559040 payload bytes: 1575936000 expert-table bytes, 2621440 router
bytes and 1600 shared-gate bytes. Input activations remain synthetic. Loading
every expert does not mean every expert was selected by these 17 inputs.

For the original branch, the maximum router error/FP32 bound ratio is
0.00255869 (limit 1). Selected IDs match the independent GPU reference exactly;
probabilities allow at most one BF16 ULP. Gate/up output has zero observed
difference. Decode down's maximum absolute difference is 2.79396772e-9; prefill
down's largest FP64 error/bound ratio is 0.0136931348. Prefill BF16 down is the
exact rounding of the independently bounded native FP32 projection. Final
combination, selected-row batch/C1 and graph replay are bit-identical in their
respective checks. The references validate components on their actual inputs;
this is not an end-to-end TensorFold model comparison.

The raw diagnostic JSON uses zero for inapplicable counters: `down_max_abs`
applies to decode and `down_bound_ratio` to prefill. An inapplicable zero is not
evidence of zero numerical error. These operator diagnostics are not benchmark
rows or model-quality scores.

Synthetic and original memcheck report zero errors; racecheck reports zero
errors/warnings. The C fixtures pass 9/9 Debug and ASan/UBSan on x86 and ARM64,
with leak detection. The first native build failed on a missing explicit CUDA
math-constants include (exit 2); the failed capsule/log remains preserved.

The [receipt](benchmarks/2026-10-02/dgx-moe/verification.json) records 19 native
arms, three 118-file capsules and 80 hash-verified collected evidence files.
Postflight at 10:25:21 UTC confirms all 38 recorded owned supervisor/child
identities absent and the unchanged own lease free. Observed GPU/platform
peaks are 51/74 C; minimum observed available memory is about 6385 MiB. Memory
budgets are admission estimates, not hard limits; ACPI sensors are not proven
per-core readings. TensorFold remains loaded; no clean performance claim is made.

## Guarded deferred composition

`lie_cuda_moe_pairs_guard_enqueue` borrows an immutable, aligned/disjoint U32
guard. Nonzero skips router reads and creates invalid picks with zero weights
without reading logits. Existing routing then sets `counts[2]`, suppressing
expert work and any guarded HC consumer. It does not reset the upstream guard.
The [attention-layer qualification](CUDA-ATTN-LAYER.md) checks original-weight
valid paths and uninitialized blocked operands across all router launch sizes.
Logits, activations and pair outputs remain untouched after an upstream fault;
bookkeeping is invalidated. Ordinary MoE entry points retain their behavior.
