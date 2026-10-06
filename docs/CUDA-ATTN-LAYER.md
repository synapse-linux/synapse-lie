# Native complete attention decoder layer

An additive deferred text prefill storage layer composes HC, original prefill
windows, second HC and MoE using actual retained cache loans. Its incoming
branch and disjoint pending output have fail-stop HOST lifetime qualification;
new CUDA dispatch and GPU model execution remain unqualified. The C17 original
prompt graph now selects this entry in HOST controls. Existing public
layouts/entry behavior stay unchanged. [Contract and receipt](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

The additive C17 `lie_cuda_attn_layer` API connects attention HC readout,
original-weight attention, residual writeback, MLP HC readout and all routed/shared
MoE experts. Ordered MoE combination is fused into the final HC writeback.
Numerical CUDA/C++ ports stay behind the C API; orchestration, validation and
resource ownership do not depend on HTTP or an upstream serving runtime.

## Composition and ownership

The layer borrows both HC descriptors, an attention-block descriptor, a deferred
MoE descriptor, input/output residual streams, output PSS and a scalar status.
Both HCs require injection and matching rows, dimensions, stream count, low-rank
width, epsilon, PP/TG mode and CUDA stream. The attention input consumes the first
HC's mixed BF16 rows and existing group32 sums. The second HC feeds the MoE.

MoE arithmetic is selected independently of HC/attention prompt/decode mode.
The complete v0.6.1 base-model rounds use grouped BF16 pairs; the native Qwen
graph preserves that choice even while HC and attention use decode paths.
The final writeback derives its pair dtype and extent from the validated MoE
descriptor. ABI1 structure sizes, stream ordering and borrowed lifetimes stay
unchanged.

The validator checks every stage before submission, then checks all connections
and all 97 canonical spans for forbidden overlap. It reuses the attention
block's canonical span enumeration so nested validation and layer composition
share the same extents. The current-device check precedes the first kernel.

Submission follows one borrowed non-default stream:

1. Copy input residual and compute partial sums of squares (PSS).
2. Attention HC readout.
3. Complete attention branch, reusing HC input sums.
4. Guarded residual/PSS writeback.
5. Guarded MLP HC readout.
6. Guarded router/selection/expert pair evaluation.
7. Guarded ordered MoE combination plus residual/PSS writeback.
8. Aggregate fault and candidate-finiteness check.

The input residual and committed KV/index-cache prefix remain immutable.
Appended rows, newly completed pooled blocks, residual output and PSS are private
candidates. No call commits tokens, rolls back state, allocates storage, waits
for CPU completion or creates a thread. Cancellation and partial submission
failure retain every buffer until the stream is drained. CUDA graph lifetime
also pins the same shapes and allocations.

## Reusable guards

HC readout now accepts an immutable, disjoint, aligned U32 device guard. Its
normalization, explicit-partial down projection, activation/injection, up
projection and mixing all skip operand reads and output writes when it is
nonzero. The new qmm partial guard checks the full `[parts,rows,columns]` output
extent, including slices beyond ordinary split-K. These are shared numerical
APIs, not layer-specific or HTTP-specific behavior.

Deferred MoE accepts the same guard. A nonzero value suppresses router reads;
selection writes invalid expert IDs and zero weights without reading logits.
The existing grouping pass consequently sets `counts[2]`, and the expert kernels
and final writeback skip numerical work. Plan bookkeeping is invalidated, while
logits, activations, pair output and final residual output stay untouched.

The unguarded entry points retain separate compile-time numerical instantiations.
Guard values are produced by completed preceding kernels on the same stream,
and are never read while peer kernels mutate them. The owner must not change
them until consumers finish.

| Layer status bit | Meaning |
| --- | --- |
| 1 | Attention branch failed; its own scalar gives detail |
| 2 | MoE plan invalid, including propagated attention failure |
| 4 | Candidate residual output is nonfinite |
| 8 | Candidate PSS is nonfinite |
| 16 | Upstream failure in the additive guarded entry point |

The [cross-layer guarded entry point](CUDA-LAYER-GUARDS.md) protects the first
HC and attention input as well as the downstream stages. Nonzero upstream status
reports only bit 16. The ordinary entry point retains the bit accumulation below.

Bits can accumulate. Attention failure normally produces bits 1 and 2 and
suppresses both final output buffers. A later HC/router failure produces bit 2.
The final checker does not read suppressed output buffers. Numerical failures
in the final residual/PSS can leave dirty candidates; every candidate requires
successful completion and zero layer status before use or publication.

## Qualification and remaining work

The qualification fixture uses original layer-3 attention, HC and all 513 MoE
entries, with synthetic residual activations and finite int8 KV history. It
compares complete output/PSS and every attention intermediate against a decomposed
path using six captured reference cubins and an independent GPU QSA selector.
MoE router logits have an independent GPU FP64 envelope; routing and final HC
writeback have separate reference checks. There is no CPU original-weight forward.

The coverage includes both PP/TG modes, 1/7/33 rows, dense/sparse history, uneven
chunks, CUDA graph replay, input/prefix immutability, current-device rejection,
fault propagation and recovery. A separate fixture places uninitialized HC/MoE
operands behind nonzero guards, including 32-part HC decode and router launch
sizes through 129 rows, with and without injection. CPU fixtures exercise all
96 extents and pairwise alias failures before the first submission.

All **12 original-weight cases** and **16 uninitialized-operand guard cases**
pass natively on GB10. **23/23 native ARM64 Debug and ASan/UBSan CTests** pass
with leak detection. GPU memcheck/racecheck/initcheck pass every guard case and
the 33-row layer in both modes with dense/sparse history, with zero errors or
warnings. Existing qmm, HC, MoE and original 33-row linear-layer regressions pass.

Each original attention-layer arm reads **1618998336 layer payload bytes** plus
**983040 norm-calibration bytes**. The largest router error/envelope ratio is
0.00463951619; this is not a relative model-quality error. The
[receipt](benchmarks/2026-10-02/dgx-attn-layer/verification.json) retains 44 native
arms: 43 pass, and the first CPU build's test-only indentation warning is retained.
Two immutable source capsules and 186 collected evidence files are hash verified.

Postflight at **17:38:36 UTC** verifies all 88 recorded supervisor/child identities
absent and the same lease free. GPU/platform peaks are 55/80.7 C; minimum sampled
MemAvailable is 4490387456 bytes. The existing reference remains loaded. ACPI
telemetry and the 8192 MiB admission estimate are not per-core temperature proof
or a memory reservation/cap; coexistence is not clean performance isolation.

This is one decoder layer without PLE. Full-model execution still needs integration
with the separately qualified [embedding/head](CUDA-MODEL-IO.md) and
[PLE](CUDA-PLE.md), the model/session/completion owner and complete quality
checks. MTP, vision, RAM/optional SSD state and matched throughput remain part of
the port. The stream dependency chain and guards do not by themselves establish
reactive scheduling gains. The reference's fused small-row HC path remains a
performance gate. No 1M model-context or throughput result follows from the
larger primitive buffer contracts.

Numerical ports retain the MIT TensorFold and MiaAI provenance/notices already
recorded in `third_party/`. The added composition, span ownership and status
propagation are first-party C17/CUDA code.
