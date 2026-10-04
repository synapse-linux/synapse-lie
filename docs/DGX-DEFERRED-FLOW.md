# Deferred MoE, shared HC buffers and final readout candidate

The original v0.6.1 TensorFold path remains completely imported and unchanged.
This candidate connects its pending-branch/residual/finalization flow in the
native C17 model graph. It has local CPU contract/sanitizer evidence only;
complete conversion, GPU numerical parity and performance acceptance are open.
The preceding source-bound128K qualification belongs to commit2203a51.

## Original sequence and current candidate

The authoritative imported reference is
`third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py`
at17c73e189f5e6a5304cda7ea37f086f9c49b4788, specifically `_pre_moe`,
`layer_forward`, `_writeback` and `finish`.

| Boundary | Preceding native sequence | Deferred candidate |
| --- | --- | --- |
| Layer MoE | Immediately blends into a separate residual bank | Keeps Y/weights/MLP injection until the next first HC |
| Next first HC | Recomputes unbranched PSS/readout | Folds preceding MoE directly into first HC write/norm/readout |
| HC workspace | Independent mutable arrays for each HC | Same-role mutable scratch/PSS/H shared; separate injections and weights |
| PLE | Separate residual output | Flushes pending MoE before arena overwrite; exact in-place H/output |
| Finish | Uses last layer's already blended H | Copies H into separate final streams, then folds last pending MoE |
| Selected prompt row | Borrows last PSS row | Copies selected PSS into row0, then reads out selected final streams |
| No-logits prompt pass | Seals without final mixer | Runs final mixer/check without vocabulary projection or output loan |

The pending descriptor is copied by the owner after successful submission only.
Its device loans belong to the admitted graph arena and borrowed stream, not a
published model-state frontier. First-HC validation proves preceding operands
are disjoint from that HC's writes before consumption. Later stage scratch may
reuse consumed operands in stream order. A PLE request with no host input
retains pending metadata, arena, state hold and weight pin; repeated readiness
requests submit no numerical work. With input available, the boundary writeback
precedes the host-to-device raw copy. Cancellation retains all outstanding
loans until explicit completion/retirement or failed-owner drain.

`lie_cuda_linear_layer_deferred_*` and `lie_cuda_attn_layer_deferred_*` require
exact shared H/PSS and same-role mutable HC aliases. Injection/scale/weight and
unrelated spans stay disjoint. The old complete/immutable layer APIs retain
all existing alias checks and arithmetic ordering. The additive in-place PLE
API permits only exact H/output equality; its gate consumes old H first, and
convolution reads each residual element before writing it, with other-row
operands in separate gated/normed arrays. Prefix tail output remains separate.

The final copy is a first-party guarded exact-byte CUDA primitive with a C17
loan validator. It performs no model arithmetic. A nonzero persistent upstream
flag suppresses operand reads/writes; no guard reset occurs. New copy GPU
compilation, guard/initcheck/racecheck and byte qualification remain open.
Readout-only finalization uses the previously prepared head API while keeping
`head_done` false, so HEAD_NONE cannot expose stale logits even after READY.

## Resource, numerical and reactive boundaries

The old admitted arena offsets remain reserved. Actual HC loans share mutable
scratch, but unused reserved regions are not claimed as a memory reduction.
The graph retains H separately from final streams and uses two persistent
status words to prevent scratch reuse from overwriting an upstream fault.
Layer candidate checks still aggregate branch/plan faults, recurrent/cache
candidate status and pre-MoE H/PSS; deferred APIs do not promise a materialized
final residual. Final selected mixed/logits checks precede publication. Device
fault behavior of the new complete sequence needs fresh GPU qualification.

No inference allocation, host wait, extra thread, HTTP dependency, new state
commit or public metrics schema is added. Existing write/norm/upmix counters
remain successful selection counts. Observer waits are excluded from future
performance controls. C1 throughput, concurrency benefit and reactive serving
responsiveness remain separate measured hypotheses.

## Local validation and remaining gates

Seven focused Debug and seven ASan/UBSan fixtures pass: linear and attention
layer contracts, PLE, graph owner, model I/O, HC and HC prompt. Each new layer
flow injects all eight submission failures, verifies no new final writeback,
rejects malformed incoming/shared loans and preserves output metadata on error.
Graph fixtures cover78 bounded PP/TG/KV/full/last/no-logits cases,12 capacity
refusals, adjacent GDN/attention flow, PLE before any pending branch, PLE after a
pending branch, repeated readiness, cancellation while waiting and all actual
recorded creation/submission/retirement failures. Guarded-copy contracts reject
partial overlap, short/wrapping loans, invalid guards and missing streams.

LSan is disabled locally for the existing ptrace environment; ASan/UBSan remain
active. First local CTest exit8 is preserved in
`evidence/native-deferred-flow-local-r1`: a test assumed PLE at layer1 while the
canonical fixture has it at layer0. Corrected fixtures additionally exercise
layer1 and cancellation with a live preceding branch; r2/r3 and final source-
bound r4 retain actual exit codes. These fixtures perform no model arithmetic.
[Local proof and exact source bindings](benchmarks/2026-10-04/dgx-deferred-flow/phase.json).

Fresh .158 admission is required before a new CUDA build/run. Next gates are:

1. Frozen current-source CUDA build, complete graph/copy/in-place guards and
   host/CUDA sanitizers; retain every failed command and exact exit code.
2. Full current-original128K committed/equivalent-frontier state, all256 full
   vocabulary logits and sampled IDs, with actual fused-selection observations.
3. Separate uninstrumented paired AR controls on that exact candidate binary,
   matching physical131072/output256/chunk2048/KV8/C1 and draft off.
4. Preserve and independently verify all sources, artifacts, raw captures and
   process/lease retirement before accepting this execution group.

The four remaining execution groups are this candidate's GPU/model acceptance,
GDN/attention multi/tree/prefill dispatch, batched forward/context growth/PLE
read-ahead and CUDA Graph preparation/selection/fallback. Final256K/1M actual
model admission,2048 outputs, concurrency, broader quality and performance
remain open. MTP and vision belong to the other forks. Existing imports,
qualified snapshots, model files and previous receipts are not modified.
