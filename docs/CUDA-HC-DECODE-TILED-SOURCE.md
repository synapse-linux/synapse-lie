<!-- SPDX-License-Identifier: MIT -->
# Original HC decode tiled selection

The subsequent [operand/staging increment](CUDA-HC-DECODE-STAGING-SOURCE.md)
uses complete raw/B/A producers, N-first warp/register repetitions, direct
post-dot parameter/XS reads and original launch axes. Its native group ring
and actual original scheduled-IR correspondence remain open.

Following `27f29b7b`, selected original text decode now borrows the already
resident tiled HC weights, rather than the legacy cold B-fragment permutation.
This is source conversion and wiring, uncompiled and untested. Build, preparation,
HOST/sanitizer/SDK/GPU/model/remote work remains postponed by the owner. Frontend
rendering/tokenization is separate from inference with prepared physical IDs.

## Original and native operations

At TensorFold pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788`,
`qwen4_exp/cuda/weights.py::hc` prepares both layouts. `forward._readout` chooses
`_readout_fused` for non-prefill windows with at most16 rows; it passes tiled
`hc.down/hc.up` to `qmm.hc_down/hc_upmix`. Wider/plain paths use the fragment
projections. This increment preserves that selected-window distinction for
D2560/S4/LOW320, down outputs320/324 and down SK32. Other native shapes retain
their recorded path and remain outside this new selected dispatch.

The shared C17 `lie_cuda_hc_tiled_decode_eligible` supplies that selection.
`lie_cuda_hc_args.weight_layout` explicitly distinguishes fragment0 from tiled1.
Original graph construction and serial/collective forward bind the actual
`down_tiled/up_tiled` loans before validation. The final mixer selects the same
branch without injection. Invalid tiled geometry is refused before submission;
there is no reinterpretation or silent fragment fallback.

Tiled words have `[ceil(N/64),K/32,64,4]` raw checkpoint nibble order. Scales
and biases have unpadded group-major `[K/32,N]` order. C17 sizes come from the
existing shared `lie_affine4_tiled_plan`; canonical span/alias/guard checks use
those exact extents. For N324, consecutive parameter groups alternate16/8-byte
alignment. Complete eight-byte BF16 vector4 producers respect this stride and
mask columns beyond N; the last four valid coefficients are read without
crossing the admitted row. Tiled zero weight rows remain fully resident.

The numerical source still stages the raw64-column word tile, then extracts
each lane's adjacent K pair for two ordered k16 MMAs. The private reusable
`qmm_tiled_operand.cuh` maps output column `lane/4`, K pair `2*(lane%4)` and
K+8 to raw words, preserving `_deq`'s consecutive-channel bits without a cold
B-fragment permutation. Quantized values0..15 are exact BF16. This is an
explicit native register mapping; actual original compiler layout/instructions
have not been inspected or accepted for this HC specialization.

Original fused down computes XS inside the kernel; original fused up/mix
keeps rounded UP in registers. The tiled branch now omits global NORM_SUMS and
UP writes and requires empty corresponding public spans. The graph planner
does not reserve these per-HC loans; original shared buffers retain their
existing whole-buffer allocation and simply omit them from this binding. No
whole-engine memory saving is claimed. Fragment callers retain both valid
intermediates. Ordered PSS, inverse, normalized BF16, GPI2 groups,32 down
slices, activation/injection, sigmoid/product and ascending stream mix stay.

## Ownership and deferred acceptance

The appended source ABI1 field changes `sizeof(lie_cuda_hc_args)` and containing
layer/head structures. All HOST/CUDA consumers must rebuild together; old
binary objects are incompatible and cannot qualify current source. Model/KV
State, scheduling, resource credits, workers and borrowed compute/capture stream
lifetimes are unchanged. Tiled arrays were already loaded; no new weight read,
allocation, conversion, event, host wait or worker is added to inference.

Declared stage arenas, existing cp.async ring/barriers, gates and fallback for
the separate fragment branch remain. Current original/generated/native matrix
layout, async staging, instruction/reduction/math, resources/spills/hazards,
complete State/logit/token identity and matched repeated performance remain
deferred. Source correspondence is progress toward1:1, not its acceptance or
a speedup. MTP/vision qualification belongs to the separate forks.

[Source identities and derivation](../third_party/tensorfold-hc-decode-tiled-source-audit.json).
[Inference conversion checklist](ALGORITHM-PARITY.md).
[Preceding complete decode producers](CUDA-HC-DECODE-PRODUCERS-SOURCE.md).
