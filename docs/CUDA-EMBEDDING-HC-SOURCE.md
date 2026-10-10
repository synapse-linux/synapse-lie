<!-- SPDX-License-Identifier: MIT -->
# Embedding, residual and RMS source conversion

This checkpoint continues the selected single-GPU affine4/group32 text source
conversion against frozen TensorFold v0.6.1
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. It is uncompiled and untested.
The owner's instruction still postpones configuration, builds, preparation,
sanitizers, SDK/GPU/model execution and performance tests until functional
conversion is complete. Historical qualification retains its earlier scope.

The [subsequent complete-producer increment](CUDA-HC-RMS-PRODUCERS-SOURCE.md)
restores packed RMS/add lowering and separate HC vector producers. It remains
uncompiled/unrun. Descriptions below retain this earlier constants checkpoint's
scope; they do not qualify the subsequent numerical source.

## Embedding

Original `glue._embed` launches `[rows,D/32]` with one warp. The previous native
lookup launched `[ceil(D/128),rows]` with four warps and a runtime copy loop.
The source now restores one 32-value group per 32-thread block and original
grid order. For D2560 there are eighty groups per row. This increases the block
count by four while preserving the total selected GPU thread count; it does
not create a HOST worker or imply a speedup.

Four lanes load the four packed words once and warp shuffles supply each lane's
eight-nibble source word. Lane zero supplies the token ID and BF16 scale/bias
to the warp. Each output remains BF16 of the same explicit F32 FMA. Copy
counts1/2/4/8 use a compile-time loop; D2560 has its own constant specialization,
with the existing runtime-dimension fallback for other admitted geometries.
Native warp redistribution is not a claim of identical generated Triton layout.

An immutable upstream guard precedes token/weight reads; token bounds precede
all indexed reads. A nonfinite value suppresses the complete offending group
before any copy stores, preserving the public contract. Other groups may be
dirty on failure. The source removes the old trailing-dimension branch because
the unchanged C17 contract already requires dimensions divisible by32.

## Separate and fused HC writeback

The original separate `glue._hc_writeback` and fused `hc_fused._write_norm`
specialize mode, stream count, slot count and partial count. Separate native
writeback previously selected those branches and loops at runtime. Both native
bodies now retain selected D2560/S4, eleven MoE slots and power-of-two partial
counts1/2/4/8/16/32 as constants. The mode and native BF16/F32 slot format are
selected on the HOST before the same single launch. Other admitted slot/partial
counts retain runtime loops, and other fused geometries retain their fallback.

Slot combination keeps ordered explicit F32 FMA, partial combination keeps
ordered F32 addition, then the same BF16 conversion and BF16 residual FMA.
The two-warp 256-value PSS reduction and its element1, then0/2/3 FMA order remain.
Fused normalization retains its four-warps/adjacent-four layout, ordered ten
PSS chunks, reciprocal/epsilon FMA and group32 sums. Only loop constants and
dispatch change; no extra barrier or numerical stage is added.

Mode0 now omits the separate HOUT store when H and HOUT alias exactly, matching
the original no-branch path. Distinct HOUT still receives the copy required by
the existing LIE contract. Pure writeback still admits modes0..3; the enclosing
model maps mode4 to mode3 for its partial-slice fallback. Fused write/norm still
admits both modes3/4. No contract is widened.

The actual shared model entries already use these enqueue functions in
`cuda_qwen_collective_forward.c` and `cuda_hc_prompt.c`; their existing C17
bindings select the new source automatically. Setup registry ownership,
qualified-path selection policy, deferred branch lifetime and stream remain.
Existing runtime HC self-check inputs are retained; their fixed slot/partial
geometry alone does not accept every new specialization.

## RMS and stream addition

Existing RMS bodies already preserve the original retained artifact's
adjacent-eight reduction, BF16 and inverse-RMS boundaries. G2560 and G10240
now specialize their masks and offsets, with the same BLOCK4096/128-thread and
BLOCK16384/256-thread launches. Other admitted groups keep their existing
BLOCK/warp dispatch. Stream addition already had constant stream loops and
the original256-value/two-warp mapping; D2560 is now constant too. Its additions
and BF16 conversion remain separate from normalization and projections.

These are shared numerical primitives. The complete MTP integration owned by
the other fork is not changed or accepted by this checkpoint. The attention
gate source was also reviewed: existing grid `[rows,24]`, 64 GPU threads,
four adjacent values, division/exp/BF16 and group sums remain unchanged.

## Ownership and remaining gates

Public ABI and spans, guarded fault/status propagation, C17 reactive resource
and completion ownership, HOST worker counts, HTTP and persisted State stay.
No allocation, stream/event/device wait or CPU model forward is added. Numerical
files retain original MIT and current Apache-2.0 provenance; first-party control
stays MIT. [Current identities](../third_party/tensorfold-glue-source-audit.json),
[source checkpoint](benchmarks/2026-10-08/glue-source/checkpoint.json).

Generated instruction/layout and launch acceptance, whole-model numerical
identity and matched performance remain open. The selected-path audit still
has router shared-layout/ldmatrix/wait correspondence and installed runtime
integration work. One grouped acceptance campaign follows functional conversion.
[Complete source checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
