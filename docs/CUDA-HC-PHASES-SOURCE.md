<!-- SPDX-License-Identifier: MIT -->
# HC producer phases and rounded BF16 retention

The subsequent [decode-producer increment](CUDA-HC-DECODE-PRODUCERS-SOURCE.md)
completes selected normalized/UP/NORMED source phases and GPI2 loops; native
packing/staging/register and installed acceptance remains open.

Following `e148180a`, this source increment continues the single-GPU affine4
Qwen text path at TensorFold v0.6.1 pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. Configuration, builds,
preparation and all tests remain postponed by the owner's repeated instruction.
Only source and retained original compiler text were read.

## Complete producer phases

The preceding fused write/norm had complete four-channel vectors but still
interleaved some phases per register wave. Frozen `hc_fused._write_norm`
produces whole PAD tensors before their consumers. The native source now
retains that complete sequence:

| Phase | Current source sequence |
| --- | --- |
| Branch | For each ordered partial/slot, load all masked vectors, then perform all per-channel F32 additions/FMAs; round the completed branch once to BF16. Mode1 retains loaded BF16 directly. |
| Residual | Load all H vectors for a stream before injection/blend. Retain the original raw BF16 FMA result and store HOUT before the separate square-sum phase. |
| Inverse | Preserve four-channel square-FMA, two-warp chunk sums, ordered chunk totals and the existing shared inverse-RMS publication. |
| Normalization | Load all scale vectors before multiplication; retain scalar rounded F32 products and the single final BF16 cast. Store all NORMED vectors before grouped reductions. |
| Group sums | Decode the retained NORMED BF16 bits into F32 and preserve adjacent-four/XOR4/2/1 group32 sums. |

The private MIT `bf16_vector.cuh` now packs four already rounded BF16 values
without another F32-to-BF16 conversion. Separate HC writeback/norm/selected-act/
mix and prefill-upmix output retain those same BF16 values for stores and F32
group/PSS consumers. The existing F32 packing overload remains for unrounded
callers. No arithmetic boundary is moved across the original BF16 casts.

## Actual original evidence read

The retained archive
`evidence/native-hc-write-norm-qualification-download-r1/evidence.tar.gz`
contains original mode0..4 TTGIR/PTX/SASS and `result.json`. Its fixture uses
seed1927, rows7, D2560, streams4, slots9 and parts3. This increment read all
five TTGIR layout declarations, selected PTX0..3 instruction/producer passages,
SASS0 inverse passages and fixture metadata directly in memory. Nothing was
extracted, compiled, disassembled or executed. Archive identity remains the
historical receipt; only selected textual-member identities are recorded here.

These original write/norm artifacts have complete BF16/F32 vector producers,
scalar normalization `mul.f32`/`cvt.rn.bf16.f32`, raw packed BF16 stores and
BF16 residual FMA. HC does not acquire the distinct paired F32 RMS lowering.
The final SASS0 fuses mean/epsilon into FFMA before MUFU.SQRT; the existing
inverse helper retains that machine boundary rather than substituting the
unfused intermediate PTX division sequence.

## Preserved contracts and remaining work

Masks precede global pointer formation; alignment fallbacks, grids, declared
shared arrays, barriers, stream/guard loans and Mode0 alias/disjoint behavior
stay. ABI1 and persisted State stay. Shared C17 reactive scheduling/resource
ownership, worker counts, startup byte gate and drained fallback stay. Loans
must remain alive through completion/drain; submission does not publish State.

Whole-tensor live arrays can change generated registers/spills. Current native
generated order/layout/resources/hazards and numerical acceptance remain open.
The retained fixture is not the model slots11/SK32 specialization. Original
prefill-upmix generated code was not found in the inspected archives; its
source mapping remains separately unaccepted. Complete decode normalized
producer/staging mappings, native text/client integration and full-model parity
still need completion/acceptance. No throughput improvement is established.

[Source derivation and textual identities](../third_party/tensorfold-hc-phases-source-audit.json).
[Conversion checklist and deferred qualification](ALGORITHM-PARITY.md).
