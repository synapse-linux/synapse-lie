<!-- SPDX-License-Identifier: MIT -->
# Kyojin MPW2 and the selected original-block GLM MoE route

The selected original-antirez-Q2 16K C1 screen runs at 467.560 PP tok/s and
14.480 ordinary AR TG tok/s. At 16,384 prompt tokens, 600 PP tok/s requires
reducing the 35.042 s prefill to 27.307 s: 7.735 s, or 22.1% of current
latency. A fresh profile of that exact selected binary attributes **6.382 s**
to routed IQ2_XXS gate/up and **3.707 s** to Q2_K down per 16K request.
These instrumented GPU costs rank work; they are not projected savings.

## Corrected source audit

An earlier version of this page said the selected LIE MoE prefill used pinned
Gufo `mul_mat_q_process_tile` with four block barriers per K step and lacked
Kyojin's wave-private weights and double-buffered activations. That was
incorrect. The selected IQ2 and Q2 kernels are first-party
`RoutedF16GEMMKernel` instantiations in
`src/models/glm53/qwen_routed_body.hip.inc`, launched from
`src/models/glm53/qwen_routed.hip.cpp`. Their `kWavePipeline` path gives each
wave its own encoded-weight rows, ping-pongs two shared activation banks,
uses a wave barrier after committing weights and one block barrier per K
stage. The selected IQ2 BM128/BN128 and packed Q2 down BN64 both reach that
path. The Gufo MMQ tile remains relevant to other roles, including the
original Q4_K KDA Q/K projection, but its barriers cannot be charged to
these routed experts. [IQ2 pipeline](GLM53-IQ2-WAVE-PIPELINE.md) and
[Q2 pipeline](GLM53-Q2-PACKED-PIPELINE.md) record the earlier ports.

Kyojin's pinned `exl3_moe_prefill.cu` `mpw2_gemm_kernel` also uses 8 waves,
wave-private decoded weights, a shared two-bank activation stage and a
global-load prefetch ring. Those concepts have already been adapted to the
original GGUF IQ2_XXS/Q2_K readers. The remaining differences are specific
layout and resource decisions, not an absent pipeline:

| Kyojin mechanism | Selected LIE path | Existing evidence / next decision |
| --- | --- | --- |
| XOR-swizzled shared F16 activation fragments | Selected path uses padded stride `BN+1`; an [opt-in original-IQ2 BM128/BN128 XOR port](GLM53-IQ2-ACT-XOR.md) now uses unpadded LDS with the source's four-chunk XOR mapping | GPU-masked ISA changes only this selected specialization: 143→146 VGPR, 42,240→41,984 LDS bytes, no spill. A matched original-model PP screen is still needed; source and static counts do not prove a gain. |
| Prefetch 1–4 K steps and optional A-fragment lookahead | One K step in the selected BM128/BN128 IQ2 path; two activation banks | IQ2 BN128 depth-two lost 454.401→449.079 PP tok/s; the BM256 activation-fragment trials also lost. These are geometry-specific negatives, not a ban on a changed layout. |
| Two output-row groups per wave where occupancy permits | Selected IQ2 BM128 and Q2 BM128 use one; BM256 IQ2 and four-wave Q2 alternatives exist | Four-wave Q2 added 48 private bytes/thread and lost 455.057→449.191 PP tok/s. Q2 BM256 had context-dependent signs. A new candidate must avoid that scratch lifetime and target a reached shape. |
| Shape-specific library GEMM selection for dense matrices | Native Q8_0/Q8_1 I8 WMMA is selected; optional Q8_0→F16 HIPBLAS path uses its default heuristic | The F16 route lost 452.568→436.578 PP tok/s; its GEMM costs 3.096 s in a diagnostic trace. Kyojin's per-shape rocBLAS solution search is *not* implemented in LIE. Screen a tuned solution against the native full operator, including unpack/pack and output conversion. |
| GLM sparse QK/PV schedule | Separate original-format QK/statistics and PV kernels, with packed probabilities, 64-head value reuse and two-bank PV LDS already selected | Kyojin also defaults to two passes (`EXL3_DSA_LAT_2P=64:4:16:4:1`); its one-shot `KV1` path is optional. The selected two-pass structure is already ported. Compare per-pass tile geometry, score traffic and reached context rather than assuming fusion wins. |

Kyojin's EXL3 trellis decoder and its bit-specific multiply shortcut do not
operate on the original IQ2_XXS codebook/signs or Q2_K affine scales. A
candidate must preserve those model bytes and adapt the useful load, layout
and scheduling idea to their actual decoder. Different EXL3 rates are not
controlled LIE performance evidence.

A [GPU-masked audit of the exact selected 467 tok/s control
binary](../config/glm53-selected-moe-static-audit-20261013.json) confirms
the routed IQ2 BM128/BN128 specialization uses 143 VGPR and 42,240 LDS bytes,
while Q2 down BN64 uses 98 VGPR and 24,832 LDS bytes. Neither has a private
segment or reported register spill. Their static global-load counts are 44
and 78 respectively, but the two kernels perform different work; these
counts cannot be converted into a time ratio or a bandwidth diagnosis.

## Next measurable sequence

1. The fresh **467 tok/s composition** profile is complete on the fixed
   original 16K physical IDs, C1/chunk2048/TG128/cache0/no-MTP. IQ2/Q2
   together cost 10.090 s; dense Q8 costs 4.431 s and sparse QK/PV together
   6.147 s of instrumented GPU time. [Exact cost table](GLM53-CURRENT-PROFILE-20261013.md).
2. For a reached hot shape, compare Kyojin's remaining mechanism at the
   **whole-operator** boundary: the staged IQ2 activation XOR candidate,
   shape-tuned rocBLAS for transient original Q8, or a measured change to
   the already two-pass sparse attention. Check occupancy, VGPR, LDS, scratch,
   bank behavior and useful bytes before an original-model screen. Repeating the existing wave-private
   port or unaltered losing switch is not a new experiment.
3. Keep IQ2 and Q2 switches limited to batched prefill. Select a PP gain
   independently of ordinary AR TG; a decode improvement needs its own
   reached decode path. Record complete PP/TG/TTFT, output IDs and actual
   command exits. Output divergence is a diagnostic, not an automatic
   performance veto. After a matched 16K gain, measure the composed winner
   at 128K before expanding the context curve.

GPU-masked builds and CPU fixtures may run on localhost `.155`; original-model
performance and GPU profiling belong on a free, coordinated `.157` window.

Source references: pinned Kyojin
[`mpw2_gemm_kernel`](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L703),
[GLM sparse-attention selection](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1572),
and [per-shape rocBLAS tuner](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu#L209).
