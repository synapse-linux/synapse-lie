<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash: Kyojin port roadmap

## Complete current cost roadmap — 2026-10-12

This current priority table covers all 89 phase/kernel entries in the two
saved `.157` traces of binary `4d3f8943…`: 58 prefill and 31 decode entries.
Every kernel is assigned exactly once; there is no unassigned `Other` bucket.
It supersedes the implementation order inferred from older traces below.
The [structured roadmap](../config/glm53-all-cost-roadmap-20261012.json)
contains source identities, exact options, status, actions and coverage checks;
the [89-row map](figures/glm53-all-kernel-roadmap-20261012.csv) retains every
full kernel name, both trace costs, call count and assigned intervention.
For the end-to-end sequence to Kyojin's PP and decode rates, see the separate
[convergence roadmap](GLM53-KYOJIN-CONVERGENCE-ROADMAP.md).

The [October 13 selected-composition profile](GLM53-CURRENT-PROFILE-20261013.md)
supersedes the saved 428.6-tok/s cost **ranking** for near-term work: routed
IQ2 6.394 s, dense Q8 I8 4.431 s, sparse PV 4.044 s, routed Q2_K 3.914 s
and KDA 3.891 s lead 16K prefill. Q8 decode kernels and vectors total 3.879
s. Scalar decode top-8 cost 0.616 s in that trace; a later decode-only wave
screen improved AR TG 13.572→14.465 tok/s and is selected independently.
The 89-row map below remains the historical complete trace, not a profile of
the selected 454.048-tok/s binary.

**Performance update, October 13:** the pre-BN128 composition measured 436.074
PP / 13.599 AR TG tok/s; historical October 11 reference was 428.599 /
12.195, using medians for both. The observed +11.52% TG progress is retained.
The new BN128 screen measured 438.233 PP against its own 437.208 control,
with identical AR decode dispatch. PV double buffering
adds +1.248% PP on its own pair and is now selected for prefill only after
recovery of the unchanged frozen reviewer. The newer Q8 K4096 triple-group
screen adds −0.272% TG and stays OFF. These isolated deltas do not replace the
historical comparison. [Progress ledger](../config/glm53-progress-since-oct11-20261013.json).
The kernel costs below remain the saved October 11 attribution, not a freshly
instrumented breakdown of the latest composition. A later matched router
screen reached **454.048 PP tok/s** (control 441.780, +2.777%) while keeping
the one-token AR dispatch scalar. Its 1.002 s prefill saving nearly exhausts
the old 1.054 s router cost. This is an isolated 16K pair, not the full curve.
[Router result](../config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json).

The next routed-IQ2 row/token geometry, BM128/BN128, compiles in Release
without spills and measured **+0.234% PP** against its own 16K C1 control.
It is selected for wide prefill in the named candidate profile. Decode's
dispatch did not change; the static 42,240 B LDS footprint and small effect
leave whole-composition and longer-context validation open.
[Matched screen](../config/glm53-iq2-pair-bn128-core16k-157-20261013-r1-results.json).

The reference is the saved October 11 profile, measured uninstrumented at
428.60 PP / 12.195 TG tok/s on 16K. The costs below are **GPU seconds per
16K/TG128 request**, averaged across the two instrumented traces; they are
not predicted savings. Prefill uses eight 2048-token chunks, C1, original
physical IDs, cache off and AR. Compile support for larger chunks or MTP
does not mean either was used. Compact IQ2 prefetch and Q2 down packed
pipeline are ON; IQ2 scale reuse is OFF in this exact binary.

P1 is the first substantial implementation wave; P2 is the following wave
or an inexpensive adjacent composition; P3 is residual fusion work that
should not trigger an expensive standalone campaign. Long context can change
that order, especially for index scoring. These are engineering priorities,
not measured speedup forecasts.

### Minimum 600 tok/s prefill target

At the matched 16K reference point, the unprofiled median is 428.599 tok/s
over 16,384 physical prompt tokens. Reaching 600 tok/s on that same prompt
means reducing prefill wall time from about 38.227 s to 27.307 s, a 10.920 s
reduction (28.57% lower latency, or 39.99% higher throughput). The 38.146 s
kernel sum below comes from instrumented traces, so it is a prioritization
map, not a directly subtractable budget for that unprofiled reduction. The
target must be verified with the same original GGUF, physical IDs, C1/AR,
chunk2048, TG128 and cache-off contract. Kyojin's published curve is a useful
directional reference, not a matched baseline. Candidate deltas are measured
against one fixed parent and are never added arithmetically.

The latest Kyojin-inspired original-IQ2 depth-two prefetch screen used that
matched contract and changed only `LIE_GLM53_IQ2_PREFETCH_DEPTH2`. The candidate
measured 429.035 PP / 13.594 TG tok/s against 431.056 / 13.591 for its ABBA
control (−0.469% PP, +0.023% TG); it is not promoted. This small negative screen
does not alter the 428.599 tok/s October 11 reference or count toward the 600
target. The two-request-per-arm result and a first-control first-token outlier
are documented in [the full result](GLM53-IQ2-PREFETCH-DEPTH2.md).

| Area | PP seconds | TG seconds | Priority | Remaining work |
| --- | ---: | ---: | --- | --- |
| Routed IQ2 gate/up | 6.948811 | 1.361882 | P1 | Prefill: the PF2 raw-weight ring and activation-fragment V1/V2 screens stay OFF (−0.469%, −1.033%, −0.735% PP on separate original-Q2 pairs). Keep measured original-IQ2 scale reuse. V2 reduced VGPR to 163 and static WMMA to 32 but still lost PP. A distinct BM128/BN128 original-IQ2 row/token tile measured +0.234% PP and is selected for wide prefill in the candidate profile; confirm in composition, then inspect wait placement and Q2_K down reuse for larger gains. Decode: adapt weight-load and activation reuse to reached original-IQ2 vector shapes while retaining their arithmetic. |
| Routed Q2 down | 4.143148 | 0.547854 | P1 | Prefill: the packed two-bank BN64 tile with IQ2 BN128 fixed measured +0.530% whole-request PP in a 16K pair and is selected for wide prefill in the named profile. Recheck the composed result and 128K before extending the selection. Decode: reduce repeated scale/activation reads in Q2DownRows. Treat half output as a separate representation experiment, not a prerequisite. |
| Dense Q8 I8 WMMA | 4.441772 | 0.000000 | P1 | Attribute the reached matrix shapes, reuse packed tiles and block scales across more useful output rows, and compare shape-specific stages. Adapt Kyojin scheduling and shape selection to Q8_0; do not repeat an unchanged generic BK4 toggle. |
| Dense Q8 F16 WMMA | 0.921071 | 0.000000 | P2 | Reuse dequantized weight fragments across token tiles and choose F16 versus I8 only per reached shape. Include packing and any extra materialization in the comparison. |
| Q8 MMQ | 0.426679 | 0.000000 | P2 | Investigate batched head dispatch and reuse of an already prepared activation pack across compatible projections; preserve head strides and count setup traffic. |
| Q8 decode pipeline and remaining vectors | 0.024044 | 3.774340 | P1 decode; P3 prefill head | K4096 and K8192/K16384 three-group options both stay OFF after matched negative TG screens (−0.272% and −0.0721%). Preserve the selected two-group route. Next target repeated block-scale/address work or activation delivery with a different mechanism. Multi-token weight reuse belongs to a later MTP experiment, not single-token AR. |
| Original Q4_K projections | 2.791491 | 0.786170 | P2 | Adapt original-format load scheduling, unpack/scale reuse and shape-specific tiling. Consider Q/K grouping only if it shares activation work without repeating the earlier unchanged grouping experiment. |
| Sparse DSA PV | 4.462761 | 0.000000 | P1 | Reduce repeated sparse-value reads and LDS transpose/stores across heads. Compare the existing unmeasured LDS-double path; separately evaluate tiled QK/PV fusion to reduce probability traffic. |
| Sparse DSA QK | 2.184212 | 0.000000 | P1 | Reuse selected key fragments across queries/heads and stage the next sparse-key tile. Evaluate a tiled fusion with PV only with its complete register/LDS footprint and total cost. |
| DSA decode attention | 0.000000 | 0.967854 | P1 | Compose the separately measured paired-head route on this reference. Compare split-key only as an isolated follow-up; account for merge and temporary-buffer costs and revisit at 128K. |
| KDA recurrence, preparation and finish | 3.928675 | 0.130311 | P2 prefill; P3 decode | Prefill: target finish, intra solve, fused H/O, preparation and state-transpose traffic in that order of measured cost. Evaluate removal of an intermediate pass without duplicating recurrence work. Keep decode experiments phase-specific. |
| mHC, residual streams and RMS | 2.937734 | 0.820774 | P2 prefill; P1 decode | Compose the measured decode-only RMS/projection fusion first. For prefill inspect remaining expand/materialization and consumer-RMS boundaries; avoid another copy of the already active one-pass fusion. Retain shape-specific projection alternatives. |
| Activation packing and narrowing | 1.490464 | 0.077911 | P2 prefill; P3 decode | Share one pack among compatible consumers; merge a pack into its producer only when it avoids full-row reduction per output CTA. Keep each quantization/rounding contract explicit. |
| Top-8 routing and expert maps | 1.082163 | 0.623731 | P2 | Wave-parallel top-8 for batched prefill is selected after +2.777% PP / 1.002 s in a matched 16K pair. One-token decode stays scalar. The saved 1.082 s is historical and must not be counted again; only the smaller expert-map remainder or a different fused route remains. |
| SwiGLU and expert combination | 0.633762 | 0.017318 | P2 prefill; P3 decode | Reduce intermediate writes around activation and expert combine. Preserve ordered weighted sums in the first variant; fast activation or half output are separately labelled numerical experiments. |
| F32 router matrix | 0.625842 | 0.000000 | P2 | Specialize tiles for the reached router dimensions, reuse input/weights, and inspect whether score production can join top-8 without serializing the matrix work. Count with routing if fused. |
| BF16 matrices and remaining BF16/F32 vectors | 0.343962 | 0.605082 | P2 | Attribute generic vector calls to roles before replacing them. Reuse activation fragments and use shape-specific K-slice parallelism; retain original BF16/F32 weights and account for reduction overhead. |
| DSA index scores | 0.261609 | 0.064059 | P3 at 16K; reassess P1 at 128K | Keep direct top-k already enabled. Reduce score materialization with tiled score/select or reuse query/key tiles; use long-context growth to decide when the change matters. |
| DSA partial top-k | 0.045674 | 0.045117 | P3 at 16K; P2 at long context | Fuse local selection with score production where it saves traffic, then include the merge cost. Preserve selected-key semantics; do not propose direct top-k again as a new import. |
| Sparse and index query packing | 0.158062 | 0.000000 | P3 | Write the required packed query layout from its producer or share it across compatible heads; avoid a standalone campaign for these small kernels. |
| Initial dense attention | 0.137202 | 0.000000 | P3 | Retain as the dense prefix/small-context path. Reuse KV tiles if this shape becomes material at 2K; measure separately from sparse attention. |
| KV projection, narrowing and expansion | 0.145568 | 0.000000 | P3 | Remove duplicated projection/packing passes and reuse prepared KV within the existing cache/state contract. Do not credit prompt-prefix reuse in a cache-off benchmark. |
| Greedy argmax | 0.000000 | 0.011722 | P3 | Use the saved wave-local reduction candidate when composing small decode changes; retain tie handling and non-finite diagnostics. The measured kernel ceiling is small. |
| GPU fills and copies | 0.002048 | 0.057902 | P3 | Eliminate only initialization ranges proven overwritten before read and batch compatible clears/copies. Attribute kernel time separately from their CPU submission cost. |
| State stores, pooling, IDs and embeddings | 0.009271 | 0.006776 | P3 | Fuse adjacent tiny passes or precompute immutable IDs where lifetime permits. Preserve recurrent/cache update order; no independent expensive performance campaign for tiny arithmetic. |
| **All GPU kernels** | **38.146024** | **9.898802** | | All 89 entries assigned once. |

### Decode Q8 shape priority from the same trace

The Q8 decode family is already using LIE's original-Q8_0/Q8_1 kernel and
Kyojin's transferable load/compute overlap; EXL3's int8 quantizer and Hadamard
arithmetic are not part of this path. The measured specialization costs make
the next decode experiment specific rather than another generic pipeline
toggle:

| Q8 decode specialization | Calls | Time/request | Share of four specialized kernels |
| --- | ---: | ---: | ---: |
| `q8_decode_pipeline<4096>` | 16,000 | 1.736771 s | 54.8% |
| `q8_decode_pipeline<8192>` | 4,352 | 0.733744 s | 23.2% |
| `q8_decode_pipeline<16384>` | 1,408 | 0.473245 s | 14.9% |
| `q8_decode_pipeline<2048>` | 5,376 | 0.226045 s | 7.1% |
| `mul_mat_vec_q_moe<Q8_0,1,false>` residual | 29,184 | 0.604534 s | separate fallback |

The four specialized kernels total 3.169806 s; with the Q8 MMVQ residual the
family costs 3.774340 s, or 38.1% of the 9.898802 s decode-kernel total. The
4096 specialization alone is 17.5% of that total, so it is the first useful
target for a decode-only follow-up. Its source already issues two independent
eight-block groups before consuming either. Compare an additional K-group
lookahead only after checking its emitted waits, VGPRs, occupancy and spills;
retain the current Q8 path if the added registers do not buy a TG improvement.
Report PP separately as a phase guard. This is a prioritization from the saved
trace, not a predicted gain or a GPU result.

The first local follow-up implements three independent eight-block groups in
registers for decode K=4096 only. On gfx1151 it compiles without LDS/private
scratch or spills; VGPR rises 19→25, code size 644→840 B, and static load and
`s_waitcnt` counts rise 8→16 and 8→18. The control's standard K=4096 function
is byte-identical in the candidate image, and the block coverage model retains
all 128 Q8 blocks in order (five triples plus one tail). The higher static
wait/load counts make the result uncertain; they do not replace TG measurement.
Keep the switch default-OFF and screen only after the higher-priority prefill
IQ2 test, with decode TG targeted and PP retained as a guard. [Build and device
audit](../config/glm53-q8-decode-triple-k4096-local-build-20261012.json).

### Roadmap crosswalk for all analyzed timing evidence

The table above is the complete per-kernel cost map for the 428.6-tok/s
reference. It is only one of the timing datasets used to choose work. The
historical `.155` kernel trace, later `.157` whole-model comparisons, isolated
candidate screens and Kyojin's published rates answer different questions;
the rows below keep their scope explicit so an older cost is not mistaken for
the current binary's cost or a one-shot delta for a qualified gain.

| Timing evidence | What it says | Roadmap consequence |
| --- | --- | --- |
| Older `.157` 428.6 PP / 12.195 TG profile: 38.146 s PP kernels, 9.899 s TG kernels; largest PP entries were IQ2 gate/up 6.949 s, DSA PV 4.463 s, dense Q8/I8 4.442 s, Q2 down 4.143 s, KDA 3.929 s. | This is historical for the 428.6 binary. The selected 454.048 PP profile has a newer [per-kernel attribution](GLM53-CURRENT-PROFILE-20261013.md): IQ2 6.394 s, dense Q8/I8 4.431 s, PV 4.044 s, Q2 down 3.914 s and KDA 3.891 s. Its remaining 8.778 s to 600 PP tok/s is a whole-request gap, not a sum of independent kernel savings. | Rank further work using the selected profile and test each reachable original-format shape against the same parent. |
| Routed GEMM comparison: the 6.949 s entry is LIE's custom original-IQ2_XXS `RoutedF16GEMMKernel`; `qwen_routed.hip.cpp` dispatches it directly and the body uses AMD WMMA builtins. Kyojin's MoE `mpw2/mpw2x` instead changes expert grouping, weight/activation reuse, load prefetch and K-loop scheduling for its packed EXL3 operands. Kyojin's separate rocBLAS tuner is for large contiguous-F16 dense GEMMs, not this routed IQ2 kernel. | These are three different paths; rocBLAS/hipBLAS cannot consume LIE's packed IQ2 blocks as-is. The useful transfer is the schedule, with LIE's own IQ2 unpack/scales and routed metadata retained. | First measure scale reuse, then add a PF2 raw-weight ring and activation staging one at a time. Inspect generated load/wait placement and register occupancy; compare against the exact IQ2 route, not against Kyojin's F16 rocBLAS percentage. See [source comparison](GLM53-LIE-KYOJIN-COMPARISON.md#mechanism-by-mechanism-comparison) and [Kyojin GEMM tuner adaptation](GLM53-KYOJIN-PORT-ROADMAP.md#kyojin-rocm-gemm-tuner-retain-the-tuning-policy-adapt-the-operand-path). |
| Dense Q8/I8 prefill: the selected 16K trace assigns 4.431 s across three reached W8A8 WMMA specializations and 0.551 s to Q8_1 packing. [Per-grid attribution](../config/glm53-q8-shape-attribution-20261013.json) isolates BK4/M8192 at 1.181 s, BK4/M4096 at 1.113 s and BK2/M4096 at 0.916 s. Kyojin's pinned ROCm `hgemm.cu` tunes contiguous F16 solutions per exact shape and keeps only same-output winners with a 3% margin; it does not operate on antirez Q8_0 blocks. | LIE already has exact-shape BK4 dispatch for K4096/M8192 and K8192/M4096. The K16384/M4096 BK4 screen was inconclusive, BM256 spilled, and the reached BK4 BN64 full-request screen regressed 455.211→452.356 PP (−0.627%). A new isolated port reconstructs original Q8_0 into temporary F16 and tries HIPBLAS on the two reached BK4 shapes, so the library path is tested rather than excluded by format difference. The padded default-HIPBLAS 16K screen measured 452.568→436.578 PP tok/s (−3.533%) with decode flat; the selected option stays OFF. Two candidate traces found 3.096 s in library GEMM versus only 0.247 s unpack and 0.346 s combined F32/F16 conversions; a 2 GiB stable cache can save at most 0.102 s of unpack across eight chunks. Defer the cache and require a measured per-shape GEMM solution before returning to this route. | BN64 remains OFF. Compare full Q8 reconstruction, input conversion, GEMM and widening against the old packing plus I8 WMMA; keep any winner prefill-only. Source pin: Kyojin `9b43d671`, `hgemm.cu` SHA256 `7d36d56cbb9ebbe1351d33bd0cc369da3185260b5f0550f3a8ae350822fca43c`; detailed attempts: [shape BK4](GLM53-Q8-SHAPE-BK4.md), [wide I8 BK4](GLM53-Q8-WIDE-I8-BK4.md), [BN64 measured result](../config/glm53-q8-bk4-bn64-core16k-157-20261013-r1-results.json), [padded local pair](../config/glm53-q8-recon-hgemm-codegen-20261013-r2.json), [matched 16K result](../config/glm53-q8-recon-hgemm-core16k-157-20261013-r2-results.json), [candidate stage profile](../config/glm53-q8-recon-stage-profile16k-157-20261013-r1-results.json). |
| Historical `.155` detailed trace: routed IQ2/Q2 18.068 s, PV 8.056 s, dense Q8 7.374 s, KDA 6.533 s; 62.902 s total GPU kernel time. | This binary predates compact IQ2 and differs from the current `.157` binary. Its large costs identify likely operator families, but cannot be subtracted from or directly ranked as current costs. | Use it to formulate mechanisms and locate old bottlenecks only. Do not claim that an old 18.068 s routed cost remains, and do not spend a new experiment on preparation kernels whose measured ceiling was 0.595 s combined. See [historical trace reconciliation](GLM53-LIE-KYOJIN-COMPARISON.md#where-lie-spends-the-time). |
| Current-composition `.157` matrix comparison: 261.577→371.247 PP tok/s at 16K and 264.387→330.537 at 128K, with decode effectively unchanged. | Large demonstrated prefill movement belongs to a composed BF16/router/IQ2 candidate against a different saved parent, with one ordered sample per point; it does not identify a single kernel's contribution. | Keep that composition as a separately named parent/arm. Measure the incremental effects of the missing Kyojin transfers one at a time, then recheck the combined curve; do not attribute the full delta to routed GEMM or add isolated percentages to it. |
| Connected prefill candidates: KDA block-16 measured +4.27% PP at 16K and +10.28% at 128K in one sample each; fused KDA whole-request screens were +4.32%, +1.08%, and −2.04% total-time movement at 2K/16K/128K. | The recurrence has real context-dependent headroom, but source-level fusion and block inverse produce mixed request outcomes. | Keep standalone KDA and fused KDA as separate dispatch choices. Next reduce measured KDA finish/intra/H-O/preparation traffic from the current profile, then evaluate the selected variant at 16K and 128K without conflating decode. |
| DSA prefill/decode screens: direct top-k +8.04% PP and −7.14% total time at 128K in one sample; wave decode scorer +12.00% TG and −0.76% total time against its saved parent; split-key decode +0.31% in a single screen. | Index/attention gains depend on context and total work; the large decode rate delta did not translate to lower full request time in that screen. | Preserve exact top-k and wave paths as context-specific candidates. Combine wave with split-key only after measuring their incremental effects on one fixed parent; re-profile index/PV at 128K because the current 16K cost ordering can change. |
| mHC timing: prefill apply→mix fusion +1.48% PP at 2K, +1.78% at 16K, +0.66% at 128K (decode-only observation slightly negative); decode fused mHC +4.65% TG at 2K and +4.69% at 16K with effectively flat PP. | The phase-specific policies prevent one phase's win from being hidden by the other; the 128K prefill result is close to observed drift. | Keep apply→mix prefill-only and fused mHC decode-only. Re-measure only in a composed candidate at long context; do not combine the separate percentages arithmetically. |
| Other measured candidates: Q8 short-row MTP +3.22% TG at 16K; paired DSA heads +1.07% TG at 16K; greedy argmax +0.029% TG; Q2-down BM256 −3.19% PP at 16K and +1.06% at 128K; 4096 outer chunks were 6.96% slower in PP than 2048 at 128K on one same-binary pair. | Some are mode-specific, marginal, or context-dependent; MTP is not the AR TG contract, and chunk PP/TG effects belong to separate phases. | Keep the short-row path scoped to MTP, paired heads and Q2-down as isolated candidates, and keep argmax below larger work. Retain 2048 for prefill; do not use the decode-side chunk movement to alter it. |
| Kyojin published GLM rates: PP 634/637 tok/s at 8K/32K, 613/589/567 at 64K/128K/256K; speculative TG about 30–32 tok/s. | Different EXL3 pack, prompt IDs, source/build provenance, warmup and MTP contract. It establishes a target gap, not a matched speedup or a per-kernel timing budget. | Use Kyojin source for candidate algorithms and its reported curve for the high-level target. Prioritize the measured original-weight LIE costs above; do not infer a 1.7× gain from the cross-project rate ratio. |

The next work is therefore determined by both absolute current cost and prior
candidate evidence: (1) finish one-change tests for IQ2-scale reuse and PV
double buffering; (2) adapt Kyojin's `mpw2` prefetch/reuse schedule to the
original IQ2/Q2 operands and then target dense Q8 tile reuse; (3) profile and
reduce the dominant 128K DSA index/PV work while preserving exact selection;
(4) keep KDA and mHC choices phase-scoped and compare their composed versions;
(5) fold in small qualified increments only after the larger candidate is
stable. Each screen compares the same fixed parent, separates PP from TG, and
reports full request time alongside kernel time. The complete trace rows and
group assignments remain available in the [89-row CSV](figures/glm53-all-kernel-roadmap-20261012.csv).

### Kyojin MPW2x load-path audit — 2026-10-12

The current IQ2 routed BM256/BN64 instantiation already emits AMD
`global_load_*` instructions for its weight and activation reads; the audited
device assembly contains no `flat_load` or `buffer_load`. LIE's kernel also
already fetches one K stage ahead while the current stage computes, with two
LDS activation banks. Therefore Kyojin MPW2x's explicit address-space-1 pointer
spelling is not itself a missing LIE optimization to copy. This is a static
code-generation finding, not a rate result. The transferable open work is the
deeper configurable PF ring and row-group A-fragment schedule. Test that only
after the already-built scale-reuse and PV-double screens, as a new
original-IQ2 candidate with register/spill inspection; do not replace the
current path based on Kyojin's EXL3 instruction or rate data.
[Audit receipt](../config/glm53-kyojin-mpw2x-global-load-codegen-20261012-r1.json).

The next source candidate applies the distinct MPW2x scheduling idea rather
than adding an address-space cast: default-OFF
`LIE_GLM53_IQ2_PREFETCH_DEPTH2` keeps two raw original-IQ2 stages in a modulo-2
ring while the paired BM256 prefill kernel consumes the current stage. Its
scale is stored per ring slot so crossing the eight-block GGUF superblock
boundary cannot corrupt the pending stage. The CMake option refuses to build
without compact IQ2 prefetch, batched prefill and paired BM256, and dispatch is
reachable only from the prefill graph.

The first compile-time-slot version duplicated the stage body: its target
instantiation emitted 96 WMMA instructions versus 32 in control and used 173
VGPRs, so it was replaced before any GPU run. The current single-body version
keeps the same WMMA count, uses 156 versus 155 VGPRs with no spills, and keeps
LDS at 43,264 versus 35,072 bytes. It adds two static global loads and nine
`s_waitcnt` instructions. This makes the candidate plausible but not an
automatic win: its extra 8 KiB of LDS and waits must be weighed against actual
prefill PP, with TG reported separately. Control/candidate builds differ only
by `LIE_GLM53_IQ2_PREFETCH_DEPTH2`; they compile locally with GPU visibility
masked, but no rate is known. The static resource and instruction counts are
not performance evidence.
[Build/codegen receipt](../config/glm53-kyojin-mpw2x-prefetch-build-pair-20261012-r2.json).

Kyojin's remaining MPW2x schedule is broader than this first LIE candidate:
its source uses two register-ring sets for both activation A and packed weights
W, then can load the next A fragment one row group ahead while issuing WMMA.
LIE already fetches activation stages into a one-stage per-thread buffer and
commits through two LDS banks; the current candidate deepens only the original
IQ2 weight ring. After measuring that isolated toggle, the next source
hypothesis is a separate one-row-group activation-fragment lookahead. Keep the
existing GGUF decode/arithmetic, inspect VGPR/LDS/spills and code size first,
and do not combine it with the weight-ring switch. Kyojin's EXL3 trellis
dequantizer does not transfer to original GGUF IQ2. The expanded source map is
in the [MPW2x audit receipt](../config/glm53-kyojin-mpw2x-global-load-codegen-20261012-r1.json).

The remaining profiler-span gaps are 0.205731 s
for prefill and 0.855444 s for decode. They
include runtime/submission/waits and profiler effects; they are not a measure
of pure reactive overhead. The request's startup/load, TTFT and wall time stay
separate because these traces do not provide their complete matched breakdown.
MTP contributes no cost to this AR trace and remains a later, separately
measured no-replay/short-row workstream.

Execution order:

1. Compose small measured increments missing from this reference, starting
   with prefill IQ2 scale reuse and decode mHC fusion/paired-head attention.
   Earlier isolated percentages are not additive; measure the new combination.
2. Work through the P1 IQ2/Q2, Q8 and sparse-attention device paths, isolating
   each new mechanism. Keep PP and TG decisions independent.
3. Address KDA, original Q4_K, mHC, routing, pack/combine and remaining
   projections; merge low-cost residual changes with their adjacent producer
   or consumer only after confirming the relevant ordering/lifetimes.
4. Attribute host/runtime gaps after device work; keep C1 kernel gains,
   submission latency and concurrent reactive throughput distinct.
5. Measure the composed candidate on the unchanged 2K/8K/16K/32K/64K/128K
   curve. Keep the original `.157`/lie-bench/physical-ID/chunk2048/C1/TG128/
   cache0/AR contract. Screen new variants at 16K rather than rerunning the
   whole curve for every small edit. Use 2K for distinct path coverage.
6. Evaluate original-model task quality after composition. Numerical deltas
   and changed IDs are reported rather than used to discard performance
   candidates automatically. Failed/incomplete requests retain their actual
   exit and progress; they are not complete TG128 measurements.

All small observed increments remain recorded, with overlap/drift marked.
A change that helps only one phase is selected in that phase; timing movement
in an unchanged phase is not attributed to it. Source and instruction counts
support the mechanism, not a promised speedup. Original formats in this model
include Q4_K for KDA Q/K; that row is not a proposed requantization.

### First composed candidate binaries — local build complete

The latest `KyojinCandidate.cmake` has been rebuilt as a common base for two
priority comparisons. All three `gfx1151` HIP-linked Release binaries and
their `--build-info` invocations exit 0 with GPU visibility masked; no model
was opened. The CMake caches confirm only one switch changes within each
comparison:

| Comparison | Control SHA256 | Candidate SHA256 | Sole option change | Next measurement |
| --- | --- | --- | --- | --- |
| Composed profile, IQ2 scale reuse | `646d0a66d511b0fd0a97a43101f562d1ce5df6ad18fb6950d19b1d98e34633a3` | `222edf85f59c6dc04e1cdd91c27a52499c0621eb992a6a9a061ce3a31b3ede7b` | `IQ2_SCALE_REUSE=OFF→ON` | 16K prefill PP; decode reported independently |
| Composed profile, PV double LDS | `222edf85f59c6dc04e1cdd91c27a52499c0621eb992a6a9a061ce3a31b3ede7b` | `45ca4fc0c3753f636d33414f856638857b9cd7444d98879275ea031a1cf159d9` | `PV_LDS_DOUBLE=OFF→ON` | 16K prefill PP; decode reported independently |

Both comparisons contain the currently composed decode mHC fusion and paired
DSA head route. The scale reuse screen on an older composition remains
historical and is not carried over as a predicted increment. The current
profile costs 4.463 seconds in sparse PV, making its already implemented LDS
double-buffer candidate the next larger prefill investigation. These builds
are not performance results; the next step needs fresh `.157` admission and
the unchanged physical-ID/C1/chunk2048/TG128/cache0/AR contract. The full
binary identity, profile cache, commands and exact comparison fields are in
the [build-pair receipt](../config/glm53-kyojin-roadmap-build-pair-20261012.json).
The candidate build advertises a 4096 default because the Kyojin profile
enables that planner; the benchmark accepts an explicit `--chunk 2048`
override. Every run must pass that override and `--kv-cache-ram-mb 0`, then
verify `prefill_chunk=2048` in the emitted identity before accepting its rate.

The separate IQ2 depth-2 raw-weight ring is now refined locally against the
same Kyojin scheduling hypothesis. Exact gfx1151 assembly for
`RoutedF16GEMMKernel<IQ2_XXS,256,64,2,pair>` showed that a runtime-indexed
`[slot][row]` array adds an 8 KiB LDS frame; separate per-stage register arrays
remove it. The final local pair keeps LDS at 35,072 B, private scratch at zero,
VGPR at 217 and WMMA/barriers unchanged (32/10); it emits two additional
global loads and two fewer waits. Both full binaries and the depth-2 path with
scale reuse disabled compile with GPU visibility masked. This supersedes the
earlier r1 codegen estimate, not a measured rate. Its old frozen test plan
references the superseded binaries and is retired; a fresh plan and Q2/Point
coordination are required before GPU screening. See the
[corrected codegen receipt](../config/glm53-kyojin-iq2-prefetch-depth2-regslots-codegen-20261012-r1.json).

The two profiling requests exited zero. The frozen remote reviewer exited one
on a CSV-selection bug; the corrected hash-verified offline replay passed.
This roadmap preserves both facts and launches no GPU work. Historical
reference/options/results below remain dated evidence, not the current cost
basis.

The first original-format AR paired-head DSA import now has a matched
`.157` 16K result: 12.962178 versus 12.824930 decode tok/s (+1.070161%)
with exact 128-token output IDs in all four BAAB arms. Prefill dispatch is
unchanged and the +0.185025% PP movement is noncausal. The switch remains
opt-in pending longer-context and integrated trials.
[Detailed mechanism and result](GLM53-DSA-DECODE-PAIR-HEADS.md).

This is the implementation order for completing the useful Kyojin execution
paths in LIE, using the original antirez GGUF and the existing C17 executor.
It supersedes the next-step ordering in the chronological experiment reports.
Source reference: Kyojin `9b43d671640f227277dad68002679f9857aba336`.
LIE starting checkpoint: `83162ed75f8115a3bcec5a1f0d8d02817ba37ca3`.

The unit of progress is a connected execution path and its measured effect
on the complete model. Imported files, compiled kernels and isolated
instruction-count reductions are intermediate work. Numerical diagnostics
do not decide whether a candidate gets a performance run.

### Active import: decode-only mHC split/collapse fusion

`LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE` now fuses the existing original-format
mHC coefficient transform and four-stream collapse into one HIP launch, only
when the session phase is decode. It preserves BF16 weights, F32 activations,
the existing coefficient routine, and per-output residual summation order;
prefill still uses the established path. CTA 0 computes and stores all 24
coefficients for later expansion. Other output CTAs calculate only the first
four sigmoid coefficients consumed by collapse, avoiding a repeated 20-pass
4×4 Sinkhorn transform while keeping one launch and no cross-block dependency.
This transfers Kyojin's launch-fusion idea, not its GatedResidual Q8
arithmetic, which does not match GLM mHC. The global option remains OFF by
default and is ON only in `KyojinCandidate`; an isolated original-model 16K
test measured +0.224% TG and +0.134% PP, a marginal positive decode increment.
The HIP kernel and C executor compile locally with the option ON; the paired
candidate/control benchmark binaries were rebuilt from the same updated
source, with only this option changed. The first pair was superseded after
removing repeated Sinkhorn work; the updated matched pair and the measured
ABBA result are retained in the [build receipt](../evidence/glm53-hc-split-collapse-pair-build-r2/build.md)
and [result](../config/glm53-hc-split-collapse-core16k-157-20261012-r3-results.json).

### New decode hypothesis: four-wave mHC projection

`LIE_GLM53_HC_DECODE_WIDE_WARP` selects a second original-format BF16 mHC
projection kernel only in the decode matrix path. The control assigns one
wavefront to each of 24 rows; the candidate assigns four wavefronts to each
row and reduces their partial sums. This adapts Kyojin's larger per-program
warp budget to the GLM 16,384x24 matrix without importing its EXL3 weight
arithmetic or changing GGUF representation. It reduces per-lane serial work
fourfold at the cost of a CTA barrier and shared-memory reduction. The profile
is currently candidate-only; the generic default remains OFF. A local pair
compiled with this option as its sole cache difference. No GPU fixture or
original-model performance run has occurred, so the effect is unknown. The
next experiment is a matched 16K C1 ABBA with decode TG as the target and PP
reported separately; changed summation order is diagnostic only. The
synthetic mHC fixture now emits its FP64 and bitwise deltas without applying a
numerical pass gate, while keeping API/buffer-lifetime failures binding; its
target compiles but was not executed on the GPU.
[Build receipt](../config/glm53-hc-decode-wide-warp-local-build-20261012-r1.json).

### Decode import: fuse mHC input RMS with parallel projection partials

`LIE_GLM53_HC_FUSED_DECODE` adapts Kyojin's one-pass mHC schedule to the
single-token AR path without using its GatedResidual arithmetic. Eight K
slices across 24 output rows emit BF16 projection partials; row zero also
reduces the original residual's RMS. A second 16-CTA pass applies the existing
24-coefficient transform and collapses the four residual streams. The existing
consumer RMS remains a third launch. This replaces separate input RMS and
projection launches while retaining row/slice parallelism; the earlier
one-CTA-per-token prefill kernel would leave a single decode token underfilled.
Only the decode branch uses this option, which is OFF in generic builds and ON
in the named Kyojin candidate. Matched control/candidate HIP builds differ
only in this option, and both pass the focused host graph, executor and lifetime
CTests. The new floating reduction association is diagnostic; original-model
TG still needs measurement, and no GPU or model was run locally. [Pair receipt](../config/glm53-hc-fused-decode-pair-build-20261012-r1.json).

The host batch-graph fixture now inherits this option per build arm and asserts
the phase dispatch directly: the control records no fused mHC decode calls,
while the candidate records all 90 attention/FFN layer-site calls for a decode
step. The fixture validates binding shape and call routing, not device
arithmetic, numerical agreement or throughput.

The first matched original-model 2K ABBA screen completed on `.157`. With
physical prompt IDs fixed, context4096, chunk2048, C1/TG128 and cache off, PP
was 508.093 versus 506.628 tok/s (−0.288%) and TG was 13.0692 versus 13.6773
tok/s (+4.653%). Since the switch dispatches only in decode, PP movement is
noncausal phase-isolation noise. Each arm had two samples: this is a promising
screen, not statistical qualification. Repeat at 16K before promoting it. All
four runs, both masked preflights, the remote and replayed CPU review, and all
46 collection hashes pass; the strong closure and five-FD release pass.
[Full samples and receipts](../config/glm53-hc-fused-decode-core2k-157-20261012-r1-results.json).

The 16K confirmation with the same binary pair and exact 16,384 physical IDs
measured 428.469 versus 428.009 PP tok/s (−0.107%) and 12.9791 versus 13.5875
TG tok/s (+4.687%). Decode gain therefore repeats at 2K and 16K, while PP
remains effectively flat. Both are two-sample ABBA screens, not a 128K result;
the phase-scoped option remains enabled in the named candidate and OFF in the
generic default. Next, check the same isolated switch at 128K before deciding
whether to retain it in the broader profile. [16K samples and receipts](../config/glm53-hc-fused-decode-core16k-157-20261012-r1-results.json).
[2K/16K phase-rate chart](figures/glm53-hc-fused-decode-screens-20261012.svg).

The matched control and candidate preserve the accumulated `KyojinCandidate`
profile: a read-only audit found 68 effective `LIE_GLM53_*` cache options in
each arm, with `HC_FUSED_DECODE` as the sole difference. This makes the next
128K screen an incremental test on the composed profile rather than a test of
the mHC kernel in isolation. [Effective-option audit](../config/glm53-hc-fused-decode-composition-audit-20261012.json).

### Active import: fused mHC prefill

LIE now has an opt-in fused Kyojin mHC path in `LIE_GLM53_HC_FUSED_PREFILL`.
For one-chunk row plans (including the canonical 2K batch), one CTA per token
reduces the original BF16 `hc_*_fn` projection and F32 residual RMS sums,
derives coefficients, collapses the streams and applies the consumer RMS. For
smaller batches that need several projection chunks, the two-pass partials and
finalize path avoids grid-wide coordination. Both paths use LIE-owned buffers
and antirez GGUF weights. The candidate composition enables them; generic
builds and default execution keep them disabled. The one-pass route removes
the separate 16K RMS/projection/collapse/4K RMS launches and partial workspace
for one-chunk batches. Its scalar projection may still lose matrix throughput,
so launch reduction alone is not evidence of a gain. The synthetic GPU A/B
fixture reports latency and numerical delta without using output agreement as
a performance gate. HIP builds and C17 workspace tests pass; original-model
performance has not yet been measured.

For single-chunk batches of at least 257 rows, the same opt-in now also fuses
attention-site stream expansion with the following FFN-site mHC projection,
collapse and consumer RMS. It avoids materializing and rereading the expanded
16K attention result and removes the separate FFN mix/norm launches. A synthetic
whole-sequence A/B fixture is prepared; it reports timing and output deltas,
with no numerical pass threshold. Neither synthetic nor original-model GPU
execution has yet been recorded for this inter-site path.
The inter-site path has its own `LIE_GLM53_HC_APPLY_FUSED_PREFILL` switch,
independent of the existing single-site mHC fusion. This allows a matched
profile pair without perturbing any other prefill or decode option.

## Historical 2K checkpoint and current composed candidate

The 2K rates below are historical results for the saved candidate profile
`cmake/glm53/KyojinCandidate.cmake` SHA256
`0be33228b40a3f09c4050b8163aee9a9c0e8c20db1f0c60cce839ae73fc6333a`. They
are not performance results for the current profile, whose SHA256 is
`cbf3c05662fb5e4406cb3c0865b3eb3ac7365776f521587d7fcc325788cd83d2`.

The recent fused-KDA control/candidate pair used a partial profile: IQ2
BM256, index 64x128/direct top-k and wave decode were all OFF. Those runs
measured fusion in isolation and must not represent cumulative progress.
`cmake/glm53/KyojinCandidate.cmake` now selects the composed numerical paths
explicitly, including when reusing a build directory with stale cache flags.
The `.157` r3 comparison profile already had wave scoring, the Q8 decode
pipeline, fused KDA prep and the packed Q2-down pipeline enabled. The current
profile adds split-key decode; grouped KDA decode and Q2-down BM256 remain off.
The current candidate also includes the fused-mHC output-extent correction,
so prefill changes cannot be attributed to decode imports.

| Saved / new executable | PP tok/s | Plain TG tok/s | First token (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| Saved current-source 2K control | 257.37 | 10.114 | 15.695 | 30.989 |
| Composed numerical profile | 368.61 | 10.139 | 11.038 | 26.330 |
| Final build, MTP support exposed, runtime AR | 362.91 | 10.431 | 11.112 | 26.099 |

The final build observes **+41.01% PP**, +3.14% TG and **−15.78% total time**
against the saved control. Both new observations use the same 2048 physical
IDs, original antirez Q2 GGUF, capacity4096, C1, chunk2048, TG128, cache0,
warmups0 and repetitions1. All128 emitted IDs equal the control in both new
runs, as a diagnostic only. The reference was neither rebuilt nor rerun;
there is no interleaved control, statistical qualification, per-kernel
attribution or long-context claim. The two samples are shown individually,
not as a median. The final build changes only MTP build admission relative
to the first composition and does not request speculative execution.
[Raw runs, exact flags, build hashes and closure](../config/glm53-composed-core2k-155-20261010-results.json).

The current composed binary `92a3f9f7` was measured separately at the
canonical 128K point with chunk2048, C1/TG128 and cache off: PP293.963 and
TG9.471 tok/s. Its saved same-geometry control measured PP294.438/TG9.328;
this one-shot therefore shows no throughput gain, while the planned 128 MiB
FLAT/HC2 allocation saving was not measured on-device. A 2K request on this
same binary reached `core_ready` but produced no PP/TG event before the user
stopped it after more than six minutes. It has no performance rate and must
not be compared with the historical 362.907 tok/s point. The failed attempt
and closure are indexed in [the progress record](../docs/PROGRESS.md) and
[`its retained summary`](../evidence/glm53-kyojin-composite-core2k-155-20261011-r1/summary.json).

The subsequent `.157` 2K sample reported executor-only PP/TG above the saved
`.155` point, but first-token and total-wall time were much worse. Source
inspection identifies request/session construction as the highest-priority
unmeasured interval: `lie_sequence_create` opens the GGUF payload, registers
the full mapped weights with HIP, builds tensor views, and allocates and
synchronously clears session buffers before the first prefill timer starts.
This path is separate from the imported Kyojin kernels and can hide their
serving benefit. Instrument and measure request preparation and session open
before extending the context curve or composing more kernels. The opt-in
session-open trace is now implemented: `LIE_GLM53_PHASE_TRACE=1` writes one
phase-timing JSON record to stderr without changing the frozen benchmark event
stream or executor timers, and its HIP static target builds locally. Capture it
with the next admitted original-model request. If confirmed, reuse immutable
payload registration and tensor views across sequential C1 requests; retain
executor PP/TG and end-to-end first-token/wall rates as separate results.

The build audit also found a real missing connection: `ExistingBench.cmake`
forced `LIE_MTP=OFF` for the core worker and `LIE_MTP=0` for the CLI despite
the implemented GLM provider ABI. `--model-mtp` could never reach the provider.
The new `LIE_GLM53_MTP` option drives both gates. CPU-only `--build-info`
reproduces the old exit2 and the corrected MTP exit0; ordinary AR remains AR.
No GPU/model arithmetic occurs in this check. The embedded predictor still
requires a separate original-model measurement in the grouped final suite.

The first original-model MTP screen is now complete on `.155` with the current
composed Kyojin profile, canonical 2K IDs, C1, TG128 and cache off. It emitted
all128 tokens with three draft slots, 157 drafted and75 accepted. The observed
rates were PP246.15/TG5.033, versus the retained same-composition AR sample at
PP362.91/TG10.431; first-token latency rose from11.11 to14.49s and total time
from26.10 to42.03s. This is a single MTP screen against the saved AR run, not an
interleaved/statistical pair, but it gives no evidence of an MTP speedup and
does not belong in the performance composition yet. Different greedy output
IDs remain a diagnostic only; they did not gate rate collection. The next MTP
work reduced logit readback by adding a GPU greedy-argmax operator for draft
and batched verification rows. The original-model follow-up measured
PP352.46/TG4.945, first token11.66s and total39.66s: PP was close to the saved
AR sample, while TG was52.59% lower and total time52.00% higher. Against the
first MTP screen, TG changed −1.75%; this single observation does not establish
a speedup. The operator fixture passed on `.155` for four full-vocabulary
rows, tie-breaking and invalid-logit reporting. The smaller D2H transfer is
therefore implemented and measured, but it did not remove the dominant cost.

The target replay hypothesis is now implemented as a bounded three-row state
history. Each KDA layer saves its convolution and recurrent state after each
verification row; each DSA layer saves its rolling tail. A partial commit
restores the accepted row directly, while the append-only latent/pool frontier
remains hidden past the accepted position. Synthetic GPU fixtures compared
all three KDA and DSA snapshots byte-for-byte against token-wise execution.
The first DSA fixture exposed a missing block barrier during history capture;
the corrected fixture passes at a ring-wrap position. This is exactly the
kind of path defect that justified a targeted device check, while separate
FP64 or output-ID concerns were not used as performance gates.

The histories add458,035,200 bytes (436.818 MiB) and write that amount during
a three-row verification burst, alongside the145.606 MiB base checkpoint.
One matched-workload screen measured MTP TG6.124 tok/s, compared with4.945 and
5.033 in the two saved MTP observations, with the same157 drafted/75 accepted;
the saved AR rate remains10.431 tok/s. This is a useful direction, not a
qualified gain: it is one candidate observation and remains below plain AR.
Keep MTP opt-in. Do not add a repeat solely to improve confidence; first
continue the higher-impact non-MTP decode and long-prefill ports, then measure
the final composition once. Full rates, all run receipts, and the failed DSA
attempt are in the [history-screen bundle](../config/glm53-kyojin-mtp-prefix-history-core2k-155-20261010-results.json).
[Both MTP plans, raw runs, closures and derived rates](../config/glm53-kyojin-mtp-core2k-155-20261010-r2-results.json).

Reproduce the current candidate with the existing pinned dependencies:

```sh
cmake -C cmake/glm53/KyojinCandidate.cmake -S cmake/glm53 -B .deps/glm53-mmq-candidate -DCMAKE_BUILD_TYPE=Release
cmake --build .deps/glm53-mmq-candidate --target synapse-lie-bench -j4
```

This profile does not load a model or grant GPU admission. The saved executable
used for the final row is `.deps/glm53-composed-mtp-admission-20261010-r1/synapse-lie-bench`
at SHA256 `6d9ee278625c97a80c37828bf91a669b3c52360b16ec18774ec16f2452c7c7ba`.
The candidate now composes original-format Q2 down packed-code/wave-private
staging and suppression of unused padded activation stores with the existing
IQ2/Q2 expert path. Both remain opt-in in generic builds and have no integrated
performance attribution yet. These dense Q8 shapes now have a Kyojin-inspired,
default-OFF BK4 plan/kernel dispatch in the candidate profile; its compile and
geometry gates precede the grouped original-model measurement. A retained
historical trace puts KDA's off-diagonal body near0.3% of total kernel time,
so that body cannot close the broad gap.
Keep the context curve and original-model AR/MTP/task evaluation grouped at
the end of the import work; the 2K result does not substitute for them.

## Next connected source slice: Q2 down packed pipeline

The Q2 BN48 down path now has an opt-in packed-code, wave-private pipeline
with two activation banks. It reduces duplicate encoded-weight reads while
preserving the original affine, palette and WMMA arithmetic. It is an
extension of the already imported native-MoE scheduling idea, not another
tile-size sweep. The current composed binary and fixed benchmark are retained.

Two new 2K observations measure PP 253.76 and 367.20 versus 362.91 for the saved
composite; plain TG is 10.56 and 6.61 versus 10.43. A diagnostic trace identifies
a 2.278-second call in an unchanged MMQ projection, with the other 67 calls
at 6.520–8.027 ms. The source experiment remains available and default OFF:
these results establish neither a stable gain nor an attributable regression.
Both wide operator fixtures pass after performance, and output identity is a
nonbinding diagnostic. No numerical gate discarded the change. All raw
observations remain, without averaging or subtracting stalls.
[Implementation, full table and next source focus](GLM53-Q2-PACKED-PIPELINE.md).

The subsequent user-requested `.157` check reuses the two binaries at 2K.
Candidate PP350.103/TG12.101 compares with an identical-control repeat at
347.775/12.142: observed +0.67% PP and −0.34% TG. The first control's
PP175.504 and 254.956-second first token remain in the report; repeating
that control alone exposes the initial pair's misleading apparent doubling.
No candidate rerun, rebuild, changed physical tokens or numerical veto occurs.
This is a marginal, unqualified difference, so retain the opt-in path without
promoting it. The next source priority remains dense Q8 and native experts;
the full context curve and task integration remain grouped at the end.
[Every `.157` sample, timer and closure](../config/glm53-q2-packed-157-20261010-results.json).

## Q8 decode source slice: independent K-group loads

The user-requested Q8 work now has a private decode-only projection entry.
It adapts the pinned INT8 GEMV load scheduling to original Q8_0 weights and
the existing Q8_1 activation pack. Revision r1 uses four row waves per CTA;
r2 restores one row wave and loads two K groups before either dot. The
prefill route, including its final vocabulary head, keeps the prior kernel.

On `.157`, the same physical2K/C1/chunk2048/TG128/cache0 contract gives
r1 PP347.743/TG11.311 and r2 PP295.477/TG12.224, against the saved composite
PP347.775/TG12.142. The control is neither rebuilt nor rerun. R2's observed
TG+0.68% remains marginal and its slower prefill is unexplained and retained;
the shorter overall wall time is not a Q8 kernel speedup. Both candidates
remain available, default OFF. No numerical diagnostic vetoed a run.
[Implementation, exact observations and completed closure](GLM53-Q8-DECODE-PIPELINE.md).

The remaining Q8 source work needs a mechanism that reduces repeated weight
or activation delivery for the measured expensive shapes; fewer static
instructions alone have not produced a substantial model gain. Do not repeat
the already measured row-width or mapped/device placement experiments.
Keep phase-specific prefill changes separate from decode and group the full
context curve, original-model MTP and task integration at the end.

### Kyojin GEMV transfer boundary

The transferable multi-row weight reuse is already represented by
`Q8ShortRowsKernel<2|3>`: for two or three MTP rows it loads each original
Q8_0 weight block once and applies it to every row, while keeping the current
Q8_1 activation pack and F32 output. Dispatch is limited to I8 mode and
`m >= 128`; this is source coverage, not evidence of a speedup. Kyojin's
`exl3_gemv_int8_kernel.cuh` arithmetic is specific to its EXL3 `mul1` affine
codebook, trellis extraction and Hadamard transform, so copying that dot-product
formula into GGUF Q8 would be incorrect. The next plausible transfer is launch
and activation-traffic reduction around the original Q8 path: `prepare()` still
quantizes activations in a separate kernel before projection. A fused variant
must avoid recomputing the full-row scale/reduction for every output-row CTA;
otherwise it trades one launch for duplicated work. Keep it a decode-only
candidate and require matched end-to-end TG evidence before promotion.

## Fixed starting point

| Context | Current candidate PP | Current candidate plain TG | Saved parent PP | Saved parent plain TG |
| --- | ---: | ---: | ---: | ---: |
| 16K | 371.247 tok/s | 11.821 tok/s | 261.577 tok/s | 11.819 tok/s |
| 128K | 330.537 tok/s | 10.133 tok/s | 264.387 tok/s | 10.131 tok/s |

These are the completed `.157` single-sample comparisons: identical physical
IDs, original weights, C1, full 2048-token chunks, TG128 and cache off. The
current candidate is executable SHA256
`7920241125382e8119a75627a4d0c458d288a22c0241571ac4e981257520d1f3`.
It remains the `.157` 16K/128K target reference. The new `.155` KDA candidate below is
the same-host porting checkpoint for the next imports. Its earlier parent and
all timings remain available; no reference rebuild is required.
[Exact results](../config/glm53-matrix-iq2-157-20261010-r1-results.json).

## First conversion result: block-16 KDA

The first new source milestone is connected and measured on `.155`, using the
original Q2 GGUF and the same saved matrix+IQ2 binary and physical IDs at each
context. The candidate enables `LIE_GLM53_KYOJIN_KDA` and
`LIE_GLM53_KDA_BLOCK_INVERSE`; this dispatch runs only in prefill chunks of at
least 512 tokens. The decode route remains unchanged. Each row is one complete
C1 run with chunk 2048, TG128 and cache off.

| Context | Saved PP | KDA PP | PP change | Saved TG | KDA TG | TG change | KDA total time | Total change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 274.63 | 286.35 | +4.27% | 10.30 | 9.60 | −6.79% | 78.65 s | −2.07% |
| 128K | 240.60 | 265.32 | +10.28% | 8.23 | 8.02 | −2.56% | 517.92 s | −8.88% |

The 128K result supports retaining this prefill path for the next composite:
its PP gain is larger at context, and total time fell by 50.50 seconds in this
single sample. The two samples are not statistical qualification, and task
quality was not assessed. The first different greedy token was position 19 at
16K and 47 at 128K; this is retained as a diagnostic, not a performance veto.
The executable, build flags, full raw outputs, timing derivations, release and
independent strong-closure receipts are in the
[KDA result record](../config/glm53-kda-block16-155-20261010-r1-results.json).

## Staged KDA fusion: matched 2K/16K/128K screen

The fused preparation candidate was built from the same current source and
profile as its control. The only build-option change is
`LIE_GLM53_KDA_FUSED_PREP=ON` versus `OFF`; KDA block inversion stays enabled
in both. Each pair uses the same canonical physical token IDs, original Q2
weights, C1, 2048-token chunks, TG128 and cache off. The requested 2K screen
ran first, followed by the roadmap's 16K and 128K points.

| Context | Control PP | Fused PP | PP change | Control TG | Fused TG | TG change | Control total | Fused total | Total change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 257.37 | 259.05 | +0.66% | 10.114 | 10.151 | +0.37% | 30.99 s | 32.33 s | +4.32% |
| 16K | 302.77 | 300.51 | −0.74% | 10.136 | 10.335 | +1.97% | 74.93 s | 75.73 s | +1.08% |
| 128K | 257.16 | 263.66 | +2.53% | 8.015 | 8.230 | +2.68% | 537.80 s | 526.82 s | −2.04% |

TG accounting correction: the derived result JSON previously divided 127
by the time for 128 decode calls. It now follows the existing core benchmark's
`output_tokens / decode_ns` convention. Raw evidence, PP, percent changes and
the workload are unchanged; all six JSONL records were independently reread,
without rerunning the models. The previous values and result hash remain in
the [correction receipt](../evidence/glm53-kda-rate-accounting-correction-20261010-r1/correction.json).

These are one-shot screening samples, not statistical qualification. The
prefill-only source cannot explain the observed TG shifts. Total time is
slower at 2K and 16K and modestly faster at 128K, so the candidate remains
experimental; this comparison neither rejects nor qualifies it. Greedy
output prefixes matched for 49/128, 41/128 and 47/128 tokens respectively;
these are diagnostics only and do not gate the performance measurements.
The previous copied-binary attempt failed before child/model launch and is not
a performance sample. Full plans, raw runs, build provenance and closure
receipts are indexed in the [fused-prep result record](../config/glm53-kda-fused-prep-155-20261010-r1-results.json).

## Second conversion result: paired IQ2 BM256

The Kyojin two-output-tile schedule is connected to the original IQ2 gate/up
weights for the 64-assignment tile. Each block computes two adjacent 128-row
projection tiles and consumes both in the existing SwiGLU/store epilogue.
Quantized bytes and projection order stay unchanged. Q2 down still uses
BM128, so the MoE conversion is partial.

Against the saved KDA-only executable on `.155`, one same-input C1 sample at
each context gave:

| Context | KDA PP | KDA+BM256 PP | PP change | KDA TG | KDA+BM256 TG | TG change | Total-time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 286.35 | 302.95 | +5.80% | 9.6008 | 9.6422 | +0.43% | −4.04% |
| 128K | 265.32 | 264.84 | −0.18% | 8.0209 | 7.9437 | −0.96% | +0.25% |

The 16K point is encouraging for prefill. At 128K this tile is effectively
flat within one run, with no observed total-time gain. All 128 emitted token
IDs matched the KDA-only parent at both points; that is a diagnostic, not a
performance or quality gate. Task quality is unassessed, and these one-shot
measurements are not statistical qualification. Keep BM256 available while
testing the complementary Q2 down tile; do not claim a long-context gain
from these measurements. The executable SHA256 is
`639e97ab70c3184638bee93488d9af65fb177ab8cdb54708723a353b330cea2b`; plans,
raw outputs and closure receipts are indexed by the
[BM256 result record](../config/glm53-kda-pair-bm256-155-20261010-r1-results.json).

## Q2 down output-row tile experiment

The single-matrix Q2_K down projection now has an opt-in BM256 output-row
tile. It retains the scaled F16 input, F32 accumulation/output and existing
ordered batch combine. This is an LIE tile-size experiment inspired by the
Kyojin grouped-GEMM schedule; Kyojin itself uses BM128 for this stage, so BM256
is not presented as a literal upstream port.

Against the saved KDA+IQ2 gate/up BM256 binary, one same-input C1 sample at
each context gave:

| Context | Parent PP | Q2-down BM256 PP | PP change | Observed TG change | TTFT change | Total-time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 302.95 | 293.29 | −3.19% | +3.75% | +3.07% | +1.69% |
| 128K | 264.84 | 267.65 | +1.06% | −3.08% | −0.54% | −0.41% |

The output-row tile runs only in the prefill route, so it does not change the
decode kernel; the opposite TG shifts are single-run variation and cannot be
attributed to this source change. The 16K point regresses and the 128K gain is
marginal in one sample. Keep the option available for composition, but leave
it out of the default candidate until repeated or bundled evidence supports a
context policy. All 128 output IDs matched the saved parent at both points;
that remains a diagnostic only. Task quality is unassessed. The binary
SHA256 is `72dc7fcce43d58f5e633f5aae3d33ebe8b0b4bc3769a8bbe1ab0c3d4e1d6b516`;
raw outputs, exact plans, build and closures are indexed by the
[Q2-down BM256 result record](../config/glm53-q2down-bm256-155-20261010-r1-results.json).

## Third conversion result: DSA score tile 64x128

The index score kernel now covers 64 queries by 128 pooled keys per CTA.
Eight warps own disjoint 16-key stripes; each keeps its key fragment while
processing four 16-query subtiles. It retains LIE's high/low F16 query pack,
F32 score matrix, preview/final selectors and exact F32 refinement. This
ports Kyojin's tile reuse policy without replacing LIE's score or selection
contract.

At 128K, one same-input C1 sample against the KDA+IQ2 gate/up BM256 candidate
raised PP from 264.84 to 266.63 tok/s (+0.68%) and lowered TTFT by 0.68% and
total time by 0.70%. The observed TG change was +1.97%, but the decode path is
unchanged and this is one sample. All 128 output IDs matched the parent as a
diagnostic. Task quality is unassessed; this is not statistical qualification.
The executable SHA256 is
`27025e617d180663629483efc316bd7e2f03ae94a5ccf1476e072aed3422092d`; exact
build, failed-first-build record, plan, raw output and closure are indexed in
the [DSA result record](../config/glm53-dsa-m64n128-155-20261010-r1-results.json).

## Fourth conversion result: direct DSA top-k

The score tile now feeds LIE's existing F32 radix selector directly, skipping
the WMMA preview, pooled-key bound and exact F32 score recomputation. This
keeps score production and the final deterministic selector, while measuring
the performance of Kyojin's single score-to-selection pass. It deliberately
does not qualify selected-key or task quality.

At 128K, one same-input C1 sample against the same 64x128 scorer with preview
and refinement raised PP from 266.63 to 288.07 tok/s (+8.04%), reduced TTFT
7.34% and total time 7.14%. TG changed −0.70% in the observation; decode
dispatch is identical. The first different generated token is index 78 and
all 128 tokens were emitted. That divergence is retained as a diagnostic; it
does not block this performance result. Task quality remains unassessed, and
the measurement is not statistical qualification. The executable SHA256 is
`289f198f883f4367515e87dbe0b4ff3c2ca3c7f481b0813c324d5a3fb9b962ab`; the
[direct-top-k result record](../config/glm53-dsa-m64n128-direct-topk-155-20261010-r1-results.json)
indexes its plan, raw output and strong closure.

The first attempted runner invocation exited 1 before inference because the
isolated shell had no `/dev/kfd` or `/dev/dri` nodes. That failure is retained.
The `.155` runner now checks both accessible device nodes before it acquires
the workload lease; the successful runs used the host execution path. `.157`
was not used.

The published Kyojin series reports PP 634/637/613/589 tok/s at
8K/32K/64K/128K and speculative TG around 30–32 tok/s. These describe the
direction of work, not a matched benchmark or a promised porting gain.
The original LIE GGUF, Kyojin EXL3 pack, prompts and speculative mode differ.
There is no published 16K point in that series. Keep LIE AR and MTP curves
separate. [Source and measurement comparison](GLM53-LIE-KYOJIN-COMPARISON.md).

## Decode screen: split-key latent attention

The opt-in short-query port assigns selected keys to 16 partitions per head,
uses coalesced warp-per-key 512-D dot products, and combines per-partition
F32 softmax state in 2.1 MiB of session-owned scratch. Against the saved
direct-top-k parent, one same-input C1 128K sample changed TG by +0.31%, PP
by −0.86%, TTFT by +0.87%, and total time by +0.81%. This does not show a
practical gain in that sample. Keep it available as a separate decode policy;
do not make its output differences a rejection rule. Task quality is
unassessed and the run is not statistical qualification. [Result and
receipts](../config/glm53-dsa-decode-split-155-20261010-r1-results.json).

## Decode screen: Kyojin few-query head-wave scoring

The existing opt-in wave scorer maps the same F32 index score work across
eight head waves in a 256-thread block and replaces repeated block barriers
with lane shuffles. The matched 128K C1 sample against the saved direct-top-k
parent observed TG 9.008 versus 8.043 tok/s (+12.00%), PP +0.55%, TTFT −0.53%
and total time −0.76%. All128 output IDs matched in this run, as a diagnostic
only. This is the strongest decode result so far, but one sample cannot
separate kernel gain from run variation. The GLM CMake profile now selects the
wave path by default, with the scalar control available through
`LIE_GLM53_DECODE_INDEX_WAVE=OFF`. Use the wave path in the next composite;
defer statistical repetition, full-curve work and task evaluation until the
source imports are composed. A fresh no-override Release configure resolves
wave ON and reproduces the measured executable byte-for-byte.
[Result, exact plans, raw sample and closures](../config/glm53-dsa-decode-wave-155-20261010-r2-results.json).

## Decode composition: wave scorer, Q8 pipeline and split-key attention

The decode contributions now have an explicit opt-in composition in
`cmake/glm53/KyojinCandidate.cmake`. It leaves all prefill choices unchanged and selects
the eight-wave DSA index scorer (+12.00% TG in its one-shot 128K screen), the
decode-only Q8 K-group load pipeline (+0.68% TG in its one-shot 2K screen),
and split-key latent attention (+0.31% TG in its one-shot 128K screen). These
are independent decode dispatches, so the small options are composed without
changing the separate KDA prefill route. An ABBA same-input 2K screen now
measures the incremental Q8 contribution with wave and split-key ON in both
arms: aggregate TG 12.751→12.843 tokens/s (+0.72%). Both candidate TG samples
exceeded both controls. Prefill moved −1.19% although its dispatch was
identical; that movement is not a causal Q8 penalty. This is two samples per
arm, not a qualified full-composite advantage over an all-off baseline.
Percentages from different contexts and parent builds must not be added.
[ABBA result and raw evidence](../config/glm53-q8-composite-core2k-157-20261012-r1-results.json).

At 128K, the Q8-ON candidate initially measured 12.149 TG tokens/s against
an older Q8-OFF control at 11.684 (+3.98%). The stage-reuse-only candidate,
whose decode dispatch was unchanged, had already moved to 12.053 against that
same older control. A fresh Q8-OFF 128K control then measured 12.053, giving
the Q8 increment **+0.79%** on identical physical IDs and geometry. This
agrees with the 2K incremental screen within its one-shot limits. Prefill
dispatch is identical and its +0.49% movement is noncausal. Retain Q8 in the
decode composition; the full wave/split/Q8 profile still needs a matched
all-off comparison across the curve.
[Initial 128K result](../config/glm53-q8-composite-128k-157-20261012-r1-results.json),
[fresh-control bracket](../config/glm53-q8-composite-128k-157-20261012-r2-control-results.json).

The grouped KDA Q8 decode experiment stays OFF: its matched 16K sample measured
TG −1.16%, despite reducing activation-pack launches. Keep that source import
available for future profiling, but do not enable it in the active decode
composition. Output identity and numerical diagnostics do not gate performance
eligibility.

An additional original-format KDA Q/K/V grouped wrapper was tested with
stage-reuse prefill storage at 2K on `.157`. TG moved from 12.757 to 12.776
tokens/s (+0.15%) while PP moved from 454.77 to 354.88 tokens/s in one
control-first pair. This was not a useful decode signal, so the PP drop was
checked in reverse order. That pair measured
12.742 control versus 12.390 candidate TG tokens/s (−2.77%) and 431.05
versus 358.63 PP tokens/s (−16.80%). The PP regression repeats, and the tiny
TG gain does not. Both switches remain OFF in the active short-context profile;
stage reuse is now restricted to capacities of at least 128K. Its corrected
three-alias 128K measurement saved 384 MiB with no established PP gain.
The saved trace attributes only 0.69% of decode time to *all*
activation packing, so further pack-only changes have a low ceiling. Prioritize
the measured DSA index/attention and routed-expert work over another packing
micro-optimization. [First pair](../config/glm53-stage-qkv-core2k-157-20261012-r1-results.json)
and [reverse-order pair](../config/glm53-stage-qkv-core2k-157-20261012-r2-results.json).

The composed local binary passes the batch graph, batch layout and
session-lifetime CTests. The graph fixture now records fused BF16 mHC bindings
and verifies that split-key attention is selected on decode. It exposed a
fourfold oversized output extent in both fused mHC prefill guards: the kernels
write 4096 output elements per token, while the checks required 16384. The
guards now match the actual output plane. This fixes path admission; the effect
on model prefill rate remains unmeasured. A new matched 2K performance plan is
frozen against the rebuilt candidate and awaits exact plan-bound NON USE
declarations before `.157` staging. A local pre-stage audit caught stale r3
constants in the first runner draft; no stage occurred. The runner and plan
now agree on r1 (plan SHA256
`768d7759e7163872f050dbc084b21ccd489499ed5c54b7f05fb6056be9a1503f`). The
runner now refuses to SSH or create a remote stage unless all three distinct
expected peer threads declare NON USE for this exact plan hash. Its local test
rejects missing replies, a stale hash and duplicate owners. These requests were
requeued against the corrected plan; remote staging remains false.
The graph and session-lifetime tests also pass under ASan/UBSan with the
candidate profile ON and OFF (`detect_leaks=0`, because the test harness uses
ptrace). The OFF build first exposed an unused test helper under `-Werror`;
the helper is now guarded by the same chunk/profile condition as its only use.
The failure and both sanitizer reruns are retained in
[`the local sanitizer record`](../evidence/glm53-kyojin-decode-composite-20261011-r1/asan-validation.json).

## What is actually connected

| Execution block | Current measured candidate | Remaining conversion |
| --- | --- | --- |
| BF16 and F32 router matrices | Matrix paths enabled for prefill; decode uses its existing entries. A same-window both-ON versus both-OFF 128K GLM Q2 BAAB run measured 388.754 versus 317.331 PP t/s (+22.508%) with no decode increment. | Preserve these imports in one reproducible candidate profile; select dense tiles by the actual original-weight shapes. The combined full context curve remains open. |
| IQ2 gate/up and Q2 down | IQ2 paired gate/up BM256 and opt-in single-matrix Q2-down BM256 are connected. The latter is mixed by context (PP −3.19% at 16K, +1.06% at 128K in one sample). | Complete the routed bundle and choose the context/shape dispatch only after the other prefill imports; decode remains separate. |
| Kyojin chunk KDA | Block-16 inverse connected in prefill; +4.27% PP at 16K and +10.28% at 128K on one `.155` sample per point. Staged fusion has one-shot matched 2K/16K/128K results above. | Keep fusion selectable and default OFF pending repetition or a measured composite; its 16K and 128K total-time effects are mixed. Retain standalone kernels as the control and keep decode separate. |
| DSA attention | Dense first-block path, sparse two-pass QK/PV, original-format 64x128 score tile, direct top-k, wave scorer and split-key decode are connected. At 128K, direct top-k gives PP +8.04% and total −7.14% in one sample; wave decode scorer gives TG +12.00% and total −0.76% versus the saved direct-top-k parent. | Measure wave plus split-key together at canonical points; preserve score/refinement alternatives for later shape dispatch. |
| Q8 dense/vector projections | Original Qwen-derived I8 WMMA / native integer dot paths connected; the Kyojin-shaped original-Q8 decode load pipeline is enabled in the explicit candidate profile, only for decode | Measure its composed TG contribution (+0.68% in the saved one-shot screen) with wave and split-key; no missing basic ROCm arithmetic API. |
| mHC / residual operations | Owned graph and decode numerical ports; opt-in Kyojin one-pass/two-pass fused mHC, prefill attention-apply→FFN-mix fusion and decode split/collapse are connected | The apply/mix switch screens +1.48% PP at 2K, +1.78% at 16K, and a marginal +0.66% at 128K; TG is non-target and slightly lower in each pair. Keep dispatch prefill-only, do not sum screens, and verify it in the fully composed curve. |
| GLM MTP | Embedded layer45, GPU-side shifted-prompt priming, draft/verify/bonus and target-state history are connected to the existing ABI. An opt-in predictor-tail history now reuses draft state for one to three emitted tokens. | The saved target-history screen reached 6.124 MTP TG tok/s versus 10.431 AR at 2K. Predictor-tail history is source-connected and CPU-validated but has no original-model rate; full acceptance plus bonus still replays. Keep both MTP and this new option opt-in. Measure predictor reconciliation, multi-query verification and projection costs before choosing the next numerical port. |

### Kyojin optimization applicability boundary

Kyojin's `hc_mix_q8r.cuh` decode optimization is specifically for
GatedResidual: it consumes an `(R, 4, D)` stream tensor with an elementwise
four-stream gate and no `comb` matrix. GLM-5.3 uses mHC on each trunk layer,
including a 24-output mixer and a dense 4x4 `comb` transform. Its packed `upt`
weights cannot be read as original GLM weights. Retain its stream scheduling,
coefficient reuse and one-launch reduction as an adaptation candidate: replace
the GatedResidual arithmetic with GLM's 24-output mixer and 4x4 `comb`, and
read the original BF16/F32 tensors. Compare the adapted mHC path with the
existing fused mHC candidate on the same original model. This is a different
operator as well as a different representation, so it requires a new GLM
kernel; the Q8R rate is not a GLM rate. The applicable Kyojin GLM path
`kda_fused_h_o`, including the recurrent output, is already called by LIE's
`kda_chunk_launch`.

The starting KDA finding is verified from the **actual saved build and link
commands**: the pre-KDA combined candidate uses the BF16/router session compiled with
`-DLIE_GLM53_KYOJIN_KDA=0`. Its session object references
`lie_glm53_gpu_kda_prefill`, not `lie_glm53_gpu_kda_chunk`.
This is stronger evidence than the presence of a source file or a default
CMake option. [Build/link audit](../evidence/glm53-kyojin-port-roadmap-r1/dispatch-audit.json).

## Ordered implementation milestones

| Order | Deliverable | Concrete source work | Completion evidence |
| --- | --- | --- | --- |
| 1 | **Complete the KDA prefill source import** | Preserve the measured block-16 candidate as the control, then fuse diagonal, off-diagonal and triangular chunk preparation without changing the 2048-token outer chunk or decode dispatch. | Matched one-shot 2K/16K/128K points are now recorded. This completes the performance screen, not statistical qualification: total time is +4.32%/+1.08%/−2.04% versus the matched control. The candidate uses scalar float4 FMA instead of matrix instructions and changes diagonal beta association to match upstream. Keep it experimental; token/output differences remain diagnostic and cannot veto performance. |
| 2 | **Complete native MoE tile reuse for original IQ2/Q2** | Adapt `mpw2` scheduling to two output tiles per wave. Change weight addressing, gate/up ownership and the epilogue together; share activation fragments and keep coalesced stores. Carry useful output-row policies into the original Q2 down shape. | IQ2 gate/up BM256 and Q2-down BM256 are connected and measured in complete original-model runs. Down-tile PP is −3.19% at 16K and +1.06% at 128K in one sample each; the combined routed candidate still needs bundle-level attribution and later integrated evaluation. |
| 3 | **Complete DSA prefill at 128K** | Port the query/key tile reuse and bounded score/top-k slab from `dsa_triton.py` and `mla_attn.py`; integrate scoring, selection and sparse attention as one stage. Reuse the existing QK/PV bodies where already equivalent. | Direct top-k is connected and measured: PP +8.04%, total −7.14% in one 128K sample versus exact F32 refinement, with first output difference at token78. Adaptive backing keeps full scores through 128K, uses 1024-query tiles from 256K to <512K and 512-query tiles thereafter. The named candidate now includes this long-context memory route; it has no candidate model-fit or throughput result yet. |
| 4 | **Dedicated short-query decode and verify paths** | Adapt Kyojin's split-key DSA/partial combination, few-query head-wave indexer and short-row projection policy to original weights. Reuse native I8 Q8 readers and keep prefill/decode dispatch independent. | The named profile composes wave scoring, the Q8 decode pipeline and split-key attention. The `.157` r3 reference already had wave/Q8, so the current one-shot plan measures split-key incrementally; no new composite rate is claimed. The wave (+12.00%) and split-key (+0.31%) screens remain single-run observations. |
| 5 | **GLM MTP through the existing LIE ABI** | Source connects explicit same-GGUF predictor admission, up to three greedy proposals, target verification, per-row target-state history for accepted-prefix commit, correction/bonus selection, EOS suppression, cancellation-aware publication and added GPU memory reporting. Opt-in predictor-tail history skips reconciliation replay for up to three emitted tokens; accepted-all-plus-bonus still re-primes. | Host provider contract and fake-GPU session lifecycle fixtures pass under ASan/UBSan; the C17 executor and linked HIP static libraries compile locally. The fixtures check allocation/close, not original-model GPU state replay. C1 only; prefix transfer unsupported. After remaining imports, run a grouped integration/device bundle covering mismatch at each draft position, full acceptance plus bonus, partial accept, cancellation and context edges; compare AR/MTP rates, drafted/accepted counts, verification work and memory. Correctness/task-quality signals stay diagnostic rather than performance vetoes. |
| 6 | **Fuse mHC prefill preparation** | Port Kyojin's single-chunk one-pass and multi-chunk two-pass projection reduction, residual RMS, coefficient generation, stream collapse and consumer RMS into an opt-in original-BF16/F32 path. | The apply→mix route is now measured separately at 2K/16K/128K: +1.48%, +1.78%, and a drift-sized +0.66% PP. Retain its prefill-only dispatch in the candidate profile; decode split/collapse separately screened +0.224% TG at 16K. The remaining gate is the fully composed rate curve, not another quality veto. |
| 7 | **One integrated candidate and final evaluation** | Compose the beneficial prefill and decode selections; wire the same provider into existing bench/server paths. Finish integration and task evaluation after the source imports. | Full 2K/8K/16K/32K/64K/128K PP/TG table and graph, plus separately reported task outcomes and MTP results. |

The phase-specific routing policy and the audit of earlier mixed PP/TG
observations are recorded in [GLM phase optimization](GLM53-PHASE-OPTIMIZATION.md).
The former shared Qwen projection switch now has independent prefill and
decode controls; prior one-shot swings in an unchanged phase remain
unattributed until paired with the matching phase-only binary.

### Remaining Kyojin DSA decode import: multi-query verification

The current `LIE_GLM53_DSA_DECODE_SPLIT` path is single-query AR decode. GLM
MTP verification calls `prefill_batch` for up to three proposal rows, so it
uses batched DSA and cannot reach the AR split path. Kyojin's pinned DSA source
has a separate fast configuration for `R >= 2` verification rows and retains
its ordinary path for `R == 1`. LIE now has the matching opt-in
`LIE_GLM53_DSA_VERIFY_SPLIT`: for 2–3 captured MTP rows past the dense prefix,
it uses 32 two-head CTAs and 12 selected-key partitions per row, sharing each
KV fragment across both heads before combining partial `(m,l,acc)` states.
The C17 batch plan reserves scratch for the maximum three verification rows.
Plain AR, one-row verification, ordinary prefill and
the prefix before sparse indexing retain their existing kernels. The named
candidate enables the option; its full HIP binary and C17 workspace test build
locally. No GPU execution or rate result exists, and the earlier single-query
split result (+0.31% TG in one sample) says nothing about this multi-query path.
Keep its effect diagnostic during the eventual grouped MTP integration.

The pinned Kyojin `_dsa_dec_fast_cfg` makes the decode split's scope explicit:
its fast preset selects 12 key splits and a 32-head by 256-column tile only
for `R >= 2`; for `R == 1` it leaves the ordinary DT path selected. Its source
comment reports no tested R=1 variant beating DT by more than 5%, while the
R>=2 box microbenchmark reports 0.091 to 0.057 ms. The current `.157` AR plan
therefore screens only the small single-query case. The higher-upside Kyojin
decode port for this model is the already-composed `DSA_VERIFY_SPLIT` inside
multi-token MTP verification; it still needs an integrated MTP performance
sample. This source microbenchmark is a prioritization clue, not a GLM result.

The pinned Kyojin `EXL3_DSA_GLUE_FUSE` does not identify another useful standalone
kernel port for this executor. Kyojin fuses the post-top-k tensor glue that
expands each selected pool ID to four token IDs, masks invalid entries, and
appends the incomplete tail pool. LIE's existing `index_select` and batched
selector already write those four expanded IDs and the tail directly in the
same GPU kernel that commits top-k results (`dsa.hip.inc` and
`index_select_batch.hip.inc`). Porting the Triton glue literally would add no
launch removal to LIE; keep attention on the still-unmeasured multi-query
verification path instead. This is a source-path comparison, not a performance
claim.

Kyojin's MHA-form dense prefill is already connected too. For a prompt chunk
inside the initial 2K dense window, `batch_dsa` dispatches to
`lie_glm53_gpu_dsa_mha_batch`: it projects the compressed latent through the
original per-head Q8 K/V weights and calls the existing tiled MHA kernel. This
matches Kyojin's dense-window strategy while the later sparse region uses the
latent DSA path. The dispatch and kernel connection are present in the named
candidate; their contribution is not yet isolated in a matched original-model
measurement. Do not start a second dense-MHA port before measuring the existing
one.

### Adapt Kyojin's quantized kernels to original GLM weights

A different quantization is a porting requirement, not a reason to drop a
kernel's scheduling or data-reuse idea. Do not interpret EXL3 bit width as a
performance multiplier. The original GLM model uses Q8_0, Q2_K and IQ2_XXS
weights on different roles; select a reader by the actual tensor type and
preserve its block scale, packing, row stride and accumulator contract. Do not
introduce a new on-disk quantization or an EXL3/Hadamard conversion.

| Kyojin source idea | Original-weight adaptation | Existing LIE path and experiment |
| --- | --- | --- |
| `exl3_dec_gemv_r`: decode one weight tile once for 2–8 verification rows | Decode original Q8_0 tiles, reuse each tile across 2–3 GLM MTP rows, and preserve the existing activation-packing and F32 output contract. The analogous Q2_K/IQ2_XXS readers are separate variants for their reached roles. | `batch_matrix` routes dense rank-2 Q8_0 through LIE's Q8 dense shape policy (W8A8 I8 or F16 WMMA), while Q2_K/IQ2_XXS enter Qwen MMQ. Compare each adapted format against its actual unchanged dispatch under the same MTP request. Keep BF16 `bf16_group<4>` as its own control. |
| `EXL3_VERIFY_FUSE`: one launch around decode projection | Preserve the launch-reduction and tile-sharing structure, replace EXL3 trellis decoding with the original Q8_0/Q2_K/IQ2_XXS reader, and omit EXL3 Hadamards that GLM does not execute. | Attribute projection and launch cost separately from DSA verification and target replay. A fused candidate must run the original GLM math; its benefit is measured in MTP TG, not inferred from EXL3. |
| `exl3_gemv_int8_kernel.cuh`: packed activation dot and residual correction | LIE's Q8 decode pipeline already adapts independent K-group loads to Q8_0 weights and Q8_1 activations. Evaluate the remaining integer-dot/residual-correction dataflow with GGML Q8_0 block scales; for Q2_K/IQ2_XXS, derive the appropriate zero-point/codebook correction rather than reusing the EXL3 affine formula. | Compare each new variant against the Q8 decode pipeline, dense W8A8 or Qwen MMQ as selected for the reached role. Retain only a reachable, phase-selected original-format variant after isolated PP/TG measurement. |
| `exl3_moe_prefill.cu` `mpw2`: activation and decoded-weight reuse across output tiles | The IQ2 gate/up BM256 and Q2 down BM256 ports already use original GGUF readers. Continue adapting prefetch, scale reuse and output ownership independently. | Isolate `IQ2_SCALE_REUSE`, `IQ2_COMPACT_PREFETCH`, `Q2_DOWN_PACKED_PIPELINE` and tile alternatives before composing them. |
| `exl3_moe_prefill.cu` `mpw2x`: global-address weight prefetch, software-pipelined activations and specialized K loop | Preserve its scheduling hypothesis, but read original IQ2_XXS/Q2_K blocks and their own scale/codebook data. LIE already has a two-bank activation candidate and compact IQ2/Q2 prefetch; inspect the emitted loads and wait placement before adding another branch. | First isolate the existing `IQ2_COMPACT_PREFETCH` and `Q2_DOWN_PACKED_PIPELINE` on the original model. If stalls remain, add one original-format prefetch/K-loop variant at a time and compare PP against those exact routes. |

The layer-45 catalog already contains nine Q8_0, one Q2_K and two IQ2_XXS
tensors, so all three original-format readers belong in the short-row audit;
the count alone does not show which projection dominates MTP time. First
record the reached role, shape and GPU phase timing. Build the first shared-tile
reader for a reached Q8_0 2–3-row projection, then extend the same scheduling
experiment to reached Q2_K/IQ2_XXS roles with their own scale and packing
logic. Check row addressing with small original-format fixtures, then run
same-window original-model MTP comparisons on `.157`. The earlier original-Q8 KDA
grouping measured −1.16% TG at 16K and remains OFF for that role; it does not
veto the different short-row MTP or Q2/IQ2 adaptations. Numerical differences
are diagnostic; invalid outputs or failed requests cannot supply rate evidence.

### Kyojin ROCm GEMM tuner: retain the tuning policy, adapt the operand path

Kyojin's `hgemm.cu` ROCm tuner reports 20–35% wins for selected large F16
GEMMs by timing rocBLAS solutions per shape, verifying winners against the
default path and caching the choice. That code assumes F16 weights and F16
activations. LIE's large GLM dense route instead reads original Q8_0 blocks,
dequantizes them while staging WMMA tiles, and narrows only the activation.
Expanding the whole Q8 matrix to F16 just to call rocBLAS would add a large
weight conversion and storage pass; the quoted Kyojin gain cannot be carried
over as-is. Keep the shape-tuning idea in scope, but benchmark tile candidates
around the fused original-Q8 reader and retain shape-specific dispatch in LIE.
The existing dense policy already has several tile families; first instrument
and compare the shapes actually reached by GLM before adding more dispatch
branches. The separate decode-only mHC fusion above is compiled and awaits an
isolated model measurement.

The catalog and current C17 dispatch narrow that experiment further. Seven
rank-2 Q8_0 layer-45 matrices (attention Q/A/B/output and shared expert
gate/up/down) enter the Q8 dense path for 2–3 rows; its shape policy selects
I8 W8A8 or F16 WMMA by dimensions, and the new candidate reaches only I8.
The two rank-3
Q8_0 DSA K/V head banks use the per-head MMQ path. The two IQ2_XXS
gate/up expert banks and one Q2_K down bank use routed MMQ. A shared-tile
candidate must therefore be compared against W8A8, per-head MMQ or routed
MMQ according to its tensor role; a single generic Q8 comparison would
misattribute the result. These are source/catalog dispatch facts, not GPU
time attribution.

An opt-in first short-row slice, `LIE_GLM53_Q8_SHORT_ROWS`, reuses the
existing W8A8 activation tile, reads each original Q8_0 weight block once
for two or three rows, and uses gfx1151 signed integer dot instructions with
original block scales. It replaces only the dense I8 short-row launch; the
F16 shapes, rank-3 head banks and routed IQ2/Q2 retain their paths. Its
matched original-model MTP 16K comparison measured 6.414983 versus
6.214799 decode tok/s (+3.221092%) with equal 128-token output lengths
and 57 accepted drafts per request. The candidate drafted three more
tokens and differed at four late generated IDs, so task quality and isolated
kernel-time attribution remain open. The generic option stays OFF, while the
explicit Kyojin candidate profile now selects it. The Q2_K/IQ2_XXS
short-row reader adaptation remains open.
[Mechanism and complete result](GLM53-Q8-SHORT-ROWS.md).

The first source-only routed-preparation slice targeted two/three-row MTP
verification and skipped the separate 288-CTA compaction launch. Its 16K
candidate timed out without a completed `input` receipt or PP/TG timers, so it
has no performance conclusion. The follow-up broadens the same default-OFF scheduling option to
one-row autoregressive decode as well: at one to three rows there are at most
24 live assignments, while the same original-format IQ2/Q2 kernels, padded
maps and sentinel initialization remain in use. The larger prefill route is
unchanged. The new build ID suffix distinguishes this 1–3-row candidate from
the earlier 2–3-row one. GPU-masked HIP compile and three focused host tests
pass; the fixture now encodes the source-supported 4096-token planner limit.
An original-GLM AR 2K BAAB screen then completed candidate A at PP502.819/TG13.045
tok/s, but control A exceeded the whole-request 700 s watchdog without job
retirement or PP/TG timers. The bench writes its physical-input witness after
generation, so the stalled phase is unknown. The window stopped before the
other three requests and has no independent performance comparison. Keep the
candidate unqualified; neither promote nor reject it based on this run. The
older MTP timeout also remains separate evidence. A separate CPU audit passed
31 collected hashes and two post-release scans. [AR result](../config/glm53-routed-short-prep-ar-core2k-157-20261012-r1-results.json),
[local validation and failures](../evidence/glm53-routed-short-prep-1to3-local/validation.json),
and [prior MTP build receipt](../config/glm53-routed-small-prep-build-20261012.json).
The timeout path in the frozen bench adapter now emits elapsed time, token
count and first-token latency only when a request fails its deadline. This
preserves the successful benchmark event sequence and timing scope while making
the next timeout diagnostic phase-informative. Its GPU-masked build is recorded
in [the partial-progress build receipt](../config/glm53-timeout-partial-progress-build-20261012.json).

The next screening order is plain autoregressive GLM first for optimizations
that reach both AR and MTP. MTP uses the same original GGUF as its target:
`lie_backend_open_mtp` requires the target and predictor paths to have the
same device and inode, opens the file once, and admits its embedded layer-45
predictor. The 16K MTP output-head batch screen recorded actual drafts and
acceptances, but its rate is an MTP-only result. The Q8 short-row kernel
requires two or three input rows; AR presents one and does not dispatch it.
Its matched MTP build pair has now been measured, after the AR paired-head
screen. An AR run of this exact short-row switch would exercise identical
kernels in both arms and could not establish its benefit.
[Build pair](../config/glm53-q8-short-rows-mtp-build-20261012.json).

The next AR-reachable source slice adapted Kyojin's head-tiled DSA decode.
The opt-in original-format pair-head kernel shares each selected F16 latent
row across adjacent heads in the 16-way split path, retaining LIE's per-head
scratch and combine. The matched original-model AR 16K comparison now
measures 12.962178 versus 12.824930 decode tok/s (+1.070161%) with all
four 128-token outputs identical. Prefill moved +0.185025% outside the
changed decode path. Keep this distinct from the MTP head-batching result;
longer-context and combined-path evidence remains open.
[Design and measured result](GLM53-DSA-DECODE-PAIR-HEADS.md).

Milestones 1–3 are the prefill track. Milestone 1's matched performance screen
is now complete but remains unqualified statistically; the next device
measurement isolates AR versus MTP with KDA fusion disabled.
Milestones 4–5 cover short-query decode and MTP. The MTP state interface was
specified alongside the session import. Grouped builds and integration/task
tests stay at the end of source conversion. Each milestone ends in a recoverable
commit with a retained candidate. Small measured benefits remain composable;
no arbitrary minimum percentage is used to discard them.

### KDA and MoE details that the port must finish

KDA's existing source already contains the native fused recurrence and
off-diagonal preparation. LIE still supplies different diagonal and inverse
work. Finish the blocked preparation as one operator and preserve its
convolution history and recurrent frontier. The historical `PF_SPLIT=2`
build has private scratch; the upstream resource claim is not a local
measurement. Inspect the emitted body while implementing the complete path,
without treating a register count as a performance verdict.
Targets: `kda_chunk.hip.cpp`, `kda_chunk_layout.c`, `prefill.inc`.

Paired IQ2 BM256 is already implemented. Its row loader maps
`flat_row = tid / 2 + 128 * u` to corresponding gate/up output rows; the paired
epilogue consumes both accumulators through the coalesced LDS transpose. The
BM256 option reuses the activation fragment across both output projections.
The measured one-shot PP change is +5.80% at16K and -0.18% at128K versus the
saved BM128 path, so do not repeat the port. See the [complete BM256 table](#second-conversion-result-paired-iq2-bm256).

An initial BM256 × BN80 screen was mis-dispatched: `pair<BN>` used BM256 only
for BN64, so the earlier BN80 measurements were BM128 and are retained as such.
After correcting the dispatcher, matched one-shot samples show BM256/BN80 at
16K with PP−10.16%/TG−4.15%, and at128K with PP+9.09%/TG+15.20%. The output
differs at128K; first-token/total timings also move against phase rates at16K.
Keep BN80 experimental/default OFF. Both contexts use the same 2048-row chunk,
so explicit context or per-expert dispatch is needed to select the path. The
device-side per-expert prototype is now measured at16K and128K without host
count readback; its mixed PP/TG/total results do not support promotion. The
universal BN80 kernel retains wide LDS for narrow descriptors, which is the
first concrete cost to remove if this policy is revisited. Details and
receipts are in the [IQ2 tile comparison](GLM53-IQ2-WAVE-PIPELINE.md).

The proposed K16384/M4096 original-Q8 BK4 screen has already run. Its four
whole-request samples were inconclusive and the generic BM256 alternative
spilled registers; do not schedule another unchanged BK4/BM256 screen. The
current high-cost Q8 shapes need a new original-format reuse schedule, chosen
by their reached M/N/K shape and checked against a same-source control.

Q2 down is a single original-Q2_K matrix, unlike the paired IQ2 gate/up. Its
BM256 trial was mixed by context; the separate packed BN64 tile now has a
matched 16K PP gain of 0.530% with the BN48 path as control. Keep BN64
prefill-only in the named profile and check 128K before extending its scope.

### Router top-8 source transfer — 2026-10-13

The saved 428.6 PP trace assigns 1.054 s to `route_top8` across 336 calls. The
former scalar path scans 288 corrected expert scores eight times in one GPU
thread per token. Pinned Kyojin's GLM routing path computes the same class of corrected
top-k selection on GPU via `torch.topk` (`block_sparse_mlp_routing.py`, source
pin `9b43d671`); its Python/Torch implementation is not the LIE executor.
The opt-in `LIE_GLM53_ROUTE_TOP8_WAVE` adapts the parallel selection idea to
one gfx1151 wave per token while preserving original GGUF logits and bias,
sigmoid probabilities, lower-index ties, selected-weight normalization and the
scalar one-token decode path. The masked local HIP build links. Generated wave
code uses 48 VGPR, no spills, no LDS and no private segment. The matched
original-Q2 ABBA 16K `synapse-lie-bench` pair on `.157` measured
**441.780→454.048 PP tok/s (+2.777%)**, saving **1.002 s** per prefill; TG
was 13.575→13.553 tok/s on the unchanged scalar decode route. All 128 output
IDs matched across all four requests. The named profile selects the wave route
for batched prefill in that first screen. The historical 1.054 s cost was a
useful ceiling, not a current profile.
[Prefill result](../config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json).

The subsequent selected-binary profile found **0.616 s** in the still-scalar
one-token route. An independent `ROUTE_TOP8_WAVE_DECODE` ABBA comparison reused
the saved control binary and measured **13.572→14.465 AR TG tok/s (+6.577%)**,
saving 0.582 s per 128-token decode. Batched prefill was unchanged and its
−0.122% timing movement was a guard. The named profile now selects the wave
router separately in both phases; neither CMake option implies the other.
[Decode result](../config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json).

### Long-context and decode details

Kyojin's indexer uses a 64-query/128-key tile and bounded row/key slabs.
LIE's current WMMA scorer uses 16-by-16 tiles followed by F32 refinement.
Adapt the whole score/selection pipeline; do not add a full exact rescore
merely to force the parent's greedy sequence. Keep the refined path as a
reference or optional diagnostic. Different scores/order are recorded and
evaluated at the final task stage. Original GGUF weights, causal visibility
and the physical 2048-token chunk contract stay fixed. Targets:
`index_scores_wmma.hip.inc`, `index_select_batch.hip.inc`, `index_plan.c`,
`dsa_attention_batch.hip.inc` and `qwen_latent_prefill.hip.cpp`.

For AR decode, adapt the selected-key split and merge, not the wide prefill
kernel unchanged. Q8 already uses native integer dot operations; the new
Kyojin INT8 GEMV source also includes codebook- and shape-specific branches.
Its extraction and scale corrections cannot replace original Q8_0/IQ2/Q2
readers verbatim. Transfer load reuse, row grouping and useful projection
fusion. The earlier Q8 allocation-copy trial supplies no consistent gain;
duplicating all Q8 weights is not the next implementation step.
[Q8 traffic and existing ISA](GLM53-Q8-DECODE-TRAFFIC.md).

MTP needs an explicit hidden-state tap. Kyojin's GLM predictor has no mHC
block of its own and supports a pre/post-final-norm input choice. Bind the
original model's intended tap instead of inheriting a Python default. LIE's
current prefill returns only the last logits and mutates the entire suffix;
verification therefore needs per-position outputs and an accepted-prefix
frontier, including recurrent state and overwritten DSA tail slots. Reuse
the original layer-45 weights and existing C17 MTP contract. Performance
screening remains separate from final behavioral diagnostics.
[State and memory inventory](GLM53-MTP-DECODE-BOUND.md),
[new pinned source receipts](../evidence/glm53-kyojin-port-roadmap-r1/source-fetch.json).

## Evaluation policy: diagnostics do not veto performance

The owner's explicit policy for this roadmap is:

1. Preserve numerical mismatches, FP64 tolerance flags, logit distances and
   different greedy tokens as diagnostics. They **do not block a performance
   run, discard a candidate or restore the old path automatically**.
2. Record the numerical command's actual exit separately from the benchmark
   exit. Do not use `numeric_pass && benchmark` to schedule candidates.
   Suspected oracle errors are investigated without losing the implementation.
3. Complete source work by coherent operator bundles. Exercise only newly
   affected diagnostic cases; reuse existing qualified evidence. Run final
   integration/task checks after the imports, not after each small edit.
4. A process that crashes or cannot produce a timed completion has an
   incomplete benchmark. Repair that implementation or harness and retain
   the candidate; this is not a numerical-oracle rejection of the idea.
5. Keep performance, task quality and runtime status as separate results.
   Neither mismatching nor identical logits alone proves task quality.

The first benchmark for a new bundle uses the fixed 16K point and saved
compatible reference. A completed long-context bundle also gets the fixed
128K point. Rebuild only changed candidate objects; repeat controls only
when a concrete environment/comparability issue warrants it. Do not insert
an entire curve or a full numerical suite between source edits. An index-only
long-context change should reach the 128K point even if its 16K effect is
small. The full curve, integration and task evaluation belong to milestone 6.

Retain actual PP, TG, TTFT and total time. Do not change prompts, introduce
padding, swap to HTTP throughput or replace the reference with a newly
chosen median. MTP has its own labelled series. Existing lifetime/parser
tests still run when those components change; their results do not turn
an arithmetic disagreement into a task-quality verdict.

KDA block-16, paired IQ2 BM256, the 64x128 DSA scorer/direct top-k, split-key
decode and the wave scorer are now connected; the wave scorer is the measured
default for new builds. These remain one-shot performance observations, not
statistical qualification or task-quality results. The native MoE grouped
tile-list strategy is not an open source import: both pinned Kyojin and LIE
compact expert assignments on device, publish a valid tile count, launch a
capacity-bounded grid and retire excess CTAs. LIE's Q2-down BM256 remains
context-mixed and opt-in; the 512-query score slab timed out and stays off.

The KDA fusion and embedded GLM MTP source imports are now connected. The
MTP provider/session host bundle compiles and its focused ASan/UBSan tests pass.
The fused KDA candidate, linked HIP numerical libraries and C17 executor also
compile locally for `gfx1151`; no device kernel has run. GPU MTP
checkpoint/replay and both original-model performance pairs still need an
admitted device run. The published 30–32 tok/s remains speculative and is not a
matched LIE target. The
[machine-readable roadmap](../config/glm53-kyojin-port-roadmap.json) records
the source comparison, ordered imports and nonbinding diagnostic policy.

## Bounded DSA score backing attempt — 2026-10-10 UTC

The direct-top-k path was rebuilt with a 512-query score slab for the fixed
128K C1 input. This reduces the planned F32 score allocation from 268,697,600
to 67,174,400 bytes (75%), while scoring and selecting each 2048-query chunk
in four slabs. The original-model request did not finish within the bench's
900-second core deadline (`interrupted or core deadline exceeded`, exit 1),
so it supplies no PP/TG value. The full-score direct-top-k parent completed in
478.726 seconds; therefore the slab candidate's total latency is over 1.88x
the parent under the same submit-to-completion scope. This is a
performance/runtime screen of the memory policy, not
a numerical rejection; keep the 512-query option off and do not use this
candidate as the composite. Strong closure on `.155` passed, KFD was empty,
the original lease is free, and model stats did not change. `.157` was not
used. [Plan, raw timeout, collection and closure](../config/glm53-dsa-direct-topk-score512-155-20261010-r1-results.json).

A subsequent source audit of the exact candidate hash found that its direct
WMMA top-k branch invoked the destructive radix selector twice per query slab.
The first invocation marks selected score entries `-infinity`; the second
therefore replaced the selected top-k with the next-ranked pools and added a
second full selection pass. That defect is present in the timed executable, so
its timeout remains valid for that binary but does not qualify the intended
single-select slab design. The duplicate call is removed in the current source
and fixed candidate build; the option stays out of the composed profile until
the corrected candidate is screened.

The corrected candidate has now been rebuilt from the current worktree in a
separate CMake tree using the exact saved score512 option profile. The fresh
executable matches the retained corrected binary at SHA256
`9896d8d9e346817c202fbc44ed8dd852ea0a6ab2f5bafcfb2d5b0180053916d8`.
This confirms reproducible compilation only. `.155` currently refuses SSH,
so the corrected 128K workload remains unmeasured; keep score512 out of the
composed profile until that run is possible. [Fresh-build receipt](../evidence/glm53-dsa-score512-fix-r1/reproduction-r2.json).

Separately, a fresh full `KyojinCandidate.cmake` composition now builds with
both single-site mHC fusion and attention-apply→FFN-mix fusion enabled. The
candidate executable SHA256 is
`ba0ec24b2c0073713102b1c71360a54d016039bfc1c2ba54483eb1c298d827af`.
This checks that the imported paths coexist at compile/link time; it does not
qualify their runtime interaction. The local build receipt records every
effective option. [Composed build receipt](../evidence/glm53-kyojin-candidate-complete-r1/build.json).

The isolated KDA fused-preparation screen is now complete at 2K/16K/128K.
Its 128K observation improved PP by 2.53% and reduced total time by 2.04%,
with mixed results at shorter contexts; output-ID differences remained
diagnostic. The explicit candidate profile now includes this prefill-only
path, while generic builds remain unchanged. A fresh full composition with
KDA fused preparation and both mHC fusions compiles and links at SHA256
`9589cffe8b7a07c07caaa188bf9e1a6cb1db51784f79fce7950917371247eb51`.
Runtime composition remains unmeasured. [KDA-enabled build receipt](../evidence/glm53-kyojin-candidate-complete-r2/build.json).

## Connected source candidates awaiting device evaluation

### Prefill: fuse the KDA chunk preparation

The pinned `kda_intra_fused.py` computes diagonal 16x16 blocks,
inter-subchunk off-diagonal blocks, and triangular composition in one
program. LIE's opt-in `LIE_GLM53_KDA_FUSED_PREP` candidate derives from the
selected Kyojin inter-off tile: it stages query/key/gate vectors in 32-dimension
segments, reuses the transformed vectors across each 16x16 diagonal tile,
computes all six off-diagonal tiles, then overlays LDS for the block-16 solve.
It replaces separate `intra`, `kda_inter_off_kernel`, and `inverse_block16`
launches with one CTA per (head, 64-token chunk). The 2048-token outer chunk,
F32 lower workspace and decode path remain unchanged. Its LDS union is about
34 KiB. A static review caught and fixed two source issues before compilation:
the first draft used the same gate direction on both diagonal operands, and
read the 128-wide vector through a 36-float LDS row. The current candidate
stages reciprocal left/right gate factors one 32-dimension segment at a time.
The HIP candidate now compiles locally, but remains unmeasured. It uses scalar
float4 FMA rather than WMMA/MFMA and applies
diagonal beta after the dot as upstream does while the baseline applies it
inside each dimension product. Those arithmetic and performance differences
remain diagnostics. The expected two-launch reduction is per KDA operator
invocation: the current 16K prompt has 272 calls and could remove 544 launches;
128K has 2,176 calls and could remove 4,352. This count assumes the existing
34 KDA layers and 2048-token outer chunks. The likely larger opportunity is
reusing Q/K/gate rows instead of reading them again in separate intra and
off-diagonal kernels. The principal risk is the fused CTA's scalar dot work and
register pressure erasing that saving; LDS is 34,368 bytes versus 32,256 bytes
for the staged off-diagonal arrays. These are source-derived estimates, not
measured speedups. Compare `KYOJIN_KDA=ON, BLOCK_INVERSE=ON,
FUSED_PREP=OFF` against the same build with only `FUSED_PREP=ON` at fixed
16K/128K inputs after the GPU build is admitted; this isolates fusion from the
already-measured block-16 solve. Keep task/numerical flags diagnostic.

Keep the original antirez inputs and LIE's BF16 `Aqk`/`Akk` output boundaries.
Keep the 2048-token outer chunk, recurrent state layout, convolution frontier
and decode dispatch unchanged. The next measurements should isolate source
families: first plain-AR parent versus KDA fusion with MTP disabled, then the
same plain-AR path versus explicit MTP with KDA fusion disabled. Only compose
them after both separate runs finish. Existing numeric flags and changed
greedy IDs remain diagnostics, not gates for either performance run.

The saved `.155` stage profile is old and cannot predict the current fused
gain. It assigns about 6.5 seconds of a 63-second 16K prefill to all KDA
kernels, with roughly 2.9 seconds in diagonal/inverse work in that historical
build. These are source-priority clues only, not current stage shares or a
speedup forecast. See the [historical source comparison](GLM53-LIE-KYOJIN-COMPARISON.md)
and [KDA source audit](GLM53-KYOJIN-AUDIT.md). Collect one attribution for the
completed composite only if its result needs diagnosis.

### Decode: GLM MTP predictor and target verification

Kyojin's pinned `glm5_next_mtp.py` defines one embedded predictor layer with a
default draft size of three. It normalizes and concatenates the target hidden
state with the embedding of the previous token, applies `nextn.eh_proj`, runs a
plain DSA/MoE block without the trunk's mHC stage, then uses the shared output
norm/head. Its generator exports a target hidden state for every position,
shifts that state against prompt tokens, and verifies proposed tokens using
per-position target logits. The published speculative rate depends on this
whole loop, not just on the predictor GEMM.

LIE catalogs the predictor's original weights. `lie_glm53_model_admit` binds
regular DSA/MoE roles for `blk.45` and the four `nextn.*` roles. The session now
maps all 46 indexed blocks to their own views over the already registered GGUF
mapping, with global tensors in a separate sentinel slot; this adds no weight
copy. An explicit MTP session-open entry also allocates independent layer-45
DSA latent/pool/tail state; ordinary AR sessions do not pay that allocation.
The MTP session source now includes more than the target verifier. MTP-session
prefill streams shifted, post-norm target hidden rows directly into the
layer-45 DSA cache, carries the previous target row across prompt chunks, and
withholds the final prompt token/hidden pair for the first predictor step; the
full hidden sequence never crosses to host memory. The one-position predictor
normalizes the token embedding/hidden pair, applies `eh_proj`, executes the
plain DSA/MoE residual block and shared head, and returns its half-rounded
predictor hidden row plus logits. An explicit draft transaction snapshots the
predictor tail and position; commit restores that frontier and rebuilds the
accepted input rows, while abort discards speculative writes. The cache-only
rebuild reuses the batched DSA projections and does not rerun predictor MoE.

Target capture evaluates shared final norm/head rows for up to three suffix
tokens and returns their logits plus post-norm trunk hidden rows. The trunk
transaction checkpoints 34 KDA convolution/recurrent frontiers and 11 DSA tail
rings, then replays only the accepted target prefix. Append-only latent/pool
rows beyond the published position remain invisible and are overwritten during
replay. Ordinary AR sessions remain unchanged. The C17 orchestration is now
source-connected through explicit same-GGUF admission and target-verified
output publication. The public LIE-owned MTP ABI is in `include/lie/mtp.h`;
model information reports the admission bound and added GPU state. Host
compilation exposed and fixed a missing contract header, a duplicate
predictor-checkpoint member name and a forward declaration needed by the
cache-prime path. The provider contract fixture exercises full draft
acceptance, mismatch correction, EOS suppression, single-token decode, stop at
the frontier and pre-cancelled requests. The executor, session lifetime and
batch-graph CPU suites compile and pass under ASan/UBSan (3/3). These fixtures
use literal mock logits and fake GPU handles: they do not execute the MTP
session's GPU checkpoint/replay path, load original weights, or qualify memory
fit, numerical behavior, task quality or performance. Tensor formats are
already covered by the existing Q8, IQ2, Q2 and BF16 readers.

At 128K the added source allocations are 152,678,400 GPU bytes for the target
checkpoint, 1,907,712 for target row buffers, 142,610,432 for the independent
predictor DSA frontier, 4,096 for predictor-tail rollback, and 32,768 for
prompt carry plus the deferred final row. Host staging is 2,543,616 bytes. These are source sizes,
not memory-fit or copy-bandwidth measurements; admission reporting is still
needed before enabling provider MTP.

The source bundle is connected; final full-model integration remains grouped
after the remaining imports and measurements:

1. **Session source imported:** layer-45 views/state, one-position forward,
   device-side shifted prompt priming and predictor begin/commit/abort are now
   present and host-compiled. Target per-position capture and trunk
   checkpoint/replay are also present. The 2.12-GiB predictor weight slice
   remains a view into GGUF; it is never copied.
2. **Provider source connected:** explicit same-GGUF admission, bounded draft
   reservation, greedy target verification, accepted-prefix commit, correction
   or bonus capture, EOS suppression and cancellation-safe publication are
   wired through the LIE-owned C17 ABI. Plain AR remains the unchanged default.
3. **Next:** under a fresh admitted GPU window, run the isolated KDA parent vs
   fused-prep pair at 16K/128K, then the isolated plain-AR vs MTP pair with KDA
   fusion disabled. Keep plain AR and MTP performance series separate and
   collect draft/accept/emitted counters and added memory. Compose only measured
   contributors; run the full context curve and task evaluation at the end and
   report task outcomes separately. Neither host fixtures nor
   numerical-oracle differences veto a performance measurement.

The target verifier is the critical design risk: every accepted prefix must
leave both the 45-layer trunk and layer-45 predictor at the same token frontier.
This is an execution-state requirement, not a numerical-oracle pass condition.
Output mismatches, FP64 flags and greedy-token divergence remain recorded
diagnostics and cannot veto a performance run. The existing state arithmetic
shows a separate predictor DSA allocation of 136.0 MiB at 128K and 1.06 GiB at
1M; capacity-fit evidence belongs with the eventual runtime admission, not with
this source import.

### Why the MoE task queue is not the next Kyojin import

At the pinned Kyojin source, `mpw_metadata_kernel` writes an expert-sorted tile
list and `num_tiles_out`; `mpw2_gemm_kernel` launches against a bounded grid
and returns for `blockIdx.y >= *num_tiles`. LIE's `compact_bounds` and routed
GEMM use the same device-built list plus bounded capacity and sentinel return.
That means the key Kyojin scheduling mechanism is already present. A smaller
persistent grid could still be a LIE-specific optimization, but it is not a
source conversion and would need a fresh matched performance result before
promotion. Avoid reopening it during the MTP import without new trace evidence.


## Kyojin KDA decode input-projection grouping

Kyojin's decode path groups `g_a`, `f_a` and `beta` projections that share one
input activation. The original GLM weights here are Q8_0, so the port keeps LIE's
Q8_1 packer and Q8 matvec kernels: `LIE_GLM53_KYOJIN_KDA_DECODE_GROUP`
prepares the shared activation once, dispatches all three original-weight
projections in one validated GPU scope, and leaves PREFILL and the dependent
`f_b`/`g_b` projections unchanged. A dedicated 128-float `g_a` buffer keeps
those live ranges disjoint; the option adds512 GPU bytes only when enabled.
This adapts the shared-input scheduling, not Kyojin's FP16 fused kernel.

The matched `.155` 16K C1 pair completed with all128 output IDs. TG was
10.120 tok/s with the option off and10.003 with it on (−1.16%); a preceding
control sample was9.84 tok/s, so the candidate lies within observed control
variation. The candidate's apparent +3.37% PP and faster complete wall time are
not attributable to a decode-only change. This implementation removes two
Q8_1 activation-pack and ID-clear launches but still dispatches three matrix
kernels, and this pair establishes no TG gain. Keep generic builds and the current candidate composition OFF for this option;
the isolated path remains available for a later integrated performance screen. The first runtime attempt exposed an alias check when
`out_gate` was used for the temporary `g_a`; the dedicated buffer fixed that
path. The failure and both successful closures are retained in the
[full result record](../config/glm53-kyojin-kda-decode-group-core16k-155-20261010-r1-results.json).

## MTP host readback batching candidate

Kyojin's `EXL3_HOST_LEAN` batches small completion readbacks and pinned host
staging. LIE's scoped MTP draft step had three separate `lie_glm53_gpu_read`
calls after ending the inference scope: fault status, greedy token, and the
4096-float hidden vector. Each blocking read synchronized the same stream,
despite all three values being available from the just-completed draft graph.
The scoped path now enqueues these D2H transfers before one `scope_end` drain;
the non-scoped path and plain AR path are unchanged. The 4096-float hidden
destination is registered once per MTP session and stays live through GPU
close/unregister, avoiding pageable staging for the largest readback. Token and
fault status remain small stack outputs whose lifetimes cover the drain. No
value is consumed before scope completion. The two small D2H copies may still
stage internally; measure before adding more pinned state.

The candidate compiles with the complete HIP profile, and the MTP session
lifetime fixture passes under ASan/UBSan. This is source/build evidence only:
there is no original-model performance result yet. The earlier MTP request was
slower than autoregressive decode, so this change should be evaluated as a
matched AR/MTP pair only after the separately coordinated MTP window is
admitted. Do not infer a serving or TG gain from fewer host synchronization
calls alone.

## Kyojin GPU-side greedy decode candidate

Kyojin samples directly from device logits for greedy decode. LIE's initial
GLM provider supports greedy generation but used to copy all 154,880 F32 output
logits (about 605 KiB) to the CPU and scan them for each token. The explicit
`LIE_GLM53_GREEDY_DECODE` candidate now runs the existing deterministic GPU
argmax kernel after the output projection and returns only the token ID and a
non-finite flag. The provider caches that next token for decode; full logits
remain available through a lazy readback when `lie_sequence_logits` is asked.
The AR path with this option off and the MTP path are unchanged. The optional
result buffer adds 8 GPU bytes per session. Ties retain the lowest token ID,
matching the C17 scan.

The full Kyojin candidate HIP build passes, and the executor contract fixture
is run with the option ON to cover next-token caching and lazy logits exposure.
This removes a large transfer and CPU scan in source terms. The original-
weight one-shot pair below is now available, but its phase timings are
confounded; keep the option in the explicit candidate profile and do not treat
the observed whole-request TG difference as a decode-only gain.

A frozen one-shot 2K control plan is ready against the canonical physical IDs:
same composed Kyojin profile, with only `LIE_GLM53_GREEDY_DECODE=OFF`; the
candidate binary is the existing ON build. The first runner invocation stopped
at its initial device preflight because this execution environment has no
accessible `/dev/kfd`. It failed before lease acquisition or model launch, so
there is no performance observation and this does not count against the
candidate. Preserve the paired test for the reserved `.155` GPU environment;
do not replace it with CPU timing or change inputs. The failed preflight and
frozen control plan are retained in
[`glm53-greedy-decode-2k-155-20261010-r1-control`](../evidence/glm53-greedy-decode-2k-155-20261010-r1-control/failed-attempt.json)
and [`config/glm53-greedy-decode-2k-155-20261010-r1-control-plan.json`](../config/glm53-greedy-decode-2k-155-20261010-r1-control-plan.json).

The reserved-host one-shot pair has now completed with the same original Q2
model, 2048 physical IDs, context4096, chunk2048 and TG128. Output IDs match
exactly. Control GREEDY_DECODE=OFF measured PP152.96/TG5.304 tok/s, prefill
13.389s, decode24.132s, first-token80.191s, total106.400s. Candidate ON
measured PP271.30/TG10.562 tok/s, prefill7.549s, decode12.119s,
first-token23.848s, total38.521s. Both commands and strong-closure receipts
passed; neither result is rejected on output quality. However, this is not a
causal estimate of greedy decode: the purported decode-only flag coincides
with a 43.6% shorter prefill and a 70.3% shorter first-token latency. Control
and candidate are separate builds/run IDs, and the benchmark exposes no
per-kernel timestamps. Preserve the observed +99.1% TG as an unqualified
one-shot signal, not as the feature's gain; the prefill swing makes the pair
too confounded to establish attribution. The candidate saves about 605 KiB
per generated token in source-level transfer volume, but its extra GPU argmax
and synchronization costs still need phase-isolated timing. Full rates and
artifact hashes are in the [result record](../config/glm53-greedy-decode-2k-155-20261010-r3-results.json).

A fresh candidate/control pair has now been compiled against the current source
and the timeout-progress benchmark adapter. Both arms keep routed short prep
OFF and use the same composed Kyojin profile; their only differing GLM boolean
is `LIE_GLM53_GREEDY_DECODE`. This removes the mixed-feature ambiguity from the
older pair and gives the next timeout a partial generated-token record. Both
builds and `--build-info` pass with GPU devices masked; no model run was made.
The proposed 2K C1 BAAB geometry remains physical IDs, context4096/chunk2048,
TG128, cache-off, no MTP. It has not been frozen or admitted while Q2 r2 owns
the shared window. [Build pair and hashes](../config/glm53-greedy-decode-pair-build-20261012.json).

## Kyojin greedy argmax reduction candidate

The device-side greedy path still reduced 154,880 logits with three shared
arrays sized for all 256 threads and a block barrier at each reduction level.
An opt-in wave-local variant now reduces within eight 32-lane waves, stores
eight partial winners, and combines those partials in one wave. It preserves
the lowest-index tie rule and reports any non-finite input; the existing GPU
fixture covers both cases. The variant is OFF outside the explicit candidate
profile.

Candidate and control were compiled from the same current generated benchmark
source with `GREEDY_DECODE=ON`; only `ARGMAX_WAVE_REDUCE` differs. Both the
benchmark and GPU numeric fixture link successfully for `gfx1151`. The fixture
has not run on a device, and there is no performance result yet. The canonical
2K C1 decode comparison is ready after the shared GPU window is released. A
source review then removed two empty combine rounds: only lanes0–7 contain
the eight partial winners, so the useful tree starts at offsets4,2,1. The
updated Release pair and both numeric fixtures rebuild successfully, and the
CMake caches differ in only the argmax switch. These compile checks do not
prove device behavior or throughput. The first frozen remote invocation
aborted before admission because its predecessor proof path pointed at the
remote run directory instead of the local retained evidence; the failure is
preserved and the next plan must transfer and hash the proof after acquiring
the five leases.
[Current pair and source receipt](../config/glm53-greedy-argmax-wave-r2-build-20261012.json),
[initial frozen plan](../config/glm53-greedy-argmax-wave-core2k-157-20261012-r1-plan.json).

## Q8 BK4 same-host full-request screen

Four matched original-antirez Q2 C1 requests were collected on `.155`: two
controls with `LIE_GLM53_Q8_WIDE_I8_BK4=OFF` and two candidates with it `ON`.
The only configured change is the wide prefill tile for K16384/M4096. Each
request used the same 16,384 physical IDs as eight 2,048-token chunks, then
TG128, capacity32768 and cache off.

| Run | BK4 | PP | TG | Prefill | Decode | TTFT | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 control | OFF | 319.77 | 10.277 | 51.237 s | 12.455 s | 56.764 s | 71.920 s |
| r1 candidate | ON | 221.96 | 4.898 | 73.815 s | 26.132 s | 95.781 s | 124.117 s |
| r3 control repeat | OFF | 308.85 | 9.321 | 53.049 s | 13.732 s | 116.507 s | 132.459 s |
| r2 candidate repeat | ON | 275.58 | 10.389 | 59.452 s | 12.321 s | 69.715 s | 84.377 s |

The first candidate's decode collapse did not repeat; TG returned to the
control range, so that first TG result is run variation and cannot be assigned
to a prefill-only dispatch. Mean prefill was 52.14 s for controls and66.63 s
for candidates, but this is not yet causally explained: the historical trace
attributes only0.979 s to this exact shape, and no candidate-side kernel trace
isolates it. The four one-shot observations do not qualify BK4 or establish a
causal regression. Keep it default OFF and revisit only after tracing the
candidate's exact shape. All four commands exited0, their raw outputs and
hashes were collected, independent strong closures passed, and the `.155`
lease was released after each. The first failed control attempt did not start a
child and is retained but excluded. No `.157` use. See the
[full result record](../config/glm53-q8-wide-i8-bk4-155-20261010-r1-results.json).

## Kyojin 4096-row outer prefill chunk

Added default-OFF `LIE_GLM53_PREFILL_CHUNK4096`, enabled by the named Kyojin
candidate. It raises the session's outer batch capacity from 2048 to 4096 and
widens the C17 workspace, routed/MMQ, dense projection, index, latent-prefill,
KDA and matrix-launch bounds used by that graph. Dense MHA's 2048-token prefix
remains a distinct phase and is unchanged. The batch planner fixture exercises
4096 rows, including routed, score-tile, latent and KDA workspace geometry.
The generic/default profile still allocates a 2048-row batch.

The full Kyojin HIP benchmark target compiled and linked offline, and the C17
batch-layout CTest passed with 6,410 checks; the generic C-only planner also
passes with 6,165 checks, and the full HIP fallback build succeeds with the
new option OFF. CPU session-lifetime and batch-graph fixtures did not link:
their fixture targets omit HIP definitions referenced by the existing MTP
DSA verification path. A follow-up now adds `--chunk 2048|4096` to the
existing `synapse-lie-bench` path through a generated copy of the SHA-pinned
benchmark source; the frozen `.deps` source remains unchanged. The profile
default and build-info identify 4096 when enabled and 2048 when disabled. This
makes the matched request possible, but no model request has been run. There
is no GPU execution, model output, memory-fit proof or performance result.
Treat this as a compiled source import only. The exact build, binary hash,
failed commands and limitations are in
[`evidence/glm53-kyojin-prefill-chunk4096-r1/build.json`](../evidence/glm53-kyojin-prefill-chunk4096-r1/build.json).

## Canonical core-suite control for the Kyojin chunk

The first `--chunk 4096` wiring changed only the older direct runner, which
cannot consume the frozen physical-ID file required for this comparison. The
generated build-tree copy of pinned `core-bench.c` now has a profile-gated
chunk maximum and profile-specific default. The `.deps` sources remain
byte-identical: `core-bench.c` SHA256
`061c5eeae854536076cfc61797e38cba79195a38a5eacd44628c7223d115211c` and
`lie-bench.c` SHA256
`6cd6dc9bf03bd60936c87f7ea398fb9f9f864961c1478ade1d610ee750412b93`.

The candidate profile defaults to4096 and accepts2048/4096; the fallback
defaults to2048 and rejects4096 at parsing (exit2, before model access). Both
compile and link. Thus the canonical core runner can compare chunk sizes with
the same model, physical IDs, provider and other flags. No GPU sample or
memory-fit claim follows from parser/build checks.

The next local audit found and fixed a mismatch in that wiring: model-open and
model-info had planned the caller's requested chunk, but session creation still
allocated batch scratch at the build maximum. On the 131,200-token plan this
meant a 2048 request was reported as 3,018,904,324 bytes while allocating the
4096 shape of 6,037,795,844 bytes, an avoidable 3,018,891,520-byte (2.81 GiB)
reservation. The executor now passes its requested capacity to regular and MTP
session creation; both session allocation and model-info use the same
context-capped plan. A CPU fixture checks the actual fake-GPU allocation delta
against the independent planner delta. Candidate ON and fallback OFF planner
and executor tests pass; the session graph fixture and ASan/UBSan run also
pass. The sanitizer CTest disables LeakSanitizer because the fixture wrapper
uses ptrace, which LSan cannot run under. These are host-side allocation and
contract checks, not a GPU memory-fit or throughput result. The updated
canonical benchmark builds have SHA256 `b4e0ad8abf0e5c1c6a56e602d7a2357a4b001916c54368097af33a86c02bb848`
(4096-capable) and `e8bf221ea8693ccfabeddf3b56ad3ccc38eedd2698d316b1dcc1f07bfd60f848`
(fallback). Reuse these hashes when opening the matched 128K window; the older
hashes in the initial build-only evidence predate this fix.
[`Capacity-fix evidence`](../evidence/glm53-kyojin-chunk-capacity-r1/results.json).

The first `.155` arm has now run on the same Kyojin candidate binary intended
for both chunks. With 131,072 physical IDs, capacity 131,200, chunk 2048, C1,
TG128 and cache off it measured PP 188.97 and TG 9.03 tok/s. Prefill took
693.60 s, first token 915.42 s and total 931.87 s; there is a 221.82 s gap between the
prefill timer and TTFT. The runner exited0, independent rate review exited0,
and closure verified the lease release and collected hashes. This is much
slower than earlier 128K observations and is only the first arm, so it does
not establish a chunk effect. Output IDs are retained as diagnostics without
a quality gate. GPU edge reached97 C in manual samples. The runner now polls
both k10temp and all amdgpu hwmon inputs against the same 98 C guard, and its
new fixture covers both sensors. The paired 4096 arm uses the frozen 131,072 IDs, the same
executable, C1, TG128, warmups0, repetitions1 and cache RAM0. The matched
4096 arm was attempted on `.155` with those same settings and exact physical
IDs. The harness emitted its identity, then failed before the first job with
`core readiness failed` (exit1), so there are no PP/TG values to compare. The
wrapper verified zero KFD clients, collected the failure, retired the
child/group and released the lease; strong closure passed. A diagnostic build
showed the exact cause: `lie_core_create()` returned NULL because the frozen
core worker rejected `chunk > 2048`, before backend or GPU startup. CMake now
generates a worker overlay that raises this admission bound to4096 only for the
opt-in Kyojin candidate; the frozen source stays unchanged and the OFF profile
still rejects4096. Both profiles rebuild, ten runner tests pass, and a
no-model C1 probe reaches the expected missing-file error with KFD empty. The
first corrected 4096 model request then reached `core_ready` but stopped at
batch layer3 with `Flash index query workspace is too small`, before any job
metrics. The guard used the separate 64-token-sliced sparse workspace and
compared against four bytes per packed query, while the actual FP16 query plane
fits in the planned `GB_EXPERT` allocation. The guard now checks that actual
buffer against `query_count*sizeof(__half)`; the 131,200/4096 batch-layout CTest
asserts the planned allocation covers the packed query. Build and focused CTest
pass. No throughput result exists for this attempt. Next is one corrected 4096
request; if it completes, repeat2048 on that same executable before claiming a
matched chunk result. Details are in
[`the chunk-admission fix evidence`](../evidence/glm53-kyojin-chunk-admission-fix-r1/results.json).
[`First admitted 4096 attempt`](../evidence/glm53-kyojin-chunk-admission-fixed-128k-155-20261010-r1-4096/summary.json).

The reported ~370 tok/s reference is now traced to the short C1 sample
`glm53-composed-core2k-155-20261010-r1`: prompt2048, context4096, chunk2048,
TG128/cache-off, binary `759c2074`, PP368.614/TG10.139. A later composed
same-geometry point measured PP362.907/TG10.431 on binary `6d9ee278`. This is a
short-context reference and must not be compared directly with the 128K rows.
[Retained short-context results](../config/glm53-composed-core2k-155-20261010-results.json).
The two earlier failed 4096 attempts remain failures, not performance samples.
[First-arm receipt and rates](../evidence/glm53-kyojin-chunk-128k-155-20261010-r1-2048/summary.json).
[4096 failed-at-readiness receipt](../evidence/glm53-kyojin-chunk-128k-155-20261010-r1-4096/summary.json).
[`Core runner evidence`](../evidence/glm53-lie-bench-core-chunk-control-r1/build.json),
[frozen 128K IDs](../evidence/glm53-existing-bench-input-131072-r1/physical-ids.json).

The packed-query capacity guard is now corrected and the one-request 128K C1
retest is frozen at
[`the 4096 workspace-fix plan`](../config/glm53-kyojin-packed-query-workspace-128k-155-20261011-r1-4096-plan.json).
It uses the canonical physical IDs and fixed TG128/cache-off settings. A
completed result is required before freezing a same-binary 2048 comparison.

The first post-fix 4096 request was stopped by its shared 98 C guard at GPU
edge99 C (CPU peak94.75 C), before a job receipt. The runner collected and
released normally and independent closure verification passed. No performance
number was produced. The next plan keeps CPU at98 C and, following the
operator's stated thermal allowance, pins a separate 102 C GPU-edge ceiling;
no fan, power or clock controls are changed.
[Stopped-run evidence](../evidence/glm53-kyojin-packed-query-workspace-128k-155-20261011-r1-4096/summary.json).

The corrected 4096 retry completed: PP275.266 tok/s, TG9.674 tok/s on the
canonical 131072-token physical prompt at context131200, C1/TG128/cache-off.
The independent reviewer had hard-coded a 2048 chunk and falsely rejected the
record; it now accepts an explicit chunk and verifies the 32 prefill calls.
Strong closure passes. The earlier 2048 sample used another executable and
cannot establish a chunk-size gain. The same-binary 2048 control has since
completed. The ~370 tok/s reference is now identified as
prompt2048/context4096; it is not the 128K comparator.
[Completed 4096 record](../evidence/glm53-kyojin-packed-query-workspace-128k-155-20261011-r2-4096/summary.json).

The exact same-binary chunk2048 control completed at PP294.438/TG9.328 tok/s,
compared with chunk4096 at PP275.266/TG9.674. This pair supports keeping 2048
for prefill: its single sample was 6.96% faster. The 3.70% decode difference
favors4096, but decode should not depend on the prefill chunk; treat it as
single-run variance, not a decode optimization. No repeated curve was run. The
next code work should inspect batch-KDA launch/workspace behavior at this fixed
128K point and preserve the 2048 default until an algorithmic change shows a
matched PP gain. The ~370 rate is qualified only for its recovered 2K/4K short-context point;
it is not a 128K comparison.
[Matched 2048 receipt](../evidence/glm53-kyojin-packed-query-workspace-128k-155-20261011-r3-2048/summary.json).

The same-binary chunk pair and short-context reference are now reconciled.
At128K, live but untimestamped KFD spot reads suggested allocation of about
5.07GB at chunk2048 and8.09GB at chunk4096, with evicted-time counters about
12.6s and56.9s. Treat that as a hypothesis rather than archived measurement.
The planner's explicit per-token vectors alone scale from2.49GiB to4.98GiB;
score/scratch/model allocations add to that. Most promising source-level next
step: map buffer lifetimes across batch stages and test a safe reuse/arena plan
to reduce peak bytes and memory eviction. Keep2048 for prefill until such a
change beats the canonical pair.

### Decode candidate: argmax wave reduction

The default-off `LIE_GLM53_ARGMAX_WAVE_REDUCE` changes only the last reduction
of the GPU greedy-token path: the eight live lane winners are combined with
shuffle offsets 4, 2 and 1, omitting two shuffle rounds over empty lanes. The
original-GLM C1 ABBA screen at prompt2048/context4096 completed on the same
binary pair (`r8`). Control averaged PP501.125/TG13.0446 tok/s; candidate
averaged PP502.818/TG13.0484 tok/s. The TG delta is +0.029%, below a useful
practical threshold and not qualified as stable. The +0.338% PP delta is not
attributable to this decode-only switch and is treated as run drift. Keep the
flag decode-only and experimental; do not count this as a performance gain.
The exact geometry and receipts are in the
[`r8 result record`](../config/glm53-greedy-argmax-wave-core2k-157-20261012-r8-results.json).

The earlier `r7` failure was a staged-path mismatch and yielded no performance
sample. The plan validator now catches that mismatch before remote stage or
lease acquisition. The repaired r8 run passed both masked preflights, all four
requests, independent review, artifact hashing and strong closure. A future
repeat would need a fresh coordinated window and is lower priority than the
larger connected prefill candidates.

### mHC apply fusion: original-model screening result

The retained-register kernel was measured on `.157` with the exact 2K C1
ABBA pair. Control/candidate aggregate PP was 483.145/490.281 tok/s
(+1.477%, +7.136 tok/s); TG was 13.0527/13.0437 tok/s (-0.069%). The option
only selects the attention-apply→FFN-mix fused route for eligible prefill
chunks; decode uses the same dispatch in both arms. This is a positive small
screening result, with two samples per arm and visible within-arm drift, so
confirm it at larger contexts before treating the percentage as stable.
[Exact samples and closure](../config/glm53-hc-apply-prefill-core2k-157-20261012-r3-results.json).

The explicit `KyojinCandidate.cmake` profile now enables both the prerequisite
single-site HC fusion and this measured inter-site fusion. Generic CMake
builds default both options off. The inter-site option defaults to the value
of `HC_FUSED_PREFILL`, avoiding an invalid combination and letting an explicit
profile inherit the setting. Generic and candidate CMake configurations both
passed; focused batch-layout and batch-graph CTests pass. The run's independent
review checked the canonical IDs and PP/TG timing only; no numerical gate was
used. That 2K window was followed by fresh 16K and128K screens with the same
prefill-only option and current profile; both later windows are documented
below. Each used a fresh runtime registry check and five-FD admission.

The previous `r1` plan is stale and its early attempt never staged; `r2` also
stopped locally before SSH because its exclusive evidence file already
existed. The current r3 plan used the hash-verified Q2 register-block r3 FINE,
acquired all five original FDs before stage, and released them only after
collection/review/strong closure. [Current binary hashes](../config/glm53-hc-apply-prefill-current-r3-build.json),
[device resource metadata](../config/glm53-hc-apply-prefill-current-r3-device-metadata.json),
[all raw receipts](../evidence/glm53-hc-apply-prefill-core2k-157-20261012-r3/).

### Local kernel follow-up: retain collapsed values in registers

The latest candidate stages each thread's 16 attention-apply→FFN-mix values
across the RMS reduction, then writes the normalized output once. This
preserves the single apply/mix pass and residual read while removing the
global scratch write/reload of the preceding r2 variant. Static AMDGPU
metadata reports 146 VGPRs, no VGPR/SGPR spills, and no private segment for
the kernel; VGPR use could still limit occupancy. Release control/candidate
HIP builds and the focused CPU batch tests pass; neither the GPU fixture nor
model was run, so performance is unmeasured. The prior frozen ABBA plan is
stale; a fresh plan must pin these binaries and the latest Q2 predecessor
before measurement.
[Current r3 build hashes](../config/glm53-hc-apply-prefill-current-r3-build.json).
[Kernel metadata](../config/glm53-hc-apply-prefill-current-r3-device-metadata.json).

### Current-profile 16K confirmation

Rebuilt the control and candidate against the current profile, including the
decode-only mHC split/collapse path in both. The only ABBA switch was
`HC_APPLY_FUSED_PREFILL`. At 16K physical prompt, context16512, chunk2048,
C1/TG128 and cache-off, PP was 428.862 versus 421.371 tok/s (+1.778%). TG
was 12.9759 versus 12.9983 tok/s (−0.172%), treated as a non-target
observation. The 2K screen had shown +1.477% PP and −0.069% TG; these are
separate one-window screens and are not added. Keep the dispatch prefill-only.
Local and remote review outputs matched; 46/46 collected artifact hashes and
post-release checks passed. See the
[complete result and evidence links](../config/glm53-hc-apply-prefill-core16k-157-20261012-r4-results.json).

### Current-profile 128K screen

Using the same fresh r4 binaries, the 128K physical prompt ABBA at context
131200, chunk2048, C1/TG128 and cache-off measured PP 389.631 versus387.092
tok/s (+0.656%). TG was12.3303 versus12.3636 tok/s (−0.270%), again outside
the target phase. This PP signal is marginal rather than stable: candidate-a
was faster, but candidate-b landed just below both controls, so within-arm
drift is comparable to the apparent gain. Keep the 2K/16K positive results,
but do not claim a dependable 128K increment from this one ABBA screen. An
integrated curve/repeat should determine whether the fused path is selected at
this high context. Both local and remote review passed, and all post-release
checks passed.
[Exact samples and closure](../config/glm53-hc-apply-prefill-core128k-157-20261012-r1-results.json).
