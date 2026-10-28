<!-- SPDX-License-Identifier: MIT -->
# IQ2 producer-side rounded operands — R534 preparation

Status: implemented and compiled as a private qualifier only. CPU ownership,
sanitizer, rejecting compilation controls and exact selected-control reproduction
pass. No GPU numerical run, timing result, model selection or new PP/TG claim.
Selected R509 and the MTP pause remain unchanged.

## Measured family and distinct mechanism

The retained R508 first-2K diagnostic prices selected IQ2 wide gate/up at
130.644439 ms and native BN64 tails at 81.638361 ms, across 48 calls each.
R520 binds their exact current functions. These are historical kernel durations,
not new throughput or physical-bandwidth measurements. The native first-2K
indexer has no score/mark calls; this experiment addresses paid routed work.

The selected BN128 body already reuses decoded weights over its token tiles.
It still reconstructs the same rounded F16 operands in both replicated WMMA
half-waves. The candidate performs that same rounded-scale/packed-half-FMA
conversion once in the existing producer, then publishes the rounded bits in
temporary LDS. Original IQ2 codes, signs, scales, tables, F16 rounding points,
F32 accumulator/K16 order, activation layout/prefetch, SwiGLU, output ownership,
all barriers and twelve-argument ABI remain. There is no persistent expanded
weight copy or additional precision conversion. Native BN64 tails stay separate.

This is a current 128-feature/eight-wave instance. The historical generic
64-feature halfstage patch used the older signed-magic conversion and changed
activation stride/swizzle as well. Its results are not reassigned to this body.
R178 half-wave shuffles and R523 wave-owned output are separate qualified
negatives; neither unchanged instance is retried.

## Explicit costs and actual compiler evidence

| Quantity | Selected control | Private candidate |
|---|---:|---:|
| Output features / threads | 128 / 256 | 128 / 256 |
| VGPR / SGPR | 232 / 36 | 232 / 36 |
| LDS bytes | 34944 | 49280 |
| Scratch / VGPR spills / SGPR spills | 0 / 0 / 0 | 0 / 0 / 0 |
| Full-function static packets | 2367 | 2274 |
| Static `v_perm_b32` | 96 | 48 |
| Static `v_pk_fma_f16` | 64 | 32 |
| Static WMMA / CTA-barrier sites | 64 / 18 | 64 / 18 |
| Reconstructed half values per source CTA/K64 stage | 32768 | 16384 |
| Weight/scale LDS requested bytes per source CTA/K64 stage | 55296 | 98304 |

The candidate trades fewer reconstruction instructions for more LDS requests
and a larger LDS allocation. This is not an occupancy or physical-traffic
measurement and cannot predict a speedup. Actual instructions cover each ELF
function's complete byte extent, including all return paths. Control function
bytes and full metadata reproduce the reached R509/R520 function exactly;
both encoded lookup tables, argument metadata and target/wave size agree.
Normal and earlier private-output preprocessed bodies remain exact.

## CPU and provenance boundary

Two CTests pass, including ASan/UBSan/LSan outside the managed sandbox. The
independent coordinate reader checks 16384 unique producer stores, 32768
replicated consumer reads and 1024 activation slots; four deliberately broken
mappings fail. Four invalid compilation modes reject a missing private owner,
unsupported BN64, an unowned include flag or combined experimental axes.
These are CPU mapping/refusal checks, not GPU floating-point or ordering proof.
Local compilation is GPU-masked, nice 10, at most two build jobs, with a 98 C
thermal guard. Maximum observed sensor reading: 79 C.

The arithmetic is derived from independently pinned MIT Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e` and retained LIE adaptations.
Existing notices remain. No DS4 or sibling-workspace source is imported.

## Required next gate

Reuse the complete real mixed 48-operator numerical/FP64 reader and the actual
192-node/2304-argument/191-edge graph contract, with the current 128-feature
control in both wide arms and the original BN64 tail. Require full loaded
images, changed-input graphs, untouched guards, actual rejection controls,
both gathered-input modes and balanced complete-operator timing. Charge the
expanded LDS work, not just the reduced instruction count. Only a useful
qualified candidate proceeds to shared model admission and canonical
PP2048/TG128 testing. No unchanged full-model curve is required by preparation.

[Machine-readable source, object and verification record](../../../../../development/validation/qwen-iq2-feature-half-stage-preparation-2026-10-28.json).
