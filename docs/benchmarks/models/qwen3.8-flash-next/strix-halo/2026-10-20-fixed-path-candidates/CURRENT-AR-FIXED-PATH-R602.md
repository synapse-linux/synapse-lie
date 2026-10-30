<!-- SPDX-License-Identifier: MIT -->
# Current ordinary-AR cost and selected-code intake — R602

CPU analysis of the two saved R600 8K/TG1 traces closes. No new GPU request, model payload read, numerical build, throughput measurement or default change occurs. R584 remains selected and MTP optimization paused. The independent R601 full256K comparison continues unchanged.

## Measured diagnostic scope

Each trace contains one observed decode step: one n1 Embed, 48 router calls for 48 catalogue layers and 36 GDN calls for 36 recurrent layers. Both have 1473 dispatches/36 names. Control kernel sum is 34.256882 ms within a 43.001724 ms span; 8.744842 ms is inter-kernel gap. The second trace has 34.078602 ms kernel sum and 9.120728 ms gap. Interval union, overlap, counts and signed closure exactly reproduce the frozen review. These cold diagnostic steps are not sustained TG128 throughput.

| Family | Control ms | Second trace ms | Control kernel share |
|---|---:|---:|---:|
| Q8 and small dense projection | 18.922555 | 18.915313 | 55.237% |
| HC projection and mixing | 7.042425 | 7.018419 | 20.558% |
| routed experts and preparation | 4.801991 | 4.673991 | 14.018% |
| GDN and PLE recurrent state | 1.207246 | 1.207649 | 3.524% |
| attention and indexer | 1.184644 | 1.184327 | 3.458% |
| Q8 activation quantization | 0.445515 | 0.439872 | 1.301% |
| expert router | 0.285834 | 0.283078 | 0.834% |
| expert counts and combine | 0.158918 | 0.139157 | 0.464% |
| activation and casts | 0.124236 | 0.134078 | 0.363% |
| normalization | 0.068478 | 0.072438 | 0.200% |
| runtime buffer operations | 0.007640 | 0.002920 | 0.022% |
| embedding | 0.007400 | 0.007360 | 0.022% |

## Tensor, operator and machine-code identity

Fourteen disjoint priced operators cover 87.192/87.249% of kernel time. All 327 original Q8 descriptors in these fixed groups are priced by stored shapes, actual calls and launch geometry. Their combined logical inventory, including prepared F16 and active routed weights, is 5,953,126,400 bytes per step. This excludes other operations and KV work; repeated requests, cache misses and physical DRAM traffic are not measured. No hardware ceiling, bandwidth-bound verdict or occupancy claim follows.

| Priced operator | Source / runtime weights | Calls | Control ms | Second trace ms |
|---|---|---:|---:|---:|
| SSM Q8 input stack | Q8_0 / Q8_0 | 36 | 6.915106 | 6.922262 |
| Attention Q8 input stack | Q8_0 / Q8_0 | 12 | 1.876552 | 1.879592 |
| Q8 output projections | Q8_0 / Q8_0 | 97 | 4.179376 | 4.180376 |
| Shared expert Q8 gate/up | Q8_0 / Q8_0 | 48 | 0.894211 | 0.886853 |
| Q8 vocabulary | Q8_0 / Q8_0 | 1 | 2.858767 | 2.863767 |
| HC F16 down | F16 / F16 | 97 | 2.952369 | 2.954640 |
| HC F16 up/mix | F16 / F16 | 97 | 3.192480 | 3.189195 |
| PLE Q8 key | Q8_0 / Q8_0 | 1 | 0.150956 | 0.129876 |
| Indexer Q8 query | Q8_0 / Q8_0 | 12 | 0.098039 | 0.098320 |
| Indexer Q8 key | Q8_0 / Q8_0 | 12 | 0.056359 | 0.055960 |
| Router/shared-gate existing prepared stack | F32 / existing F16 mirror | 48 | 1.360201 | 1.369721 |
| SSM alpha/beta existing prepared stack | F32 / existing F16 mirror | 36 | 0.532988 | 0.528586 |
| IQ2_XXSrouted selected experts | IQ2_XXS / IQ2_XXS | 48 | 2.570447 | 2.544891 |
| Q2_Krouted selected experts | Q2_K / Q2_K | 48 | 2.231544 | 2.129100 |

All 36 static code objects match the actual captured executable byte-for-byte. Thirty-five LIE symbols each match a unique embedded function/complete ABI metadata. The remaining symbol is the external ROCm `__amd_rocclr_copyBuffer`: its 0.007640/0.002920 ms remains in the runtime family, with no owned-image identity claim. This corrects the initial failed reader instead of dropping its work. Static binding is not a runtime loaded-module census.

Full ELF byte extents for the eight highest-time symbols are audited, including every return block and excluding alignment padding. Selected Q8 K-cooperation remains 175 static packets, 36 VGPR, 11 SGPR, 2560 bytes LDS, zero scratch and one barrier. Q2 down is 473 packets, 78 VGPR, 22 SGPR, zero LDS/scratch and no CTA barrier. These are static facts, not measured occupancy or dynamic instruction cost.

## Decisions before another kernel

1. Prioritize the reached Q8 fixed path: its K-cooperative input alone costs 8.791658 ms/25.664% of control kernel time. Dense/small projection plus HC families account for about 75.8%.
2. Preserve the six separately qualified Q8 decisions (R366/R377/R386/R438/R440/R485). Most regress both reached shapes; the small shape-specific R366 signal remains recorded. No unchanged retry is admitted. These historical receipts were inspected and hashed, not replayed or remeasured in R602.
3. Examine one distinct original-byte address-delivery hypothesis for the actual Q8 K2560 consumer. Native ISA already performs 64-bit code loads; changing names or adding the already-selected IQ2 arithmetic signs cannot be counted as a new optimization. Any candidate needs the exact original per-wave products, FMA order, scale bits and caller, followed by full operator numerics and matched performance. No candidate is admitted by this intake.
4. Keep the Q2 expert-cohort idea secondary: at C1 AR ten slots currently occupy two groups of eight waves, with six inactive waves. Two groups of five preserve the ten active owners in source arithmetic. This removes no useful weight bytes and proves no speedup. Batched/MTP paths must remain untouched; this is not yet an implementation.

Original F32 router/shared-gate and alpha/beta weights already feed a prepared F16 stack. R187/R188 record changed values, including rounded-to-zero values. Parent parity does not prove original-F32 equivalence; this precision debt stays explicit and no new narrowing is introduced.

## Validation and remaining gates

Corrected attribution and static audits exit 0 under GPU-masked local CPU execution. Initial missing-runtime-symbol and source-path failures remain with exact source/log/exit records. Peak local CPU is 86.375 C under the 98 C bound. No original-model, graph replay, task-quality, new timing, model selection or family completion is claimed.

[Receipt](../../../../../development/validation/qwen-current-ar-fixed-path-intake-2026-10-30.json).
