<!-- SPDX-License-Identifier: MIT -->
# GLM exact-index refinement cap search on .155

The exact-index refinement grid was reduced from 256 to 128 CTAs per query
with DPP enabled in both arms. This changes row ownership and serial work per
CTA, but not the predicate, arithmetic or output address. The source
ownership audit covers every row once. The selectable caps are now 128, 256,
512 and 1024; the default remains 1024.

The `.155` GPU component compared cap128 with cap256, then cap64 with cap128,
at 128K/256K-shaped score strides. Each pair alternated order, recorded three
raw HIP device-event timings per arm and compared every F32 output byte.
All twelve comparisons were byte-identical.

| Shape/pattern | cap256 → cap128 latency | Change | cap128 → cap64 latency | Change |
| --- | ---: | ---: | ---: | ---: |
| 128K mixed | 0.332743 → 0.311944 ms | −6.25% | 0.310742 → 0.323887 ms | +4.23% |
| 128K all-pass | 0.202139 → 0.189916 ms | −6.05% | 0.194003 → 0.308378 ms | +58.96% |
| 128K floor | 0.181581 → 0.170279 ms | −6.22% | 0.181621 → 0.136136 ms | −25.04% |
| 256K mixed | 0.767518 → 0.664846 ms | −13.38% | 0.622767 → 1.025202 ms | +64.62% |
| 256K all-pass | 0.434334 → 0.415899 ms | −4.24% | 0.417343 → 0.642065 ms | +53.85% |
| 256K floor | 0.366327 → 0.346730 ms | −5.35% | 0.341400 → 0.274916 ms | −19.47% |

![Component latency change for 128K and 256K shapes](figures/glm53-index-refine-cap-search-155.png)

Cap64 improves only the sparse-floor case and regresses sharply in the
mixed and all-pass cases, so it remains fixture-only. The cap128 original-
model 16K quality run compared all 129 full-F32 frontiers and 128 output
IDs to the saved cap256 binary: every byte matched. This does not prove F32
identity at long context.

These are component timings, not model prefill rates. The canonical original-
model 256K C1/TG128 screen completed with the same 262,144 physical IDs,
2,048-token chunks, 128 greedy output IDs, capacity 262,272 and cache off.

| Original-model 256K | Prefill, tokens/s | Decode, tokens/s |
| --- | ---: | ---: |
| Saved DPP/cap256, first | 178.717765 | 6.458699 |
| Saved cap256 control recheck | 173.837404 | 6.842334 |
| Saved DPP/cap256, second | 178.813295 | 6.326482 |
| **New DPP/cap128** | **169.558548** | **6.660413** |

The new cap128 prefill is 5.125% and 5.176% below the two saved cap256
samples, respectively, despite the component win. Its input hash and all
128 output IDs match those samples. The benchmark, independent core review
and strong closure exited 0; the original `.155` lease is free, KFD empty,
and the CPU guard stayed below 98°C (95.875°C peak). This is one sample
against older controls, so the percentage is descriptive, not a causal
regression estimate. The frozen
[screen contract](../config/glm53-index-dpp-cap128-256k-screen-contract.json)
required cap128
to exceed *both* saved cap256 prefill points before a new same-window control
was justified. It failed that screen. No extra full-model request was run and
cap128 is not promoted. The higher decode number relative to the saved
cap256 samples is likewise not an attributable gain.

The grid audit reports 128K CTA counts of 181,665,792 at cap128 versus
359,006,208 at cap256, and 256K counts of 366,215,168 versus 728,104,960.
These are scheduled work items across the sparse layers, not measured DRAM
traffic or elapsed time. The saved 256K trace spent 119.726 GPU seconds in
exact refinement out of 1,514.753 summed kernel seconds; this bounds the
likely impact of a refinement-only change on prefill, but kernel sum and
wall-clock throughput are different quantities.

[Complete component summary and raw timings](../evidence/glm53-index-refine-cap-search-155-20261010-r1/summary.json),
[16K quality comparison](../evidence/glm53-index-dpp-cap128-quality16k-155-20261010-r1/quality-comparison.json),
[256K original-model rate review](../evidence/glm53-index-dpp-cap128-core256k-155-20261010-r1/review.json),
[256K strong closure](../evidence/glm53-index-dpp-cap128-core256k-155-20261010-r1/strong-closure.json),
[grid arithmetic](../evidence/glm53-index-refine-cap128-vs256-155-20261010-r1/grid-audit-v2.stdout),
[256K trace analysis](GLM53-256K-PROFILE.md).
