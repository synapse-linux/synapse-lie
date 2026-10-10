<!-- SPDX-License-Identifier: MIT -->
# GLM exact-index DPP plus 256-CTA result on .155

The original antirez GLM-5.3-Flash Q2 model completed one unprofiled C1
`synapse-lie-bench --suite core` request with 131,072 frozen physical input
IDs, 128 greedy output IDs, 2,048-token chunks, capacity 131,200 and KV
cache off. The candidate enables `LIE_GLM53_INDEX_REFINE_DPP=ON` and caps
exact-index refinement at 256 CTAs/query. Both changes are opt-in; the
generic build remains unchanged. The saved `lossless-head64` control uses
the same IDs, capacity, model and benchmark settings on the same .155 host.

| Original-model 128K | Saved control | DPP + cap256 | Change |
| --- | ---: | ---: | ---: |
| Prefill, tokens/s | 183.666371 | **194.931311** | **+6.133%** |
| Prefill executor time, s | 713.641801 | 672.400955 | −5.779% |
| Decode, tokens/s | 8.379656 | **8.549416** | +2.026% |
| Decode executor time, s | 15.275090 | 14.971783 | −1.986% |

The independent core reviewer verified 128/128 output IDs identical to the
control (SHA256 `8e216084c34de336da8e93937a2b4dc0733f0cf26d1491438b47e5e01ef5a24d`).
One original-model 16K `glm-quality` run compared all 129 full-F32 frontiers
to the saved control: every frontier and all 128 generated IDs are byte-exact
(max absolute error and RMSE both zero). This does not establish full-F32
equality at 128K or quality against an independent oracle.

An eight-run position-balanced **synthetic component** campaign on .155
used 128K-shaped score stride 32,800 with finite-cutoff, all-refine fallback
and exact-floor cases. The independent reviewer verified all eight original
leases/closures, 144 raw positive timings and byte-identical complete F32
dumps. Comparing the composed OFF/cap1024 and ON/cap256 medians gives:

| Exact-refinement fixture | OFF/cap1024, ms | ON/cap256, ms | Time change |
| --- | ---: | ---: | ---: |
| Finite cutoff | 0.408187 | 0.325492 | −20.258% |
| All-refine fallback | 0.231414 | 0.204224 | −11.750% |
| Exact floor | 0.199414 | 0.182643 | −8.410% |

These timings cover a single kernel, not model prefill. The production
comparison combines the DPP reduction and CTA cap, so it cannot attribute
the model gain to either change alone.

The exact 256K C1/TG128 request was then measured on `.155` in a chronological
candidate/control/candidate sequence, using the same 262,144 physical IDs,
capacity 262,272, cache off and both frozen binaries. The earlier control
sample is shown to expose temporal drift, not used as the current improvement
denominator. The comparison rule was frozen before the last candidate ran.

| Original-model 256K, chronological | Prefill tokens/s | Decode tokens/s | PP vs intervening control |
| --- | ---: | ---: | ---: |
| Older control | 159.703423 | 6.394098 | Temporal reference only |
| DPP + cap256, first | 178.717765 | 6.458699 | +2.807% |
| Control recheck | 173.837404 | 6.842334 | Reference |
| DPP + cap256, recheck | 178.813295 | 6.326482 | +2.862% |

The control rose 8.850% from its older sample with no binary change. Thus
the candidate's 11.9% difference from that older point cannot be attributed
to DPP/cap256. Both candidates exceed the intervening control in prefill,
while their decode is 5.607% and 7.539% lower respectively. All four runs
have identical physical input and all 128 generated IDs; commands, independent
reviews and strong closures exited 0. Three single-sample B-A-B points show a
directional prefill advantage, not a confidence interval or stable production
gain. The 16K quality check is stronger than output-ID equality but does
not substitute for a long-context F32 oracle. The eight other changed
`partial_topk` machine bodies differ by one scalar-add literal each; the
static audit did not independently prove the address semantics of these
literal changes. No default promotion follows from this result.

The candidate and control binaries have SHA256
`6caffe506d309da53163c1411822b17ec85cdbff8f64161405b084594b317b0c`
and `039086e355ce4e85e5b94bbdc6c442db5c3b854827e4c1416c1a6412756c3b66`.
All model and component commands exited 0. Independent strong closure found
no owned GPU process or KFD client and the original .155 lease free after
each window. No .157 work was performed. The next isolated optimization
target is the BF16 grouped prefill GEMV, which costs 224.542 GPU seconds in
the saved 256K trace; its proposed group-8 source patch remains untested.
The high-register index WMMA scorer costs 86.098 s. A separate-half scorer
trial reduced VGPR only 247 to 244 while adding instructions, so it has not
been dispatched or GPU tested.

[Compact result and source hashes](../evidence/glm53-index-dpp-cap256-155-r1/summary.json),
[component plan](../config/glm53-index-refine-dpp-155-20261010-r1-plan.json),
[independent component review](../evidence/glm53-index-refine-dpp-155-20261010-r1/independent-review.json),
[16K quality comparison](../evidence/glm53-index-dpp-cap256-quality16k-155-20261010-r1/quality-comparison.json),
[128K core review](../evidence/glm53-index-dpp-cap256-core128k-155-20261010-r1/review.json),
[128K strong closure](../evidence/glm53-index-dpp-cap256-core128k-155-20261010-r1/strong-closure.json),
[256K chronological PP/TG graph](figures/glm53-256k-rate-sequence.png),
[256K B-A-B summary and source hashes](../evidence/glm53-index-dpp-cap256-256k-bab-r1/summary.json),
[256K frozen comparison contract](../config/glm53-index-dpp-cap256-256k-bab-contract.json),
[gfx1151 static diff](../evidence/glm53-index-dpp-cap256-build-r1/static-diff.json),
[256K control and attribution](GLM53-256K-PROFILE.md).
