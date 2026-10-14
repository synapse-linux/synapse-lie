<!-- SPDX-License-Identifier: MIT -->
# GLM index refinement CTA cap

For the current cap128/cap64 GPU measurements and original-model quality
check, see [the .155 cap search](GLM53-INDEX-REFINE-CAP128-155.md). The
preparation notes below describe an earlier checkpoint; their statements
about unrun GPU tests and selectable cap values have been superseded.

The [128K-shaped paired GPU component](GLM53-INDEX-128K-CANDIDATES.md)
measured cap256 as 11.000% faster than cap1024 with 5.658% passing rows,
but 18.822% slower in a full-refinement fallback. Both F32 outputs are
byte-identical. A later [original-model result](GLM53-INDEX-DPP-CAP256-155.md)
combined cap256 with DPP and measured 194.931 PP / 8.549 TG tokens/s at
128K, versus 183.666 / 8.380 for the saved cap1024/DPP-OFF control.
That model comparison cannot separate the gain from either option. The
unrun statements below refer to the historical preparation checkpoint.

The bounded WMMA sparse indexer launches one 256-thread CTA for eight pooled
rows. Every wave checks one approximate score and recomputes a passing row in
the original F32 product, tree and head order. At long context, the current
1,024-CTA cap launches many CTAs even when their rows fail the threshold. The
saved 16K synthetic fixture recomputed 16.21% of live rows; that fraction
cannot be extrapolated to 128K. The default-OFF candidate-count diagnostic
will measure the actual long-context fraction.

`LIE_GLM53_INDEX_REFINE_CTA_CAP` now permits 256, 512 or 1024. Its default is
1024, preserving the existing launch geometry. A reduced cap requires the
input-scaled bounded WMMA path. Both tiled and untiled launches, and the
existing GPU fixture, use the same value. The kernel's row stride is
`gridDim.x*8`: changing the cap changes only which CTA owns a row, not its
predicate, exact arithmetic, or output address. The source-level ownership
check covers every row exactly once for all three selectable caps.

| Complete 2K-chunk prompt | Default 1024 CTA/query | Candidate 256 CTA/query | Launch reduction | Maximum rows per wave in last query |
| ---: | ---: | ---: | ---: | ---: |
| 16K | 50,462,720 | 36,044,800 | 28.57% | 2 |
| 128K | 1,301,938,176 | 359,006,208 | 72.43% | 16 |
| 256K | 2,778,333,184 | 728,104,960 | 73.79% | 32 |

These are scheduled CTA counts across 11 sparse DSA layers, not measured GPU
time or DRAM traffic. Every visible score is still read, and the reduced grid
makes each wave visit more rows serially. It may win when most rows fail the
bound or lose when many pass it; occupancy and launch overhead remain unknown.
The 256-cap gfx1151 fixture and `synapse-lie-bench` compiled locally with GPU
visibility masked. The source arithmetic and two focused host CTests pass.
The fixture's new `--refine-cap-128k` mode runs a 17-query sparse case ending
at 128K and a one-query full-refinement fallback at that boundary. It restores
the same approximate score matrix before each arm, alternates launch order,
checks every resulting F32 score byte, and reports paired kernel-only medians.
At preparation this mode had compiled with GPU visibility masked but **had
not run**. At the time, the `.155` SSH endpoint refused two read-only
availability probes, so no lease was taken and no remote stage occurred.

The next admitted GPU component comparison should run 1024 and 256 on the
same approximate score snapshot and threshold, check the entire refined F32
score buffer byte for byte, and time the refinement alone. Only if that
component wins should an original-model run compare complete F32 frontiers
and canonical 128K prefill/decode using frozen physical IDs and an
uninstrumented binary. The candidate-count diagnostic runs separately;
its extra scan and synchronization invalidate its PP/TG for performance.

[Launch arithmetic and source hashes](../config/glm53-index-refine-grid-audit.json),
[local build and test receipt](../evidence/glm53-index-refine-cap256-local-r2/receipt.json),
[candidate-count diagnostic](GLM53-INDEX-CANDIDATES.md).

A newer source-only screen checks hypothetical 64/128-CTA caps. At 128K,
the exact grid formula would launch 90,832,896 / 181,665,792 CTAs,
versus 359,006,208 at cap256. At 256K the respective counts would be
183,107,584 / 366,215,168 versus 728,104,960. The saved original-model
128K candidate count averages 1,087 exact rows per query over its final
16K window: if distributed evenly, about 2.12 passing rows per wave at
cap64, 1.06 at cap128 and 0.53 at cap256. The row ownership proof covers
both hypothetical caps, but neither is implemented or GPU measured; the
candidate distribution, longer per-wave loop and all-refine fallback can
reverse the timing. This screen identifies a bounded next component test,
not a speedup prediction.
[64/128 arithmetic and source hashes](../evidence/glm53-index-refine-cap64-128-offline-r1/analysis.json).
