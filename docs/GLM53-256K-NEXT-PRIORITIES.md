<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash Q2: next 256K prefill targets

The original-model `.155` 256K trace sums 1,514.753 GPU kernel seconds.
The first 128K consumes 718.966 seconds; the second 128K consumes 795.787.
Matrix index scoring grows by 42.856 seconds and exact F32 refinement by
33.882 seconds: together **76.738 of the 76.821 seconds** of total growth.
This makes those two paths the first targets for flattening the long-context
curve. The measured six-second union gap puts a 0.397% ceiling on eliminating
all observed C1 GPU idle time, so scheduling changes cannot replace a faster
numerical path for this request.

The following is an *optimistic kernel-sum screen*, not predicted PP/TG. It
asks how much one isolated family would have to shrink to yield 2% higher
prefill throughput if all other time stayed fixed. The threshold follows
from `1 - 1/1.02` divided by that family's share of 1,514.753 seconds.
Actual executor time, overlap, clock drift and changed outputs still require
a canonical same-host benchmark.

| Candidate family | Measured GPU seconds | Share | Family reduction needed for +2% whole prefill |
| --- | ---: | ---: | ---: |
| Index score + exact refinement together | 205.824 | 13.59% | 14.4% |
| Flash KDA | 194.347 | 12.83% | 15.3% |
| Exact index refinement alone | 119.726 | 7.90% | 24.8% |
| F32 router groups | 103.714 | 6.85% | 28.6% |
| Matrix index scoring alone | 86.098 | 5.68% | 34.5% |
| Index BF16 query alone | 82.255 | 5.43% | 36.1% |
| Both index selectors | 19.892 | 1.31% | Impossible in isolation |

The [cap128 original-model screen](GLM53-INDEX-REFINE-CAP128-155.md) did
not improve prefill, despite faster synthetic refinement. The
[F32 router group8 test](GLM53-DIRECT-F32-GROUP8.md) lost its apparent
component benefit when the unchanged control was repeated. The
[LDS index-key variant](GLM53-INDEX-SCORE-LDSKEY.md) raised VGPR and LDS
use and stopped before GPU execution. These results remove three small
edits from the immediate queue; none justifies a new full 128K/256K curve.

The next source experiment should attack **packed query rereads across
matrix index key tiles** while respecting the existing 247-VGPR scorer,
or combine a materially faster exact F32 reduction with the unchanged
score/order contract. A credible candidate first needs a `Release` gfx1151
resource check, complete F32 output equality on 128K/256K-shaped components,
then 16K original-model full-frontier quality and a canonical high-context
PP/TG comparison. The saved
[candidate-count diagnosis](GLM53-INDEX-128K-CANDIDATES.md) found only
5.814% of visible rows passing
the exact-rescore bound at 128K, but a compact-row queue would need an
overflow-safe fallback and a component comparison against the current
single-pass scan before another full-model run.

[256K trace and raw references](GLM53-256K-PROFILE.md),
[index scorer query-traffic audit](GLM53-INDEX-WMMA-BOUND.md),
[128K candidate-count evidence](../evidence/glm53-index-candidates-128k-155-20261010-r1/analysis.json).
