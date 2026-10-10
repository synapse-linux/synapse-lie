<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash Q2: next 256K prefill targets

The [subsequent current-parent screen](GLM53-MATRIX-IQ2-REOPENED.md) now
measures the reopened BF16/router paths at canonical 16K: 260.197 PP versus
196.370 for the parent, and 274.629 with the new IQ2 wave pipeline. These
single-sample rates justified the canonical 128K candidate point, which
completed at 240.599 PP / 8.231 TG against the earlier same-host parent at
194.931 / 8.549. Task quality remains unassessed. The trace proportions below belong to the old
paths and cannot be reused as a profile of this matrix-enabled candidate.

The original-model `.155` 256K trace sums 1,514.753 GPU kernel seconds.
The first 128K consumes 718.966 seconds; the second 128K consumes 795.787.
Matrix index scoring grows by 42.856 seconds and exact F32 refinement by
33.882 seconds: together **76.738 of the 76.821 seconds** of total growth.
This identifies the cause of the *slope within this request*, not the main
path to the required whole-model prefill and decode rates. The two index
kernels total 205.824 seconds, or 13.59% of all measured prefill kernel time.
Even deleting both without replacement would leave most of the performance
gap. The measured six-second union gap puts a 0.397% ceiling on eliminating
all observed C1 GPU idle time, so scheduling changes cannot replace a faster
numerical path for this request.

The following accounting is a ceiling on what a single family can contribute,
not predicted PP/TG. Actual executor time, overlap, clock drift and changed
outputs still require a canonical same-host benchmark. It prevents another
component-only speedup from displacing the whole-model objective.

| Candidate family | Measured GPU seconds | Share | Maximum whole-prefill rate gain if this work vanished |
| --- | ---: | ---: | ---: |
| Routed IQ2 pair + Q2 down | 268.893 | 17.75% | 21.58% |
| Original BF16 groups | 224.542 | 14.82% | 17.39% |
| Index score + exact refinement | 205.824 | 13.59% | 15.73% |
| Flash KDA | 194.347 | 12.83% | 14.72% |
| F32 router groups | 103.714 | 6.85% | 7.35% |
| Both index selectors | 19.892 | 1.31% | 1.33% |

The rows are disjoint kernel families in this trace, but their ceilings
cannot be added to predict an implementation speedup. The
router matrix already demonstrated an 8% 16K prefill gain over its *older*
BF16-matrix parent, but changed the generated sequence. The BF16 matrix
also diverged from the lossless control. Those historical results establish
neither a qualified upgrade nor a rate for the current optimized binary;
the current-parent measurement is linked above. At 128K the exact DPP/cap256 option
measured 194.931 PP and 8.549 TG tokens/s; at 256K its two PP samples were
178.718 and 178.813, only 2.8–2.9% above the intervening saved control,
with slower TG. These facts do not justify promoting another small scorer
change as a step toward matching Kyojin.

The [quality audit](GLM53-QUALITY-AUDIT.md) reopens BF16 matrix and F32 router
evaluation. Their changed continuations are not task-quality rejections.
Together their old paths account for 21.67% of this trace; their existing
imports deserve performance screening on the current parent, while final
task scoring and matched-history analysis establish quality separately.

The [cap128 original-model screen](GLM53-INDEX-REFINE-CAP128-155.md) did
not improve prefill, despite faster synthetic refinement. The
[F32 router group8 test](GLM53-DIRECT-F32-GROUP8.md) lost its apparent
component benefit when the unchanged control was repeated. The
[LDS index-key variant](GLM53-INDEX-SCORE-LDSKEY.md) raised VGPR and LDS
use and stopped before GPU execution. These results remove three small
edits from the immediate queue; none justifies a new full 128K/256K curve.
The later 128K/256K-shaped scorer-only timing has no model PP/TG result;
its experiment is retained as a patch and the active source is restored.

The next implementation decision must address a large **executed whole-model
path**. Start with the original-format routed IQ2/Q2 multiply and its actual
weight/tile reuse, then the BF16 mHC/index-query and KDA bodies. Compare the
already imported LIE/Qwen mechanisms with the pinned Gufo and Kyojin source
at the same tensor shapes; do not copy their model format or speculative TG
figure. Keep prefill-only dispatch separate from decode. For decode, the
existing Q8 path already emits native AMD integer dot instructions and the
saved 16K trace assigns it 4.252 seconds of steady kernel work across 128
tokens after excluding one diagnostic outlier. Any decode change needs a
plain-greedy comparison before treating Kyojin's MTP rate as a target.

Only after a candidate shows a material complete-model effect at the frozen
16K point should a high-context run be repeated on `.155`, using the same
physical IDs, core benchmark, capacity and cache policy as its saved control.
Preserve full-F32 frontier and generated-ID checks. Index scoring remains the
specific target for flattening the 128K→256K slope; its next experiment needs
a complete score/order-preserving design, not another isolated query-tile
timing. The [candidate-count diagnosis](GLM53-INDEX-128K-CANDIDATES.md)
found only 5.814% of visible rows passing the exact-rescore bound at 128K,
but a compact-row queue still needs an overflow-safe fallback.

[256K trace and raw references](GLM53-256K-PROFILE.md),
[index scorer query-traffic audit](GLM53-INDEX-WMMA-BOUND.md),
[128K candidate-count evidence](../evidence/glm53-index-candidates-128k-155-20261010-r1/analysis.json).
