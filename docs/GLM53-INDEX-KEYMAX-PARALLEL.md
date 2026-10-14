<!-- SPDX-License-Identifier: MIT -->
# GLM pooled-key maximum: parallel long-context candidate

The opt-in bounded WMMA indexer computes one maximum absolute pooled F16 key
value per DSA layer and sparse prefill chunk. Its existing kernel scans the
whole visible pool with one 256-thread CTA. In the saved original-model 16K
trace, 77 calls total 0.032975 s, versus 2.156601 s in exact refinement.
The source requests 2.997 GB of cumulative pooled-key reads by 128K,
11.902 GB by 256K, and 189.346 GB by 1M across the 11 DSA layers. These
are logical read counts, not measured traffic or long-context durations.
[Existing geometry and trace](../config/glm53-index-key-maximum-depth-audit.json).

`LIE_GLM53_INDEX_KEYMAX_PARALLEL` is a default-OFF candidate requiring the
bounded WMMA indexer. Below 8,192 pooled rows it retains the original
one-CTA kernel, so the saved 16K geometry does not change. From 8,192 rows,
up to 1,024 CTAs each scan disjoint strided values and write one partial
maximum into unused `GB_ATTENDED` scratch; a second CTA merges the partials
into the existing threshold input. At the final queries of 128K, 256K and
1M this uses 1,024 first-stage CTAs. It does **not** remove the cumulative
full-pool reads, and it adds one launch per DSA layer/chunk.

The reduction result is invariant to this regrouping: each F16 value
converts exactly to F32, finite values become nonnegative by absolute value,
nonfinite values become positive infinity, and the reduction starts at
positive zero. `max` selects one of those exact values without rounding.
The threshold formula, score matrix, exact F32 refinement, selector and
decode remain unchanged. The largest scratch extent is 12,292 bytes for
2,048 queries and 1,024 partials, below the smallest validated sparse
`GB_ATTENDED` allocation. This is a source-level equivalence and lifetime
argument; the new GPU kernels still need direct numerical comparison.

Masked local gfx1151 compilation succeeds for the provider and WMMA
fixture. The original maximum, partial and merge kernels report respectively
8, 8 and 6 VGPR/thread, 1,024 bytes LDS each, and no compiler-reported
spills. Two focused C17 layout/plan tests pass. The GPU fixture now contains
12 same-input maximum comparisons at 8,192, 32,768 and 65,536 pooled rows,
with finite, signed-zero, infinity and NaN cases; it compiles but has not
been executed. The initial fixture build exited 2 on unused-function
warnings; marking the new fixture-visible
kernels `maybe_unused` corrected it, and the rebuild exited 0. No GPU,
original-model or performance run occurred.
[Local receipt](../evidence/glm53-index-keymax-parallel-local-r1/receipt.json).

Before a full-model trial, an admitted original-weight 128K/256K stage trace
must establish that key maximum is material beside the index score producer,
exact refinement and both selectors. If so, run the prepared numerical
fixture, then measure the whole index stage in both launch orders. Keep
canonical PP/TG tokens, output checks and the 16K path unchanged.
