<!-- SPDX-License-Identifier: MIT -->
# Exact-winner cutoff for GLM index refinement

The current bounded WMMA prefill indexer uses one error allowance `E` for
all visible pool rows. Let `a_i` be its approximate F32 score and `x_i` the
original-order exact score, assuming `|x_i - a_i| <= E`. The preview selector
returns the 512 approximate winners `S`, with lowest approximate winner
`r = min(a_j, j in S)`. The current cutoff retains every row with
`a_i >= r - 2E`, with conservative downward rounding and nonfinite fallback.

A two-pass alternative can first compute exact scores for the same 512
winners, then set `L = min(x_j, j in S)`. Any outside row satisfying
`a_i + E < L` cannot displace one of those winners in the exact top 512.
Equality must remain eligible because lower pool IDs break ties. The new
cutoff is therefore `L - E`, rounded downward before comparing. Since each
winner has `x_j >= a_j - E >= r - E`, it follows that
`L - E >= r - 2E`: the new candidate set is a subset of the current one
under the **same** error assumption. No per-row error estimate is required.
Nonfinite approximate or exact values still force the current full-rescore
fallback.

The [exhaustive finite toy check](../tests/glm53_exact_winner_bound.py)
covers 59,049 five-row/two-winner combinations, including ties. Every true
exact top-two row remained eligible; 25,380 combinations retained fewer
candidates, at most three fewer in that toy domain. This establishes only
the conditional selection rule. The gfx1151 WMMA error envelope underlying
the existing `E` is not independently proved, and the toy frequencies do not
predict original-model candidate counts or runtime.

An implementation needs a way to retain the first pass's 512 exact scores
and to mark those winners so the second pass does not recompute them. It
also adds a launch, synchronization and winner gathering. A bitset or compact
candidate list would change scratch ownership and lifetime; it must preserve
the score matrix used by the final selector, signed-zero/tie order and
nonfinite behavior. If original-model candidate counts are already near 512,
these extra costs can exceed any saved dots. Measure those counts before a
GPU implementation and then require complete selected-ID, F32 frontier and
canonical PP/TG comparisons at 128K.

[Test exits, source hashes and limits](../evidence/glm53-exact-winner-bound-local-r1/receipt.json).
