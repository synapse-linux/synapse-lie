<!-- SPDX-License-Identifier: MIT -->
# GLM long-context score backing: default-OFF query-tile candidate

## Source status and validation

`LIE_GLM53_INDEX_SCORE_TILE512` implements a default-OFF source candidate
for sparse DSA chunks with more than 512 queries at capacities of at least
128K. Its slab is 1024 query rows below 512K capacity and 512 rows at and
above 512K. It is enabled in `KyojinCandidate.cmake` for the long-context
composition; generic builds remain OFF. C17 owns the bounded score allocation and per-tile offsets/selector
policy; HIP reuses the existing numerical kernel bodies. The original WMMA
candidate and control compile with GPU masked. Focused C17 geometry tests
pass in normal and ASan/UBSan builds; their device `.text` sections are
byte-identical (319,432 bytes). The optional build now also supports the
existing F32 scalar scorer without enabling WMMA. In this composition the
masked scalar control and tiled candidate compile, and their entire 310,728-byte
device `.text` sections match byte for byte. The optional row4 F32 scorer
also compiles with tiling; its numerical behavior remains separately
unqualified. Focused scalar C17 geometry tests pass 2/2 in Release and
ASan/UBSan builds. WMMA tiling still requires bounded F32 refinement. None of
these static checks is a GPU numerical, original-model fit, quality or
performance result. The earlier local LeakSanitizer-enabled test
run exited 8 because ptrace is unavailable; rerunning the same focused tests
with leak detection disabled exited 0. The failed exit is retained in the
[local receipt](../evidence/glm53-index-score-tile512-local-r1/receipt.json).

The unchanged control C17 batch plan allocates `tokens * (context/4) * 4` bytes for
`GB_SCORES`; a full 2,048-token chunk at 128K reserves 256 MiB, at 256K
512 MiB, and at 1M exactly 2 GiB. The
same capacity-based row stride is passed to the scalar or WMMA scorer and
final top-k. WMMA also uses preview top-k, threshold and exact refinement.
These stages consume one query row independently; the full selected-ID output remains
2,051 slots per query and is read later by sparse attention. The existing
one-token decode score buffer is separate.

A query-tiled prefill path reuses a **1024-row** score allocation from 128K to
512K capacity; from 512K upward it
uses **512 rows**. This halves the score/select rounds at 256K compared with
a fixed 512-row slab while capping the 1M allocation at 512 MiB. It reuses
the slab while
keeping that original capacity stride and every numerical kernel body. For
ragged final batches, backing rows are the smaller of the available query
count and the context-selected slab width. Thus a 513-query/256K batch reserves
513 rows rather than rounding its workspace up to 1024.
For
each tile, it must rebase the query, head-weight and selected-ID views to the
tile's original token offset, pass `position + offset` as the causal origin,
and complete the selected scorer and final selection in the owned stream
before reusing the scores. The F32 path launches the original scalar scorer
directly for each rebased tile, with no activation conversion, preview,
threshold or refinement. The WMMA path performs those additional stages. Its
packer writes all F16 high halves followed by all low halves for the supplied token count;
merely rebasing its original full-chunk pointer would read the **wrong low
halves**. Each tile therefore needs its own pack into the existing expert
scratch before its scorer. The same conversion applies independently to
each F32 input element, so this changes data placement and launch count,
while retaining the scorer's numerical body. Sparse attention starts only
after all 2,048 selected-ID rows are filled. For WMMA, the pooled-key maximum
must be computed once at the **original full-chunk horizon** and held outside the reused per-tile
threshold slots; recomputing it at each tile would change the refinement
bound and multiply long-pool reads.

| Context capacity | Full 2,048-query scores | 1,024-query slab | 512-query slab | 256-query tile | Extra WMMA pack/index launches with 1,024 / 512 / 256 rows over a full-capacity prefill |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 32 MiB | 16 MiB* | 8 MiB* | 4 MiB* | 0 / 0 / 0* |
| 128K | 256 MiB | 128 MiB | 64 MiB | 32 MiB | 4,158 / 12,474 / 29,106 |
| 256K | 512 MiB | 256 MiB | 128 MiB | 64 MiB | 8,382 / 25,146 / 58,674 |
| 1M | 2 GiB | 1 GiB* | 512 MiB | 256 MiB | 33,726 / 101,178 / 236,082 |

The named Kyojin composition now uses the 1,024-row slab beginning at 128K.
This halves the nominal 128K score backing (about 128 MiB saved at the 131,200
physical context used by the current C1 benchmark), while adding an estimated
4,158 WMMA pack/index launches for a full 128K prefill. One C1 candidate sample
measured 292.954 PP t/s and 9.282 TG t/s, against the preceding same-geometry
sample at 294.438 PP and 9.328 TG. The differences are -0.504% and -0.494%; a
single pair cannot establish a throughput change. The planner confirms the
smaller score allocation, but GPU allocation peaks were not instrumented, so
this remains an opt-in memory-footprint experiment with no demonstrated rate
gain. The sample deliberately used no quality gate. See the
[candidate receipt](../evidence/glm53-dsa-score-tile128k-gpu-155-20261011-r2/summary.json).

Rows marked * are counterfactual slab sizes; the active policy does not select
them at those capacities.

The launch counts assume eleven DSA layers and every 2,048-token chunk up
to capacity; the first chunk uses dense MHA. They include one pack and five
index stages per tile, minus their current once-per-chunk launches. They
exclude one whole-chunk key maximum and sparse attention. The exact F32
512-query route adds only the scorer and final-selector launches: 4,158 at
128K, 8,382 at 256K, and 33,726 at 1M. It does not add WMMA packing or
refinement. The one-row F32 scorer launches one workgroup per pooled row and
query; WMMA launches one per 16 pooled rows and 16 queries. At the end of a
full 2,048-query chunk, the grids are:

| Context capacity | F32 workgroups per DSA layer | WMMA workgroups per DSA layer |
| ---: | ---: | ---: |
| 128K | 67,108,864 | 262,144 |
| 256K | 134,217,728 | 524,288 |
| 1M | 536,870,912 | 2,097,152 |

Tiled chunks leave these totals unchanged and add launches; at 256K two
1024-query tiles are used, while 512-query tiles are used at 512K and above.
The 256-fold workgroup count does not imply a 256-fold time difference: each
WMMA workgroup handles a larger tile and the bounded path performs packing,
selection and F32 refinement. It does make the F32 route a memory/numerical
control rather than a demonstrated high-context throughput solution. The
WMMA path has a separate exact original-model full-logit witness at 16K and
one matched PP/TG pair; its 128K/256K quality and rate remain unqualified.
The 16K table row is hypothetical: the option does not tile that path.
At 1M the 512-query option removes 1.5 GiB from the nominal score allocation;
at 256K the 1024-query option uses 256 MiB rather than the 128 MiB fixed
512-row slab. This does **not** reduce the number of score cells calculated or
prove that the original model fits 1M. Extra launches and worse cache locality
may reduce prefill throughput.

The [reproducible source/geometry audit](../config/glm53-index-score-tiling-audit.json)
checks every query's causal position, visible pooled-row count, selected-ID
slot and score-tile bound for canonical full chunks and a ragged case. It
also finds no selector-strategy difference between a canonical full chunk
and any of its 128/256/512-query tiles: all strategy thresholds align to
the 2,048-token chunk boundaries. **Irregular chunks can cross a strategy
threshold inside a tile sequence.** An implementation must preserve the
full-chunk strategy explicitly, rather than deriving it separately from
each tile's final position. Source arithmetic does not prove GPU output or
handle lifetime equivalence.

A 512-query WMMA packed query tile is 8 MiB. Both routes use stack-local
selected-ID views backed by the enclosing scope, avoiding thousands of
persistent `lie_glm53_gpu_view` handles at 1M. The normal submission scope
preserves ordered GPU work; outside that scope, `complete()` can synchronize
per tile. The C17 fixture covers ragged and selector-threshold crossings.
Cancellation and sticky-fault behavior still need GPU qualification.
Before any long-context rate claim, GPU comparison must require complete selected-ID arrays and
F32 output frontiers against the unchanged control at 2K, 16K and 128K,
followed by canonical PP/TG and allocation peaks at 128K/256K. Only after
those fit should a 1M session-open and prefill check be attempted.

No model payload, GPU execution, performance sample or 1M fit result is
part of this audit. The original [source and validation receipt](../evidence/glm53-index-score-tiling-offline-r1/receipt.json)
remains historical; the [F32 route receipt](../evidence/glm53-index-score-tile512-scalar-local-r1.json)
records the new build and image comparison.
