<!-- SPDX-License-Identifier: MIT -->
# GLM long-context score backing: default-OFF query-tile candidate

# Source status and validation

`LIE_GLM53_INDEX_SCORE_TILE512` now implements a default-OFF source candidate
for sparse DSA chunks with more than 512 queries at capacities of at least
128K. C17 owns the bounded score allocation and per-tile offsets/selector
policy; HIP reuses the existing numerical kernel bodies. The candidate and
control compile with GPU masked. Focused C17 geometry tests pass in normal
and ASan/UBSan builds; the candidate/control device `.text` sections are
byte-identical (319,432 bytes). This is **not** a GPU numerical, original-model
fit, quality or performance result. The optional build requires the existing
WMMA scorer and bounded F32 refinement. The local LeakSanitizer-enabled test
run exited 8 because ptrace is unavailable; rerunning the same focused tests
with leak detection disabled exited 0. The failed exit is retained in the
[local receipt](../evidence/glm53-index-score-tile512-local-r1/receipt.json).

The unchanged control C17 batch plan allocates `tokens * (context/4) * 4` bytes for
`GB_SCORES`; a full 2,048-token chunk at 1M reserves exactly 2 GiB. The
same capacity-based row stride is passed to the scalar or WMMA scorer,
preview top-k, threshold, exact refinement and final top-k. All five stages
consume one query row independently; the full selected-ID output remains
2,051 slots per query and is read later by sparse attention. The existing
one-token decode score buffer is separate.

A query-tiled prefill path reuses a **512-row** score allocation while
keeping that original capacity stride and every numerical kernel body. For
each tile, it must rebase the query, head-weight and selected-ID views to the
tile's original token offset, pass `position + offset` as the causal origin,
and complete scorer, preview, threshold, exact refinement and final selection
in the owned stream before reusing the scores. The WMMA packer writes all
F16 high halves followed by all low halves for the supplied token count;
merely rebasing its original full-chunk pointer would read the **wrong low
halves**. Each tile therefore needs its own pack into the existing expert
scratch before its scorer. The same conversion applies independently to
each F32 input element, so this changes data placement and launch count,
while retaining the scorer's numerical body. Sparse attention starts only
after all 2,048 selected-ID
rows are filled. The pooled-key maximum must be computed once at the
**original full-chunk horizon** and held outside the reused per-tile
threshold slots; recomputing it at each tile would change the refinement
bound and multiply long-pool reads.

| Context capacity | Current full-chunk scores | 512-query tile | 256-query tile | Extra pack and index launches with 512 / 256 tiles over a full-capacity prefill |
| ---: | ---: | ---: | ---: | ---: |
| 16K | 32 MiB | 8 MiB | 4 MiB | 1,386 / 3,234 |
| 128K | 256 MiB | 64 MiB | 32 MiB | 12,474 / 29,106 |
| 256K | 512 MiB | 128 MiB | 64 MiB | 25,146 / 58,674 |
| 1M | 2 GiB | 512 MiB | 256 MiB | 101,178 / 236,082 |

The launch counts assume eleven DSA layers and every 2,048-token chunk up
to capacity; the first chunk uses dense MHA. They include one pack and five
index stages per tile, minus their current once-per-chunk launches. They
exclude one whole-chunk key maximum and sparse attention. The 16K path
should remain unchanged until a full-model comparison justifies tiling there.
At 1M the 512-query option removes 1.5 GiB from the nominal score allocation,
but it does **not** reduce the number of score cells calculated or prove that
the original model fits 1M. Extra launches and worse cache locality may
reduce prefill throughput.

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

A 512-query packed query tile is 8 MiB. The candidate uses stack-local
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
part of this audit. [Source and validation receipt](../evidence/glm53-index-score-tiling-offline-r1/receipt.json).
