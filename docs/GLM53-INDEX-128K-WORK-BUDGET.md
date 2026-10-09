<!-- SPDX-License-Identifier: MIT -->
# GLM 128K index work budget

The current sparse prefill indexer materializes one F32 approximate score for
every visible pool row. For a complete physical prompt of `N` tokens, the
source-level count is `11 × sum(floor(v/4), v=2049..N)`: 11 DSA layers and
queries beyond the 2048-token dense window. The WMMA scorer writes these
cells; the preview selector, exact-refinement predicate and final selector
each traverse them. The 128K selector remains in the 32,768-row resident
strategy, which used 169 VGPR and no private bytes in the saved gfx1151 build.

| Complete prompt | Approximate score cells, 11 layers | One F32 traversal | Four logical traversals | Minimum exact-refined rows |
| --- | ---: | ---: | ---: | ---: |
| 16K | 363,292,160 | 1.353 GiB | 5.413 GiB | 80,740,352 |
| 128K | 23,616,198,144 | 87.977 GiB | 351.909 GiB | 726,663,168 |

Thus the score-matrix traversal count grows **65.006×** from 16K to 128K,
while the minimum exact-dot count grows **9×**. The final 2048-query chunk
alone writes 253.998 MiB of logical score cells per DSA layer at 128K.
These are source-level cell accesses, not physical DRAM bytes or measured
runtime. Compiler load reuse and cache behavior can change actual traffic.
The selector can read a score twice in its initial loop; the table counts
only one read per selector invocation, so four traversals is a lower bound.

The saved 16K `.155` trace spent 2.157 s in exact refinement versus 63.042 s
of prefill. It spent 10.525 s in paired IQ2, 8.056 s in sparse PV, 7.543 s
in routed Q2 down, 7.374 s in dense Q8 and 6.533 s in KDA. That trace is
diagnostic and does not establish `.157` speed or a 128K projection. It does
show why a faster DPP reduction alone has a small possible whole-prefill
effect at 16K, while the all-row score and selection path needs explicit
128K measurement.

The next informative high-context measurement is the original-model
candidate distribution: if the bound passes close to 512 rows per query,
exact-dot work is small relative to all-row scans and a compact candidate
queue becomes plausible. If most rows pass, the exact dots need a tighter
proven error bound or faster arithmetic. The prepared OFF/ON DPP component
window measures the two extremes without claiming either describes the
model. Any design must preserve the original F32 scores, tie order, nonfinite
fallback and complete selected IDs; changing score storage precision is not
a lossless shortcut.

[Formula, source hashes and saved-trace values](../config/glm53-index-128k-work-budget.json).
