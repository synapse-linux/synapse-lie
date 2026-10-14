<!-- SPDX-License-Identifier: MIT -->
# GLM 128K and 256K index work budget

The later [original-model 256K trace](GLM53-256K-PROFILE.md) resolves the
measurement proposed below: score generation costs 86.098 GPU seconds,
exact refinement 119.726 seconds, and preview plus final selection only
19.892 seconds. The two index producer stages account for 76.738 of the
76.821 seconds of added kernel time between the first and second 128K halves.
The source-level selector reread upper bound below is therefore not a
measured bottleneck. The later [cap128 model screen](GLM53-INDEX-REFINE-CAP128-155.md)
failed to improve prefill, so its synthetic kernel gain cannot be applied to
this work budget as a model speedup.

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
| 256K | 94,482,798,080 | 351.976 GiB | 1,407.903 GiB | 1,464,860,672 |

Thus the score-matrix traversal count grows **65.006×** from 16K to 128K,
while the minimum exact-dot count grows **9×**. The final 2048-query chunk
alone writes 253.998 MiB of logical score cells per DSA layer at 128K.
These are source-level cell accesses, not physical DRAM bytes or measured
runtime. Compiler load reuse and cache behavior can change actual traffic.
The selector can read a score twice in its initial loop; the table counts
only one read per selector invocation, so four traversals is a lower bound.

At 256K, the score-cell count is **260.074×** the 16K count. More importantly,
the selector switches from resident to streaming at the first 2K chunk after
128K: the full-chunk planner chooses one strategy for all its queries. The
131,072 queries in that suffix are 50.39% of the sparse queries but account
for **70,866,599,936 score cells, or 75.005%** of the 256K total. Both
preview and final streaming selectors can reread a finite score repeatedly
through their radix loop; 68 reads per cell across the two selectors is a
source-level worst case if all sixteen digits execute. The resulting
17.531 TiB is an upper bound on logical score reads, not measured DRAM
traffic or a runtime forecast. A 128K prefill remains in the resident
selector and cannot qualify the 256K selection cost. The exact original-model
256K trace must separate preview, refinement and final selection and record
actual radix iterations before choosing a selector replacement.
[Current-source regime calculation](../config/glm53-index-256k-selector-regime.json),
[hierarchical candidate audit](GLM53-INDEX-HIERARCHICAL-SELECT.md).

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
