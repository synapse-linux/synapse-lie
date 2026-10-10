<!-- SPDX-License-Identifier: MIT -->
# GLM exact-index DPP reduction candidate

The source and geometry preparation below predates the completed .155
component, quality and original-model runs. See the
[measured DPP/cap256 result](GLM53-INDEX-DPP-CAP256-155.md). The candidate
remains opt-in; .157 was not used.

The saved original-model 16K bounded-index trace spends 2.157 s in exact F32
refinement and 0.322 s in WMMA scoring. The refinement kernel checks every
visible approximate score and runs a 32-head exact dot for each row passing
the cutoff. The existing wave reduction uses five `__shfl_down` steps per
head. Its gfx1151 function has 26 VGPR per lane and no spills.

`LIE_GLM53_INDEX_REFINE_DPP=ON` is an experimental, default-OFF option that
changes only the wave reduction inside this kernel. The offset-16 shuffle
still crosses the two 16-lane rows. Offsets 8, 4, 2 and 1 use AMD DPP
`row_shl` with full row/bank masks and out-of-bound zero. Only lane zero
writes the dot, and every source it reads in those four steps lies in its
first 16-lane row. The host symbolic test confirms that lane zero retains
the same ordered 32-input F32 addition tree. The installed ROCm rocPRIM
header uses `0x101` for `DPP_ROW_SL1`; LLVM disassembles this candidate's
controls as `row_shl:8/4/2/1`. These checks do not replace device numerical
comparison. The option changes no C17 scheduler, model state, ABI, HTTP
surface, metrics or persistent allocation.

| gfx1151 exact-refinement function | Default OFF | DPP ON |
| --- | ---: | ---: |
| Machine-code bytes | 1,092 | 932 |
| VGPR per lane | 26 | 20 |
| SGPR per lane | 23 | 23 |
| Spills / LDS bytes | 0 / 0 | 0 / 0 |
| Static `ds_bpermute_b32` | 10 | 2 |
| Static DPP row-shift controls | 0 | 8 |
| All static instructions | 202 | 173 |

For this bounded-refinement algorithm, each sparse query recomputes at least
the approximate top 512. Across 11 DSA layers, a complete 128K prompt
therefore has a floor of 726,663,168 exact rows. Each row runs 32 heads and
the candidate replaces four row-local reduction steps per head: **93.013
billion source-level reduction steps** at that floor. The corresponding 16K
floor is 10.335 billion. These are opportunities for changed instructions,
not measured instruction counters or a runtime prediction. In the saved 16K
original-model run, even removing the entire 2.156601 s refinement at zero
cost could improve whole-prefill throughput by at most 3.542%; the DPP edit
can remove only part of that work. At 128K the true candidate count, cache
behavior and stage time remain unknown. This arithmetic supports testing DPP
even if the candidate count is near its floor, while retaining the separate
scan/compaction diagnostic.
[Formula, source guards and original job duration](../config/glm53-index-refine-dpp-opportunity.json).
[Read-only host and arithmetic command exits](../evidence/glm53-index-refine-dpp-opportunity-local-r1/receipt.json).

The default-OFF function bytes match the two retained original-model binaries
exactly. The DPP function bytes in the fixture and the linked
`synapse-lie-bench` are also identical. Both the fixture and production HIP
library compile with GPU visibility masked. A smaller static body and fewer
registers are hypotheses about runtime, not measured speedups. The 16K
candidate fraction and 128K candidate distribution do not establish how
often the changed reduction runs on the original model.

The fixture's `--refine-dpp-dump FINITE.bin FALLBACK.bin FLOOR.bin` mode uses
the existing 128K-shaped finite-cutoff and all-refine fallback cases plus a
17-query case with exactly 512 distributed passing rows per query. Its odd
row-ID permutation selects no row in the final four pooled positions, so all
17 causal query lengths retain that exact floor; selected NaN, +Inf and -Inf
scores also exercise the nonfinite predicate. Each binary checks its own
1,024/256-CTA output equality and writes the complete refined F32 score
matrix for byte-for-byte comparison between DPP OFF and ON. A physical
131,072-token prompt plus TG128 needs context capacity 131,200. The fixture
now uses that capacity's 32,800-row score stride while keeping 32,768
visible pooled rows at the boundary. The finite and floor files are each
2,230,400 bytes; the fallback file is 131,200 bytes. These are synthetic
component inputs at the fixed 128K boundary, not
substitutions for canonical physical model tokens.
A focused C17 index-plan assertion checks both boundary shapes against the
production score stride and visible rows; Release and ASan/UBSan CTests pass.
[Host geometry receipt](../evidence/glm53-index-plan-128k-local-r1/receipt.json).
[Exact floor geometry, current binary hashes and dump sizes](../config/glm53-index-refine-dpp-fixture-r4.json).
At the time of this preparation, this mode had **not run on a GPU**. The fixture
prints all three raw timings for each case and CTA cap, alongside their
median. The independent reviewer checks 24 result rows, 144 finite positive
timings and the median arithmetic, then retains each raw timing and the
complete F32 dumps. Recompiling this host-output change left both OFF and ON
gfx1151 refinement-function hashes unchanged. Only a
passing component was intended to proceed to exact original-model selected
IDs, whole output and canonical 128K PP/TG under a separate admission,
using the [frozen original-vocabulary physical IDs](../evidence/glm53-existing-bench-input-131072-r1/physical-ids.json).
The first local [r1 plan](../config/glm53-index-refine-dpp-157-r1-plan.json)
was never run: its fixed OFF-then-ON order could confound a timing comparison
with warm-up or host drift. The likewise unrun
[r2 plan](../config/glm53-index-refine-dpp-157-r2-plan.json) balanced order
but used score stride 32,768, which matched the final visible pools rather
than the real 131,200-capacity benchmark stride. The current
[r3 plan](../config/glm53-index-refine-dpp-157-r3-plan.json) has SHA256
`44d1b025343afeb29ba01c577ded88aebc0cf278e18904178fd466def0b764bc`.
It uses OFF/ON/ON/OFF then ON/OFF/OFF/ON, so each arm appears once at every
position across the two cycles. Four measurements per arm support both
cycle-level and pooled medians, while the raw samples remain available for
inspection. This reduces a known order bias but cannot by itself establish
model PP/TG or a statistically qualified GPU speedup.
The [window runner](../tools/glm53-index-refine-dpp-window.py) acquires the
five original nonblocking leases and records admission before it reads or
stages the two fixture binaries. It checks current-boot registry, predecessor
receipt, KFD, CPU temperature, memory and model stat identity; collects all
three dumps for each of the eight runs and invokes a separate Python reviewer
that compares raw F32 bytes. It records command exit codes, two owned-process
retirement scans, collection hashes and a release or abort event before
releasing all FDs. After
each child exits it waits up to 30 seconds for that child's KFD client to
disappear; a foreign client or timeout is recorded as a failed command.
The r1 local mock window passed its admission, review and release sequence;
the r3 CPU-only reviewer mock passes all eight balanced runs and rejects
altered F32 or invalid timing. These are runner checks, not numerical GPU
evidence. Q2/main's Core-19 r8 window took `.157` after GLM declared exact
NON USE; there was no GLM stage, GPU process, lease or reservation. R3 had no
peer declarations or standing admission. A post-r8 GLM window required
verified Q2 strong closure and FD release, followed by fresh exact peer
handover. At the time, `.155` refused SSH. [R3 local receipt](../evidence/glm53-index-refine-dpp-window-local-r3/receipt.json),
[r2 historical local receipt](../evidence/glm53-index-refine-dpp-window-local-r2/receipt.json),
[r1 historical local receipt](../evidence/glm53-index-refine-dpp-window-local-r1/receipt.json),
[r8 non-use declaration](../config/glm53-non-use-157-halo-original-core19-r8.json).

[Static comparison and source hashes](../config/glm53-index-refine-dpp-local-isa-compare.json),
[ISA audit](../tools/glm53-audit-index-refine-isa.py),
[symbolic tree check](../tests/glm53_index_refine_dpp_tree.py),
[current three-case build and command exits](../evidence/glm53-index-refine-dpp-local-r2/receipt.json),
[original two-case build record](../evidence/glm53-index-refine-dpp-local-r1/receipt.json).
