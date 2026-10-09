<!-- SPDX-License-Identifier: MIT -->
# GLM exact-index DPP reduction candidate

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
matrix for byte-for-byte comparison between DPP OFF and ON. The finite and
floor files are each 2,228,224 bytes; the fallback file is 131,072 bytes.
These are synthetic component inputs at the fixed 128K boundary, not
substitutions for canonical physical model tokens.
[Exact floor geometry, binary hashes and dump sizes](../config/glm53-index-refine-dpp-fixture-r2.json).
This mode has **not run on a GPU**: `.155` still refuses SSH. After a fresh
coordinated component admission, compare all three OFF/ON output files and
the paired kernel times; a mismatch rejects the candidate. Only a
passing component should proceed to exact original-model selected IDs,
whole output and canonical 128K PP/TG on `.157` under a separate admission.
At 22:05 UTC the current `.157` registry ended in Q2 r7's release, whose
receipt hash matches the owner report; KFD was empty. This is no standing
admission. The [new frozen one-shot plan](../config/glm53-index-refine-dpp-157-r1-plan.json)
hashes to `2c3ddcff94c1d9e384722a9e507e19e67cbd8af36015331132936b4f52ab3ff5`.
The [window runner](../tools/glm53-index-refine-dpp-window.py) acquires the
five original nonblocking leases and records admission before it reads or
stages the two fixture binaries. It checks current-boot registry, predecessor
receipt, KFD, CPU temperature, memory and model stat identity; collects all
three dumps per arm and runs a separate Python reviewer that compares raw
F32 bytes. It records command exit codes, two owned-process retirement scans,
collection hashes and a release or abort event before releasing all FDs. After
each child exits it waits up to 30 seconds for that child's KFD client to
disappear; a foreign client or timeout is recorded as a failed command.
The local mock window passed the stage-after-admission, review and release
sequence without executing HIP. This is runner validation, not numerical
evidence. Strix Point gave exact plan-specific NON USE; Q2/main and Qwen3.6
requests were queued but remain unconfirmed. Q2/main subsequently proposed a
new Core-19 r8 window. GLM declared exact NON USE for r8 and suspended this
local-only DPP plan through its closure and final notices; there is no `.157`
GLM stage, GPU process or reservation. A post-r8 GLM window needs fresh
coordination. `.155` still refuses SSH. [Local receipt](../evidence/glm53-index-refine-dpp-window-local-r1/receipt.json),
[r8 non-use declaration](../config/glm53-non-use-157-halo-original-core19-r8.json).

[Static comparison and source hashes](../config/glm53-index-refine-dpp-local-isa-compare.json),
[ISA audit](../tools/glm53-audit-index-refine-isa.py),
[symbolic tree check](../tests/glm53_index_refine_dpp_tree.py),
[current three-case build and command exits](../evidence/glm53-index-refine-dpp-local-r2/receipt.json),
[original two-case build record](../evidence/glm53-index-refine-dpp-local-r1/receipt.json).
