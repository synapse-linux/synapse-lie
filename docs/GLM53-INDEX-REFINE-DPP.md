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

The default-OFF function bytes match the two retained original-model binaries
exactly. The DPP function bytes in the fixture and the linked
`synapse-lie-bench` are also identical. Both the fixture and production HIP
library compile with GPU visibility masked. A smaller static body and fewer
registers are hypotheses about runtime, not measured speedups. The 16K
candidate fraction and 128K candidate distribution do not establish how
often the changed reduction runs on the original model.

The fixture's `--refine-dpp-dump FINITE.bin FALLBACK.bin` mode uses the
existing 128K-shaped finite-cutoff and all-refine fallback cases. Each binary
checks its own 1,024/256-CTA output equality and writes the complete refined
F32 score matrix for byte-for-byte comparison between DPP OFF and ON.
This mode has **not run on a GPU**: `.155` still refuses SSH. After a fresh
coordinated `.155` component admission, compare both output files for each
case and the paired kernel times; a mismatch rejects the candidate. Only a
passing component should proceed to exact original-model selected IDs,
whole output and canonical 128K PP/TG on `.157` under a separate admission.

[Static comparison and source hashes](../config/glm53-index-refine-dpp-local-isa-compare.json),
[ISA audit](../tools/glm53-audit-index-refine-isa.py),
[symbolic tree check](../tests/glm53_index_refine_dpp_tree.py),
[local command exits](../evidence/glm53-index-refine-dpp-local-r1/receipt.json).
