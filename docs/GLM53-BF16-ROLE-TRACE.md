<!-- SPDX-License-Identifier: MIT -->
# GLM BF16 prefill cost by source role at 256K

The saved `.155` original-model 256K ROCm trace records 17,130 calls and
224.542127 GPU seconds in the original `bf16_group` kernel. Its name alone
does not identify the model role. The [offline reader](../tools/glm53-bf16-role-trace.py)
sorts only the prefill, decode, BF16, mHC-split and index-store markers by GPU
start timestamp. A BF16 launch immediately followed by `hc_split_collapse`
belongs to mHC; a group of two or four launches ending at `latent_store`
belongs to the index path. It checks the complete C17 graph geometry in every
2,048-token chunk: 90 mHC projections and 11 index layers, with two index
BF16 roles in the first chunk and four thereafter. The resulting 17,130 calls
and 224.542127 seconds exactly reproduce the independent kernel-stage total.

| Original BF16 role | Calls | GPU seconds | Share of BF16 time |
| --- | ---: | ---: | ---: |
| mHC mix, attention and FFN | 11,520 | 112.122 | 49.93% |
| Index query, 1536×4096 | 1,397 | 82.255 | 36.63% |
| Index key | 1,408 | 13.952 | 6.21% |
| Index pool gate | 1,408 | 12.578 | 5.60% |
| Index weight, 4096×32 | 1,397 | 3.636 | 1.62% |

The first and second 128K halves of the same profiled request spend 112.892
and 111.650 seconds in BF16, respectively. BF16 therefore does **not** explain
the trace's 76.821-second increase in total GPU kernel time between those
halves. Index score generation and exact refinement account for 76.738
seconds of that increase. For absolute prefill work, mHC and index query are
the useful BF16 targets; optimizing the 4096×32 index-weight projection alone
can save at most its 3.636 measured GPU seconds in this trace, before any
overhead or numerical effects.

The current `bf16_group` reuses each stored BF16 weight across four tokens;
its measured gfx1151 body uses 20 VGPR per lane and no spill. A source-level
eight-token group would halve the requested weight loads across the saved
256K call geometry, from 13.950 to 6.975 TiB, while each token could retain
its own F32 FMA order and warp reduction. These counts are HIP operand
requests, not DRAM bytes: caching, extra registers and longer CTA work may
erase the gain. A subsequent [index-only group-8 component](GLM53-BF16-INDEX-GROUP8.md)
is byte-exact on mapped-weight, short-tail and complete 2K-token synthetic
fixtures, and reduces the index-query mapped-weight median by 6.832% on
`.155`. It has no original-model PP/TG result or long-context F32 oracle.
[Source arithmetic](../evidence/glm53-bf16-group8-offline-r1/opportunity.json),
[baseline machine resources](../evidence/glm53-bf16-group8-offline-r1/baseline-isa.json).

The recent BF16-ON quality run changes all four index roles and mHC together
and diverges at generated output 19. This role attribution cannot identify
which projection causes that difference. A later role-specific numerical
screen would be required before promoting any BF16 matrix dispatch. All
times here are from one instrumented run; they are neither unprofiled PP/TG
nor a prediction of a replacement kernel's speedup.

The first reader attempt exited 1 because it assumed the whole ROCm CSV was
timestamp-ordered. The second exited 1 because it assumed unrelated kernels
could not interleave between role markers. Both failures are retained. The
corrected reader sorts the five relevant marker families, checks exact group
terminators and validates every chunk. It reads the saved trace without a GPU
run; [role report](../evidence/glm53-profile-256k-155-20261010-r1/bf16-role-trace.json),
[first failure](../evidence/glm53-profile-256k-155-20261010-r1/bf16-role-trace-first-failure.json),
[second failure](../evidence/glm53-profile-256k-155-20261010-r1/bf16-role-trace-second-failure.json).

The focused synthetic parser checks pass 2/2 through CTest. The first
ASan/UBSan CTest attempt returned exit 8 because LeakSanitizer cannot run
under this command environment's ptrace restriction; that raw failure is
retained. The rerun with leak detection disabled, but address and undefined
behavior sanitizers still active for the C GGUF parser test, passes 2/2.
[Validation logs](../evidence/glm53-bf16-role-trace-validation-r1/ctest-no-lsan.stdout).
