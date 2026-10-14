<!-- SPDX-License-Identifier: MIT -->
# GLM BF16 matrix isolated from the lossless baseline

The first BF16 matrix model test used a Kyojin KDA parent whose outputs had
already diverged. This follow-up turns on only `LIE_GLM53_BF16_MATRIX` in the
`lossless-head64` configuration and uses the original antirez GLM-5.3-Flash
Q2 model on the owner-reserved `.155`. The saved 16K `lossless-head64`
`glm-quality` witness is the control; it was not rerun.

Both configurations were rebuilt with GPU visibility masked. The CMake
option diff contains only BF16 OFF versus ON. The frozen baseline, current
BF16-OFF control and BF16-ON candidate contain the same 147 nonempty gfx1151
device-function bodies, byte for byte. The original BF16 matrix kernel was
already linked into the frozen executable; the option changes its C17 prefill
dispatch for batches of at least 32 tokens. The newly built host binaries
have different whole-file hashes, so device-function identity alone does not
claim identical host behavior. The run's model and input identities match the
saved quality control.

The BF16-ON original-model command and independent strong closure both exit
0. It generated 128 IDs, but first differs from the control at zero-based
output position **19**. All 20 frontiers through that position have the same
input history; their F32 arrays are not byte-equal. The first prefill frontier
has logit RMSE **0.5023** and maximum absolute difference **2.7047**. Across
the 20 aligned frontiers, RMSE is **0.2807**, mean total-variation distance is
**0.0299**, and maximum total-variation distance is **0.1482**. At the first
different choice, the control and candidate top-token margins are both near
0.1 (0.1041 and 0.1007). No threshold was applied and no task-quality oracle
was run: different IDs fail byte equivalence on this prompt, but do not by
themselves establish worse task quality. The candidate remains eligible for
the [reopened quality evaluation](GLM53-QUALITY-AUDIT.md).

The old instrumented +11.789% 16K prefill result belongs to the divergent
Kyojin parent and cannot be transferred to this lossless configuration. This
quality command does not produce a canonical PP/TG rate. BF16 stays default
OFF, and its rate is not added to the qualified curve. The most useful next
step for this path is to isolate which BF16 projection family accounts for
the frontier difference before spending a full benchmark window on it.
The [saved 256K trace attribution](GLM53-BF16-ROLE-TRACE.md) identifies mHC
and index query as the two material BF16 families; it does not assign
numerical responsibility to either one. Other high-cost families in the
256K profile remain index score/refinement, KDA and routed experts.

The [frozen .155 plan](../config/glm53-bf16-lossless-quality-155-20261010-r1-plan.json),
[compact result with artifact hashes](../config/glm53-bf16-lossless-isolated-result.json),
[static comparison](../evidence/glm53-bf16-lossless-isolated-build-r1/static-diff.json),
[quality comparison](../evidence/glm53-bf16-lossless-quality-155-20261010-r1/quality-comparison.json),
and [independent strong closure](../evidence/glm53-bf16-lossless-quality-155-20261010-r1/strong-closure.json)
retain the exact scope and exits. The 79,918,080-byte raw F32 candidate witness
stays in local `evidence/`; its SHA256 is pinned in the compact result instead
of duplicating the binary in Git.
