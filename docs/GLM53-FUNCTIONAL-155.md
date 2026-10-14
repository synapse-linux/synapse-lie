<!-- SPDX-License-Identifier: MIT -->
# GLM source-import functional gate on .155

The owner-reserved local `.155` GPU ran the frozen source-import binaries on
2026-10-09. The model arms used the original antirez
`GLM-5.3-Flash-Q2.gguf` on USB, the same 16,384 physical token IDs, context
capacity 32,768, chunk 2,048, and greedy output limit 128. The control was
rerun on `.155`; no cross-host rate or quality comparison is involved.

| Arm | Result versus same-host control |
| --- | --- |
| Sparse-PV numeric head64 fixture | 4 cases, 600 FP64 comparisons, 0 outside tolerance; fixture only, no model weights |
| Lossless source imports | 128/128 generated IDs and all 129 full F32 logit frontiers byte-exact |
| Lossless imports plus PV head64 | 128/128 generated IDs and all 129 full F32 logit frontiers byte-exact |
| All imports, including F16 Q2 routed output | First generated-ID difference at zero-based index 19; 20 aligned frontiers, maximum absolute logit difference 2.792515, aggregate RMSE 0.262933 before divergence |

The all-imports comparison excludes the 109 frontiers per arm following the
first token difference because their model states are no longer aligned. Its
first prefill frontier already differs (maximum absolute difference 2.792515,
RMSE 0.448749). This is a real full-model numerical difference and the
all-imports arm is not quality qualified. The two byte-exact arms establish
that the lossless imports and head64 change do not cause this difference in
this workload. The remaining compiled change is the F16 Q2 down-output and
F16-reading ordered combiner pair; the present run does not distinguish
intended F16 rounding from a defect inside that pair. `LIE_GLM53_Q2_HALF_OUTPUT`
remains opt-in and defaults to OFF.

At the first different output, the control selects ID 358 over 576 by 0.104092
logit, while all-imports selects 576 over 358 by 0.152000. The small local
argmax margin explains how this particular output flips, but does not make
the broad prefill-logit difference harmless.
The control-to-candidate softmax KL is 0.052732 nat at the prefill frontier
and averages 0.006724 nat over the 20 same-state frontiers; later frontiers
are excluded. These are measured differences without a GLM-specific quality
threshold. [Aligned-logit calculation](../evidence/glm53-q2-half-logit-divergence-r1.json).

A follow-up source-index audit independently composed the F32 wave-local
epilogue and the F16 CTA-wide epilogue for the 48-row Q2 tile. All 6,144
accumulator elements map to the same distinct output coordinates, including
three masked-edge cases. The 16- and 32-row tiles use the same wave-local
epilogue branch in both builds. Thus this source review found no token/slot
permutation in the changed Q2 output path; it does not prove the GPU's
numerical result. For a full 2,048-token chunk, F16 writes 128 MiB of the
256 MiB output allocation, saving at most 128 MiB of producer writes without
reducing the allocation. The first draft of the symbolic check compared an
index expression to itself and is superseded by the independent v2 audit.
[Executable audit](../tools/audit_glm53_q2_half_layout.py),
[v2 receipt](../evidence/glm53-q2-half-layout-audit-r2.json).

The first numeric attempt ran inside a sandbox that hid `/dev/kfd`; it exited
1 with `no ROCm-capable device is detected` and is retained. ROCm outside that
sandbox identified the gfx1151 GPU, and the numeric fixture passed in a new
window. All four original-model commands exited 0. Each window collected and
hashed its outputs, retired its own child and process group, observed empty
KFD, checked unchanged original-model stat fields, and released the original
lease. Independent review rehashed collection artifacts, reconstructed the
full-logit comparisons, checked two scans of owned identities, and acquired
then released the original lease. The review exited 0. No performance rate,
task-quality threshold, long-context coverage, or independent teacher score
is inferred from these functional checks.

[Frozen plan](../config/glm53-source-import-functional-155-r1-plan.json),
[independent review receipt](../evidence/glm53-functional-155-review-r1.json),
[source-route difference audit](GLM53-FINAL-GATE-STATIC-AUDIT.md). Raw command,
logit and collection evidence remains in local `evidence/glm53-functional-155-*`.
