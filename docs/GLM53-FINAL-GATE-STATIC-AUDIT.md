<!-- SPDX-License-Identifier: MIT -->
# GLM final source-import gate: frozen-binary scope

The five executables in the [r3 grouped gate](../config/glm53-source-import-final-gate-r3-plan.json)
were checked by SHA256 before extracting their gfx1151 device bundles. The
checks ran locally without GPU visibility, model access, remote stage or
inference. They establish which compiled device functions differ between
arms; they do not establish numerical equivalence, occupancy or speed.

| Arm versus `lossless-imports` | Observed device-code difference |
| --- | --- |
| `saved-index-control` | Routed expert bundle has the pre-import template instantiations; sparse-PV bundle has the pre-import PV body. Batch/combiner bundle is identical. |
| `lossless-head64` | Only `latent_pv` differs. QK, routed experts and batch/combiner function bytes match. |
| `numeric-head64` | Only `latent_pv` differs in the three relevant bundles. This executable is the separate numerical fixture. |
| `all-imports` | Two Q2 down instantiations replace the F32-output ones; `experts_combine_half` is added. The routed IQ2 functions and sparse QK/PV functions match `lossless-imports`. |

In the `all-imports` batch bundle, ten other common function hashes differ by
one or two bytes each. Each differing byte is part of the literal in an
`s_add_u32` immediately after `s_getpc_b64`. The literal points to a shifted
read-only address because the new kernel descriptor changes layout. The
recomputed targets contain the same available 4–64 data bytes in both arms;
function lengths and every other code byte match. Those ten differences are
address relocation effects, not separately changed numerical kernels.

The four benchmark executables all return exit0 for `--build-info` with GPU
visibility masked, but print the same historical `build_id`. That field does
not distinguish the gate arms. The SHA256-pinned executable names and the
device-code comparison identify them. The fixed seven original-model
commands also share the same 16K physical IDs, 32K capacity, 2048 chunk and
TG128, as verified in the [static contract](../evidence/glm53-final-gate-static-contract-20261009-r1/receipt.json).
No integration, quality or rate command has run for this r3 gate.

The first command's `--latent-prefill-only` exit policy was also checked
against the frozen fixture source. Every structural/numerical assertion uses
`CHECK`, which exits immediately before the final JSON summary on failure.
Only after all four cases and GPU close complete does the fixture print
`sparse_prefill=true`, `cases=4`, `original_model=false` and return exit1
for `FP64_outside>0`. The runner's narrow summary check can therefore keep
the later model arms diagnostic in that case without relabeling the fixture
as passed. Any other exit1 has no matching final summary and stops the window.
This is source-control-flow evidence, not a GPU result or a quality waiver.

[Bundle hashes](../evidence/glm53-frozen-bundle-diff-r1/receipt.json),
[function-code hashes](../evidence/glm53-frozen-kernel-code-diff-r1/receipt.json),
[PC-relative instruction/data audit](../evidence/glm53-frozen-kernel-code-diff-r1/pc-relative-audit.json),
[masked build-info exits](../evidence/glm53-final-gate-build-id-r1/receipt.json).
