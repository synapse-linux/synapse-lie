<!-- SPDX-License-Identifier: MIT -->
# GLM final source-import gate: frozen-binary scope

The later [same-host .155 functional gate](GLM53-FUNCTIONAL-155.md) found both
lossless arms byte-exact and the F16 Q2 all-imports arm divergent. The audit
below records the earlier static state of the frozen binaries.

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

The C17 call graph makes the changed prefill paths reachable for this exact
16K workload. The session creates a 2048-token batch plan, so it submits eight
full chunks. Eleven of the 45 trunk layers (`layer % 4 == 3`) enter DSA in
each chunk. The first chunk at position 0 uses dense MHA. The seven chunks at
positions 2048–14336 satisfy the sparse eligibility predicate and call
`lie_glm53_gpu_latent_prefill`, then the HIP QK/PV launcher. This gives 77
sparse layer/chunk visits. Each is sliced into 32 groups of 64 tokens, hence
2464 PV kernel launches in the source path. `lossless-head64` changes each PV
grid from two 256-thread head blocks per token to one 512-thread head block;
it does not remove the QK pass or reduce the number of PV launches. Reusing
the gathered value tile across all 64 heads is therefore a plausible local
gain, not evidence of a whole-prefill gain.

All eight chunks also enter the compact routed expert call in each of the 42
trunk layers after the first three: 336 layer/chunk visits. The binding checks
require original IQ2_XXS gate/up and Q2_K down tensors. At 2048 tokens with
top-8 routing, the route plan selects the 64-row paired IQ2 tile and 48-row
Q2 down tile. The `all-imports` F16 Q2 producer is paired with the F16-reading
ordered combiner in the same batched prefill path. It changes one rounding
boundary, so full-F32 frontier and generated-ID checks are necessary even
though the source still sums slots in order. Token-by-token decode enters
`decode_experts` and single-token latent attention instead of these batched
prefill kernels. The gate's TG arm can reveal a changed state carried from
prefill; it does not test a new decode kernel.

These are source-route deductions under successful original-model loading and
normal chunk admission. They do not prove runtime dispatch, numerical
equivalence or a measured speedup; those are the purposes of the frozen gate.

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
