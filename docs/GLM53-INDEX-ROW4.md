<!-- SPDX-License-Identifier: MIT -->
# GLM four-row F32 prefill index candidate

`LIE_GLM53_INDEX_ROW4` is default OFF. It groups four adjacent pooled-key
rows in one 256-thread CTA, retaining the original F32 query, F16 pooled
keys, score layout, 128-product reduction tree, ascending 32-head sum and
radix selector. There is no new quantization or independent model path.
This changes only the batched prefill score kernel; decode retains its own
dispatch. The existing `test_glm53_dsa_gpu --batch-state-only` compares the
whole/split batched output, complete score and selected-ID buffers against
the token-wise control, including causal boundaries and nonfinite inputs.

For each head and lane, four F32 query elements are loaded once and used
against four key rows. Each row still computes
`(p[l]+p[l+64])+(p[l+32]+p[l+96])`, followed by shuffle offsets 16 through 1.
Thread zero accumulates heads in the same order. A partial final group writes
only valid rows. At a 16K frontier with a 2,048-token chunk, the launch-grid
upper bound falls from 8,388,608 to 2,097,152 CTAs per DSA layer. The
logical query-load upper bound falls from 128 GiB to 32 GiB per layer; these
are source counts, **not measured memory traffic or speed**. L1/L2 reuse,
register pressure and four-row serial work may change the actual result.
The compiled gfx1151 row4 kernel uses 43 VGPR and 2,560 bytes LDS per CTA,
versus 18 VGPR and 640 bytes for the one-row wave scorer; neither spills
private bytes. Disabling row-loop unrolling reduced row4 SGPR use from 52
to 40 without changing its 43 VGPR. This occupancy cost makes GPU timing
essential before treating the lower CTA count as a win.

This is a follow-up to the retained [group4 trial](GLM53-INDEX-SCORE-GROUP4.md),
not an untested idea introduced in isolation. Its register variant passed
15 synthetic DSA cases with byte-exact scores/state, but an original-model
run produced no job record after 372 seconds and ended with child exit -9;
there is no rate to compare. That variant held all four heads' query lanes
in registers across a row loop (69 VGPR, 640 B LDS). Its unrun shared-query
alternative used 52 VGPR and 17,024 B LDS. The current layout holds only
one head's query lanes at a time, stages four keys in 2,560 B LDS, and
computes all four row dots before one final block barrier. It uses 43 VGPR,
with two source-level block barriers per CTA rather than up to eight in the
old register row loop. These differences explain why its static resource
profile is better; they do not establish a speedup. The separate
[query4 trial](GLM53-INDEX-QUERY4.md) grouped the other axis and was 8.62%
slower on the original 16K-shaped component, so it is not a performance
reference for this row4 candidate.

The saved scalar 16K trace attributes about 5.03 seconds to index scoring
out of roughly 63 seconds of complete prefill. Even an impossible zero-cost
row4 scorer could save no more than that scorer time at the measured 16K
point. The bounded WMMA scorer has already shown a larger component gain
and a single matched 16K full-model result, though its numerical envelope
is unproved for arbitrary inputs. Row4's main possible role is an exact-F32
fallback or a long-context path if direct timings support it. A full-model
run before a direct same-input component comparison would repeat the old
group4 trial's inconclusive path. [Prior-trial audit](../evidence/glm53-index-row4-prior-trial-audit-r1.json).

With GPU devices masked, CMake configuration and the `lie_glm53_gpu` plus
existing DSA fixture builds exit 0. The first build exited 2 because a HIP
launch macro straddled a preprocessor branch; the second exited 2 because the
control kernel became unused under the new option. Both source defects were
fixed before the successful build. No GPU numerical fixture, original-model
quality run or PP/TG benchmark has run for this candidate. The .155 host
refused SSH on port 22 during preparation. Q2's r4 window then owned the
.157 handover; GLM declared exact non-use and did not stage this candidate.

The initial numerical gate is the existing DSA batch fixture on an admitted
nonperformance GPU. Next compare the one-row and row4 score kernels directly
on identical 16K-shaped inputs before considering an original-model C1
comparison; a 128K-shaped component can then test the scaling hypothesis.
The later [lossless three-arm rate plan](../config/glm53-lossless-rate-157-r3-results.json)
used older SHA-pinned binaries and completed without this row4 option.

The component gate is now an existing-build-tree GPU test target,
`test_glm53_index_row4_gpu`, with 2K-boundary and 16K-shaped cases by default
and an explicit `--128k-component` diagnostic. It uses identical F16 keys,
F32 queries and F32 weights for both kernels, checks every live score byte,
inactive score sentinel and allocation guard, then reports alternating-order
five-sample HIP-event medians. It does not select experts, run a model or
replace `synapse-lie-bench`. Local CMake configure and masked-GPU compilation
pass; **the GPU test has not run**. The first direct build command exited 2
because the preexisting build tree had not been regenerated to add the new
target; configure and rebuild then exited 0. [Fixture preparation](../evidence/glm53-index-row4-component-ready-r1.json).

The fixture compares row4 with the one-row **scalar F32** scorer. The current
canonical 16K control uses a bounded WMMA scorer plus exact refinement, so
winning this component pair would not by itself beat the actual control.
At 128K the index produces 65.0x as many valid score cells as at 16K while
sparse PV query rows grow 9.0x. A canonical long-context stage profile must
first show whether index work dominates enough to justify testing this exact
F32 fallback against the WMMA path; no extra row4 GPU window is scheduled
from the scalar-only component preparation.
[Timer and scaling audit](../config/glm53-16k-timer-long-context-audit.json).

[Local build and source receipt](../evidence/glm53-index-row4-local-r1.json),
[coordination declaration](../config/glm53-non-use-157-halo-q2-core19-r4.json).
