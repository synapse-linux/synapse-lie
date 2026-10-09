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

With GPU devices masked, CMake configuration and the `lie_glm53_gpu` plus
existing DSA fixture builds exit 0. The first build exited 2 because a HIP
launch macro straddled a preprocessor branch; the second exited 2 because the
control kernel became unused under the new option. Both source defects were
fixed before the successful build. No GPU numerical fixture, original-model
quality run or PP/TG benchmark has run for this candidate. The .155 host
continues to refuse SSH on port 22. Q2's r4 window owns the .157 handover;
GLM declared exact non-use and will not stage this candidate there.

The initial numerical gate is the existing DSA batch fixture on an admitted
nonperformance GPU. Only after byte equality would a same-host/same-input
C1 16K comparison and long-context score timing justify promotion. The saved
lossless three-arm rate plan uses older SHA-pinned binaries and is unaffected.

[Local build and source receipt](../evidence/glm53-index-row4-local-r1.json),
[coordination declaration](../config/glm53-non-use-157-halo-q2-core19-r4.json).
