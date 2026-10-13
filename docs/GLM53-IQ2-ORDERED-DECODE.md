<!-- SPDX-License-Identifier: MIT -->
# Ordered packed IQ2 signs for original GLM decode

The selected GLM original-antirez-Q2 decode calls
`mul_mat_vec_q_moe<GGML_TYPE_IQ2_XXS,1>` for routed gate/up. The current
16K profile attributes 1.356 s per 128 output tokens to IQ2 vector kernels.
This experiment adapts LIE's previously measured Qwen Q2
[ordered-sign transfer](Q2-IQ2-SIGNS.md) to that reached GLM specialization.
It changes neither model weights nor the tiled routed prefill implementation.

`LIE_GLM53_IQ2_ORDERED_DECODE` is an opt-in build switch, OFF by default.
The overlay generator verifies the exact pinned Gufo `vecdotq.hpp` SHA256
before replacing only the `vec_dot_iq2_xxs_q8_1` sign expansion and scale
ordering. The original header in `.deps` remains untouched. The parity bit
is reconstructed from the seven stored signs, four signs are expanded at a
time and packed-byte negation replaces per-byte comparisons. An explicit
gfx1151 `v_mul_f32` maintains the Q8/8 then weight-scale product order under
fast-math, following LIE's Q2 ordered-sign component qualification.

The paired GPU-masked Release builds differ only in this option. The
[codegen receipt](../config/glm53-iq2-ordered-decode-codegen-20261013-r1.json)
confirms exactly two changed original-IQ2 decode specializations among 13
shared device functions, with no register spill. The reached one-row IQ2
kernel shrinks from 3,388 to 1,524 device-code bytes and 78 to 39 VGPR;
the four-row IQ2 specialization is compiled but not selected for routed
gate/up. Static code size and register counts are hypotheses, not throughput
or model-quality results. A matched physical16K C1/chunk2048/TG128/cache0
original-model ABBA comparison on `.157` is still required before selecting
the switch for AR TG. PP is an unchanged-path guard; numerical diagnostics
are recorded separately and do not veto a performance candidate.
