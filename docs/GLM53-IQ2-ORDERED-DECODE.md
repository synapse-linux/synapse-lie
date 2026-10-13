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
gate/up. Static code size and register counts were hypotheses, not throughput
or model-quality results. The matched physical16K C1/chunk2048/TG128/cache0
original-model ABBA comparison on `.157` is now complete:

| Request | PP tok/s | AR TG tok/s |
| --- | ---: | ---: |
| Control A | 469.456 | 14.4793 |
| Candidate A | 466.649 | 15.0993 |
| Candidate B | 465.243 | 15.1087 |
| Control B | 466.155 | 14.4772 |
| Aggregate control | **467.800** | **14.4783** |
| Aggregate candidate | **465.945** | **15.1040** |

AR TG rises **4.322%**. Both candidate TG samples exceed both controls.
PP moves **−0.396%**, smaller than the 3.301 tok/s spread between controls;
the tiled prefill path is unchanged. The named Kyojin candidate profile now
selects this switch for decode only, while the global default stays OFF.
This is a two-sample-per-arm 16K result, not a 128K curve or quality
qualification. All runs emitted 128 tokens and finished by length; output
token IDs are not recorded by this core benchmark. The previously qualified
Qwen Q2 component had byte-exact ordered-sign output replay, but GLM
model-level numerical behavior remains a separate diagnostic, not a
performance veto.

All four original-model commands and the independent reviewer exited zero.
The 47 collected artifacts passed hash verification. Strong closure SHA256
is `953e25488b34a42a11ceae5aa2362efb3f4dda7c7fd2565c5b5f28a99d2c5159`;
five-FD release SHA256 is
`5d8adcaedb45ceb5cea116d71c5d6e6f714ad9736fbf0a94dbd09fa86075a213`.
External verification found two empty owned-process scans, empty KFD, free
ports 8000/19880, unchanged model metadata and all five original locks
reacquired and released. No `.157` job or future grant remains.
[Frozen plan](../config/glm53-iq2-ordered-decode-core16k-157-20261013-r1-plan.json),
[result](../config/glm53-iq2-ordered-decode-core16k-157-20261013-r1-results.json).
