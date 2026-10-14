<!-- SPDX-License-Identifier: MIT -->
# Sparse PV normalization reuse: local candidate

The saved original-format 16K GLM trace attributes 3.169 seconds to sparse
QK and 8.056 seconds to sparse PV, across 2,464 calls of each. QK currently
computes exponentials to form a denominator relative to its running maximum.
PV then computes exponentials of the same scores relative to the final
maximum, rounds each probability to F16, and performs WMMA PV. The
denominator calculation is duplicated across the two passes.
The two-pass schedule follows the pinned Kyojin review; this denominator
placement is a first-party LIE experiment, with no Kyojin code imported.

`LIE_GLM53_PV_SUM_IN_PV` is a default-OFF, PREFILL-only experiment in LIE's
existing two-pass path. QK still writes every original score and final F32
maximum, but omits its exponential denominator. PV sums its existing F32
exponentials in 16-key groups before rounding them to F16 for WMMA. The
output divides by that new F32 sum. The numerical reduction order changes;
there is **no** claim of exact logits, model quality or faster execution.
Original antirez model bytes, state layout, scratch bounds, token IDs, QK
matrix arithmetic and DECODE remain unchanged. The C17 option requires
explicit batched prefill.

Local ROCm gfx1151 compiles of the original, disabled and enabled bodies all
exit 0. The disabled QK and PV instruction streams equal the saved original
source exactly. The CMake-wired HIP library and existing numerical fixture
build offline with exit 0. A focused host layout test passes 1/1; no GPU
fixture, original model or performance test has run.

| gfx1151 kernel | Disabled | Candidate |
|---|---:|---:|
| QK VGPR / LDS bytes / private bytes | 104 / 23,296 / 0 | 103 / 23,296 / 0 |
| QK static instructions / `v_exp_f32` | 423 / 9 | 402 / 0 |
| PV VGPR / LDS bytes / private bytes | 136 / 26,112 / 0 | 141 / 26,240 / 0 |
| PV static instructions / `ds_bpermute` | 2,212 / 0 | 2,265 / 4 |

Static instructions are not dynamic timing. PV gains a 16-lane reduction and
five VGPRs; they could outweigh the removed QK exponential work. No spill is
reported in either compiled candidate kernel. The prior 3.169-second QK
stage is an upper bound on any whole-prefill saving from its elimination,
before any PV cost. The next qualification is the already-existing
`test_glm53_numeric_gpu --latent-prefill-only`, frozen at SHA256
`319d8f4cad6fa7beef24c1206bd6270b3128ddf3726a259c40241fa168ef06d8`.
It covers four sparse geometries against its unchanged independent reference
and tolerances. Only after that passes would a matched original-model
16K/TG128 PP/TG test be useful. `.157` remains unavailable to GLM for the
exact Core-19 build window; the frozen fixture is not a GPU admission.

A separate CPU reduction-order screen uses 244 deterministic score cases,
including lengths 2048/2051, ties and large score ranges. Against a
double-precision sum its largest relative denominator errors are
`2.33e-7` for the previous online QK reduction and `5.81e-7` for the PV
variant. This checks the proposed grouping, not gfx1151 `__expf`, attention
outputs or model quality. A read-only SSH check of `.155` returned connection
refused, so the GPU fixture remains unexecuted there.

[Local static evidence](../evidence/glm53-pv-sum-in-pv-local-r1/static.json),
[CPU screen](../evidence/glm53-pv-sum-in-pv-local-r1/denominator-oracle.json),
[.155 connectivity record](../evidence/glm53-pv-sum-in-pv-local-r1/remote-155-check.json),
[next-window contract](../config/glm53-kyojin-next-window-preparation.json).
