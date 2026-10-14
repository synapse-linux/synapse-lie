<!-- SPDX-License-Identifier: MIT -->
# GLM BF16 eight-token grouping on .155

The original-model 256K kernel trace attributes 224.542 GPU seconds to
`bf16_group`, including 112.122 s in mHC and 82.255 s in index query.
The original four-token kernel reads each BF16 weight once per four input
tokens. An opt-in eight-token variant keeps each token's F32 FMA order and
warp reduction, but issues one weight read per eight tokens. The option
`LIE_GLM53_BF16_GROUP8` is **OFF by default**. When enabled, it dispatches
eight-token groups only for the three observed index projection shapes
`1536×4096`, `4096×128` and `4096×32`; mHC and other shapes retain the
original four-token kernel. Decode uses a separate projection path.

The first whole-BF16 group-8 experiment compiled on masked gfx1151 without
spills. The eight-token body has 18 VGPR, 40 SGPR and 508 static instructions,
versus 20 VGPR, 24 SGPR and 278 instructions for group four. Its short-tail
and full-2048 synthetic numerical fixtures were byte-exact. A two-run ROCm
trace pair was unstable: the first group-8 run also slowed the unmodified
`matrix_vector` kernel fourfold on the largest geometry; a repeat returned
both kernels near the control. The compiled `matrix_vector` function body is
identical between those original two binaries. Those single dispatch timings
do not establish a model speedup.

The more relevant follow-up uses **read-only host-mapped BF16 weights**, as
the model does, and checks the complete output byte-for-byte against the
original per-token GPU projection. Each reported rate is the median of nine
correlated calls after three warmups on one `.155` run per binary. Both
binaries were rebuilt from the same source except for the grouping option.

| BF16 role shape, 2048 tokens | Four-token median | Index-only eight-token median | Latency change |
| --- | ---: | ---: | ---: |
| mHC, 16384×24; original kernel retained | 6.974 ms | 6.932 ms | −0.612%; timing noise, same kernel |
| Index key / pool gate, 4096×128 | 7.871 ms | 7.108 ms | **−9.697%** |
| Index query, 1536×4096 | 52.741 ms | 49.137 ms | **−6.832%** |
| Index weight, 4096×32 | 1.743 ms | 1.811 ms | +3.905% |

The `bf16_group<4>` machine body is byte-identical in both binaries. The
index-only candidate also passed the complete 2048-token HC composition and
ragged lengths 1, 3, 4, 5, 7, 8, 9 and 17 against the original GPU arrays.
All mapped-rate and final numerical commands exited 0; their independent
closures found retired processes, no KFD clients and the original `.155`
lease free. The earlier whole-BF16 group-8 variant remains a saved experiment
and is not the branch's active dispatch.

These are synthetic operators using the same mapping mechanism, not original
GGUF weights or a full model forward. The nine timings within one run do not
give a confidence interval. No new original-model PP/TG gain is claimed;
the last qualified long-context points remain in
[the 256K DPP/cap256 report](GLM53-INDEX-DPP-CAP256-155.md). The index-only
candidate needs a model-level quality and rate gate before it can be promoted.

[Component graph](figures/glm53-bf16-index-group8-155.png),
[all raw timings and hashes](../evidence/glm53-bf16-index-group8-155-20261010-r1/summary.json),
[index-only full numerical receipt](../evidence/glm53-bf16-index-group8-full-numeric-155-20261010-r1/command.stdout),
[index-only ragged numerical receipt](../evidence/glm53-bf16-index-group8-ragged-numeric-155-20261010-r1/command.stdout),
[whole-BF16 static pair](../evidence/glm53-bf16-group8-local-r1/static-pair.json),
[whole-BF16 unchanged-code comparison](../evidence/glm53-bf16-group8-local-r1/code-bodies.json).
