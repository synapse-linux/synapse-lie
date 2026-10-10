<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash Q2: kernel profile at 256K on .155

One diagnostic-only ROCm kernel trace used the frozen `lossless-head64`
executable SHA256 `039086e3…`, original antirez Q2 GGUF, exactly 262,144
physical input IDs, 128 greedy output IDs, C1, 2K chunks and cache off. The
profiled request and the separate canonical 256K request generated **identical
128 output IDs**. Command, independent review and strong closure exit 0; the
original lease is free, KFD empty and model stat unchanged. The profiled run
reported 172.373 PP / 6.235 TG tok/s, but these callback-affected rates are
**not** the performance curve. The canonical unprofiled point remains
**159.703 PP / 6.394 TG tok/s** on `.155`.

![256K GLM kernel time by prompt depth and family](figures/glm53-256k-kernel-profile.png)

From the first prefill embedding kernel to the first decode embedding kernel,
the GPU span is 1,520.786 s. The union of kernel intervals occupies
1,514.753 s (**99.603%**); 6.033 s is not covered by a kernel. This excludes
model registration and does not attribute the gaps to the CPU or reactive
scheduler. The executor prefill timer differs from the traced GPU span by
only 4.907 ms. For this single C1 request, scheduling away all observed
GPU gaps would have a strict 0.397% span ceiling.

| Prefill kernel family | GPU seconds | Share of kernel sum |
| --- | ---: | ---: |
| Original BF16 groups | 224.542 | 14.82% |
| Flash KDA | 194.347 | 12.83% |
| Routed IQ2 paired F16 | 152.109 | 10.04% |
| DSA index exact refinement | 119.726 | 7.90% |
| Routed Q2 scaled F16 | 116.784 | 7.71% |
| Original F32 router groups | 103.714 | 6.85% |
| Qwen dense Q8 I8 WMMA | 96.987 | 6.40% |
| Sparse WMMA PV | 94.023 | 6.21% |
| DSA index WMMA scores | 86.098 | 5.68% |
| Sparse WMMA QK | 67.663 | 4.47% |

The [BF16 source-role attribution](GLM53-BF16-ROLE-TRACE.md) separates the
224.542-second grouped kernel into 112.122 seconds of mHC, 82.255 seconds of
index query and 30.165 seconds of the other index roles. Its BF16 total
falls slightly between the two 128K halves, so it does not explain the
long-context slope in this request.

The full index path costs **236.685 s (15.625%)** of the 1,514.753 s
prefill kernel sum. Its preview plus final top-k selection costs only
**19.892 s**. Even a zero-time replacement for both selectors would save at
most **1.308%** of the traced prefill GPU span. The hierarchical selector
design is therefore a lower priority than score generation and exact
refinement. The current binary uses the scalar `key_max` launch at every
depth; the optional parts-plus-merge source branch is not active. The trace
does not count radix iterations, so it cannot estimate the selector's
actual score reread count.

The first 64 chunks (through 128K) accumulate 718.966 s of kernels; the
last 64 accumulate 795.787 s, a **76.821 s** increase within this profiled
request. Index kernels grow from **71.698 to 164.987 s**. In that growth,
WMMA scoring adds 42.856 s and exact refinement adds 33.882 s; together
their 76.738 s increase is almost the entire total-kernel difference, with
other families increasing and decreasing. This is phase accounting, not a
claim that an isolated edit will save 76.738 s. The index reader verified
all 1,397 launches of each score/refinement/selector phase and the expected
15/16/32/64 sparse chunks in resident-8K/16K/32K/streaming top-k modes.

The next high-context optimization should target the **WMMA score and exact
F32 refinement** paths while preserving original score order and selected
IDs. For absolute prefill throughput, BF16 groups, KDA and routed experts
have larger whole-run costs. Existing default-OFF BF16/router matrix and
Kyojin KDA candidates reduced some 16K kernel times, but their model outputs
diverged; they need an independent quality decision before promotion. Q8
already uses native AMD integer WMMA here, and its 96.987 s is not the main
long-context slope. A separate model-level Q8 placement experiment found no
consistent kernel benefit from copying the mapped weights.
The later [exact F32 router group8 component](GLM53-DIRECT-F32-GROUP8.md)
failed its rechecked performance screen despite byte-exact output; its
apparent first-control gain was temporal drift. The later
[cap128 exact-refinement model screen](GLM53-INDEX-REFINE-CAP128-155.md)
also failed to exceed either saved cap256 prefill point. Neither result
changes the measured need to optimize index score generation at high depth.
An [offline LDS key-tile variant](GLM53-INDEX-SCORE-LDSKEY.md) increased
the scorer's VGPR count from 247 to 254 and added 4 KiB LDS; it was stopped
before GPU measurement.

This is one original-model profiled run, not a variance study, server test,
MTP test or long-context quality oracle. Its raw 189,350,048-byte kernel CSV
is retained locally and archived losslessly as a verified 17,889,049-byte
zstd file; the archive is committed so this analysis can be reproduced after
checkout. The first depth-reader attempt exited 1 because it assumed the
optional parallel key-max branch; its failure is retained. The corrected
reader accepts and verifies both scalar and split source configurations,
passes focused tests and reads this trace with exit 0.

[Frozen plan](../config/glm53-profile-256k-155-20261010-r1-plan.json),
[analysis receipt](../evidence/glm53-profile-256k-155-20261010-r1/analysis-receipt.json),
[stage report](../evidence/glm53-profile-256k-155-20261010-r1/stage-review.json),
[depth report](../evidence/glm53-profile-256k-155-20261010-r1/index-depth-review.json),
[raw-trace archive](../evidence/glm53-profile-256k-155-20261010-r1-archive/receipt.json),
[independent closure](../evidence/glm53-profile-256k-155-20261010-r1/strong-closure.json),
[canonical 256K rate](../evidence/glm53-long-256k-155-20261010-r1/review.json).
