<!-- SPDX-License-Identifier: MIT -->
# Wide original-Q8 GEMM: per-shape I8 stage trial

Kyojin's pinned ROCm [`hgemm.cu`](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu)
screens GEMM solutions by shape and excludes decode-sized matrices from its
prefill tuning. LIE can apply that policy to its original GGUF Q8_0 kernel
without adopting EXL3 weights or Kyojin's F16 GEMM. The saved 16K LIE trace
attributes 7.374 s to all Q8 dense projections, but this exact K16384/M4096
shape appears in only 12 model tensors, hence 96 expected calls over eight
chunks. The profiler's 384-call grid bucket containing those calls sums
2.548 s of 62.902 s prefill kernel time and also contains other K widths.
Thus even eliminating the entire mixed bucket would save at most 4.05% of
kernel time; this candidate's actual ceiling is lower.
[Catalog and trace calculation](../evidence/glm53-q8-wide-i8-bk4-local-r1/shape-bound.json).

The first offline variant doubled output rows per CTA from128 to256 for only
the K16384/M4096/T>=96 projection. Although the gfx1151 binary compiled,
its code object rose from180 to256 VGPR and introduced36 VGPR spills per lane
plus108 bytes of private segment. It was rejected before a GPU run; its exact
patch and static measurements are retained in
`evidence/glm53-q8-wide-i8-tile256-local-r1/`.

The retained opt-in `LIE_GLM53_Q8_WIDE_I8_BK4` keeps the 128×128 output tile
and the same Q8 weight loader, Q8 activation pack and I8 WMMA arithmetic.
Only the original wide prefill shape uses four 32-element K blocks per LDS
stage instead of two. At K16384 this halves the loop's stage count from256
to128 while preserving the order of each K-block accumulation. Other shapes,
including one-token decode, retain the earlier launch. The option is OFF by
default, requires batched prefill and cannot be combined with the separate
wide-F16 experiment.

The offline ROCm7.2.4/gfx1151 build succeeds. The code object has203 VGPR,
zero spills, zero private segment and36,864 bytes of LDS, versus180/0/0/
18,432 for the current tile. The larger LDS and register footprint may lower
occupancy enough to erase the saved barriers, so this static screen establishes
only a plausible candidate. No GPU numerical, original-model, PP or TG result
exists yet. The frozen local benchmark is SHA256
`9cdd74527ff961f2cef12dedf64b3d4b79d2deea2fa89063843dfc8faee77cd2`.
[All static fields](../evidence/glm53-q8-wide-i8-bk4-local-r1/static.json).

The next GPU priority is a larger stage, particularly the 18.069 s routed
IQ2/Q2 expert sum or 8.056 s sparse PV sum. This BK4 candidate remains
available for a bounded component screen; only a worthwhile component gain
would justify a same-host 16K/TG128 original-model control/candidate pair.
That pair must establish full-array numerical behavior, PP, TG and Q8 dense
kernel attribution before a quality or performance claim. The source remains
an isolated opt-in until then.
