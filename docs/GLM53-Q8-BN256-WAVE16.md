<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 BN256 sixteen-wave prefill screen

The current matched GLM-5.3-Flash original-Q2 16K checkpoint is 481.909
prefill tok/s. Its earlier 467.560-tok/s kernel trace attributes 2.293 s to
the two reached original-Q8 BK4 dense shapes and 4.431 s to dense Q8/I8 as a
whole. These timings are prioritization evidence, not a prediction of this
candidate's gain.

Kyojin uses shape-specific tiles to reuse weight fragments over more input
tokens. The [reapplicable source patch](../experiments/glm53-q8-bn256-wave16.patch)
adapts that idea to LIE's original Q8_0 weights and Q8_1 activations: the
existing BK4 prefill kernel keeps 128 output rows and sixteen waves but expands
its token tile from 128 to 256. Both F32 and F16-output BK4 launch grids use
256-token columns. Other matrices and one-token AR decode are untouched. The
patch applies to the currently pinned sixteen-wave candidate; it has not been
enabled in the named profile.

At a 2,048-token chunk, each reached Q8 matrix occupies 34 MiB. The wider
tile needs eight rather than sixteen CTAs per 128-row output block, halving
the **logical** repeated weight reads per projection call from 544 to 272 MiB.
L2 may already satisfy much of that traffic, so these are not measured DRAM
bytes or latency savings. The token GEMM work is unchanged.

The [GPU-masked gfx1151 static receipt](../config/glm53-q8-bn256-wave16-static-20261013-r1.json)
records a successful HIP object compile and `git apply --check`. Against the
BN128 sixteen-wave object, both BN256 outputs use 55,296 rather than 36,864
bytes of LDS per CTA and 196 rather than 162 VGPR per thread, with no reported
private bytes or spills. Static WMMA instructions per wave rise from 32 to 64
while CTA count halves at N=2,048. This geometry may limit resident CTAs or
increase scheduling cost. Neither launch feasibility, output agreement nor
whole-request performance has been measured.

Next, use a frozen original-weight physical-16K C1/chunk2048/TG128/cache0/
no-MTP ABBA comparison on `.157` after the Q2 ownership window closes. Compare
prefill and AR TG from canonical durations and retain any gain only for the
phase it improves. BN128 sixteen-wave remains an independent candidate; the
BN256 screen should determine whether the larger reuse opportunity warrants
integration before spending a second window on wave ownership alone.
