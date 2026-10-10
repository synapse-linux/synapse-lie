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
only a plausible candidate. Four same-host original-model requests have now been collected: two BK4-OFF
controls and two BK4-ON candidates, all using the same physical prompt IDs and
C1 contract. The follow-up control returned to the first control's PP range,
and the repeated candidate returned to normal TG, so the first candidate's
large decode penalty was run variation. Across these one-shot samples, control
PP was 319.77/308.85 tok/s and BK4 PP was 221.96/275.58 tok/s. The mean
prefill duration is 52.14 s for controls and 66.63 s for candidates, but this
is not yet causally explained: the historical trace attributes only0.979 s to
the exact K16384/M4096 shape, and no candidate-side trace isolates it. TTFT
and total time also vary substantially. The result is inconclusive, not a
qualified speedup and not a confirmed causal regression. BK4 remains default
OFF; further GPU measurement should follow a candidate-side shape trace that
can account for the observed prefill gap.
[All static fields](../evidence/glm53-q8-wide-i8-bk4-local-r1/static.json).

| Run | BK4 | PP (tok/s) | TG (tok/s) | Prefill (s) | Decode (s) | TTFT (s) | Total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 control | OFF | 319.77 | 10.277 | 51.237 | 12.455 | 56.764 | 71.920 |
| r1 candidate | ON | 221.96 | 4.898 | 73.815 | 26.132 | 95.781 | 124.117 |
| r3 control repeat | OFF | 308.85 | 9.321 | 53.049 | 13.732 | 116.507 | 132.459 |
| r2 candidate repeat | ON | 275.58 | 10.389 | 59.452 | 12.321 | 69.715 | 84.377 |

The first pair's decode and total-time swings were not reproducible. Mean PP
was314.31 tok/s for controls and248.77 for candidates; mean prefill time was
52.14 s and66.63 s, respectively. Those two samples per arm are insufficient
to claim causality, especially because the saved historical trace attributes
only0.979 s to this exact shape and no candidate-side kernel trace was captured.
The BK4 candidate is therefore inconclusive and remains default OFF. All four
runs used the same 16,384 physical IDs, eight2,048-token chunks and TG128;
all independent closures passed and leases were released. The first failed
control attempt occurred before child start due to missing execute bits and is
excluded from performance data.

The next source review should move to the routed IQ2/Q2 expert sum (18.069 s
in the saved trace) or sparse PV sum (8.056 s). Reopen BK4 only after a
candidate-side shape trace explains why full-request prefill differs by more
than the historical contribution of the exact kernel. The decode path is
unchanged; the original extreme TG delta is run variation. BK4 remains opt-in
and default OFF.
