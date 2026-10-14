<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash Q2: exact-index candidates at 128K on .155

The original antirez Q2 model completed the same 131,072 physical input IDs,
2K prefill chunks, C1/cache-off and TG128 as the canonical `.155` point. This
separate binary adds a candidate-count GPU scan and one CPU read per sparse
DSA layer. Its 128 generated IDs match the canonical run, but its measured
179.910 PP / 8.178 TG tok/s are **diagnostic only**. Canonical throughput
remains **183.666 PP / 8.380 TG tok/s**. No `.157` resources were used.

All 693 expected records (63 sparse chunks × 11 DSA layers) passed exact
position/layer, live-row and count-range checks. Across them, the current
bounded-WMMA threshold sends **1,373,012,985 of 23,616,198,144 visible score
rows (5.814%)** through original-order F32 refinement. Rank-512 selection
alone requires 726,663,168 rows; the other 646,349,817 are 47.075% of the
current exact rescoring count. There were no `-Inf` cutoff queries. The 490
all-passing queries are confined to the first 16K window, where the visible
row count begins at 512; they do not signal a nonfinite fallback.

![Candidate fraction and F32 rescoring by prompt depth](figures/glm53-128k-index-candidates.png)

| 16K window end | Passing / visible | Average F32 rows per query |
| ---: | ---: | ---: |
| 16K | 32.734% | 754 |
| 32K | 14.064% | 864 |
| 48K | 9.081% | 930 |
| 64K | 6.791% | 974 |
| 80K | 5.455% | 1,005 |
| 96K | 4.621% | 1,041 |
| 112K | 3.971% | 1,057 |
| 128K | 3.539% | 1,087 |

The final 2K chunk alone averages about 1,075 passing rows per query, or
3.307% of its visible rows. The absolute candidate count still grows with
depth even while its fraction falls. Tightening the threshold could remove
at most the excess above 512 under this two-stage selection scheme; it would
still scan every approximate score and its gfx1151 WMMA error envelope needs
an independent numerical guarantee. The rank-512 floor makes a pure cutoff
change less promising than changing how those candidates are scanned and
scored.

The already implemented, default-OFF 256-CTA refinement grid was tested once
against the 1,024-CTA grid on identical 128K-shaped synthetic buffers. All
resulting F32 score bytes match. With 5.658% passing rows, the paired median
fell from **0.408059 to 0.363172 ms** (11.000% lower latency). With a
full-rescore fallback, it rose from **0.230279 to 0.273622 ms** (18.822%
higher). The model's last-window candidate fraction is lower than the first
fixture and far from the fallback. That suggests a possible gain on this
prompt but does not establish a model-level speedup or safe general dispatch.
If the 11% component saving applied to every one of the 119.726 s of exact
refinement measured in the separate 256K trace, it would amount to about
13.17 s, or 0.866% of that trace's prefill GPU span. This is an illustrative
cross-run calculation, not a measured or maximum model gain. The option
remains OFF while larger BF16, KDA, expert and index-scoring costs are
investigated. A conditional fallback-safe policy would require another
measured design, not an unconditional cap change.

The first 26-query synthetic counter fixture exited 2 before any kernel:
the command sandbox hid `/dev/kfd`. The run was independently closed and the
error retained. Its SHA-frozen retry with device access exited 0; the
original-model diagnostic and paired component also exited 0. Each scope
released its original lease and independently verified no owned process,
group or KFD client remained. The original model's six-field file identity
was unchanged. One prompt and one paired component sample do not establish
variance, full F32-state equality or independent task quality.

[Machine-readable analysis](../evidence/glm53-index-candidates-128k-155-20261010-r1/analysis.json),
[depth report](../evidence/glm53-index-candidate-count-model128k-155-20261010-r1/candidate-review.json),
[model output review](../evidence/glm53-index-candidate-count-model128k-155-20261010-r1/review.json),
[paired component output](../evidence/glm53-index-refine-cap-paired-155-20261010-r1/command.stdout),
[model strong closure](../evidence/glm53-index-candidate-count-model128k-155-20261010-r1/strong-closure.json),
[paired strong closure](../evidence/glm53-index-refine-cap-paired-155-20261010-r1/strong-closure.json),
[original failed fixture](../evidence/glm53-index-candidate-count-functional-155-20261010-r1/command.stderr).
