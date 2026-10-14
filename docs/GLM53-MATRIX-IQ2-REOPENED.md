<!-- SPDX-License-Identifier: MIT -->
# GLM original Q2: reopened matrix paths and IQ2 pipeline

## Matched .157 comparison — 2026-10-10 UTC

The same saved parent and combined candidate now complete a fresh `.157`
comparison at both canonical contexts. Prefill rises **41.926% at 16K**
and **25.020% at 128K** in these single ordered samples. Decode is effectively
unchanged. No binary is rebuilt, no original weight is converted, and no
input, chunk, sampling or cache parameter changes between paired arms.

| Physical prompt | Arm | PP tok/s | PP change | TG tok/s | TG change |
|---|---|---:|---:|---:|---:|
| 16,384 | Saved DPP/cap256 parent | 261.576908 | — | 11.818735 | — |
| 16,384 | BF16 + router + IQ2 | 371.246854 | +41.926% | 11.821458 | +0.023% |
| 131,072 | Saved DPP/cap256 parent | 264.387137 | — | 10.131333 | — |
| 131,072 | BF16 + router + IQ2 | 330.536629 | +25.020% | 10.132857 | +0.015% |

All four requests use the existing `synapse-lie-bench --suite core`, C1,
TG128, cache off, no warmup and one repetition. The 16K request has eight
full 2048-token chunks and capacity 32768; 128K has 64 full chunks and
capacity 131200. Both physical-ID files are identical to the `.155` series.
The parent executable SHA256 starts `6caffe506d30`; the combination starts
`792024112538`. The execution order is parent16K, candidate16K, parent128K,
candidate128K. These are two context points, not a complete context curve.

| Prompt / arm | PP seconds | TG seconds | First token seconds | Complete job seconds | Outside PP/TG seconds |
|---|---:|---:|---:|---:|---:|
| 16K parent | 62.635498 | 10.830262 | 234.469866 | 245.976265 | 172.510505 |
| 16K candidate | 44.132361 | 10.827767 | 46.217861 | 57.746051 | 2.785924 |
| 128K parent | 495.757856 | 12.634073 | 504.436955 | 517.758591 | 9.366661 |
| 128K candidate | 396.543041 | 12.632173 | 402.641778 | 415.970978 | 6.795764 |

The measured prefill savings are 18.503 seconds at 16K and 99.215 seconds
at 128K. The first parent also has a 172.511-second residual outside the
executor PP/TG timers. A read-only observation records 95,600,324,608 bytes
read from storage by that process. Readiness itself takes only 0.206 seconds;
the large residual belongs to the first request after readiness. It is not
added to the kernel speedup, and the entire residual is not attributed to a
single operation without a trace. No cache flush or warming request is added.

Each of the four runs reproduces all 128 output IDs from its own `.155`
counterpart. Parent and candidate differ from each other at zero-based
positions 19 (16K) and 47 (128K), consistently on both machines. The
independent reviewer checks the input IDs, counts, timing contract and file
hashes; it does not use sequence equality as a task-quality oracle. This is
an observed reproducibility result for these inputs, not universal
determinism or a scored-task quality result. Matrix options remain default
OFF, with final application-quality qualification still open.

![Canonical prefill and decode samples on .157](figures/glm53-matrix-iq2-reopened-157.png)

[PNG](figures/glm53-matrix-iq2-reopened-157.png),
[SVG](figures/glm53-matrix-iq2-reopened-157.svg),
[CSV with all timing values](figures/glm53-matrix-iq2-reopened-157.csv),
[full results, output IDs and hashes](../config/glm53-matrix-iq2-157-20261010-r1-results.json),
[frozen four-command plan](../config/glm53-matrix-iq2-157-20261010-r1-plan.json).

The four benchmark commands, four masked input preflights and independent
review exit 0. All 55 collected artifact hashes are verified locally. Two
external scans verify retired workload and keeper process groups, empty KFD,
unchanged original model metadata, free ports 8000/19880 and all five original
lease identities released. Peak observed CPU temperature is 89.25 °C.
Three final notices are queued with exit 0. No `.157` job or future grant
remains. [External closure](../evidence/glm53-matrix-iq2-157-20261010-r1/external-closure.json).

## Earlier .155 screen

On 2026-10-10, the owner-reserved `.155` completed four canonical 16K
requests using the original antirez model. The BF16/router matrix paths
remain useful performance candidates after the quality-audit correction.
Combining them with the new IQ2 wave pipeline measures **274.629 PP tok/s**,
versus **196.370** for the saved current DPP/cap256 parent. This is a
**39.853% observed difference in one ordered sample per arm**, not a
statistical speedup or a task-quality qualification. `.157` was not used
for this earlier series.

## Fixed comparison

Every arm uses `synapse-lie-bench --suite core`, the same 16,384 physical
token IDs, eight complete 2048-token chunks, capacity 32768, C1 greedy AR,
TG128, cache off, no warmup and one repetition. There is no HTTP, profiler,
forced token, padding, EOS override, weight conversion or new precision
format. The input's little-endian ID SHA256 is
`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`.

| Arm, in execution order | Executable SHA prefix | PP seconds | PP tok/s | Change from parent | TG seconds | TG tok/s |
|---|---|---:|---:|---:|---:|---:|
| Saved DPP/cap256 parent | `6caffe50` | 83.434209 | 196.370291 | — | 12.835812 | 9.972100 |
| IQ2 wave pipeline only | `2f30dc5f` | 81.297125 | 201.532343 | +2.629% | 12.895481 | 9.925957 |
| BF16 + router matrix only | `5b61a14c` | 62.967587 | 260.197361 | +32.503% | 12.860845 | 9.952690 |
| BF16 + router + IQ2 pipeline | `79202411` | 59.658678 | 274.628950 | +39.853% | 12.427049 | 10.300112 |

The combination is 5.546% above the matrix-only sample. The smaller IQ2-only
and decode differences remain susceptible to run-order and machine drift.
No separate BF16-versus-router gain can be inferred from the combined matrix
arm. Each request returns all 128 tokens and finishes by length.

| Arm | First token seconds | Complete job seconds |
|---|---:|---:|
| Parent | 142.055663 | 157.042963 |
| IQ2 | 87.246471 | 102.645077 |
| Matrix | 68.402388 | 83.751952 |
| Matrix + IQ2 | 65.237954 | 80.309419 |

All timers are retained. The first parent has a much larger duration outside
executor PP/TG. No amount is subtracted and the whole-wall difference is not
attributed to the kernel changes. Startup/page residency was not equalized;
there is no repeated-control confidence interval.

## Existing canonical 128K point

The same combined executable completes 131,072 unchanged physical IDs,
64 full chunks of 2048, capacity 131200 and all 128 generated tokens. Only
the new candidate runs; the same-host DPP/cap256 parent is retained from
02:17 UTC, while the candidate completes at 06:09 UTC. This four-hour gap
limits causal attribution. Both requests use the same physical IDs and
core benchmark. The runtime timeout is shorter for the candidate, but no
timeout occurs and the complete workload is unchanged.

| Metric | Historical parent | Matrix + IQ2 | Observed change |
|---|---:|---:|---:|
| Prefill seconds | 672.400955 | 544.773357 | -18.981% |
| Prefill tok/s | 194.931311 | 240.599138 | +23.428% |
| Decode seconds | 14.971783 | 15.550258 | +3.864% |
| Decode tok/s | 8.549416 | 8.231375 | -3.720% |
| First token seconds | 677.861383 | 550.335804 | — |
| Complete job seconds | 694.917074 | 568.416245 | — |

The generated sequences first differ at zero-based position 47; task quality
remains unassessed. This point supports further prefill work and establishes
no decode improvement. It is a single high-context point, not a complete
context curve. The candidate exits 0 with CPU peak 95.625 °C, unchanged
model stat identity and independent closure at 06:10:31 UTC.

![Canonical prefill and decode samples on .155](figures/glm53-matrix-iq2-reopened-155.png)

[PNG](figures/glm53-matrix-iq2-reopened-155.png),
[SVG](figures/glm53-matrix-iq2-reopened-155.svg),
[CSV](figures/glm53-matrix-iq2-reopened-155.csv),
[complete results, output IDs and raw-evidence hashes](../config/glm53-matrix-iq2-reopened-20261010-r1-results.json).

## What actually changes

The IQ2 arm replaces only the saved routed GPU archive. Its paired BN64
gate/up body alternates two activation banks and uses wave-private weight
synchronization. It retains original weight decoding, product accumulation
order and SwiGLU. At K4096, the loop has 64 block barriers plus one final
barrier instead of 128; epilogue synchronization is unchanged. The affected
body uses 97 VGPR versus 96, with zero private scratch. This is an adaptation
of the pinned native Kyojin GLM pipeline, not its EXL3 weight reader.
[Source, relevant operator checks and import boundary](GLM53-IQ2-WAVE-PIPELINE.md).

The matrix-only arm recompiles only the C17 session object with the existing
`LIE_GLM53_BF16_MATRIX` and `LIE_GLM53_ROUTER_MATRIX` options. All saved GPU
archives are reused unchanged. BF16 projections and the F32 router enter
their compensated WMMA kernels only in PREFILL. The generic build still
defaults both options OFF. The combination links that same session object
with the IQ2 archive; it introduces no additional compilation or algorithm.
The generic provider/build strings are inherited from the saved provider;
the complete executable and linked-input hashes identify each experiment.

DECODE dispatch and reactive scheduling are unchanged. Matrix runs have a
different continuation, so decode routing after divergence is not an
identical workload. The observed 10.300 TG does not establish a decode
optimization. These measurements do not establish a reactive speedup.

## Numerical evidence and quality

The new IQ2 T1024/T2048 operator cases pass unchanged checks, including
complete fused-versus-separate middle buffers, sampled independent FP64
dots, guard regions, routing and finiteness. Existing matrix operator
qualifications are reused; they are not rerun on every performance change.
The IQ2-only request produces the same 128 IDs as the parent. Both matrix
arms produce the same 128 IDs as each other and first differ from the parent
at zero-based position 19. No full-F32 frontier comparison was added to these
uninstrumented rate runs.

Original weights are unchanged, but the matrix summation order differs.
The changed greedy sequence is neither a task-quality failure nor a pass.
Task quality remains **unassessed**, under the
[corrected evaluation policy](GLM53-QUALITY-AUDIT.md). Final integration and
scored-task checks remain separate from this import/performance screen.

## Remaining useful ports

The now-reviewed native Kyojin MoE body exposes more than the legacy Qwen
caller considered in the first audit. In particular, two output tiles per
wave reuse each activation fragment for two products. LIE currently has
one output tile per wave in the paired IQ2 body. A two-tile port needs
matching gate/up row addressing and an epilogue that retains coalesced
stores; merely increasing BM or removing its assertion is incorrect.
Additional registers and LDS must be measured, not assumed to be free.

Kyojin's larger expert-token tile can avoid decoding the same weights twice
for skewed 65–128-row buckets. LIE's existing 64-row tile is already a good
fit for many buckets at 2048 input tokens and top8/288 experts. Therefore
the next shape decision should use actual bucket occupancy. An internal
expert tile does not change the canonical 2048-token prefill chunk.

The block-16 KDA and fast-exp candidates remain available with their earlier
numerical evidence. Their incremental value must be measured on this new
parent, without discarding them merely for a changed continuation. The new
matrix path also changes the bottleneck proportions, so the old 256K trace
must not be presented as a profile of this combination.

All five new original-model commands and independent closures exit 0; owned processes
are retired, collections verified, model stat identities unchanged and the
original `.155` lease released. Frozen plans, command logs, full benchmark
records and hashes are retained in the corresponding local `evidence/`
directories. No saved control is rebuilt and no binary is deployed.
Two saved host layout-contract checks also pass in normal and ASan/UBSan
builds, with GPU visibility masked and leak detection disabled in the latter.
Those checks do not exercise the new HIP body; its evidence is the two
GPU operator cases and the original-model runs above.
