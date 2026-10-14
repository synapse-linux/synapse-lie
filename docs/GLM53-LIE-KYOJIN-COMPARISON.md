<!-- SPDX-License-Identifier: MIT -->
# Original GLM-5.3-Flash: LIE and Kyojin execution comparison

This is a source and saved-trace comparison, not a matched Kyojin-versus-LIE
benchmark. LIE serves the original antirez GGUF (96,505,816,384 stored bytes)
through its C17 session and original-format HIP kernels. Kyojin publishes an
EXL3 GLM pack of 99.73 GB. Its [official model card](https://huggingface.co/yamz-labs/GLM-5.3-Flash-EXL3-Yamz)
describes a 2.05-bpw base with expert layers 29–44 taken from a 3.05-bpw
pack, not a uniform three-bit model. The stored sizes differ by only about 3.34%; they
do **not** establish equal memory traffic, arithmetic, quality, warmup or GPU
residency. Sixteen Kyojin expert layers have a different bit allocation from
the 2.05-bpw base; no same-size GGUF quality comparison is published on its
model card. A change from two to three bits does not multiply execution time by
three. A packed value can fit in a 32-bit register in either representation;
throughput still depends on extraction and sign/scale instructions, the
dequantized WMMA operand type, register pressure and spills, tiling, occupancy,
weight reuse and memory transactions. In LIE's actual IQ2 path, for example,
each 256-value superblock is 66 bytes and needs codebook/sign lookup and scale
work; its Q2_K path is 84 bytes per 256 values with affine scales. These are
different operations despite both using ordinary word-sized registers.

## What the reported rates do and do not compare

| Item | LIE saved original-weight run | Kyojin published GLM |
|---|---|---|
| Prefill | Latest `.157` same-window C1: **261.577→371.247 tok/s at 16K** and **264.387→330.537 at 128K**, saved DPP/cap256 parent versus BF16/router/IQ2 candidate; one ordered sample per arm and context, full 2,048-token chunks, cache off | **634 tok/s at 8K**, **637 at 32K**, then 613/589/567 at 64K/128K/256K; cold prompts after one discarded 8K request and engine-reported steady-state rates |
| Decode | **11.819→11.821 tok/s at 16K**, **10.131→10.133 at 128K**, 128 greedy autoregressive tokens; decode dispatch unchanged and no GLM MTP inference | **30–32 tok/s by context**, speculative MTP enabled, 256 tokens and server counters |
| Weights and code | Original antirez GGUF; paired LIE arms use identical physical-ID files at each context, 16K JSON SHA256 `86372469…` and 128K `c28c9f84…`; candidate task quality unassessed | Published mixed-bpw EXL3 pack; figures name source commit `39dc956`, whereas this source review pins `9b43d671640f227277dad68002679f9857aba336` |

The published 634–637 versus 371.247 numbers are an approximately 1.71x
**indicative reported-rate difference**, not a controlled speedup measurement.
The earlier LIE lossless head64 sample was 284.971; it is retained separately
and is not the parent of the new paired matrix comparison. Kyojin has
no published 16K point for this series, and Kyojin prompt IDs, pack, machine
state, source revision, warmup and measurement phase are not paired with LIE.
Its own notes
say first-launch GLM prefill is 200–240 tok/s while dense GEMM solutions are
being tuned and later reaches the published rates. That first-launch timer
includes one-time solution selection; it is not an untuned steady-kernel
throughput estimate. The decode rates cannot be
divided into a trunk-kernel speedup because LIE is one-token autoregressive
and Kyojin verifies multiple MTP draft tokens per trunk forward. Kyojin's
separate 24.6-to-47.3 tok/s width sweep concerns **Qwen3.8**, not GLM, and
cannot supply a missing plain-decode GLM baseline.
[The GLM MTP boundary audit](GLM53-MTP-DECODE-BOUND.md) inventories its
embedded layer, shows why the current final-logit prefill cannot verify a
partial accepted burst, and bounds the conditional accepted-token count
needed to approach 30–32 tokens/s.

Sources: [Kyojin benchmark and method](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/doc/benchmarks.md),
[Kyojin figure revision](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/doc/figures.json),
[Kyojin Qwen-only decode sweep](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/README.strix-halo.md#cost-of-verify-width--and-why-single-stream-stops-near-47),
[LIE .157 current comparison](../config/glm53-matrix-iq2-157-20261010-r1-results.json),
[earlier lossless comparison](../config/glm53-lossless-rate-157-r3-results.json),
[earlier .157 control](GLM53-ROUTED-FAST-SWIGLU.md),
[source/archive pin and hashes](../config/glm53-kyojin-audit.json),
[LIE .157 input plan](../config/glm53-kyojin-fast-swiglu-20261009-r2-plan.json),
[LIE .155 input plan](../config/glm53-index-wmma-bound-model16k-155-r2-plan.json).

There is a provenance limit between Kyojin sources and measurements. Its
[benchmark page](https://github.com/Yamz-Labs/kyojin/blob/main/doc/benchmarks.md)
says the current 634/637 series was measured from public code at the figure
commit. The [official pack card](https://huggingface.co/yamz-labs/GLM-5.3-Flash-EXL3-Yamz)
describes its separate 580/584 served series as development builds and says
the published tree differed in the MoE prefill kernel and quantizer files.
These statements concern different published series; the card's warning
cannot be silently transferred to the 634/637 series, but neither series
identifies the pinned `9b43…` source reviewed here as its measured binary.
Thus a Kyojin source feature is a test hypothesis for LIE, not an established
share of the measured gap.

## Where LIE spends the time

The latest full-profile `.157` binary was measured at 16K in
[`glm53-oct11-profile-core16k-157-20261012-r4`](../config/glm53-oct11-profile-core16k-157-20261012-r4-results.json).
It reports executor phase timers, but **does not contain a per-kernel or
per-family trace**. Its current cost breakdown is therefore:

| Measurement on the 428.6-tok/s binary | Value |
|---|---:|
| Physical prompt | 16,384 tokens, eight 2,048-token calls |
| Mean executor prefill time | 38.213 s |
| Median executor prefill time | 38.227 s |
| Sample range | 38.124–38.274 s |
| Aggregate executor prefill rate | 428.757 tok/s |
| Time required for 600 tok/s on this prompt | 27.307 s |
| Remaining reduction to reach 600 | 10.906 s (28.5% of current prefill time) |

All four samples use the same original Q2 physical IDs, C1, context capacity
16,512, chunk 2,048, TG128, cache off and zero warmups. Source commit is
`59e8845b8c97e636799dd9386f9450ba4cb9d53d`; binary SHA256 is
`4d3f894350d19593bd2186a89f7e15ba2d7249e4973f1200b276182f3774e45c`.
`GPU_SCOPES=ON` in the build does not mean per-kernel costs were recorded:
the saved request records contain only whole-prefill and whole-decode
durations. The current family costs cannot be reconstructed from them or by
scaling the older trace.

The only saved detailed 16K stage trace for the earlier WMMA-index candidate
is from `.155`, not the latest `.157` four-request matrix comparison. It uses the same physical
16K IDs as its own `.155` scalar comparator **and the `.157` arms**, with
the 8 x 2,048/TG128/cache-off contract, but an experimental scorer and a
different host. Its same-binary repeat gives 259.881 prefill tok/s, with
62.902 seconds of GPU kernel activity in a 63.042-second GPU span; measured
gap is 0.140 seconds. The 28,775 prefill GPU calls are real, but host-side
reactive scheduling or HTTP changes cannot remove the occupied GPU time in
this C1 run. These are **costs**, not removable savings.

| LIE prefill family, saved candidate | GPU seconds | Share of kernel time | Connected implementation |
|---|---:|---:|---|
| Routed IQ2 gate/up plus Q2_K down | 18.068 | 28.7% | Original-format, GPU-grouped compact expert assignments and paired gate/up matrix tiles |
| Sparse DSA value pass (PV) | 8.056 | 12.8% | Two-pass WMMA attention, F32 stats/output |
| Dense Q8_0 I8 projections | 7.374 | 11.7% | Owned Qwen-style Q8 activation pack and I8 matrix path |
| Chunk KDA | 6.533 | 10.4% | Native chunk recurrence plus LIE preparation/state/history |
| Q4_K matrices | 3.939 | 6.3% | Original-format matrix reader |
| Sparse DSA score pass (QK) | 3.169 | 5.0% | Already vectorized 16-byte F16 tile loads |
| mHC and normalization | 3.061 | 4.9% | C17 graph with separate numerical kernels |
| Index scorer, query pack, refinement, selection | 2.698 | 4.3% | Experimental bounded WMMA/F32 hybrid, default OFF |

The first four families take 40.031 seconds, 63.6% of measured GPU kernel
time. Even deleting the entire **experimental** index stage would leave over
60 seconds of kernel work in this trace. The newer `.157` head64 arm measures
57.493 seconds of executor prefill but has no matching stage trace; its
5.610% gain cannot be assigned wholly to PV. A Kyojin-like reported
634–637 tok/s at exactly 16K would imply about 25.7–25.8 seconds, but Kyojin
has no matched 16K point. This old stage table is a search guide, not the
cost breakdown of the 428.6 tok/s binary. A fresh trace of that binary is
required before assigning any of its 10.906-second target gap to experts,
PV, Q8, KDA or index work.

The 18.068-second expert sum is **historical**, not a measurement of the
current 284.971 tok/s binary. The `.155` trace used executable SHA256
`c9a4b6d7…`, from before the compact IQ2 import. The frozen `.157` control
then used 102 VGPR in its active paired BN64 kernel; the imports and head64
arms use 96 VGPR and a different routed device bundle. For the identical
16K physical IDs in one ordered `.157` window, control → imports saves
0.505225 seconds of complete prefill, while imports → head64 saves another
2.720440 seconds. The first change combines IQ2 and sparse-PV store edits;
the second changes only the sparse-PV device bundle. Neither time difference
is a measured IQ2-kernel saving, and the historical 10.525-second IQ2 cost
cannot be subtracted from the current 57.493-second prefill. A new stage
trace of the frozen head64 executable is needed before ranking its current
expert, PV and dense-Q8 costs. [Frozen-binary resource comparison](../evidence/glm53-import-final-resource-screen-r1/receipt.json),
[same-window times](../config/glm53-lossless-rate-157-r3-results.json),
[device-bundle reconciliation](../evidence/glm53-lossless-import-outcome-reconciliation-r1.json).

Within the routed path, the same 16K trace separates the two numerical
bodies from four measured preparation kernels. Paired IQ2 and Q2 down total
18.069 s; `PackQ2ScaledRowsKernel`, input narrowing and the two compact-map
kernels total 0.595 s. The latter are only **0.946% of the 62.902 s complete
prefill GPU kernel sum**, even if all four could be removed without replacement.
The serial `compact_bounds` scan alone totals 0.014 s across 336 calls.
This ceiling excludes routing, HIP memset and host time, and is not a
predicted speedup. It rules out a preparation-only rewrite as the main way
to close the measured gap; the IQ2/Q2 multiply bodies and sparse attention
remain the larger numerical targets.
[Exact trace fields and source hashes](../config/glm53-routed-preparation-ceiling-audit.json),
[validation receipt](../evidence/glm53-routed-preparation-ceiling-audit-r1.json).

For decode in the `.155` candidate, 16.348 of 17.685 GPU-span seconds are
kernel activity. Q8 vectors cost 5.655 s, DSA attention 2.764 s, routing
2.188 s and IQ2 vectors 1.535 s over 128 emitted tokens. Its 7.238 tok/s is
unstable and not a substitute for the latest `.157` 11.896 tok/s control. MTP changes
the number and width of trunk forwards; kernel-by-kernel optimization and MTP
acceptance must be measured separately.

An offline role-by-role read of that `.155` decode trace assigns 5.655 s to
Q8 vectors. The apparent 1.914 s DSA-output role contains one 1.403 s GPU
dispatch at step 6/layer 3; its other 1,407 calls sum to 0.511 s. Steadier
Q8 costs are KDA output (0.812 s), KDA value (0.721 s) and shared gate/up
(0.535 s). The outlier remains in the saved decode rate, and its cause is
unmeasured. [Exact grid-to-role attribution](GLM53-DECODE-Q8-ROLES.md).

The same trace has two further long GPU calls: 1.744 s in DSA decode
attention and 1.499 s in expert routing, each far beyond its kernel median.
Together with the Q8 call they consume 4.646 s, 28.42% of all decode GPU
kernel time, at three different steps. The other DSA-attention calls sum to
1.020 s in this trace, so its 2.764 s raw family sum is not a demonstrated
per-call algorithmic cost. LIE's already-compiled two-head prefill kernel is
a more numerically conservative one-token experiment than transplanting Kyojin's
F16 split-key/online-softmax decoder, but neither has decode performance
evidence. [Dispatch and source audit](GLM53-DECODE-STALLS.md).

An offline comparison of both saved same-binary `.155` traces confirms every
prefill and decode dispatch ID and GPU launch geometry matches. Isolated long
calls and one 5.407-second decode GPU idle interval explain nearly all of the
observed **between-run** timing difference; the cause of those intervals
remains unmeasured. [Paired trace calculation](GLM53-PAIRED-STALLS.md).
Its per-family check makes the active Q8 vectors the largest consistent decode
kernel cost (4.260/4.252 s below the diagnostic 10 ms cutoff), ahead of IQ2
vectors and DSA attention. Prefill still centers on paired IQ2, sparse PV and
Q2 down. These diagnostic partitions do not change the published PP/TG.
[The original Q8_0 tensor-footprint audit](GLM53-Q8-DECODE-TRAFFIC.md)
calculates 6.198 GB of packed weights addressed per decode token and shows
why shared gate/up fusion has a small ceiling in the current GLM graph.

Sources: [saved stage trace](../config/glm53-index-wmma-bound-model16k-r2-attribution.json),
[same-binary repeat and variance](GLM53-INDEX-WMMA-BOUND.md),
[LIE routed implementation](../src/models/glm53/qwen_routed.hip.cpp),
[original IQ2/Q2 unpack](../src/models/glm53/qwen_routed_body.hip.inc).

The latest three-arm result also separates executor time from client time.
The control's 83.400-second total includes 11.920 seconds outside its measured
60.719-second prefill and 10.760-second decode. The two later arms each have
about 1.488 seconds outside those calls. The control's first-token-minus-prefill
interval is also about 10.43 seconds longer, but that interval includes the
first decode call. Subtracting all decode time from the post-first interval
would double-count that call; the saved record cannot split its duration
from other pre-first-token work. In the frozen C17
core, sequence creation occurs before the prefill timer and opens the GGUF
payload, registers the mapped weights with HIP, creates views and allocates
scratch. Those steps are plausible cold-start contributors, but this run has
no timer around them, so their exact share is unknown. The 13–16% apparent
client-wall gain cannot be credited in full to the imported kernels. The measured
prefill gain remains a one-sample observation with control-first order.
[Timer and source audit](../config/glm53-16k-timer-long-context-audit.json).

At 128K, source work shifts relative to the 16K trace. Sparse PV visits at
most 2,051 selected keys per query after the first 2K tokens, so the number
of sparse query rows and PV calls grows **9.0x** from 16K to 128K. The
index scorer still produces every valid pooled-key score: its cells grow
**65.0x** over the same range, and its minimum F32 score stores grow from
1.35 to 87.98 GiB across the 11 DSA layers. The ratio of index cells to
sparse PV query rows therefore grows **7.22x**. These are exact source
counts, not GPU time or measured DRAM traffic. They explain why the 16K
head64 result alone cannot predict 128K throughput; a long-context stage
trace should measure index scoring/refinement and PV before selecting the
next kernel target. The 256K point also crosses a separate selection regime:
the bounded-WMMA path runs preview and final radix selectors, and both
stream score keys from the first 2K batch after 128K onward. A 128K-only
profile cannot attribute their long-context cost.
[Static counts and source hashes](../config/glm53-16k-timer-long-context-audit.json),
[selector transition audit](../config/glm53-index-selector-dual-pass-prefill-audit.json).

The saved `.155` trace shows why scorer geometry alone is insufficient:
of 2.698 seconds in the index family at 16K, exact F32 refinement accounts
for 2.157 seconds (79.93%) and WMMA scoring for 0.322 seconds (11.94%).
The last 2K chunk spends 0.373 seconds in refinement versus 0.073 in the
WMMA scorer. Kyojin's pinned indexer defaults to F16 scores and a 64-query
by 128-key tile; LIE's bounded original-format path writes F32 scores from a
16-query by 16-key wave tile, then recomputes near-threshold candidates in
exact F32 before final selection. Tile area and register use differ, but neither alone
predicts a same-model speedup. First count how many rows actually pass the
refinement bound at 128K; it scans all visible rows even when most skip the
exact dot. [Saved-depth breakdown](../evidence/glm53-index-depth-trace-16k-r1.json).

An offline launch audit counts 371.94 million LIE scorer CTAs across the full
256K prompt, with 369.17 million passing its coarse causal guard. Kyojin's
64x128 tile covers 32 times the output area of LIE's 16x16 tile, but its
eight-warp/F16-score implementation and tiled selection have different work.
The transferable memory policy is its bounded 256-row by 32,768-key score
backing (16 MiB by default). LIE's capacity-based F32 backing is 512 MiB at
256K and feeds two selection passes plus exact refinement. Porting the
backing policy requires all four stages to agree on tile-local strides and
global exact order. [Grid and backing audit](GLM53-INDEX-WMMA-BOUND.md).

In the saved 16K run, eliminating the entire LIE index family with no
replacement work would change prefill throughput by only 4.471%; eliminating
the scorer alone yields 0.514%. Kyojin's approximate tile-local top-k cannot
be copied before LIE's exact refinement: a candidate outside its tile's
approximate top-512 can still enter the exact top-512. A lossless bounded
matrix path needs a second score pass or retained scores, plus the existing
non-finite and tie rules. [Counterexample and timing bound](GLM53-INDEX-WMMA-BOUND.md).

### Executed-work geometry, not measured DRAM bandwidth

The saved 16K trace has **2,464 sparse-PV calls**: 11 DSA layers x seven
sparse 2,048-token chunks x 32 slices of 64 rows. The first 2K chunk uses
the dense MHA path. Each PV row launches two 32-head CTAs. In each CTA the
16-key loop gathers a 512-half-value row for every valid selected key, while
the other CTA gathers that same value row for its different head block.
With 2,048–2,051 valid selected IDs, the source therefore requests about
**616.0–616.9 GiB** of 16-byte value payloads across the 16K prefill,
counting both CTA requests. Dividing by its 8.056-second PV kernel sum gives
an **82.1–82.2 GB/s nominal payload rate**, not measured DRAM bandwidth:
the repeated head-block values can hit cache, invalid IDs are skipped and
gather transaction/coalescing counters were not captured. Each 16-byte
value load is currently scattered as eight half stores into transposed LDS
before WMMA. Kyojin also uses a 32-head/16-key two-pass PV shape in the
pinned source; the duplicated value request alone is not proof of its gap.

The routed count probe on the same LIE input observes mean **423.86 paired
IQ2 tasks** and **505.09 Q2-down tasks** in each of 336 MoE calls (42
layers x eight chunks). At the actual tensor shapes, one complete paired
expert contains 4,325,376 packed IQ2 bytes and one down expert contains
2,752,512 packed Q2_K bytes. Traversing each full matrix once per live task
is about **616 GB paired + 467 GB down = 1.083 TB nominal packed bytes**
over the request. This is a task/format calculation, not a memory-controller
counter: superblock headers may be reread and cache may serve later accesses.
It does show why changing a few scalar bit shifts cannot by itself explain
the 18.068-second combined expert kernel sum. Tile reuse, gather locality,
dequantization and WMMA occupancy have to be measured together.

### Packed bits versus executed work

The user-visible bit width is not the device-register allocation unit. Both
packed IQ2 and Q2 use ordinary word-sized registers; the compiler allocates
registers for **all simultaneously live operands and temporaries**, not one
register per quantized weight. This trace reports 104 VGPR/thread for paired
IQ2 gate/up and 96 for scaled Q2 down, with zero scratch bytes in both.
IQ2_XXS decodes 66-byte/256-value superblocks through
grid-index and sign lookups, then scales and converts the result for F16 WMMA.
Q2_K reads 84-byte/256-value superblocks, extracts two-bit codes and affine
scale/min metadata; its active scaled path already builds an exact four-value
F32-to-F16 palette per 16-element group and selects the half bits by permute.
The WMMA input precision and F32 accumulation remain the same. Thus a
two-versus-three-bit label predicts neither a threefold rate change nor
unchanged kernel speed; bytes fetched, extraction, temporary live ranges,
occupancy, grouping and weight reuse matter independently.

The saved trace makes the priority sharper. Across 336 calls each, paired
IQ2 costs **10.525471 s** with a 31.157 ms median and 37.033 ms maximum;
Q2 down costs **7.543497 s** with a 20.287 ms median but one 820.401 ms
call. Removing that one call only as a diagnostic leaves 6.723095 s of Q2
work. All recorded times remain in the benchmark. The more stable large
target is therefore the IQ2 pair, followed by Q2 down and sparse PV.
Changing the Q2 down token tile from 48 to 64 already cut its kernel time
about 9.3% in two separate original-model runs, yet **slowed both complete
prefills**; same-width quantized values did not protect register occupancy
or the other stages. [Trial and complete results](GLM53-ROUTED-DOWN64.md).

The dense-Q8 category also needs shape-level attribution before choosing a
kernel to tune. Each of its 1,464 main I8 GEMMs immediately follows its
activation quantizer (dispatch gap one or two). The quantizer grid and GEMM
grid recover all seven `(N,K,M)` shapes at N=2,048:

| K, M | Calls | GPU sum (s) | Median (ms) | Maximum (ms) |
|---|---:|---:|---:|---:|
| 4,096, 12,288 | 48 | 1.945135 | 8.188 | **1,548.090** |
| 4,096, 8,192 | 272 | 1.738336 | 6.011 | 107.812 |
| 8,192, 4,096 | 272 | 1.365877 | 5.001 | 5.867 |
| 16,384, 4,096 | 88 | 0.978661 | 10.819 | 13.611 |
| 4,096, 2,048 | 672 | 0.889198 | 1.343 | 1.481 |
| 12,288, 4,096 | 24 | 0.203790 | 8.308 | 9.797 |
| 4,096, 1,536 | 88 | 0.101637 | 1.205 | 1.301 |

The 1,548.090 ms launch is 79.6% of its own shape's 1.945135 s total;
the other 47 launches total 0.397046 s. Its cause is not established by
this trace. The K=16,384/M=4,096 wide-tile proposal touches only 0.979 s
of the current main-GEMM trace, whereas steady K=4,096/M=8,192 and
K=8,192/M=4,096 are larger tuning surfaces. The seven shapes sum to
7.222634 s; smaller dense-Q8 launches make up the remainder of the
7.374 s family. Shape medians and single-launch exclusions are diagnostic
only: neither changes the recorded prefill seconds or tokens/s.
[Trace, exact counts and derivation](../config/glm53-expert-q8-shape-audit.json).
[Actual local command exits](../evidence/glm53-expert-q8-shape-audit-r1/command.json).

The eight `batch_embeddings` dispatches give exact prefill-chunk boundaries
in this same trace. The unusually long launches are **not confined to the
first chunk**: Q2 down dispatch 438 takes 820.401 ms in chunk 1, dense Q8
dispatch 2,873 takes 1,548.090 ms in chunk 2, and the F32 router dispatch
22,102 takes 1,273.147 ms in chunk 7. A 107.812 ms dense-Q8 launch also
appears in chunk 4. In ordinary chunks, the F32 router family totals
87–94 ms across all 42 layers, whereas chunk 7 totals 1.360 s. Q2 down
totals 0.826–0.852 s per chunk outside chunk 1; dense Q8 I8 totals
0.703–0.807 s outside chunk 2. These are different kernel families at
different positions, so a single slow shape or a one-time first-chunk
warmup does not explain them. Their correlated HIP launch API calls last
2.575–12.904 microseconds; the long durations are in GPU kernel timestamps,
not in those CPU launch calls. The trace does not identify their cause.

The same `.155` decode sample has three separate launches of 1.402–1.744 s
at output tokens 3, 7 and 84, respectively in latent attention, a Q8 MoE
vector kernel and `route_top8`. Together they occupy **4.646 s of the
recorded 17.685 s decode phase** (26.3%). This quantifies why its 7.238
tok/s cannot stand in for a stable plain-decode control. All these launches
remain in the published timers and stage sums; neither the chunk table nor
a median-adjusted rate is a new benchmark result.
[Exact phase markers, chunk sums and launch durations](../config/glm53-expert-q8-shape-audit.json).

Prior same-format Qwen experiments also narrow the next IQ2 hypothesis.
Putting its 2 KiB codebook plus 1 KiB sign table in LDS gave exact model
outputs but **1.63% lower complete prefill**; staging expanded F16 weights
in LDS gave exact outputs but **2.11% lower complete prefill** in their
respective Qwen trials. GLM has different shapes and these are not GLM
performance measurements, yet repeating either data movement unchanged has
weak evidence. The useful next GLM IQ2 test needs a distinct measured
mechanism, such as fewer weight reads per useful expert assignment or an
occupancy improvement, with the existing exact-output and full-model gates.
[The compact raw-prefetch import](GLM53-IQ2-COMPACT-PREFETCH.md) lowers the
active paired BN64 code object's VGPR 102→96 and code bytes 11,292→10,692,
and has now entered a grouped model gate. Its `.155` full-F32 16K witness is
byte-exact; the combined compact-IQ2 plus packed-PV arm measures only +0.839%
prefill in one `.157` sample. There is no IQ2-only rate or per-kernel trace,
so this sample does not validate a large expert-stage gain.
[Qwen table trial](Q2-IQ2-TABLE-LDS.md),
[Qwen F16-stage trial](Q2-IQ2-HALFSTAGE.md).

The most obvious PV source cleanup was screened offline while the GPU was
unavailable. An unapplied experimental patch explicitly hoists both per-head softmax
statistics out of the 129-iteration value loop. Both gfx1151 builds exit 0,
but the candidate's PV code object has **139 versus 136 VGPR**, **2,221
versus 2,212 static instructions**, and **18 versus 17 static 64-bit global
loads**, with zero private spill in both. Disassembly places the parent's
statistic load before the backward branch over the value-key loop; both arms
retain 16 static 64-bit loads inside that loop. The original compiler already
hoists this statistic access, so the source edit is rejected before a GPU run.
The eight WMMA opcodes, nine half-LDS stores and two barriers are unchanged.
A useful next PV candidate must attack the gather/transpose work or measured
register live range, not this already optimized statistic load.
[Offline patch](../experiments/glm53-pv-stats-hoist.patch),
[calculations, code-object fields and hashes](../config/glm53-pv-expert-traffic-audit.json),
[actual local command exits](../evidence/glm53-pv-stats-hoist-local-r1/command.json).

## Mechanism-by-mechanism comparison

| Mechanism | Kyojin at pinned source | LIE today and implication |
|---|---|---|
| Dense GEMM choice | rocBLAS solutions are screened on live operands per shape; a winner must beat the default by 3%, is cached by arch/version, and rows <256 are excluded. | Fixed original-Q8 I8 tile path. The 7.374 s dense-Q8 family is a relevant tuning target, but Kyojin's F16 GEMM solution cannot be called on packed Q8 bytes. In this saved trace, K16384/M4096 is 88 calls and 0.979 s, not the whole mixed 2.548 s profiler bucket used in an earlier screen. A wider I8 tile already spilled 36 VGPR per lane; bit width did not prevent a performance risk. |
| Routed experts | The actual GLM WMMA caller supports batches from 32 rows with no legacy 2,048-row cap. The native default uses a 128-row token tile, two output tiles per wave, private weight staging and double-buffered activations with one block barrier per K iteration. | LIE already has grouping, GPU compaction and paired gate/up, but its active paired IQ2 tile covers 64 token rows and has two barriers per K iteration. A [first pipeline port](GLM53-IQ2-WAVE-PIPELINE.md) adapts wave-private weights and double activation buffers while preserving original IQ2 bytes and product order. The earlier 16-row/2,048-limit description came from the legacy Qwen path and is superseded. |
| Prefill chunking | Outer big-chunk policy defaults to 4,096 while preserving recurrent tail checkpoints. | Batch/routed planners currently cap at 2,048. Raising only the API-side chunk limit leaves two 2,048-row internal graphs, and LIE already skips intermediate vocabulary projections. A real port spans C17 layouts, HIP extents, KDA checkpoints, DSA causality and expert subchunking. There is no measured LIE 4,096 gain yet; see the [source audit](GLM53-KYOJIN-CHUNK-HC-AUDIT.md). |
| DSA | Tiled matrix index scorer/top-k and two-pass sparse QK/PV with bounded score backing. | LIE already has two-pass sparse WMMA and a WMMA indexer. The saved 16K trace assigns 4.3% to the index stage and 8.056 s to PV. The newer default-OFF head64 arm measures +5.610% complete prefill on one original-model input with unchanged output IDs, but has no stage trace. At 128K the index score count grows much faster than sparse PV rows; measure both before extrapolating this gain. |
| KDA | Fused gate+cumsum and optional fused state/output paths; source claims +2.0% on its own 4K prefill for gate+cumsum. | LIE already ports the native fused recurrence/output and off-diagonal intra kernel, while prepare/gate-prefix/inverse/state transpose and original Q8/Q4 projections remain separate. KDA-family 6.533 s excludes those projections; a fusion estimate must count all affected families. Prior native KDA whole-model output diverged, so independent quality is a gate. |
| Decode acceleration | MTP verification batches, grouped expert reads and small-row fused projection paths. | LIE's original catalog includes MTP weights but has no MTP execution. The original Q8_0 `G_B` projection cannot enter Kyojin's contiguous-F16 small-row gate directly. First optimize/qualify plain trunk decode, then implement state-correct MTP and measure accepted tokens per forward. |

Primary source: [Kyojin GEMM tuner](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu),
[GLM grouped dispatch](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/block_sparse_mlp.py#L1701),
[native MoE pipeline](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu),
[chunk/fusion defaults](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/README.strix-halo.md),
[DSA index/attention](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/mla_attn.py),
[KDA fusion](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/gated_delta_net.py),
[LIE graph](../src/models/glm53/prefill.inc),
[LIE chunk limit](../src/models/glm53/batch_layout.c),
[LIE routed limit](../src/models/glm53/qwen_routed_layout.c).

## Decision and measurement gate

1. The earlier WMMA-index full-F32-frontier quality and same-host `.157` core
   PP/TG pair pass on the original 16K input: all 129 frontiers are byte
   exact and that matched pair improves prefill by 3.94%. The newer lossless
   plus head64 arm measures +5.610% versus its saved WMMA-index control in
   one ordered sample, with identical generated IDs. Neither result proves
   repeatability or longer-context logits. Keep these options opt-in until
   those gates pass; do not rerun the qualified synthetic 2K/16K fixture.
2. For a larger prefill contribution, inspect the **actual 18.068 s expert
   path** and the index/PV paths at compiled-ISA level. Prototype one
   original-format change at a time, with same-bit operands/accumulation and
   register/LDS/spill comparison before a component run. A fixed register
   width is not sufficient evidence of an equal kernel cost.
3. Before a full long-context curve, profile a canonical original-model
   128K point with real tokenizer-calibrated IDs and exact state/output
   checks. The index-to-PV source work ratio is 7.22x its 16K value there.
   Evaluate 4,096-token outer chunks only as an end-to-end graph/state
   change; retain a 2,048-token expert subpath if Kyojin's internal
   boundary is needed.
4. A definitive cross-project rate attribution needs the **same host**, prompt
   token stream, context capacity, cache/cold-state rule, power profile,
   prefill timer boundary and warmed/untuned state, plus profiler traces for
   **both** engines. Compare plain autoregressive decode first; report MTP
   speculative throughput and acceptance separately. The public Kyojin
   table has no such paired trace, so no percentage of the gap is assigned to
   one of its mechanisms here.

These steps preserve the current original GGUF weights and the existing
quality contract. This timer/scaling audit added no GPU job or model
conversion. Any future GPU run follows the repository's five-lease
coordination protocol.
