<!-- SPDX-License-Identifier: MIT -->
# Prefill/readiness and ordinary-AR deep audit — October 22

The retained measurements identify two separate costs: substantial GPU compute,
and highly variable PLE row-read service that can expose a one-to-two-second
dependency wait. The completed cache-first experiment addresses a replacement
limitation but confirms limited reuse and mixed throughput. It cannot by itself be the
plan for the entire prefill/decode target.

The original offline audit rechecks 32 hash-bound R209 syscall streams, the exact C17 row vectors at all
64 depths through 128K, and the R207 control trace. The separately admitted
R210 comparison now completes512jobs,80verified hashes and external closure.
Its measured results below are distinct from the address simulation.
The later [R211 residency diagnostic](ROW-RESIDENCY-128K.md) directly observes
file-page state in 128 separate original-model jobs. It refines the next steps
and cache table below; it does not replace these retained timings or turn the
address simulation into a measurement.
The subsequent [R212 buffered-advice comparison](ROW-RANDOM-BUFFERED-128K.md)
now completes 512 jobs and 85 hash checks. Its mixed performance and separate
observers narrow the next intervention without changing the numerical module.
The [additional stability and measurement-boundary audit](#8-r212-stability-and-measurement-boundary-audit)
rechecks all 512 retained jobs and 17 frozen artifacts. It quantifies repeated-
walk variation, checkpoint costs and core timing enclosure without another GPU
run. R213 subsequently qualifies filemap/syscall capture on private CPU fixture
files. The new [R213/R214 original-model diagnostics](#12-original-model-filemap-attribution-through-128k)
complete 204 jobs and associate file-page insertions with the actual reader
intervals through 128K. They explain much of the observed readiness variation;
physical block service, decompression CPU time and causal observer overhead
remain unmeasured. No production policy or numerical conversion changes.

![Measured read concurrency and separate address-model analysis](ROW-READINESS-DEEP-AUDIT.svg)

## 1. The long-context curve contains two different effects

The current native numerical module's retained R207 control profile gives the
following interval decomposition. Values are milliseconds for PP2048, diagnostic
TG1. Kernel totals are not unprofiled benchmark times. The gap column is elapsed
time between kernel intervals, not a sum of GPU work.

| Physical depth | Kernel interval union | Gaps between kernels | Attention/indexer kernels | HC kernels | Routed/preparation kernels |
|---|---:|---:|---:|---:|---:|
| 2K | 1284.950 | 1376.731 | 45.716 | 342.861 | 393.483 |
| 8K | 1381.963 | 28.305 | 153.119 | 337.650 | 392.750 |
| 16K | 1404.139 | 1871.164 | 189.111 | 338.726 | 381.001 |
| 32K | 1435.731 | 1703.744 | 222.820 | 338.091 | 380.569 |
| 64K | 1477.462 | 1263.940 | 263.874 | 340.238 | 379.518 |
| 128K | 1552.805 | 923.312 | 335.822 | 340.666 | 380.996 |

All 64 rows close `kernel_union + gaps = span`. The 64K trace contains
0.010560 ms of kernel overlap, which is subtracted from the sum. The initial
plot checker incorrectly assumed zero overlap everywhere and failed; its exit1
is retained. The corrected analysis uses the interval union without rerunning
the model or changing any raw record.

The dense mixed-storage F16-compute family adds about 307–313 ms at these
depths. HC and routed work remain large even when row reads are quick. At 128K
attention/indexer costs 335.822 ms, versus 45.716 ms at 2K, so a short-context
ranking cannot permanently exclude it. Conversely, the exceptionally slow
16K/32K points have much larger exposed gaps than their additional GPU compute.
Every depth uses a different next 2048-token corpus chunk; this curve includes
content-dependent routing and is not a controlled context-length-only sweep.

R207's qualified HC candidate saves 1.773–3.471 ms at every depth. Those savings
remain positive evidence, but are much smaller than the row-service variation.
The unprofiled comparison has 37 positive and 27 negative PP cells, with 55
overlapping observed ranges. This prevents a global performance claim; it does
not erase the qualified component improvement.

The [complete measured PP/AR table](HC-MIX-PARALLEL-128K.csv) retains all slow
samples. In particular, its 2K controls are 1566.440 and 825.603 PP. Their
1081.300 aggregate cannot establish a stable regression against an isolated
historical 1587-class observation. It also cannot be replaced by the faster
declared warmup. Matching the protocol and accounting for readiness is required.

## 2. The slow reader is already issuing concurrent work

R209 timestamps show an average of **31.747 active `pread` calls** over the
summed reader-service intervals. All 32 calls are in flight for **92.559%** of
that elapsed time; at least 24 are in flight for **99.189%**. These are
time-weighted values across 32 diagnostic points, not an average of per-point
percentages and not block-device queue depth.

| Same physical input | Reader service ms | Mean active reads | Time with all 32 reads | Calls taking at least 1 ms | Largest call ms |
|---|---:|---:|---:|---:|---:|
| A, 2K | 8.785 | 6.513 | 0.000% | 1 | 1.146 |
| B, 2K | 1007.624 | 31.829 | 94.296% | 11091 | 4.841 |
| A, 8K | 2100.329 | 31.896 | 97.170% | 17614 | 95.777 |
| B, 8K | 17.235 | 23.887 | 4.241% | 144 | 3.506 |
| B, 16K | 1142.476 | 31.889 | 95.419% | 11770 | 4.836 |

The one-second B2K wait is made up of many slower reads, not one read lasting a
second. At A8K every worker accumulates about 2088–2097 ms inside read calls;
it is not a lone final worker stranding an otherwise idle pool. These facts
contradict an explanation based solely on too few submitted requests or on
BF16 decoding taking a second. They do not prove that 32 readers is optimal:
reducing issue width might reduce contention, or might reduce useful parallel
service. That requires a separate matched intervention.

Thread CPU brackets in the slow cases are small relative to the sum of call
wall times. Brackets include instrumentation outside the inner wall interval,
so their ratio can exceed 100% in very fast cases; it is not CPU utilization.
Asynchronous filesystem/decompression work runs outside these thread brackets.
No SSD bandwidth, decompression share or memory-bandwidth ceiling is established.

The independent event sweep verifies that the occupancy integral equals the
sum of read durations, nonzero occupancy equals the read union, all events stay
inside their original frame, and concurrency never exceeds 32. Every recomputed
frame exactly matches the frozen review. [All 32 rows](ROW-READ-CONCURRENCY.csv).

## 3. Cache capacity and replacement order are separate problems

Three caches must remain distinct:

| Cache | Data | Relevance to this diagnosis |
|---|---|---|
| PLE encoded-row cache | Original BF16 rows, 320 bytes each | R210's completed same-capacity policy comparison; mixed PP/AR, default OFF |
| Filesystem page cache | File pages and their storage-service history | R211 now measures residency and latency through 128K; physical I/O, decompression, readahead and page-lock attribution remain open |
| Model KV/prefix cache | Attention/recurrent state for an exact token prefix | Disabled serving retention in this comparison; explicit benchmark prefix snapshots remain part of the unchanged protocol |

An 8 MiB encoded-row budget rounds down to 16,384 power-of-two slots, holding
5 MiB of row payload. Descriptor/scratch/output accounting is additional. A
2048-token chunk requests 32,768 rows, about 32,000 of them distinct. Thus the
payload budget is smaller than one gather before considering subsequent reuse.

The cache index is `(row * 2654435761) & 16383`. Because the multiplier is odd,
this permutes the low 14 bits. IDs separated by a multiple of 16,384 always
collide. Changing only the odd multiplier would rename slots without changing
collision sets. At 128K, 32,032 current distinct rows use 14,123 slots; 17,909
rows exceed one per occupied slot. This is an exact address property, not a
measurement of cache-lock contention.

The original large-gather path sorts unique IDs and lets each worker check the
cache immediately before its read. Earlier misses can replace later useful
hits. R210 captures already available hits into the borrowed output before
publishing sorted misses. It preserves original BF16 values, row order in the
output, duplicates, ownership and the numerical module. It neither keeps all
previous rows nor solves first reads.

## 4. The deeper policy issue: reuse and retained heads disagree

The model metadata and exact C17 planner identify the first eight tables as
2-gram heads and the last eight as 3-gram heads. At 128K, of 5988 distinct rows
seen in earlier prompt chunks, **5378 (89.813%) belong to the first eight**.
The current sorted serial address replay ends with **11981 of 16384 slots
(73.126%) occupied by the last eight**. Sorted replacement favors later table
IDs, while the greater observed prompt-reuse opportunity is in earlier tables.

This is a structural policy hypothesis, not a live cache-state snapshot.
Parallel completion order, busy-slot skips and intervening AR requests are
excluded from the serial replay. Do not infer these exact occupancy percentages
for the running model. The measured R209 hit rate of about 0.3% establishes that
the actual current cache is ineffective on this input; it does not establish
which proposed replacement policy is fastest.

| Depth | All prior-prompt reusable rows | Control hits available before the serial gather | Control hits surviving sorted serial reads | Cache-first serial hits |
|---|---:|---:|---:|---:|
| 8K | 1487 | 207 | 103 | 195 |
| 16K | 2326 | 202 | 108 | 194 |
| 32K | 3705 | 183 | 109 | 176 |
| 64K | 5195 | 198 | 108 | 187 |
| 128K | 5988 | 204 | 117 | 192 |

The two replay policies evolve their own cache contents; candidate hits need
not equal hits initially available in the control. Across the 63 nonempty-reuse
chunks, control avoids 6985 reads and cache-first avoids 11865, out of 2,016,184
distinct requests: **0.346% versus 0.588%**. The difference is about **0.242
percentage points**, not an expected 0.242% speedup. Read latency is nonuniform,
and submission now performs extra cache probes. R210 therefore measures complete
PP/AR and submission cost separately, retaining every negative cell.

Even perfect retention of every earlier prompt row would still leave 26,044
first-in-prompt rows at 128K. Its encoded-only cumulative footprint would be
561,748,160 bytes, before metadata and outputs. This opportunity bound does not
authorize a larger allocation or prove it would help. [All 64 address rows](PLE-CACHE-ADDRESS-AUDIT-128K.csv).

## 5. Decode: historical sustained replay and current depth costs are separate

![Separately scoped historical replay and current depth attribution](AR-DEEP-AUDIT.svg)

The retained R102 data already contain four TG128 traces with HIP API records.
Reusing them avoids another GPU run. The new CPU audit verifies their original
collection hashes and all **2048 actual AR steps**, including **2016 established
replay steps**. It checks each step against 48 router, 48 IQ2 gate/up, 48 Q2-down,
36 GDN and 12 attention calls. The divisor is observed work, not an assumed
TG128-versus-TG127 convention. All numerical dispatches are classified.

This older numerical module predates the selected Q8 K-cooperative route. Its
times are historical evidence of execution structure, not a current-product
performance result. The prefill-only control/candidate switch in that window
does not change the recorded AR path. All four samples and every step remain.

At physical2K, the three observed stages differ substantially:

| Historical step cohort | Observed steps | Mean numerical kernels, ms/step | Mean gap inside numerical span, ms/step | Mean numerical span, ms/step |
|---|---:|---:|---:|---:|
| First eager execution | 4 | 33.200 | 9.787 | 42.987 |
| First graph execution | 4 | 33.286 | 9.694 | 42.980 |
| Established graph replay | 504 | 33.018 | 3.333 | 36.350 |

Each first graph step has two recorded begin-capture/end-capture/instantiate
sequences. The following 126 steps per point have none. These observations
support separating initialization from replay; they do not prove that all extra
time in the first graph step is capture time. API and GPU intervals overlap.

The vocabulary result is an independently identifiable step boundary. After
the final result at2K/4K/6K, the old embedding-delimited window includes
**165.5–169.1 ms of following work**, including **54.5–54.6 ms of recorded
runtime-buffer kernels**. This suffix is retained separately, not charged to
the last model token or discarded. The numerical window, inter-step work and
suffix exactly reproduce every old kernel total and interval union.

The embedding-to-last-vocabulary span differs from the core decode timer by
only about0.05–0.11ms on average, with a small signed clock/boundary residual.
It remains a trace interval rather than a replacement benchmark timer.
Inter-step spans add about23.2–24.0ms over128 steps; this is separate from
the much larger sum of tiny gaps inside the recorded graphs.

Across established replay, **99.824% of the 6.720seconds of summed inner gaps**
lie between kernels with the same `hipGraphLaunch` correlation. The median
positive gap is1.920us; just3 of2,967,552 gaps reach50us. Those three slow gaps
are retained. A repeated C callback or one CPU kernel launch per graph node
therefore cannot explain this trace structure. Device dependencies, dispatch
and profiler effects remain unresolved; same-graph correlation is not proof
that fusion would recover those gaps or that host effects are absent.

| Historical replay family, physical2K | Mean ms/step | Share of numerical kernel time |
|---|---:|---:|
| Q8 dense projections and vocabulary | 16.912 | 51.22% |
| HC down, up/mix and combine | 6.703 | 20.30% |
| Routed expert projections | 4.468 | 13.53% |
| Small dense F16-compute projections | 1.829 | 5.54% |
| GDN/SSM recurrence | 1.133 | 3.43% |
| Attention/indexer | 1.017 | 3.08% |
| Preparation, routing, normalization and remaining named work | 0.954 | 2.89% |

[All2048 steps](HISTORICAL-AR-REPLAY.csv) and
[hash-bound historical replay audit](../../../../../development/validation/qwen-historical-ar-replay-2026-10-22.json).
Seven malformed/unknown-event controls reject. No throughput or hardware
ceiling is derived from these instrumented durations.

The current-module R207 trace supplies a different useful view: one AR step
at every depth through128K. The full HIP module is identical to the module
used in R210. Both profiles and all128 recorded steps reconcile with their
frozen reviewer. After-vocabulary setup is again accounted separately; its
161–230ms suffix at selected shallow/intermediate points is not decode work.
The final128K point has no such suffix. These are first-step diagnostics,
not sustained replay qualification of the current composition.

| Physical depth | Current numerical kernels, control/candidate ms | Q8 dense/vocabulary, mean ms | HC, mean ms | Attention/indexer, mean ms |
|---|---:|---:|---:|---:|
| 2K | 34.275 / 34.317 | 17.083 | 7.041 | 1.123 |
| 8K | 34.037 / 34.095 | 17.037 | 7.035 | 1.183 |
| 16K | 33.981 / 34.130 | 17.005 | 7.016 | 1.249 |
| 32K | 33.932 / 34.191 | 16.990 | 6.997 | 1.402 |
| 64K | 34.551 / 34.905 | 17.009 | 7.022 | 1.798 |
| 128K | 35.294 / 35.274 | 16.968 | 6.994 | 2.532 |

The earlier single-step gap cannot be described as the permanent AR penalty.
Conversely, long-context attention grows in both phases and must not be ruled
out from its short-context share. Q8/HC still dominate this AR numerical work.
[All128 current-module step partitions](AR-DEPTH-128K.csv);
[identities, invariants and limits](../../../../../development/validation/qwen-ar-depth-audit-2026-10-22.json).
The first local extraction rejected its assumed generic-Q8 vocabulary matcher;
the actual planar vocabulary symbol was then matched and checked. Initial exit1
and source are retained. No model test was repeated for an analysis error.

The exact current symbols further narrow the next AR investigation. These are
means of the two recorded single steps, not TG128 throughput. The selected-depth
record includes every symbol, duration and call count and reconciles to each
numerical total; generic symbols may cover several reached matrix shapes.

| Reached AR kernel | Calls per observed step | 2K ms | 128K ms |
|---|---:|---:|---:|
| Selected `mul_mat_vec_q8_k_cooperative` | 48 | 8.853 | 8.775 |
| `mul_mat_vec_q8<1,false,1,false,false,true,1,false>` | 122 | 4.478 | 4.437 |
| `HcScalarUpMixKernel<false>` | 97 | 3.210 | 3.195 |
| `HcDownF16VecKernel` | 97 | 2.967 | 2.956 |
| `Q8PlanarVocabularyKernel` | 1 | 2.860 | 2.865 |

The largest current Q8 route is already the qualified K-cooperative variant;
proposing K cooperation again would duplicate selected work. A next candidate
must identify an additional delivery/reuse deficit in that body or in another
measured shape. The single vocabulary call is also material and cannot be
ranked by dispatch count alone. At128K the attention kernel itself is1.501ms;
score selection/marking and the other attention/indexer work account for the
rest of the2.532ms family. This preserves the distinction between matrix work
and the surrounding selection algorithm.

## 6. Precision and required savings must be priced correctly

The owner's exponent-grouping idea has a separate completed CPU audit. All
71,884,800 inspected original F32 weight words are exactly representable as
BF16. Block256 exponent packing reconstructs every word exactly and uses
113,572,608 bytes including the stated address/alignment overhead, versus
143,769,600 bytes for exact BF16. It is not yet a qualified GPU consumer.

The selected loader already prepares these weights as F16. Of the original
values,24,873 change in the CPU round-trip and734 become zero. This is existing
behavior, not a new optimization here, and requires its separate original-value
device/quality assessment. Changing a descriptor to BF16 alone is unsafe:
the current matrix dispatch can also narrow activations. Lossless weight
storage and activation/arithmetic precision need separate contracts.

The packing proposal saves about30.2MB beyond a16-bit payload, only0.506% of
the priced major-projection weight subtotal. It could still be useful if its
complete consumer improves, but it cannot explain a large end-to-end target
by byte count alone. [Full original-value and exponent audit](RESOURCE-DIAGNOSIS.md#precision-boundary-existing-preparation-is-not-a-losslessness-proof).

The desired2300PP at PP2048 means an elapsed budget of890.435ms per chunk;
37AR means27.027ms per token. The retained short-context prefill kernel union
alone is1284.950ms, and the historical steady AR numerical kernels alone are
33.018ms. Even setting the observed gaps to zero in those particular traces
would not meet those budgets. This is arithmetic on diagnostic samples, not a
hardware ceiling, a forecast or a comparison of historical and current builds.
It demonstrates why readiness work and substantial kernel-cost work both stay
necessary. Removing only metadata, launches or tiny copies is insufficient.

## 7. What this changes in the optimization order

These are refinements of existing roadmap items, not new completed families:

1. **Keep R210's completed scope and mixed result.** All eight walks, native
   outputs, CPU replay and external retirement pass. Hit reuse improves, but
   PP37positive/27negative and AR18positive/46negative depth cells retain the
   candidate OFF. Keep positive cells; do not promote from the serial replay.
2. **Use the completed R211/R212 evidence to isolate the remaining R02 cost.**
   [Direct residency observation](ROW-RESIDENCY-128K.md) now covers 128
   original-model jobs through 128K: 1,309,591 of 1,309,593 reads lasting at
   least 1 ms see a missing file page. At 128K, the actual consumer waits
   1.548–1.580 s. Physical device requests, asynchronous decompression, page
   locks and readahead within those slow reads remain distinct unknowns.
   R212 executes the current-parent buffered NORMAL/RANDOM intervention with
   complete consumer cost and matched PP2048/TG128. PP has 27 positive and37
   negative depths, AR8positive/56negative; production remains NORMAL. Advice
   alone does not remove the slow service. Do not change mount options, rewrite
   the checkpoint, flush caches or alter clocks to make the diagnosis cleaner.
3. **Price retention against first-read service before another cache change.**
   The head/reuse imbalance motivates a same-budget retention hypothesis,
   measured with real request order and decode interference. Compare complete
   submission and consumer time; count discarded reads and metadata. A different
   hash constant alone is not that intervention. Across all64chunks,85.706%of
   distinct gather requests have not appeared in earlier prompt chunks. At128K,
   perfect prior-prompt retention still leaves26,044 first-in-prompt rows.
4. **Continue dominant GPU work separately.** Dense projections, HC and routed
   preparation remain roughly 1.0 second of the retained short-context GPU sum.
   At long context, attention/indexer becomes similarly material. P01/P02/P05
   and P07 remain required even if row waits are improved. Existing positive
   Q8 decode and HC producer/consumer optimizations remain selected.
5. **Use sustained AR evidence at its actual scope.** R102 now supplies2048
   verified historical steps and real graph/API boundaries; it supports the
   Q8/HC priority and rejects treating every node as a CPU launch. The current
   R207128K first-step audit establishes depth costs but cannot replace a
   current-composition TG128 attribution. Any next AR experiment must preserve
   eager/capture/replay distinctions and charge whole operator latency.

Concrete next discriminators within the same open items are:

| Existing item | Next action | Result that would justify proceeding |
|---|---|---|
| R02 / PLE | R211 identifies missing pages; R212 completes buffered advice with mixed results. Separate extent expansion/decompression, page-lock waits and actual block service before a new retention/issue-width intervention | A reduction in complete submit-to-consumer time and matched PP2048/TG128, with every depth and slow cell retained |
| P05 / P01 | Price a remaining HC projection/writeback or dense SSM operand-delivery change; preserve original numerical order | Complete component cost falls, then the shared caller selects it and whole-model PP confirms it |
| Native AR / P01 | Use current sustained replay to select one costly Q8/HC shape and inspect its actual operand/instruction delivery | A measured complete-kernel improvement without a new numerical narrowing or prefill regression |
| P07 | Separate attention, indexer and compact-mask preparation at deep context; preserve masks, ties, tails and splits | Savings in the complete long-context operator and the corresponding corpus-walk cells |
| P02–P04 | Require a distinct reached reuse/layout deficit before another expert variant | Removed reconstruction or delivery work survives register/LDS/barrier cost and full-chain timing |
| R01/R04, R03/N01–N03 | Keep concurrency/scratch and GPU–NPU mechanisms separate from C1 claims | Qualified ownership/transport, then C2–C8 or co-run measurements with shared-memory costs |

A failed tile, prefetch distance or compiler schedule is evidence about that
variant. It does not close its entire family. Equally, reimplementing reuse
already present in the selected parent is not a new optimization. This is why
remaining families cannot be translated into an exact number of remaining runs.

The retained failures also explain why lower-level changes have not yet met
the overall target. Halving source-level loads did not necessarily halve actual
memory transactions; wider SSM reuse added register/LDS/barrier costs; and some
small HC savings are overwhelmed by variable row service in the model timing.
The next hypothesis must remove a measured complete-chain cost and preserve
the independent prefill/decode selectors. A smaller instruction count, more
kernel names or fewer synchronization calls is insufficient on its own.

The R212 results expose why a depth-only policy would be premature. At2K the
NORMAL PP samples are734.342/1638.192 and RANDOM1593.586/738.163tok/s: both
policies have a fast and a slow sample. At32K and64K both RANDOM samples beat
both controls, which is positive evidence worth retaining. But at128K RANDOM
loses32.493% in the matched aggregate. Depths use different corpus chunks and
share evolving file-page history; these observations do not establish a causal
context threshold. Separate observer128K reads take about4.35ms under either
policy, whereas R211 observed1.57–1.60seconds there. Logical gather size has
not grown proportionally with context: about32,000 rows/10.25MB are requested
at both2K and128K. Slow file-page service remains a different effect from the
measured growth of attention/indexer computation.

The exact address census strengthens this distinction. At128K those rows touch
33,993 pages, about139.2MB of page address space. They also occupy31,458 geometric
128KiB bins with only626 multi-row bins and at most3rows in any bin. A hypothetical
full-bin expansion spans4.123GB, but this is not measured SSD traffic or actual
decompression volume. Grouping requests by bins therefore has limited within-
chunk reuse; it needs actual filesystem service evidence rather than an assumed
hundreds-fold bandwidth gain. The complete arithmetic and all64depths are in
the [R212 portable record](../../../../../development/validation/qwen-row-random-buffered-2026-10-22.json).

Source and native-job evidence also limit the scheduler proposal. The shared
core starts its PP work clock when preparation is submitted; pending binding
overlaps preceding GPU work with the same read ticket. All512R212jobs have one
2048-token prefill call, zero replayed prefix tokens and exactly2048new tokens.
Existing next-chunk lookahead only accepts a second chunk already in the same
prompt. The next corpus point is a later request and cannot be supplied early
without changing the benchmark. A multi-chunk cold prompt or multiple ready
sessions could offer more overlap, but needs its own complete latency/resource
measurement. Moving the timer after readiness would only conceal the delay.

The [canonical proposal inventory](../../../../../development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md#proposal-reconciliation-including-unimplemented-mechanisms--october21)
still has **16 open families**: seven GPU proposals, four reactive proposals,
three NPU proposals and two residual F32/scalar-SSM/PLE items. This is not a
promise that exactly 16 more experiments will complete optimization. Current
128K qualification, eventual 256K and C1–C8 delivery, and task-quality checks
are separate acceptance work. MTP optimization remains paused.

## 8. R212 stability and measurement-boundary audit

The new CPU-only analysis rehashes the eight raw walk streams, their eight
telemetry records and the frozen review against the strong-closure inventory.
The strong/release identities match the published R212 record. All 512 jobs
again satisfy the original C1 AR, one new PP2048 call, exact restored frontier,
TG128/TG1 separation and owner-clock equations. This is a reanalysis of completed
work, not another set of model requests. [Reproducible analysis](../../../../../../tools/analyze-q2-128k-stability.py)
and [full portable result](../../../../../development/validation/qwen-128k-stability-audit-2026-10-22.json).

The full measured walks contain identical useful work: 64 suffixes of 2048
tokens and 64 ordinary-AR generations of 128 tokens. Their summed phase times
are directly comparable for that complete fixed sequence:

| Execution order | Row advice | Summed PP seconds | Summed AR seconds | Capture + restore seconds, outside PP/AR |
|---|---|---:|---:|---:|
| control-a | NORMAL | 124.269 | 301.230 | 8.071 |
| candidate-a | RANDOM | 149.914 | 301.542 | 7.882 |
| candidate-b | RANDOM | 98.165 | 301.799 | 7.585 |
| control-b | NORMAL | 117.419 | 301.129 | 6.968 |

Across both complete walks, RANDOM changes aggregate PP by **-2.576%** and
aggregate AR by **-0.163%**. This does not replace the per-depth table: a full-
sequence aggregate weights each chunk's actual time and describes this corpus
mix only. In particular, candidate-a and candidate-b differ by **51.749 s** of
prefill despite identical advice, input, binary and numerical dispatch. The
control repetitions differ by 6.850 s. Averaging cannot establish what produced
that difference.

For each depth, compare the absolute mean policy difference in milliseconds
with the larger within-policy two-sample difference. The within-policy
difference is larger at **40/64 PP** and **57/64 AR** points. The two adjacent
A/B comparisons reverse direction at **28 PP** and **29 AR** points. These are
descriptive consistency checks, not confidence intervals or 64 independent
experiments. They explain why a policy selected from a few favorable depths
would be fragile. Positive component results and positive cells stay retained.

The 2K candidate AR observation at 24.1325 tok/s is real in the saved record.
It does not establish a phase-wide 6.816% decode regression: the other candidate
sample is 27.7219, and the entire candidate AR sequence is only 0.163% slower.
Its cause remains unattributed; it is included in every relevant total.

### Timing, checkpoints and memory

The maximum difference between the whole-core prefill interval and the inner
prepared-phase interval is **0.504637 ms** across the 256 measured jobs. The
largest corresponding AR enclosure is **1.592555 ms**, and the largest recorded
admission queue time is **0.046419 ms**. Thus these measured boundaries cannot
directly explain the second-scale PP spread or the roughly 0.68 s 2K AR outlier.
This does not rule out a delay inside those intervals.

Temporary prefix checkpoints are distinct from serving-cache retention. Their
capture/restore costs are included in job total and recorded separately from
PP/TG. The largest retained payload is **4,184,320,092 bytes**.
At 126K it is 3990.479 MiB, approximately 3.897 GiB. The final 128K point restores the
prior checkpoint and does not capture another. Source inspection shows that
`sample_impl` releases its previous checkpoint handle after submission;
`lie_core_checkpoint_begin` retires the job's resume handle before new prefill.
This is not a growing list of one snapshot per depth. At 128K the four restore
durations are about 52–65 ms, already excluded from PP/TG by the unchanged
contract. Do not remove that exclusion or change the historical benchmark.

The sampled `MemAvailable` minimum is about 64.05 GiB for the measured processes,
and all eight walks stay above 64.03 GiB. That is an estimate including
reclaimable memory, not 64 GiB of idle RAM or a residency guarantee for the PLE
table. [Linux's definition](https://docs.kernel.org/filesystems/proc.html#meminfo).
The retained telemetry does not provide file-LRU eviction/refault, memory-PSI,
per-task blocked stacks or compressed-worker CPU attribution. No global
out-of-memory cause or harmlessness of checkpoint memory can be proved from
`MemAvailable` alone. Indirect cache interference remains a hypothesis.

## 9. The diagnosis must separate service time from useful GPU work

The table below summarizes the retained R207 control GPU attribution. It is
diagnostic elapsed device work, not a second unprofiled throughput comparison.
The individual family sums reconcile to the stated kernel totals; all symbols
are classified. Stored tensor types must remain distinct from F16 computation.

| Numerical family | PP2048 at 2K, ms | PP2048 at 128K, ms |
|---|---:|---:|
| Routed experts and preparation | 393.483 | 380.996 |
| HC projection and mixing | 342.861 | 340.666 |
| Dense projections using F16 operands from mixed original storage | 313.040 | 307.754 |
| GDN/PLE recurrent state | 127.289 | 122.220 |
| Attention and indexer | 45.716 | 335.822 |
| Q8 dense projection | 43.205 | 45.285 |
| Remaining explicitly classified families | 19.356 | 20.063 |
| Total kernel interval union | 1284.950 | 1552.805 |

Two consequences follow without assuming a memory-bandwidth ceiling:

1. Removing PLE waits is necessary for stable PP, but cannot be the whole speed
   plan. A 2300 PP target at 2048 new tokens allows 890.435 ms. Even without gaps,
   the observed 2K kernel union would require about 30.7% less numerical time.
   This is a budget against a diagnostic sample, not a prediction or a device
   limit. Small HC changes remain useful, but a 2–3 ms saving cannot supply the
   missing hundreds of milliseconds alone.
2. The measured priority changes with depth. Attention/indexer grows from 3.56%
   to 21.63% of GPU work. At 128K it is comparable to HC and dense projections.
   Treating attention as permanently negligible because of a 2K profile would
   omit an important part of the user's long-context objective.

In the 128 current-module first-step AR observations, Q8 plus HC account for
24.124 ms of 34.296 ms at 2K, and 23.962 ms of 35.284 ms at 128K. These are first-step
means of the two diagnostic arms, not sustained TG128 results. The existing
historical 2048-step replay evidence supports the same family priority. The
already-selected K-cooperative Q8 body must not be proposed as new work; the
remaining generic Q8 shapes, vocabulary consumer and HC projection/writeback
need their own reached-shape and complete-cost analysis. A current sustained
replay trace remains the missing acceptance evidence for their precise ranking.

## 10. Concrete next work, with evidence gates

The existing 16 families remain the inventory. They are not 16 known remaining
experiments. The next work is ordered as follows; no new roadmap numbering is
introduced and no family closes with this audit.

| Existing item | Concrete missing evidence or implementation | Exit condition |
|---|---|---|
| R02, PLE file service | R213/R214 now attribute the same owned rows to file-page population and compressed-extent records; quantify residency loss and remaining blocked/block/decompression time before selecting one bounded lossless delivery policy | Reduce the exposed readiness interval with preparation, memory and cache interference charged; preserve whole-device/unmatched events as unassigned |
| P01/P05, short-context PP | Reached dense and HC projection/writeback redesign beyond already selected norm/epilogue fusion | Complete component latency improves, actual shared caller selects it, and paired unprofiled whole-model cost confirms the supported phase |
| P01/P05, ordinary AR | Current sustained replay attribution and one exact shape/format variant over the remaining dominant Q8/HC bodies | No MTP or PP dispatch spillover; numerical contract and full consumer cost pass; preserve small reproducible gains |
| P07, long-context PP/AR | Attribute index selection, mask preparation and attention separately on the retained long-context shapes | Preserve masks, ties, tails and split behavior; preparation plus compute improves in the corresponding depth cells |
| Composition acceptance | Combine only compatible admitted variants, then verify the canonical walk and the explicitly requested wider regimes | Retain all slow samples; 256K, C1–C8 and task quality are separate from this 128K AR screen; MTP optimization stays paused |

P02–P04 remain material expert work, but another prefetch/tile variant needs a
distinct measured delivery or reuse deficit. R01/R04 multi-session/scratch and
R03/N01–N03 GPU–NPU work need their own ownership, transport and contention
evidence; they do not substitute for the large measured C1 costs. The lossless
F32 exponent-packing proposal still needs a GPU consumer and a separate
activation/accumulation contract. No new lossy conversion is selected.

R213 has a bounded, FD-owned tracepoint collector and an independent
schema decoder. The private CPU fixture below qualified filemap/syscall capture
before the separately frozen model diagnostics in section 12. The available
block issue/complete schemas contain no
unique request pointer, and block-device events do not themselves identify a
model inode. A `(device,sector,length)` match can be ambiguous. Btrfs extent-
map cache hits can also omit on-disk extent-detail events. Coverage gaps must
remain unknown, never become zeros or claimed model I/O.

## 11. Qualification found a false-zero trap in filesystem attribution

The R213 collector is now compiled and tested locally, including ASan, UBSan
and LeakSanitizer. Its independent binary/schema decoder rejects 28 malformed,
lost, throttled, counter-mismatched or incomplete fixtures. The real capture
uses Linux perf tracepoint FDs; it changes neither global tracefs configuration
nor cache/sysctl settings. Root is dropped before capture. The live test creates
two private 256 KiB files on `.157`; only those files receive `DONTNEED`.
No original model bytes or GPU context are accessed.

The initial live test rejected its executable-identity check: after dropping
root, the helper's non-dumpable `/proc/PID/exe` was not readable as the ordinary
user. A read-only `sudo readlink` for the exact owned PID/start fixes the check
without weakening process protections. Both failures remain saved. The next
attempt read the private files correctly but captured **zero events** and exited1.
That is failed instrumentation, not zero filesystem cost.

The cause is now observed and reproduced: the private file's `stat().st_dev`
is52, while filemap records contain `s_dev=34`. `findmnt` reports the mount's
device as0:34, with the same Btrfs UUID for `/` and `/home`; their `stat()`
devices are36 and52 respectively. Upstream Btrfs exposes a root/subvolume
anonymous device in [file attributes](https://raw.githubusercontent.com/torvalds/linux/master/fs/btrfs/inode.c),
whereas [filemap tracepoints](https://raw.githubusercontent.com/torvalds/linux/master/include/trace/events/filemap.h)
read the inode superblock device. These source definitions explain the observed
identity distinction; they are not a claim that upstream master is this host's
exact compiled kernel. Re-encoding device52 as major/minor still gives52 and
does not repair this semantic mismatch.

An inode-filtered diagnostic exposed device34. A separately frozen confirmation
then bound the measured device, exact new target inode and fixture PID, with a
target-FD `pread64` witness. Its full binary records pass independent decode:

| Own read phase | `pread64` entries | Filemap get-pages events | Page-cache additions |
|---|---:|---:|---:|
| Unselected decoy file | 0 | 0 | 0 |
| First target read | 1 | 3 | 64 |
| Repeated target read | 1 | 3 | 0 |

All64 page additions have order0 and exactly cover indices0–63. Every event
belongs to the fixture thread and its declared read intervals; the decoy has
no events. All72 records reconcile with perf's count; lost and throttle counts
are zero and summed enabled/running times agree. Those summed times are across
96 FDs, **not elapsed capture time**. Substituting the original stat device into
the decoder's expected identity deliberately fails. This negative control
protects against the exact false-zero interpretation encountered here.

The five small fixture attempts retain25 hash-verified artifacts, actual exits
and failures. The final fixed-filter fixture and its independent review exit0.
Two external scans find all fixture PID/start identities and owned groups gone,
KFD empty; the R212 release tail and original model metadata are unchanged.
[Portable qualification record](../../../../../development/validation/qwen-tracepoint-private-qualification-2026-10-22.json),
[collector](../../../../../../tools/qualification/tracepoint-capture.c),
[decoder](../../../../../../tools/qualification/tracepoint-decode.py),
[independent fixture review](../../../../../../tools/qualification/review-tracepoint-private-fixture.py).

This closes the **instrument's private filemap/syscall fixture**, not R02.
It measures neither original-model physical I/O bytes nor decompression time,
and does not establish low observer overhead at millions of row reads. A
subsequent model diagnostic must pin its actual superblock and subvolume,
reader identities and clock intervals, prove coverage, retain any ambiguous
asynchronous events, and measure observer cost separately. No global cache
drop, model rewrite, benchmark-timer exclusion or numerical-policy change is
justified by this result. P01/P05 numerical work remains independently open.

The intended bounded diagnostic must therefore report file-specific evidence
separately from device-wide context, reject lost/throttled/truncated traces,
verify private-file attribution before original-model use, and quantify its
own perturbation. Existing metadata establishes available mechanisms, not the
share of latency spent decompressing. There is no justification yet for
rewriting the original checkpoint, changing mount options, issuing unscoped
direct-block reads, enlarging queues or declaring storage bandwidth saturated.
[FIEMAP's encoded-extent contract](https://docs.kernel.org/filesystems/fiemap.html#extent-mapping)
also prevents interpreting encoded extent spans as directly readable payload.

## 12. Original-model filemap attribution through 128K

R213 runs three four-point walks through 8K. R214 runs three 64-point walks
through 128K. Both use the saved R211 reader-observer binary, the identical
selected numerical module and original Qwen Q2 model. The sequence is
`filemap-a`, reader `observer` without perf capture, then `filemap-b`. Each
request adds 2048 physical tokens, C1 AR, TG1, chunk2048, ctx262273/YARN2,
RAM0/liveOFF/SSD0 and the canonical snapshot contract. These are instrumented
diagnostics, not PP2048/TG128 throughput qualification or task-quality tests.
The preceding R212 comparison remains the unprofiled performance evidence.

The collector filters the actual model inode, filemap superblock device34,
Btrfs subvolume257 and PLE address range. Independent review binds event times
to the same reader TGID/TID, syscall interval and requested page range; every
successful row read has a matching get-pages witness. All records reconcile
with perf counters, with no lost or throttled records. Events outside actual
row reads are retained separately rather than charged to prefill. The diagnostic
adds no model-page eviction or rewrite; filesystem/clock settings remain unchanged.

### 12.1 Readiness accounts for most of the repeated-walk variation

The 8K run is fully resident: both captured passes cover 255,437 successful
row reads and observe zero page insertions inside them. All 12 requests finish
row preparation before the consumer needs it. This is a covered warm result,
not a silent empty capture. The 128K run exposes a different cache history:

| R214 pass, all 64 depths | Diagnostic prefill total, s | Exposed row-readiness interval, s | Arithmetic remainder, s | Reader service total, s |
|---|---:|---:|---:|---:|
| filemap-a | 97.425 | 3.842 | 93.583 | 4.548 |
| observer | 133.591 | 40.309 | 93.282 | 41.530 |
| filemap-b | 126.733 | 32.827 | 93.905 | 34.064 |

The remainder is `prefill_ns - max(0, rows_ready_ns - consumer_start_ns)`,
summed over the same requests. It varies by only 0.624 s across these walks,
while total prefill varies by 36.166 s. It includes GPU computation and other
runtime work; it is **not** an independently measured GPU total. This interval
accounting supports row readiness as the main source of this variation.
It does not make perf capture a speedup: the sequential histories differ and
the instrumentation overhead is not causally isolated. These results do not
erase earlier complete-operator regressions or automatically rehabilitate a
rejected kernel. They show why small whole-model deltas need stable, matched
delivery conditions as well as numerical and complete-consumer qualification.

| Physical context | filemap-a reader service, ms | observer reader service, ms | filemap-b reader service, ms |
|---|---:|---:|---:|
| 2K | 10.698 | 827.132 | 503.906 |
| 16K | 8.164 | 642.884 | 456.669 |
| 32K | 8.291 | 472.036 | 368.426 |
| 64K | 8.247 | 632.007 | 514.701 |
| 96K | 8.617 | 614.444 | 542.770 |
| 112K | 49.637 | 396.710 | 347.233 |
| 120K | 683.660 | 321.264 | 282.460 |
| 128K | 503.584 | 303.158 | 358.309 |

The first pass has some missing pages as early as 12K and misses at 16 of
64 depths. Both later passes have misses at every depth, including 2K. There
is no universal 112K threshold, and a later walk is not necessarily warmer.
At 128K, resident-read medians are 0.290–0.420 us; absent-page medians are
2.848–2.908 ms. Increasing the existing 32-reader concurrency without explaining
this service cost is not justified by an unfilled queue.

![Actual reader service and page insertions at every depth](FILEMAP-READINESS-128K.svg)

### 12.2 The actual file-cache amplification is now measured

| Captured R214 pass | Useful row bytes, MiB | Page-cache insertions, MiB | Inserted/requested bytes | Insertions outside the immediate request's pages |
|---|---:|---:|---:|---:|
| filemap-a | 622.913 | 1832.984 | 2.943x | 89.748% |
| filemap-b | 622.914 | 17046.375 | 27.366x | 91.097% |

The second pass inserts 16.647 GiB cumulatively while returning about 623 MiB
of requested row payload. At its 128K point alone, 10,212,160 requested bytes
accompany 135,528,448 inserted bytes, or 13.271x. The first pass's 128K point
has the same requested payload and 224,772,096 inserted bytes, or 22.010x.
Within each point the insertion counts equal the union of inserted file pages;
the result is not duplicate counting of the same page within that point.
Across different points pages can recur, so totals are cumulative insertions,
not unique whole-walk file coverage or a simultaneous resident footprint.

These events occur on the same reader threads inside their actual reads.
The extra pages are outside that immediate read; this does not prove that all
are useless to another request or future chunk. Nor are insertion bytes SSD
bytes: Linux emits the [filemap insertion event](https://raw.githubusercontent.com/torvalds/linux/master/mm/filemap.c)
when the folio enters the mapping, independently of a completed physical read.

There are 4,685 and 109,244 matched Btrfs regular-file extent records in the two
passes; every reported compression code is3. Upstream
[Btrfs compression code](https://raw.githubusercontent.com/torvalds/linux/master/fs/btrfs/compression.c)
maps3 to Zstd and can populate additional folios within a compressed extent
through `add_ra_bio_folios`. This is a source-supported mechanism consistent
with the observed amplification. Upstream master is not a pin of this host's
compiled kernel, and these tracepoints do not measure decompression CPU time,
block-device bytes, page-lock waiting or the reason pages lost residency.
Cached extent-map hits need not emit regular-file extent details, so the
compression records are a witnessed subset, not a classification of all reads.

The first capture also has 1,701 page insertions and the second 2,298 outside
the observed row-read intervals; they remain unassigned. No whole-device
traffic is substituted for missing per-file attribution. Turning transformer
KV RAM off does not disable the Linux file cache, and enlarging the small
encoded-row cache cannot remove first touches that have no prior row reuse.

### 12.3 What this changes in the implementation order

The next work has two distinct objectives: stabilize exposed data delivery and
reduce the already measured numerical cost. R02 should test one bounded,
lossless residency/delivery change after identifying what invalidates or
displaces these pages. Count cache retention, requested/expanded/consumed bytes,
preparation time and the complete consumer; no global cache drop, original
model rewrite or precision narrowing is justified by this result. A larger
row cache alone is an incomplete remedy because prior-prompt reuse is limited.
Blindly raising threads, prefetch depth or geometric read size is also not an
evidence-backed response to 27.366x observed page population.

The inspected [C17 row-read loop](../../../../../../src/row_reader.c) performs
the bounded `pread` and encoded-row copy; it contains no per-read `DONTNEED`.
The separate [weight-upload fallback](../../../../../../src/weight_upload.c)
does advise `DONTNEED` on each uploaded range. That source path's existence is
not evidence that it evicts these PLE rows on the measured HIP route. A useful
next residency check must bind any actual advice to the same inode and range,
and distinguish explicit release from kernel reclaim. Do not remove an
unrelated loader's memory policy merely because its function name matches.

P01/P05 remain the next numerical implementation priority: dense projection
and HC projection/writeback together take about 656 ms of the retained 2K
GPU profile. The already admitted native Q8 K-cooperative decode and HC
MoE-to-next injection are the baseline, not new candidates. Ordinary AR needs
current sustained-replay attribution of its remaining Q8/HC shapes; the current
TG1 observations cannot qualify sustained TG128. At long context, P07 deserves
its own selected indexer/attention breakdown: its cost rises from 45.716 to
335.822 ms, so short-context rankings cannot govern the entire 128K curve.

There are still **16 open proposal families**, not 16 predetermined experiments:
P01–P07 (7), R01–R04 (4), N01–N03 (3), remaining small F32 consumer fusion (1),
and scalar-SSM/encoded-PLE policy (1). R213/R214 close two diagnostics within
R02; they do not close that family or add a new roadmap. Small reproducible
gains remain eligible for the applicable phase. Composition, 256K, C1–C8 and
task quality are separate acceptance work; MTP optimization remains paused.

### 12.4 Validation, failures and retirement

R213/R214 complete 12/192 original-model jobs, respectively. Each frozen review
and saved-data CPU replay exits0, verifies 53 artifacts, closes every service
partition and checks the exact native first output IDs. This is a TG1
diagnostic consistency check, not a broader quality gate. The frozen collector
scope has 15 negative scope/archive controls and six attribution controls;
the underlying decoder's 28 negative controls remain retained.

The first R214 archive collection exits1 after a 180-second transport timeout.
Its 211,091,456-byte partial archive, source hash and error receipt are retained.
Only collection is retried with a separately retained gzip-1 archive and a
900-second transfer bound; no model command is repeated. Final collection and
independent replay pass. Offline reconciliation rehashes both artifact sets
with GPU visibility masked and a 98 C CPU guard; its sampled peak is retained
in the portable record.

Both owned workloads are strongly closed and externally checked: two empty
PID/start/process-group scans, empty KFD, unchanged model metadata and matching
registry release. The standing original-five-FD waiver is explicit; no claim
of acquiring or releasing waived locks is made. No GPU job, reservation or
future grant remains. Production remains R201/R202; no default or numerical
kernel changed in these diagnostics.

| Window | Frozen plan SHA256 | Strong closure SHA256 | Release SHA256 |
|---|---|---|---|
| R213, 8K | `1fd876c34bf8829cb64d09c0cb9afaca84cff87d35e0e1d41d38d48a12537311` | `59fe2e462777eeb9d86fd780b170d63bac0ca32206e9a26c1b9d0a0e95fe70ad` | `eab9ff9c5ea811a9c07c341d9ce5a776c7b8844f07f7bccfa5071e10c1669189` |
| R214, 128K | `d0e3c1b96ba4b784ce5d90889eaae04e14d7cc0d4a525f7bf611e3cbb7cd58db` | `ff0db337803f84e80a96c838460fb4acad675abf5d0bd025130e36499e118c3a` | `44084278c051f8920917d5081174a3d17b57681df4265669139b654a5abdc5ef` |

[All 192 points and closure/source hashes](../../../../../development/validation/qwen-filemap-readiness-2026-10-22.json),
[128K CSV](FILEMAP-READINESS-128K.csv),
[offline reconciliation script](../../../../../../tools/analyze-q2-filemap-readiness.py).

## 13. R215 separates upload, initial cache state and later residency loss

R215 completes two more original-model walks through 128K, 64 depths each,
PP2048/TG1, the same physical IDs and the selected R201/R202 numerical module.
A link-only C17 observer records the original weight-upload ranges and advice,
four complete file-residency bitmaps, and the existing per-row read records.
It introduces no cache advice, payload touch, model mutation or numerical path.
Both frozen and independent CPU reviews pass; all 41 artifacts hash-verify.
These observations answer a causal question and are not a TG128 performance
qualification or a production improvement.

### 13.1 The loader-eviction hypothesis is not supported

Each walk performs 3,451 weight-upload reads returning 43,301,634,048 bytes;
their descriptors all carry `O_DIRECT`. Its 1,223 upload-copy calls account for
43,287,498,240 bytes. Neither read nor copy ranges overlap the PLE table.
No wrapped `posix_fadvise` call targets this inode during either observed
process. In particular, the fallback `DONTNEED` path is not reached.

The initial PLE cache residency is 50.236 GiB in pass A and 47.311 GiB in B.
Both retain exactly the same PLE page bits through upload finish and close:
**zero losses and zero gains**. Global file-reclaim counters also do not move
during upload. Cached memory grows by about 75 MiB, while GPU-active memory
grows to about 41.75 GiB. Removing the loader's fallback policy would therefore
not address the observed slow reads in these two walks.

Descriptor flags alone are not a per-read physical-I/O proof: upstream
[Btrfs documentation](https://btrfs.readthedocs.io/en/latest/Compression.html)
states that direct reads of compressed data fall back to buffered I/O. The
verdict here rests on the retained residency/range observations, not an
assumption that `O_DIRECT` bypasses every filesystem mechanism.

### 13.2 Runtime cache turnover is real, but most misses predate this walk

| Observation | upload-a | upload-b |
|---|---:|---:|
| PLE resident after upload, GiB | 50.236 | 47.311 |
| Initially resident PLE absent at exit, GiB | 3.087 | 17.441 |
| Initially absent PLE resident at exit, GiB | 0.162 | 12.830 |
| PLE resident at exit, GiB | 47.311 | 42.700 |
| Global file pages reclaimed in the final interval | 4,920,767 | 4,671,092 |
| Actual row reads with missing pages | 321,431 | 267,258 |
| Those reads already not fully resident after upload | 321,429 | 266,600 |
| Initially fully resident reads that later miss | 2 | 658 |

The final interval includes runtime setup, inference, checkpoint activity,
teardown and process exit. Its global `kswapd` counters increase; direct-reclaim
and global cache-drop counters do not. This is consistent with system reclaim,
but does not identify the evicting allocation or assign all reclaim to this
model. `mincore` scans are observations over an interval, not atomic snapshots.

The page-level join changes the interpretation: **99.9994% and 99.7538% of the
missing-page reads concern pages already missing after upload**. Only two and
658 reads lose initially resident pages before consumption; their first depths
are 122K and 110K. It would be incorrect to explain all current waits by the
large residency loss seen at process exit.

Each walk touches 1,800,830 distinct file pages, about 6.870 GiB of page coverage,
while returning about 623 MiB of row payload. Every successful read observes
all its pages resident immediately afterwards. Nevertheless, at process exit
340,084 and 267,256 requested pages are absent again, **18.8848% and 14.8407%**
of the touched set. This provides a concrete mechanism for an incompletely
warm repeat: pages read during a walk need not survive until its end.
There are no intervening missing requested pages at the A-exit/B-start boundary:
B's initial bitmap exactly matches A's final bitmap in the PLE range.

Minimum sampled `MemAvailable` remains 64.377/64.389 GiB. This includes
reclaimable memory and does not establish retention of any particular file
page. It is not evidence that reclaim or residency loss cannot occur.
The next missing attribution is the responsible live allocation/zone and
per-file reclaim, not another aggregate-RAM estimate.

### 13.3 Exposed delivery remains a separate, substantial latency term

| Summed diagnostic phases over 64 depths | upload-a | upload-b |
|---|---:|---:|
| PP elapsed, s | 124.407 | 116.747 |
| Exposed same-request row readiness, s | 31.282 | 23.310 |
| PP minus exposed readiness, s | 93.125 | 93.437 |

The remainder changes by 0.312 s while PP changes by 7.660 s. The accounting
again separates a large delivery variation from the remainder; it does not
turn that remainder into an independently measured GPU time.

| Physical context | A exposed readiness, ms | B exposed readiness, ms |
|---|---:|---:|
| 2K | 470.908 | 482.137 |
| 16K | 447.136 | 438.459 |
| 32K | 355.166 | 311.442 |
| 64K | 485.847 | 433.609 |
| 96K | 528.546 | 198.340 |
| 112K | 30.940 | 0.000 |
| 120K | 22.145 | 0.000 |
| 128K | 0.000 | 77.146 |

An absent-page read can remain expensive even at the last depth; B's 128K
absent-read median is 85.701 ms across only 12 absent/partial reads. Its resident
median is 0.410 us. A has no missing reads at that depth. Neither a universal
context threshold nor a monotonic degradation curve describes these data.
Depths also consume different corpus chunks; they are not repeat samples.

![Per-depth readiness and loss of initially resident requested pages](UPLOAD-RESIDENCY-128K.svg)

### 13.4 Numerical work still has to improve independently

The retained R207 control trace uses the identical numerical module. Rehashing
and re-attributing it preserves caller-specific HC classification instead of
classifying every `DenseF16` symbol as a stored F16 weight. The following is
kernel execution time for one new 2048-token chunk, not whole-request wall time
or a bandwidth estimate:

| Reached prefill family | At 2K, ms | At 128K, ms |
|---|---:|---:|
| Routed experts and preparation | 393.483 | 380.996 |
| HC projection and mixing | 342.861 | 340.666 |
| Dense projection via F16 operands, mixed stored formats | 313.040 | 307.754 |
| GDN/recurrent state | 127.289 | 122.220 |
| Attention and indexer | 45.716 | 335.822 |
| Q8 dense projection | 43.205 | 45.285 |

HC plus the dense F16-operand family account for **51.045%** of the 2K kernel
sum. The single reached stacked-SSM projection contributes 157.944 ms in 36
calls. The routed Q2-down and IQ2-BN128 kernels contribute 156.772 and 137.025 ms.
At 128K the attention/indexer family reaches **21.627%**: selected attention
is 217.112 ms, indexer scoring 85.380 ms and marking 33.023 ms. These are more
useful specialization targets than kernel-count growth or unspecified launch
reduction. Prefill and sustained AR still require separate decisions; a TG1
profile cannot qualify sustained TG128 decode.

The existing 16 open families remain unchanged. R215 closes a diagnostic inside
R02, not R02 itself. The concrete implications are:

1. Do not patch weight upload as the alleged PLE eviction source: this run
   excludes that hypothesis for the observed path.
2. Treat initial missing-page service and retention between requests separately.
   A bounded lossless delivery/retention candidate must count preparation,
   cache footprint, useful versus expanded bytes and the complete consumer.
   A known benchmark's future input must not be prewarmed outside its timer.
3. Continue P01/P05 with the actual dominant shapes. Before skipping an HC F32
   publication, prove every Q8/observation/steering consumer has an equivalent
   input. The proposed deferred-Q8 norm has different rounding and load costs;
   it is not a safe deletion of a redundant store.
4. Rank P07 separately at long context. Its measured growth cannot be repaired
   by a short-context-only variant or by faster file readiness alone.
5. Recheck retained small positives after delivery conditions are accounted for;
   keep every negative sample. A cleaner explanation of variance does not
   automatically promote an old candidate or erase complete-operator losses.

### 13.5 Qualification and closure

The observer passes 12 normal/ASan/UBSan CPU fixtures and 12 negative reader/
scope controls. Initial fixture-link and sandbox LeakSanitizer failures are
retained; the corrected link and outside-sandbox sanitizer run pass. No frozen
remote workload failed or was rerun. Both 128K commands, review, independent
saved-data replay and external retirement exit0. All 128 first output-ID
witnesses match the native reference; task quality is not assessed.

The diagnostic executable differs only in link-time host observation; its
GPU module remains `8e84fd136fc7fa17599bf61380e80def275ec18bcbfc22a8557435411ed5d92f`.
The observed remote CPU peaks are 82.0/83.5 C. Offline analysis is GPU-masked,
bounded and guarded at 98 C, below the owner's 100 C maximum.

Frozen plan `522d48f85927b5550eb0b67d91818d2d820ce54ce35d4e2a31ae889e8a012530`;
strong closure `6b9fe32454de54a774fb0e9ec532c3ba4598b6e64d0eb6dea38fb0a38dd27695`;
release `563a98449bba8e3ecff07b83fd9b6037ab8b703bd5c07851631137fd97bd5acb`.
Two external scans verify retired owned PID/start/groups, empty KFD, unchanged
model metadata and the exact registry release. The original-five-FD waiver
remains explicit; no lock acquisition/release is claimed. No owned GPU job or
future grant remains. Production stays R201/R202 and MTP optimization is paused.

[All 128 points, page joins, source hashes and numerical priorities](../../../../../development/validation/qwen-upload-residency-2026-10-22.json),
[CSV](UPLOAD-RESIDENCY-128K.csv),
[reproduction script](../../../../../../tools/analyze-q2-upload-residency.py).

## Reproduction and evidence boundary

[Portable audit, hashes, all metrics and exact reused trace binding](../../../../../development/validation/qwen-row-readiness-deep-audit-2026-10-22.json).
Local CPU reproduction is in
`evidence/q2-ar-prefill-recovery-20261019/r210-row-cache-first/deep-audit.py`
and `deep-report.py`. Both preserve original R209/R207 data and receipts.
The full C17 row-vector hash matches the independently checked R209 census.
No model tensor payload is read. Analysis and plotting are GPU-masked; peak
local CPU is 94.625 C, under the admitted 98 C guard and owner's 100 C ceiling.

The [completed R210 record](ROW-CACHE-FIRST-128K.md) remains separate from this
offline audit. It corroborates hits0.346859->0.587533%,but not a global speedup.
At2K both observed gathers have zero hits and32055reads, yet their service
times are1234.129/1736.477ms. At128K73fewer reads accompany1882.115/4.763ms
service,while uninstrumented PP changes-0.449%. One sequential TG1 observer
pair cannot explain the separate ABBA result causally. The read-service problem
remains open and production selection stays OFF.

The additional AR scripts are `ar-replay-audit.py` and `ar-depth-audit.py` in
the same local evidence directory. The former verifies four historical CSV/API
pairs, the latter both current-module128K traces. The final analysis/export
CPU peak is94.25C. Their receipts bind source/output hashes, raw collections,
every phase partition and the retained first matcher failure. They start no GPU
work and change no serving or benchmark implementation.

## 14. Next R02 intervention: bounded service-triggered issue credits

This is an unimplemented design following R216, not an admitted optimization
or a new proposal family. R216's64-reader comparison preserves all favorable
long-depth cells and all early reversals. It does not justify selecting width
from context length: every PP2048 gather still requests32768rows. Neither that
experiment nor a full32-reader queue establishes an SSD/memory ceiling.

The next candidate can keep a bounded64-worker pool but initially expose only
32 issued-reader credits. Workers use the existing queue mutex; a queued
request is eligible only when both its priority and current issue-credit bound
permit it. The highest-priority queued demand is considered before prefetch;
credits must not let lower-priority work bypass an unissued higher-priority
request. Already issued reads remain nonpreemptible, as in the current contract.
Do not create workers, timers or callbacks per request.

A large gather may expand to64credits only after a completed native eight-row
read batch demonstrates sustained slow wall service while unissued work remains.
A one-millisecond batch threshold is a **candidate discriminator**, motivated by
R209's retained millisecond read intervals, not a measured optimal setting or a
context threshold. Scheduler preemption can also trip it. Keep the wall-service
classification separate from a claim about physical I/O or decompression.
Small16-row AR requests do not request expansion. Initial wakeups and the
post-expansion credit return need explicit accounting: leaving all64workers
broadcast-awake for every AR request would repeat the R216 guard concern.

Before any model trial, the C17 implementation must prove all of the following:

- Preserve the original exact BF16 decode, row/output order, duplicate-copy
  behavior, cache policy, native read batches and error propagation.
- Maintain both request-local and whole-pool outstanding-credit invariants;
  do not accidentally allow two nonexpanded requests32credits each. Demand
  priority, generation identity, cancellation and final copying remain valid.
- A worker returning after cancellation/error releases its issued credit once;
  queued retirement never releases a credit for work that was not issued.
- All-worker slow-read, cancellation, close and partial-create/failed-join
  fixtures account for every owned worker and preserve borrowed output until
  actual retirement. Collect never means a GPU consumer has retired.
- The resident-read, small-demand and steady AR path avoid the expansion clock
  and secondary wake cost wherever possible. Charge every remaining clock,
  mutex operation and wakeup in the complete model comparison.
- Account for extra scratch, metadata and OS thread stacks separately. The
  R216+262912-byte reader-owned delta excluded those stacks; it cannot price
  a different implementation automatically.

Use private synthetic files and deterministic held-read/error fixtures first,
with focused normal and ASan/UBSan checks. Then compare the same canonical
PP2048/TG128 corpus walks through128K against the unchanged32-reader product;
retain all slow samples, AR guard losses and small favorable cells. Separate
service observations cannot be subtracted causally from those uninstrumented
runs. An implementation, a numerical fixture and measured useful performance
remain three separate gates. R222's exact HC-view window changes none of this
reader policy and must close before another GPU window is admitted.
