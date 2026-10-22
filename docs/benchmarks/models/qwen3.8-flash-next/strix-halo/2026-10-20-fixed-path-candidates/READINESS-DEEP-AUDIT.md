<!-- SPDX-License-Identifier: MIT -->
# Prefill/readiness and ordinary-AR deep audit — October 22

The retained measurements identify two separate costs: substantial GPU compute,
and highly variable PLE row-read service that can expose a one-to-two-second
dependency wait. The completed cache-first experiment addresses a replacement
limitation but confirms limited reuse and mixed throughput. It cannot by itself be the
plan for the entire prefill/decode target.

This audit adds no model run, source-policy change or numerical conversion.
It rechecks 32 hash-bound R209 syscall streams, the exact C17 row vectors at all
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
