<!-- SPDX-License-Identifier: MIT -->
# Prefill/readiness deep audit — October 22

The retained measurements identify two separate costs: substantial GPU compute,
and highly variable PLE row-read service that can expose a one-to-two-second
dependency wait. The next cache-first experiment addresses a replacement
limitation but has limited address-level opportunity. It cannot by itself be the
plan for the entire prefill/decode target.

This audit adds no model run, source-policy change or numerical conversion.
It rechecks 32 hash-bound R209 syscall streams, the exact C17 row vectors at all
64 depths through 128K, and the R207 control trace. The R210 original-model
comparison was admitted separately and is still running. Its results must not
be inferred from the address simulation below.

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
| PLE encoded-row cache | Original BF16 rows, 320 bytes each | The R210 policy under test |
| Filesystem page cache | File pages and their storage-service history | A likely source of variability; residency and physical I/O remain unmeasured |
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
and submission now performs extra cache probes. R210 must measure complete
PP/AR and submission cost before a decision, including every negative cell.

Even perfect retention of every earlier prompt row would still leave 26,044
first-in-prompt rows at 128K. Its encoded-only cumulative footprint would be
561,748,160 bytes, before metadata and outputs. This opportunity bound does not
authorize a larger allocation or prove it would help. [All 64 address rows](PLE-CACHE-ADDRESS-AUDIT-128K.csv).

## 5. What this changes in the optimization order

These are refinements of existing roadmap items, not new completed families:

1. **Close R210 before changing its scope.** Review all eight walks, exact native
   outputs, submit/read/wait cost, matched PP/AR and external retirement. Retain
   a small supported benefit if present; do not promote from the serial replay.
2. **Resolve the remaining read-service cause in R02.** Separate page-cache
   misses, actual device requests, asynchronous decompression and scheduling.
   Use bounded validated observation or a one-factor issue-width comparison;
   do not change mount options, rewrite the checkpoint, flush caches or alter
   clocks to make the diagnosis appear cleaner.
3. **Price a replacement-policy intervention before another capacity increase.**
   The head/reuse imbalance motivates a same-budget retention hypothesis,
   measured with real request order and decode interference. Compare complete
   submission and consumer time; count discarded reads and metadata. A different
   hash constant alone is not that intervention.
4. **Continue dominant GPU work separately.** Dense projections, HC and routed
   preparation remain roughly 1.0 second of the retained short-context GPU sum.
   At long context, attention/indexer becomes similarly material. P01/P02/P05
   and P07 remain required even if row waits are improved. Existing positive
   Q8 decode and HC producer/consumer optimizations remain selected.
5. **Establish sustained AR attribution before the next large decode claim.**
   The retained R166 single-step evidence ranks Q8 dense/vocabulary at 50.622%
   and HC at 20.368% of kernel time, but includes a cold first-step boundary.
   It is not a steady TG128 trace. R207/R209 TG1 diagnostics do not supply that
   missing sustained decode evidence. Preserve eager/capture/replay distinctions.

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

The [running R210 record](ROW-CACHE-FIRST-128K.md) remains separate from this
offline audit. No new speedup, production default or completed model window is
claimed by this document.
