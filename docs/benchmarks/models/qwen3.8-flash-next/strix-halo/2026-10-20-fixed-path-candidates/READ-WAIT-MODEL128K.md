<!-- SPDX-License-Identifier: MIT -->
# R285: long-context PLE read waits, partial diagnostic

The instrumented original-model walk completes all64 frontiers through128K.
The measured step after8K coincides with increased PLE row-service waiting.
The saved same-numerical-module GPU trace shows no blanket fallback to generic
kernels after8K. These are distinct evidence sets, not a cross-run causal
subtraction or a throughput comparison.

Frozen full qualification remains **failed**. The model and observer exit0;
the frozen reviewer exits1 because kernel symbol addresses are hidden. A
separate strict offline replay also exits1: ten wrapper reads at6K and three
at10K do not match the selected syscall capture. No original failure is
replaced. A separate partial analysis passes its stated consistency checks
and reports62 completely matched frontiers and two incomplete frontiers.
It does not turn the full qualification into a pass.

## Actual timing scope

One C1 AR `synapse-lie-bench --suite corpus-walk-core` walk, PP2048,
chunk2048, TG128, capacity262273, RAM prefix cache0, live cacheOFF, SSD cache0,
carried corpus checkpoints, no MTP. Exact saved R242 observer executable,
R223 numerical module. The extra instrumentation affects these durations;
do not interpret them as normal throughput measurements.

The table reports milliseconds for each2048-token increment. The core wait
overlaps the row-service interval; the columns must **not** be added.

| Context | Instrumented prefill ms | Core waits for PLE ms | PLE service ms | Syscall/wrapper association |
|---|---:|---:|---:|---|
| 2K | 1299.724 | 77.465 | 94.799 | complete |
| 8K | 1612.818 | 278.677 | 295.029 | complete |
| 10K | 2294.437 | 954.883 | 970.640 | 3 unmatched reads |
| 16K | 2302.858 | 936.857 | 952.076 | complete |
| 32K | 2500.016 | 1101.677 | 1118.547 | complete |
| 64K | 2883.715 | 1449.029 | 1465.169 | complete |
| 128K | 3029.459 | 1520.558 | 1537.267 | complete |

Between8K and10K, prefill grows681.618ms, PLE service675.611ms and the
core's explicit wait676.206ms. The wrapper clocks are complete; the three
unmatched10K syscall records prevent complete syscall attribution there.
At16K and128K, both independent read records match completely. At128K, the
core waits1520.558ms inside3029.459ms of instrumented prefill. This identifies
the row-preparation dependency as the immediate place to investigate; it
does not establish filesystem compression as the sole underlying cause.

## What the reader states establish

All5,269,877 raw events satisfy the wire/lifecycle checks; recorder loss/error
counters are zero. There are2,100,475 selected completed reads and1,060,541
raw switch pairs, including835 outside-read observer pairs. These zero
counters did not detect the13 wrapper/syscall discrepancies. That is why
independent call correspondence remains necessary. The13 wrapper intervals
sum3.331422ms; they are retained as unknown, not assigned invented stacks.

A separate CPU audit places all13 intervals strictly inside their service
frames: ten consecutive reads on one thread at6K, and three on another at10K.
They are not clipped service-boundary records. The old wrapper stores neither
FD/offset nor CPU identity, so these saved records cannot reconstruct each
filter decision or identify the missing-capture cause. No record is recovered
and neither failed review changes. Future observer work needs those identities
and entry/filter/exit reason counters; it must not waive the discrepancy.
[Saved burst audit](../../../../../development/validation/qwen-read-wait-missing-bursts-2026-10-24.json).

At128K, the matched32-reader suspension sums are48734.314ms before an
observed wakeup,24.543ms after it and1.077ms with unknown wakeup. These are
overlapping thread-duration sums, not elapsed wall time. The measured
post-wakeup dispatch delay is small here. The data do not yet separate the
upstream initial I/O, compressed-page completion, residency and reclaim
dependencies that cause the pre-wakeup wait.

A same-boot ftrace function-address map was read without changing
`kptr_restrict` or tracing settings. It is partial: nearest-entry names and
offsets can cross an untraced function. No codec/mmap/reclaim cause is claimed
from those provisional names. Raw PCs remain in the retained analysis.

## Kernel-selection answer and next boundary

The source HC8192 bound tests batch rows. PP2048 remains eligible even at128K.
The saved64-frontier trace keeps dense, HC and routed specialized entries;
attention remains residual WMMA, including a late-V variant beyond a64K
prefix. Long-context attention/indexer optimization remains open, but the
evidence does not support an across-the-board generic path beyond8K.

Next resolve the13-record observation discrepancy, then distinguish the
reader's upstream completion/residency mechanism and admit a bounded
lossless remedy with ordinary PP2048/TG128 controls. Do not rerun an unchanged
curve, promote a noisy context cutoff or warm future corpus input outside
measured work. R02 and all unclosed kernel-family items stay open; normalR223
and MTP's paused status remain unchanged.

## Closure and evidence

All31 collected hashes verify. Strong closure, registry release and
independent external process/group/BPF retirement pass; no owned GPU job
remains. The standing five-FD waiver is recorded as
`owner-waived-five-fds`; no waived lock acquisition or release is claimed.
The frozen reviewer error and both offline outcomes are retained.

Plan `8751e3fac0453b46a5d1b156660ae7c1fa4434b6d867f08ff9fd39e48dd4ed30`.

Strong `460f89e4c7ecc6fa33fba2bd0c7f8d3ac733663971b89554ac77143d18bfcc87`; release `334ac7bc48f83d9db874aeb3401b49aa5079deb129d9330f0b20643b106f5aee`
at `2026-10-24T01:02:30.602567+00:00`.

[All64 rows and hash-bound limitations](../../../../../development/validation/qwen-read-wait-model128k-r285-2026-10-24.json),
[timing CSV](READ-WAIT-MODEL128K.csv),
[same-module saved dispatch audit](../../../../../development/validation/qwen-long-context-dispatch-audit-2026-10-24.json).
