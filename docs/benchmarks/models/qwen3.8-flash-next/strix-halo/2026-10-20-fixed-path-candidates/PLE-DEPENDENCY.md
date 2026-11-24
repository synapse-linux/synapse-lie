<!-- SPDX-License-Identifier: MIT -->
# PLE dependency localization — October 21

The largest exposed PLE delay is waiting for rows to become ready. Across the
32 retained points, unfinished rows account for 99.4521% of the sum of the
measured HC-combine-to-PLE-narrowing gaps. Actual CPU copies take
0.9466–1.2548 ms; correlated GPU H2D copies take 0.3162–1.1509 ms. This directs
the next investigation to reader dispatch, row I/O and decoding, rather than
assuming that the upload or attention arithmetic explains the second-scale gap.
Those reader contributions have not yet been separated from one another.

This is a diagnostic result, not a speedup. No policy, arithmetic, default,
model, benchmark implementation or task harness changes. The selected product
remains R201; the HC parallel publication option remains default OFF.

## Matched diagnostic protocol

Two independent original-Qwen-Q2 C1 AR processes walk 2K..32K in 2K steps.
They use the unchanged canonical `synapse-lie-bench --suite corpus-walk-core`,
physical IDs and exact prefix snapshots of R207: PP2048/chunk2048, context262273,
YARN2, RAM0/liveOFF/SSD0, no MTP, ignore-EOS. TG1 is explicit because these are
profiles. There are no throughput measurements or task-quality claims.

The observer bench SHA is
`90642fef012bb7b99398d76dbcabb4bbe44ccd74fa0dad3305bc5cf6189bdc1c`.
The complete HIP module is identical to R207, SHA
`8e84fd136fc7fa17599bf61380e80def275ec18bcbfc22a8557435411ed5d92f`.
Every original static-link input is hash-identical. Link-only C17 wrappers
observe submit, wait, stage-copy completion, actual `memcpy` and actual
`hipMemcpyAsync`. Production call sites are checked in the linked executable.
The observer preserves every original call, argument, output and return status.
Normal and ASan/UBSan fixtures check multidimensional completion counts, nested
stage waits, copy contents, pending-output lifetime and HIP error propagation.
`completion.elements` counts the whole output, not elements per row.

ROCm records kernels, HIP APIs and memory copies separately. All 32 uploads
match one HIP API envelope on the same thread and a H2D copy correlation ID.
The nested API timestamps validate the CPU/trace clock relationship. There is
no copy-byte CSV field: the wrapper records the actual 20 MiB argument. Each
completion has 32,768 rows and 5,242,880 float elements. Stored rows remain
BF16/160 elements, using the already admitted buffered I/O policy; the row
cache remains distinct from the disabled serving KV RAM cache.

## Reader variability at identical depths

All values are milliseconds. The reader interval spans submitted-to-ready;
the exposed gap excludes GPU kernels. The full CSV retains all 16 depths in
each process, including slow samples.

| Context | Reader A | Reader B | Exposed gap A | Exposed gap B |
|---|---:|---:|---:|---:|
| 2K | 1082.779 | 5.428 | 1053.183 | 0.329 |
| 4K | 1212.853 | 5.207 | 1184.814 | 0.347 |
| 8K | 99.556 | 644.241 | 71.609 | 616.390 |
| 16K | 1204.151 | 46.969 | 1177.156 | 17.951 |
| 22K | 1270.300 | 39.141 | 1243.270 | 9.602 |
| 26K | 1164.496 | 140.500 | 1137.547 | 113.628 |
| 32K | 1218.612 | 45.771 | 1191.685 | 16.862 |

[All points and separate copy/API timings](PLE-DEPENDENCY.csv).
The same inputs can be fast or slow at the same context. This excludes a
context-size-only explanation of these observations. It does not isolate
filesystem/page-cache pressure, device service, row decoding, cache locks or
CPU scheduling as the underlying cause. Reader counters describe cumulative
logical read calls/bytes and cache hits, not physical storage traffic or DRAM
bandwidth. The two processes are neither cold-cache guarantees nor identical
machine-state replicas. Do not subtract the gaps from throughput and present
the result as achieved performance.

For each observed GPU dependency gap the following five clipped intervals
partition its duration exactly: rows not ready; ready to consumer return;
consumer return to upload call; upload API; upload return to first PLE narrow.
Actual GPU copy intervals are reported separately and never added twice. CPU
upload calls may precede execution of the preceding GPU kernel; the retained
GPU copy correlation establishes the asynchronous dependency.

## Collection, reviewer failure and closure

All 32 original-model jobs exit0. Physical inputs, output tokens and every
per-depth prefill kernel count match R207 native control. All 38 collected
artifact hashes verify. No HC parallel kernel executes.

The frozen reviewer and launcher retain exit1. Its selector asked for the
absent demangled `NarrowKernel<half>`; the actual symbol is
`NarrowKernel<__half>`. Its CPU-call ordering assumption also cannot associate
the already-ready asynchronous cases. Corrected **offline-only** analysis uses
the exact retained symbol and HIP-correlated GPU-copy interval; all32 clock,
copy and exact gap-partition checks pass. Positive, already-ready async and nine
invalid-input CPU fixtures discriminate the checker. The frozen plan, failed
review, original traces, exit codes and strong receipt remain unchanged. No
GPU rerun is used to recover the analysis.

Strong closure
`a56666b211fa28c898834ba4d5243c7ce3c041bb04f5b1d3dc7587a7f7652388`;
release
`8b045bc7595a394aa7441f51c199dac541587ee2795dc35dfd8cecbe418e93da`.
External two-scan owned PID/group/KFD/modelstat/registry verification passes.
CPU maximum88.625 C, GPU80 C. Standing original-five-FD/GLM-off waivers apply,
without a held/released-FD claim. No owned GPU job, waiter, reservation or future
grant remains. No remote build, installation, tuning, conversion or cleanup.

The next open R02/readiness item is to separate reader service and CPU preparation
before selecting a bounded optimization. Existing PLE lookahead and buffered
I/O are already present. Wider HC admission, 128K timing recovery, 256K,
concurrency, MTP and task quality remain open; this diagnostic closes none of
those acceptance gates.

[Binding, all measurements, counter snapshots and failure recovery](../../../../../development/validation/qwen-ple-dependency-2026-10-21.json).
