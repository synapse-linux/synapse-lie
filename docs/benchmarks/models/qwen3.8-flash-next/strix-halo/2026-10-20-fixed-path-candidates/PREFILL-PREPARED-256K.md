<!-- SPDX-License-Identifier: MIT -->
# Actual prepared-prefill dependency attribution through 256K

R267 completes two original-Qwen Q2 C1 AR corpus walks, 128 physical frontiers
each, from 2K through 256K. PP2048/chunk2048/TG128, exact physical IDs,
ctx262273/YARN2, RAM0/liveOFF/SSD0 and carried-prefix snapshots match the retained
protocol. All 256 output vectors match the pinned native witnesses. MTP remains
paused. Normal R223 numerics and private R260 numerics are unchanged; the only
additional code is the previously GPU-qualified, link-only C17 observer.

This closes actual CPU-to-device attribution, not a new unprofiled throughput
comparison. Only eight prepared regions per arm are profiled. Every frontier
still executes all 128 AR output tokens. The earlier
[full ABBA throughput table](IQ2-CONTEXT-COMMIT-MODEL256K.md) remains the
performance reference; these instrumented times must not replace it.

## Main result

Across the eight observed prepared regions, native device gaps total 5,837.377ms.
At least 5,740.757ms (98.345%) coincide with the actual row-reader wait. Candidate
gaps total 9,986.541ms, with at least 9,880.441ms (98.938%) in that wait. Each
quantity is measured within its own process/pass. This establishes that nearly
all observed GPU idle time is exposed row-readiness latency; it is not inferred
from a preceding kernel name or by subtracting different traces.

The six eligible IQ2 kernel totals improve 821.390 to 798.802ms (-2.750%). This
positive component result is retained. It cannot overcome the much larger
readiness variation here. At 256K the target saves 3.626ms and whole kernel union
saves 5.006ms, while gaps increase 390.835ms; the observed prepared span grows
385.536ms. The exact DMA/kernel/overlap/gap delta ledger closes without clamping.

|Physical context|Native IQ2 ms|Private IQ2 ms|Native device gap ms|Private device gap ms|Native wait in gap, lower bound ms|Private wait in gap, lower bound ms|
|---:|---:|---:|---:|---:|---:|---:|
|2048|137.868|137.681|1076.025|1395.798|1062.554|1375.314|
|8192|135.860|136.326|1177.824|1526.911|1167.772|1516.763|
|65536|137.787|133.882|801.966|942.305|791.158|931.893|
|131072|137.101|133.340|198.519|893.956|187.440|882.591|
|196608|136.839|133.132|1133.424|1395.210|1121.515|1383.519|
|229376|137.274|133.389|634.274|1461.017|618.370|1450.201|
|249856|136.191|132.486|367.662|1532.827|356.797|1519.486|
|262144|136.199|132.572|447.682|838.517|435.149|820.673|

The private IQ2 path is selected only at the six profiled depths from 64K
through 256K. Both 2K/8K points run native kernels, yet their host waits also
grow. Identical inputs and reader policy do not ensure identical OS residency.
This pair does not prove that changing IQ2 makes storage slower. Every selected
numerical dispatch/geometry matches after normalizing just the qualified IQ2
symbol, using per-agent/queue/stream FIFO order.

## What is and is not expensive

Across all 128 points per arm, reader-wait medians are 738.696/1,205.235ms.
Actual CPU copy medians are only 1.133/1.139ms; each copies exactly 20,971,520
bytes once. The upload API medians are 0.080/0.081ms. All 16 profiled uploads
correlate to one H2D DMA operation each, taking 0.828–1.150ms, with no correlated
GPU copy kernel. The original dtype and BF16-to-F32 preparation are unchanged;
this is no evidence for a lossy precision change.

The upload wrapper and marker endpoints give a measured clock-offset bracket,
6.38–10.079 microseconds wide at these points. Both guaranteed and possible
reader-wait/device-gap intersections are retained; there is no assumed identical
host/GPU clock or cross-run subtraction to estimate critical wait. Kernel and
DMA interval unions account for overlap and close to each observed marker span.

The separate read-only process-I/O monitor starts partway through native. It
brackets 44 native waits and all 128 candidate waits. Five/25 waits have a
strictly positive physical-read lower bound even at one-second resolution.
These counters cover the whole owned GPU process and all its threads: they
are **not** PLE-file byte counts, syscall-duration evidence, storage causality
or a measured hardware bandwidth limit. Missing/zero lower bounds mean only
that this coarse observer cannot resolve that interval.

## Preserved review failure and recovery

Both model commands, both profiler wrappers and both masked preflights exit0.
The frozen remote reviewer exits1 at its first frame because it expects
`submit_demand`; the actual staged reader correctly emits `submit_prefetch`.
`lie_row_stage_submit` passes `LIE_ROW_PREFETCH`, including for the current
request. That priority label does not mean a future corpus chunk was warmed.
The original launcher/collector exit1, failed review, strong/release `passed:false`
and exact traceback remain unchanged.

A separate read-only CPU replay changes only that label in the checker. All
other command, physical input/output, status, geometry, runtime code-object,
clock, copy and ledger gates pass. Forty-three negative controls reject corrupt
events, including the wrong stage-priority label. All 56 collected artifact
hashes are verified before and after replay. No inference is repeated to repair
the checker, no saved trace or command is changed, and no original failure is
relabeled exit0. The qualified outcome is recovered diagnostic attribution.

## Remaining intervention and selection decision

The context selector exists and is observed at its exact boundaries; automatic
promotion of the complete private 64K..256K interval remains unqualified. Keep
the positive IQ2 component and every prior positive/negative performance cell.
Do not choose isolated winning cells from this single profiled pair.

The next focused block is the reached row service: reconcile the retained
128K syscall/filemap/cache/read-concurrency experiments with this actual 256K
critical-path ledger, then qualify a phase/context-specific service intervention.
Do not merely retry more readers, cache-first or RANDOM advice globally: those
have retained mixed results. Current evidence distinguishes readiness from the
20MiB CPU copy and DMA; it does not yet distinguish current per-file read
latency, page population, decompression, scheduler delay and cache contention.
No new model window is frozen/admitted by this report. All16 optimization
families and the overall PP/AR targets remain open; normal R223 stays selected.

## Evidence and closure

- [All 256 exact host frames](PREFILL-PREPARED-256K-HOST-FRAMES.csv).
- [All 16 selected device profiles and wait bounds](PREFILL-PREPARED-256K-DEVICE-PROFILES.csv).
- [Portable complete frames, per-kernel deltas, commands, corrected replay,
  original failures and receipts](../../../../../development/validation/qwen-prefill-boundary-model256k-attribution-2026-10-23.json).
- Raw local traces and immutable collection:
  `evidence/q2-ar-prefill-recovery-20261019/r267-prefill-boundary-model256k/`.

Plan SHA256 `ebf57a89773370b379d5838f6699bd38bc3cf38ff23b956e803bed1b4029a667`.
Original strong receipt SHA256 `6f15368a1f0712bb866f3f1a083eb27278d3015c0f65a324ff64ec122ef76688`;
release SHA256 `9ea5f9fc7c8e3b4212a42214ef9b49fc21f18284e09d58a181af8599114dab1a`.
Release is recorded at 11:34:07UTC. Two independent external scans find all
owned PID/start identities and groups absent and KFD empty; exact registry,
boot and original model metadata match. Standing FD/GLM-off owner waivers mean
`leases=[]`, `owner-waived-five-fds`: no lock ownership/release/reacquisition
claim. No foreign cleanup, remote build/install/tuning/model hash/mutation or
future grant. No owned GPU work remains.
