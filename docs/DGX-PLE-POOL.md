# Fixed C17 read pool in the original CUDA model

The shared engine now distributes sparse PLE reads over a precreated I/O pool.
`--io-workers 1..64` controls the CUDA benchmark's gather pool (default16 for
mapped RAM, native 64 for SSD); explicit SSD 16 selects the fallback profile.
All sessions share the applicable pool; all SSD tables share one native pool.
The inference owner remains one thread. Queue admission,
completion notifications, cancellation latches and buffer loans stay in the
C17 core, outside HTTP. This is not native GPU multisequence batching.

The generic `lie_io_batch` contract separates weight geometry from scheduling.
The affine4 gather retains its sorted/deduplicated/coalesced reads and scatters
exact bytes into the original row order. It groups up to 64 disjoint reads in
its existing 1 MiB scratch window, drains before reuse, and verifies source
identities after all groups. The weight library creates no threads. Every item
finishes before batch return, including on failure; the lowest failing item
index supplies the diagnostic. No running read loses its buffer loan.

The fixed pool is created once per queue. The configured participant count
includes the future-I/O caller; a 16-participant pool creates at most 15 helper
threads, and a 64-participant pool at most 63. Each helper requests a 512 KiB
stack, so the gather pool adds at most 7.5 MiB or 31.5 MiB respectively. The
caller stack is already charged to its future-I/O queue. Guard pages/TLS/runtime
overhead are additional. The benchmark JSON plan reports participant count,
helper count and stack bytes and includes the stacks in `accounted_bytes`.
For SSD reads, the native TensorFold pool counts its calling thread among the
requested participants and serializes whole batches. LIE's SSD pipeline has the
same whole-gather serialization. For a batch of `n` runs, the C pool grows to
`min(n, workers) - 1` persistent helpers before its future-I/O caller starts
item zero; completed early reads do not suppress helper creation. A batch with
at least 64 runs therefore uses the caller plus 63 helpers, while every run is
still processed when the batch is larger than 64. The generic pool retains two
dispatch lanes for other callers, but SSD gathers enter one at a time. The
throughput effect remains unmeasured until conversion is complete. This source
correction is not built or tested; earlier qualification and throughput
receipts describe the preceding code.
There is no per-request thread creation, model forward on CPU, page-cache flush,
FD access-hint change or host tuning. PLE tables remain on disk. Optional SSD
KV persistence is a different feature.

The policy follows the native SSD-reader mechanism in MIT MiaAI recipe patch
0003 at `c506d4c1498a32be7f8f9bd5555a2105caea9c10`; LIE owns the C17 implementation,
bounds and shutdown rather than importing its PyTorch extension/singleton.
See `third_party/MiaAI-TensorFold-LICENSE`, [I/O](IO.md), [weights](WEIGHTS.md)
and [ABI changes](ABI.md). Static consumers rebuild for the extended I/O structs.

## Qualification

On `.158`, the complete native core suites pass **41/41** in Debug and
ASan/UBSan with leak detection. Deterministic barriers prove concurrent dispatch
at 1/4/64 workers, cancellation/stop while reads are active, retained result
loans, nested dispatch refusal, deterministic failure, reuse without allocation
or new workers, partial helper creation and retry after failed joins. Follow-up
checks cover rollback join failure and reporter metadata/export; two CTests pass
in both configurations, including 14 Python report cases (one optional plot skip).

Sparse PLE fixtures compare the 1/16/64-worker path with the serial gather,
including every observed synthetic read-failure boundary. Original one-token
and 33-token gathers match byte-for-byte in native and ASan runs, including
statistics. The complete synthetic GPU session, generator and benchmark pass;
session/generation CUDA memcheck and initcheck report no errors. CPU fixtures
and sparse row checks are separate from original-model inference below.

The complete Release model executable is built afresh from the 641-file source
capsule `8b0544c96d013392`, SHA256
`f3a3fabafaabe26c52029e9e9ab9ddf0c9bf858537bb543c3d41dacef89db4eb`.
Capsule `56ed32e52a7d6742` adds follow-up tests, reporter CSV fields and docs;
production source/header/kernel/client bytes are unchanged. Both source manifests
and the current production files verify by hash.

## Whole-model measurements

Original affine4 checkpoint, 8192 physical input tokens, C1, capacity262144,
chunk2048, int8 KV, 32 greedy outputs, top-k20/top-p0.95/seed1234. The controlled
number-list/template prompt is unchanged from prior tests. No MTP or prefix
reuse. All four arms produce the same 32 IDs, also matching the earlier
TensorFold reference. This repetitive workload is not a quality test.

There is one observation per arm, in the displayed order. Each process loads
the model separately; OS page-cache effects are uncontrolled and loading is
excluded from rates. The profiled arm is separate from unprofiled measurements.

| I/O workers | Profiler | Load s | Setup s | Prefill-to-sample s | Prefill token/s | Decode s (31 intervals) | Decode token/s | Generation wall s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | no | 128.540976 | 0.236714 | 4.598818 | 1781.327289 | 1.425292 | 21.749929 | 6.024111 |
| 16 | no | 125.979733 | 0.178106 | 4.129912 | 1983.577219 | 1.150189 | 26.952092 | 5.280102 |
| 64 | no | 113.732788 | 0.208737 | 4.109162 | 1993.593645 | 1.128836 | 27.461912 | 5.237999 |
| 16 | CUDA + OS runtime | 117.294545 | 0.206775 | 4.180501 | 1959.573665 | 1.148930 | 26.981621 | 5.329432 |

The 16-worker observation improves prefill throughput by 11.35% and decode by
23.92% over the serial control. The 64-worker increment over 16 is only 0.50%
for prefill and 1.89% for decode here. This single observation does not establish
an optimum. The later source-parity correction selects 64 for native SSD runs;
the measured 16-worker arm remains historical and unchanged.
GPU session allocation remains 5709588232 bytes. Total accounted bytes are
85232978344 / 85240842664 / 85266008488 for 1 / 16 / 64 workers respectively.

The older exploratory TensorFold 8K result remains 2597.50 prefill / 34.76 decode
token/s, with different allocated slots, resident features and timing boundaries.
The overall performance target is not met. This increment does not extend the
128K candidate qualification, which was previously thermally interrupted.

## What the trace establishes

The new 16-worker trace records up to **16 simultaneous pread calls** from 16
I/O threads. These are buffered file reads, including OS page-cache effects;
API tracing is thresholded and does not establish physical SSD traffic.

| Phase | Recorded preads | Sum across threads ms | Union of read intervals ms | Read/GPU-kernel overlap ms |
| --- | ---: | ---: | ---: | ---: |
| prefill | 3589 | 802.201264 | 83.243440 | 28.145728 |
| decode | 1487 | 601.932912 | 56.247392 | 9.420688 |

Do not interpret summed thread time as request latency or bandwidth. The
largest recorded pread is 10.698 ms during prefill / 10.382 ms during decode.

Relative to the previous vector-attention trace, the accumulated decode gap
between the linear-layer check and PLE embedding falls **229.805984 → 67.004960
ms** over 31 intervals. Kernel time is nearly unchanged, **892.101760 →
889.185856 ms**. The previous trace was from another window with CUDA tracing
only; this one also traces OS runtime APIs. These observations support the I/O
concurrency mechanism, without identifying every remaining gap as disk latency
or proving a general reactive scheduling speedup. The asynchronous owner/credit/
completion pattern was already present. The configured five-slot TensorFold
reference remains eager, without CUDA graph replay.

## Retirement and retained failures

All four original-model children/supervisors return exit0. The window controller
returns **125** when its post-restart Docker `Mounts` comparison differs. It did
not preserve that failing inspect payload, so the exact transient difference
cannot be reconstructed. No mount/configuration mutation command was issued.
Eight subsequent leased, read-only inspections verify identical complete mount
entries, configuration and image, and the reference is healthy/idle with
PID179774/start70506921. The original result remains unchanged; recovery has a
separate receipt. No second stop/start or tuning was needed.

The first offline trace analyzer also returns exit1 because it requests the old
`profile-8192` name. Corrected analysis uses `profile16-8192`, with no repeated
inference. At **1791009040548511210 ns**, postflight verifies 56 owned identities
absent, both source capsules intact, the same lease free and 144 collected files
by hash. Model-window GPU/platform peaks are 62/70.2 C; minimum MemAvailable is
39994490880 bytes. Source/evidence remain persistent locally and on `.158`.

![Original 8K I/O worker rates and the separate PLE gap traces](benchmarks/2026-10-03/dgx-ple-pool/benchmark.svg)

- [Full measurements and allocations](benchmarks/2026-10-03/dgx-ple-pool/measurements.csv)
- [Exact output IDs and timings](benchmarks/2026-10-03/dgx-ple-pool/measurements.json)
- [Qualification and identities](benchmarks/2026-10-03/dgx-ple-pool/verification.json)
- [Independent restoration check](benchmarks/2026-10-03/dgx-ple-pool/restore-verification.json)
- [Read concurrency and overlap](benchmarks/2026-10-03/dgx-ple-pool/io-profile.json)
- [Decode gaps](benchmarks/2026-10-03/dgx-ple-pool/decode-gaps.json)
- [Native reporter CSV](benchmarks/2026-10-03/dgx-ple-pool/runs.csv)

MTP and vision remain with the other fork. Remaining base-engine work includes
fused numerical paths, next-chunk PLE read-ahead, native GPU batching, shared
prefill workspace and production tokenizer/client binding, followed by repeated
matched context/concurrency qualification. The current benchmark still reloads
weights between processes; resident repeated trials are needed for that matrix.
