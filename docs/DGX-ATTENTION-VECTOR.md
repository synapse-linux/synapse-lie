# Vector cache reads in original-model CUDA attention

The complete C17/CUDA text engine now loads sixteen adjacent cache channels per
thread. Int8 uses a 16-byte read and one F16 scale for those channels;
BF16 uses two 16-byte reads. Shared-memory writes pack BF16 pairs. Four-byte
aligned borrowed cache views retain a scalar-word fallback, so public alignment,
extents and the C17 ABI do not change. There is no new allocation, host wait,
thread, model format or runtime dependency in the inference path.

The numerical algorithm remains the MIT TensorFold attention/kvquant path at
`191188075bca56a7c71074a79375eb4c1cb22e1c`. Vector reads follow its contiguous
operand grouping; CUDA mapping, guards and memory ownership remain LIE-owned.
Midpoint dequantization, BF16 rounding, kWidth4 MMA order, softmax/chunk/H32
reduction and all fault/cancellation/completion semantics remain unchanged.
`third_party/TensorFold-LICENSE` continues to apply.

## Focused qualification

Native `.158` tests pass 13 exact int8 comparisons (partials, output and gate)
against the previously captured pinned TensorFold oracle, plus five independent
GPU FP64 BF16 controls. Every case also checks four-byte aligned K/V views
against the aligned result. Cases include dense/sparse selection, 1/7/33/256
rows, tile/chunk edges, 256K/1M operator capacity, graph replay, upstream/numeric
faults, cache/query immutability and recovery. Twelve full/tiled block cases
pass. CUDA memcheck and initcheck report zero errors.

The new source capsule is `a190e50fbddd04e9` (629 files). The changed attention
object and fixture are compiled on `.158`; unchanged Release engine objects
come from verified capsule `31482bf8fc6e1531`. This is the same complete model
path as the previous shared-memory-layout checkpoint. No reference engine is
linked into production; compiled TensorFold oracle modules are test-only.

An isolated synthetic trace compares the same 256-row sparse workload in the
old and new fixtures. The first attention chunk kernel takes 10.936768 ms
before, 1.969376 ms after; its compiled TensorFold control takes 0.765344 and
0.765408 ms respectively. These are individual profiled synthetic launches
with the idle reference resident, not whole-model throughput or an isolation
claim. They motivated the original-model comparison below.

Optional Nsight Compute counters fail with `ERR_NVGPUCTRPERM` (exit1), while
the fixture completes successfully. No privilege, driver setting or clock
change is attempted. Nsight Systems traces are available. This counter failure
is retained separately from the passing numerical/sanitizer checks.

## Original-model comparison

The campaign uses the original affine4 checkpoint, C1, capacity262144,
chunk2048, int8 KV, 32 greedy outputs, seed1234/top-k20/top-p0.95. The two
physical prompts have exactly 8192 and 131072 tokens and preserve the same
controlled number-list/template workload as earlier comparisons. These are
performance inputs, not long-context quality tests. Loading/setup are separate.

There is one observation per arm. The baseline is the previous shared-memory
layout; the candidate adds vector cache loads. All three completed 8K arms
produce the same 32 IDs as the earlier TensorFold reference. The completed 128K
baseline also matches the preceding 128K output IDs.

| Prompt | Version | Load s | Setup s | Prefill-to-sample s | Prefill token/s | Decode s (31 intervals) | Decode token/s | Generation wall s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | baseline | 130.489194 | 0.205506 | 7.546795 | 1085.493943 | 1.645541 | 18.838792 | 9.192336 |
| 8192 | candidate | 129.141098 | 0.201910 | 4.420693 | 1853.103281 | 1.285075 | 24.123102 | 5.705768 |
| 8192 | candidate, profiled | 127.646869 | 0.217435 | 4.467057 | 1833.869471 | 1.316400 | 23.549070 | 5.783458 |
| 131072 | baseline | 124.936494 | 0.214905 | 139.652025 | 938.561397 | 1.719393 | 18.029622 | 141.371419 |
| 131072 | candidate, thermal stop | 119.594762 | 0.179089 | — | — | — | — | 68.515149, incomplete |

At 8K, observed prefill throughput increases **70.72%** and decode **28.05%**.
This does not establish repeatability or the TensorFold performance target.
Its earlier exploratory 8K result is 2597.50 prefill and 34.76 decode token/s;
allocated slots, resident features and timing boundaries differ. Device session
allocation stays 5709588232 bytes in all five LIE arms.

The 128K candidate is stopped at ACPI temp1/temp6 **85.0 C**, against the
existing 85.0 C limit; GPU temperature is 72 C. Supervisor exit125 / child130,
position110592, zero output tokens. Its partial wall duration is retained,
but no prefill/decode rate or 128K gain is derived. No thermal limit, driver,
clock or host setting is changed. This is not an allocation failure or a
completed context-quality result.

## Profile and remaining engine work

| CUDA trace | Attention prefill s | Attention decode s |
| --- | ---: | ---: |
| previous shared-memory layout | 3.689936576 | 0.394240192 |
| vector cache reads | 0.643140288 | 0.042938016 |

The baseline trace is from the preceding window with the same baseline binary;
the candidate trace is the separate profiled arm above. Kernel counts remain
7907 for prefill and 37262 for decode. These profiled kernel totals are separate
from the unprofiled throughput pair.

The candidate trace spans 1.316177312 s between first/final vocabulary readbacks,
including 0.892101760 s of kernels. Its largest internal gap is between the
linear-layer check and PLE embedding: 0.229805984 s across 31 intervals,
maximum 0.023621696 s. This is a boundary observation, not an isolated SSD latency
measurement or a measured reactive scheduling penalty. LIE currently serializes
deduplicated PLE reads on its bounded I/O worker; upstream SSDTable uses up to
16 read batches. Measure that path before attributing the gap or changing it.
The configured five-slot TensorFold reference uses eager MultiDecoder execution,
with no CUDA graph replay. Optional one-slot capture is a distinct upstream path.

The existing C17 inference owner, bounded I/O and asynchronous completion remain
unchanged. No reactive speedup is claimed from this numerical-kernel change.
MTP and vision remain with the other fork. Base work still includes PLE read
overlap, remaining fused numerical paths, native GPU batching, shared prefill
workspace and production tokenizer/client binding, followed by repeated matched
whole-model qualification.

The exclusive window restores the pinned TensorFold container healthy, with
image/configuration/mounts preserved: PID165482/start70318457. Postflight at
1791006821703477015 ns verifies all 52 owned process identities absent, the
unchanged lease free, three source capsules intact and 130 collected files by
hash. Controller exit125 remains recorded for the thermal stop. Raw logs/traces
are retained in persistent local `evidence/` and on `.158`.

![8K rates and attention kernel times; 128K candidate incomplete](benchmarks/2026-10-03/dgx-attention-vector/benchmark.svg)

- [Complete timings and allocations](benchmarks/2026-10-03/dgx-attention-vector/measurements.csv)
- [Raw records, output IDs and per-output times](benchmarks/2026-10-03/dgx-attention-vector/measurements.json)
- [Qualification, identities and thermal-stop receipt](benchmarks/2026-10-03/dgx-attention-vector/verification.json)
- [Baseline profile](benchmarks/2026-10-03/dgx-attention-vector/baseline-profile.json)
- [Candidate profile](benchmarks/2026-10-03/dgx-attention-vector/candidate-profile.json)
- [Decode gaps](benchmarks/2026-10-03/dgx-attention-vector/decode-gaps.json)
- [Reproducible chart source](benchmarks/2026-10-03/dgx-attention-vector/plot.py)
