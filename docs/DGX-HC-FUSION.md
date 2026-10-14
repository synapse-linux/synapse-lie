# Fused HC in the complete original engine

The C17/CUDA text engine now uses the pinned TensorFold three-kernel HC decode
path: normalization/down projection, activation/injection, then up projection/
stream mixing. Eligible decode rows up to 16 use fusion; prefill, larger rows
and unsupported slice/split geometries retain the five-kernel path. All borrowed
intermediates and rounding contracts remain available. Native checks establish
functional correctness. The complete original-model comparison establishes
**no throughput improvement**; the overall performance target remains open.

## Complete resident comparison

Dedicated .158 GB10, original checkpoint revision
`dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`, capacity262144, chunk2048, int8 KV,
C1, 16 fixed I/O workers and one inference owner. Both arms load weights once,
run one warmup and five measured fresh-state sessions. Input is the same
repetitive 8192 physical tokens; output is32 greedy tokens, seed1234/top-k20/
top-p0.95. MTP, vision and prefix reuse are absent. The separate single-trial
candidate CUDA profile is excluded from medians. All13 sequences match every
one of the32 preceding reference output IDs.

| Arm | Single load s | Prefill median s | Prefill median token/s | Observed prefill min–max | Decode median token/s | Observed decode min–max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate HC | 126.748116 | 4.102051 | 1997.049677 | 1993.493783–1999.162163 | 28.538057 | 28.206529–28.721401 |
| Fused decode HC | 125.658707 | 4.113314 | 1991.581424 | 1988.618614–2002.673359 | 28.159371 | 27.620218–28.333530 |

Observed medians change−0.27% prefill and−1.33% decode. Five serial trials and
overlapping ranges, with uncontrolled GPU/filesystem warming, establish neither
significance nor a stable regression. They do not support a speedup or parity
claim. Prefill includes readback/sampling/scheduling; decode uses31 inter-output
intervals and excludes the first token. Loading, setup, generation and retirement
are separate in the [complete12 trial rows](benchmarks/2026-10-03/dgx-hc-fusion/measurements.csv)
and [all records/distributions](benchmarks/2026-10-03/dgx-hc-fusion/measurements.json).

![All measured samples and observed ranges](benchmarks/2026-10-03/dgx-hc-fusion/benchmark.svg)

## What the full-model trace shows

The candidate decode GPU interval is1.095985 s, with0.896055 s of kernel
execution and31248 calls. It uses3007 fused normalization/down calls totaling
61.964 ms and3007 fused up/mix calls totaling54.389 ms; activation totals15.978 ms.
There are no separate normalization/mixing decode calls. Prefill retains the
separate path:4.096356 s interval,4.056088 s kernel execution and7907 calls.
Dense/grouped projections remain large costs. These are totals within one
profiled request, not independent operation latencies. See
[every phase/kernel total](benchmarks/2026-10-03/dgx-hc-fusion/profile-phases.json).

The earlier [writeback profile](benchmarks/2026-10-03/dgx-hc-writeback/profile-phases.json)
uses the same baseline binary, but comes from a different campaign. It records
37262 decode calls:6014 more than this candidate, consistent with removing two
calls for each of3007 HC readouts. Its separate normalization/down total is
51.645 ms, versus61.964 ms here. This cross-trace observation suggests extra
work inside fusion can absorb the submission savings; it is **not a matched
baseline profile or a causal isolation of the throughput difference**. Reducing
kernel count alone does not establish performance acceptance.

No inference thread, I/O worker, callback, host wait or synchronization is added.
The existing C17 readiness/credit/completion flow is preserved. This qualifies
a numerical-kernel port, not a reactive speedup. Full-model graph replay, GPU
sampling, PLE next-chunk read-ahead, native GPU batching/shared workspace and
tokenizer/production HTTP binding remain base-engine work. MTP/vision remain
with the other fork. This campaign adds no long-context, concurrent-serving,
general quality or matched TensorFold performance result.

## Exactness, provenance and restoration

All41 native arms pass: focused Debug and ASan/UBSan3/3 each, CUDA build,
16 synthetic and10 original-HC-weight cases,16 guard cases,78 graph windows,
resident C1/C2 fixtures and CUDA memcheck/initcheck/racecheck. Rows1/7/16/17/33
cover fusion eligibility and fallback. All used readout intermediates match the
decomposed path exactly, as does clear-guard execution. Independent scalar/FP64
GPU oracles, chunk/in-place/graph checks and input immutability are retained.
Original HC-weight tests use synthetic activations; the separate complete-model
runs above supply original-weight generation evidence. See the
[26 operator records](benchmarks/2026-10-03/dgx-hc-fusion/operator-cases.json).

Candidate source capsule`071c17bb0cdbc562` produces benchmark SHA256
`c507f812d1ed66ef15ce5da59d95785b3fcaa6cdef162a7bb66820c2088bb728`.
Baseline capsule`60c9679c988b3d5d` produces SHA256
`c883d2466da43968fee9b7c2d8867bffa437233ca06129bfc35a1f4118cd3044`.
The fusion arithmetic/policy derives from official TensorFold MIT pin
`191188075bca56a7c71074a79375eb4c1cb22e1c`, family`qmm.py`/`forward.py`;
`third_party/tensorfold-audit.json` records source hashes and selected derivations.
No TensorFold Python runtime is called by the owned engine. HC ABI1 and executor
ABI2, span lifetimes, state publication and metrics contracts stay unchanged.

All three complete-model arms and the stop/restore controller exit0. The pinned
TensorFold reference is restored healthy/idle with full configuration, image
and canonical mounts preserved. At1791018663642559841 ns, final postflight
verifies90 recorded identities absent, both source capsules immutable, the
same lease free and220 collected files by hash. GPU/platform peaks are67/76.5 C;
minimum MemAvailable39968043008 bytes. The
[verification receipt](benchmarks/2026-10-03/dgx-hc-fusion/verification.json)
retains every command exit. Sources, builds and evidence are persistent. No
dependency installation, host tuning, .157 action or publication occurs.

Rebuild the derived report without executing inference:

```sh
python3 docs/benchmarks/2026-10-03/dgx-hc-fusion/analyze.py
python3 docs/benchmarks/2026-10-03/dgx-hc-fusion/plot.py
```

The analyzer requires the retained local evidence collection; plotting uses an
already available Matplotlib. Raw evidence is never rewritten.
