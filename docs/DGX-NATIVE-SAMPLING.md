# Owned CUDA sampling and original-model controls

The shared C17 generator can now consume a sampled-token loan from the owned
CUDA session. The complete 48-layer text forward stays in the native C17/CUDA
composition. Two sampler kernels replace the full-vocabulary D2H transfer and
host scan with an eight-byte result. Output credits, input commit, cancellation,
numerical validation and retirement retain the existing reactive boundaries.
The [sampling contract](CUDA-SAMPLING.md) defines selection and fallback.

All 26 original-model requests complete on the dedicated .158 GB10. Native
host/device sampling produces identical full output IDs in every workload.
Sampled prose differs from the unchanged upstream TensorFold forward at output
21. The diagnostic confirms different model logits, independently of sampling.
Neither forward parity nor the full performance target is closed.

The [additional owner-requested DGX Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark)
uses vLLM/NVFP4, FP8 KV and MTP3. Its prose sweep reports 48.7 token/s at C1 and
162.9 aggregate at C8, with 512K YaRN, BF16 recurrent state and full CUDA graphs;
structured counting is separate. These settings differ from native MLX4/int8
AR. Useful measured hypotheses are native batching, graph coverage, reduced
draft vocabulary and PLE read-ahead. Its one matched 32K chunk-width comparison
reports a 10.9% prefill gain at 8192 versus 2048, with a memory/serving-latency
tradeoff. These are research candidates, not established LIE gains or imported
AGPL implementation. Our native forward parity must be resolved first.

## Complete rates and timings

| Physical input / workload | Sampling | Output | Measured trials | Prefill to first sample (s) | Prefill (token/s) | Inter-output decode (s) | Decode (token/s) | First to last output (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 / prose, T1 | Host | 256 | 5 | 0.193747 | 330.326938 | 8.536889 | 29.870366 | 8.732938 |
| 64 / prose, T1 | CUDA | 256 | 5 | 0.191433 | 334.319758 | 8.547561 | 29.833071 | 8.738995 |
| 8192 / counting, T0 | Host | 32 | 5 | 4.148483 | 1974.697845 | 1.098977 | 28.208052 | 5.247885 |
| 8192 / counting, T0 | CUDA | 32 | 5 | 4.126704 | 1985.119472 | 1.080972 | 28.677890 | 5.201717 |
| 131072 / counting, T0 | Host | 256 | 1 | 83.192558 | 1575.525549 | 10.171051 | 25.071155 | 93.363609 |
| 131072 / counting, T0 | CUDA | 256 | 1 | 82.683535 | 1585.224926 | 9.160064 | 27.838233 | 91.843599 |

Each repeated row contains independently computed medians; timings need not
sum to the median total from another trial. Decode uses outputs minus one over
last-output minus first-output time. Prefill includes the first sample. Weight
loading, trial setup and retirement are separate in the
[all 26-trial CSV](benchmarks/2026-10-03/dgx-native-sampling/measurements.csv) and
[campaign CSV](benchmarks/2026-10-03/dgx-native-sampling/campaigns.csv).
Short/8K arms have one additional excluded warmup each. Long arms have no
request warmup and one observation each. Load times are respectively
137.327225/90.130801, 92.292903/94.618036 and 106.533014/95.528503 seconds
(host/device); these serial arms have uncontrolled page-cache/thermal history.

![Every measured native trial, prefills and decode](benchmarks/2026-10-03/dgx-native-sampling/benchmark.svg)

Short prose gives no stable decode improvement. The 8K medians differ by 1.67%
with overlapping ranges. The 128K pair observes 11.04% higher decode throughput,
but one serial pair does not establish a repeatable causal gain. Prefill at 128K
still falls below 8K. These controls isolate the requested sampling mode within
the native composition; they do not isolate a reactive scheduling change.

Earlier unchanged original TensorFold AR controls use the same physical prompts,
seed, output limits and sampling settings:

| Original AR reference | Output | Prefill (token/s) | Decode (token/s) |
| --- | ---: | ---: | ---: |
| 64 / prose, T1, five measured trials | 256 | 370.315110 | 35.069621 |
| 131072 / counting, T0, single observation | 256 | 2237.467962 | 31.811647 |

These are earlier-window controls, not interleaved measurements. The native
performance gap remains; prose output identity also fails. Original MTP/lookup
rates belong to a different mode and must retain that label. See
[original controls and speculative limits](TENSORFOLD-DECODE.md#ar-controls-with-the-same-256-outputs).

## Shared conditions and numerical diagnostic

Checkpoint `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP`, revision
`dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`, affine4/group32, SSD PLE,
int8 KV, context capacity 262144, C1 and AR are fixed. Maximum prefill chunk is
2048; the 64-token case has effective chunk 64. One inference owner and
16 bounded I/O workers serve fresh state each trial. Seed 1234, K20/P0.95,
T1 prose and T0 counting, final-row prefill logits, no prefix reuse, MTP,
vision or HTTP are used. The same native executable serves all six arms.

At output ordinal 20 (zero based), absolute position 84, both engines have the
same 64 input IDs and 20 generated IDs. Read-only observers capture the complete
BF16 rows: 248320 values, 496640 bytes each. Only 3208 values are exactly equal;
maximum absolute difference is 2.375, RMS 0.3334362538896898. The unchanged
original NumPy rule applied offline to each row selects native 2582 and original
1144, reproducing the observed mismatch. Token 2582 has native logit 18.5 versus
original 17.625; token 1144 is 20.75 in both rows. This establishes a forward
numerical difference rather than a sampler-induced difference. The first
differing layer and its cause remain to be located.

All 256 greedy 128K IDs agree with upstream; 8K IDs agree with the existing
counting oracle. That coverage cannot replace sampled-prose quality parity.
[Diagnostic values and row hashes](benchmarks/2026-10-03/dgx-native-sampling/logits-diagnostic.json)
and executed observers are retained. Instrumented runs supply no performance
evidence.

## Native qualification and ownership

Native .158 Debug, Release and ASan/UBSan pass 7/7 focused CTests each, covering
ABI/result loans, budget/span validation, late cancellation, allocation/enqueue/
copy/numerical failures, discard recovery, retained failed close and benchmark
parser/backend continuity. CPU logits are visibly synthetic; no CPU model
forward is implemented. A fresh full native CUDA build, 2160 host/device
token/error vectors, generation/session GPU checks, sampler memcheck/initcheck
and shared-generation memcheck pass.

Bounded racecheck passes for both complete full-vocabulary kernels at actual
T1/K64 (`--launch-skip 3632 --launch-count 2`). The preceding skip 3616 run passes
T0/effective K1, despite configured K64, and is recorded separately. The expensive
exhaustive racecheck is stopped by the owner controller, supervisor 125/container
137; its incomplete result remains failed. Two earlier native CPU compile
attempts exit 2 (misleading indentation and missing fixture extern); corrected
native builds pass. Initial local preparation/path refusal receipts remain
under persistent `evidence/native-sampling-r1/`. No result is overwritten.

Runtime capsule `c96f78d2659355ce` has 1248 files. Latest CPU/report capsule
`4bf53b550b682db8` has 1249; all 174 compiled `src/`, `include/`, `kernels/`
paths match the GPU-qualified capsule. Executable SHA256 is
`64c869e2eb333d0472d4b263dbaf1c0cce02651b1a94753dc28e539bed30261b`.
All five capsules verify unchanged. Jobs use the existing pinned CUDA image,
network disabled and read-only model/source mounts.

Postflight at 1791035724779671775 ns verifies 151 collected files, 387 recorded
owned identities absent and collector absent, GPU free and the same lease
device 66306/inode 35395086 available before acquisition. TensorFold remains
stopped; its full configuration, image and canonical mounts are preserved.
Fan/firmware supervision reaches 12/12 without stopping solely for maximum fan
power. Model telemetry peaks GPU 75/platform 86.4 C, minimum GPU headroom 10 C,
with no violations. No host tuning, dependency installation, service deployment,
.157 action or publication occurs.

[Qualification, failures and boundaries](benchmarks/2026-10-03/dgx-native-sampling/verification.json)
bind the values to exact source/executable and ownership receipts. Raw archives
remain persistent locally and on .158. Reproduction is offline:

```sh
python3 -B docs/benchmarks/2026-10-03/dgx-native-sampling/analyze.py \
  --evidence evidence/native-sampling-collected-r1
python3 -B docs/benchmarks/2026-10-03/dgx-native-sampling/plot.py
```

Numerical parity, full performance parity, native batching/shared prefill,
next-chunk PLE read-ahead, graph replay and tokenizer/shared HTTP binding remain
open. Custom MTP and vision remain assigned to the other fork.
