# Original-model attention workspace comparison

Date: 2026-10-03. Device: NVIDIA GB10 on dedicated `.158`. All four LIE arms
execute the same original 48-layer affine4 checkpoint, greedy AR, C1,
capacity262144, chunk2048, int8 KV, 32 outputs and seed1234. MTP is disabled.
Prompts contain a controlled repetitive number list inside the original chat
template. These are physical-token performance workloads, not context-quality
tests. There is one observation per arm, no warmup series or confidence interval.

The tiled version reuses 256-row QSA/selection/attention scratch while retaining
wide projections. Its device allocation per session falls from 6416023288 to
5709588232 bytes: **706435056 bytes (673.7 MiB)** saved. This is planned owned
allocation, not total process RSS. The tiling does not apply to one-row decode.

| Prompt | Version | Load s | Setup s | Prefill-to-sample s | Prefill token/s | Decode s (31 intervals) | Decode token/s | Generation wall s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | baseline | 127.774 | 0.242 | 7.801 | 1050.18 | 1.752 | 17.70 | 9.552 |
| 8192 | tiled | 126.178 | 0.198 | 7.623 | 1074.64 | 1.605 | 19.31 | 9.228 |
| 131072 | baseline | 122.765 | 0.267 | 141.703 | 924.98 | 1.794 | 17.28 | 143.497 |
| 131072 | tiled | 115.397 | 0.195 | 143.475 | 913.55 | 1.716 | 18.07 | 145.191 |

All 32 output IDs agree before/after at both lengths. The 8K prefill time falls
by 2.28%; the 128K prefill time rises by 1.25%. These observations establish no
consistent prefill improvement. Decode differences cannot be attributed to
tiling: the one-row decode branch is unchanged, and timing variability is not
estimated by this run. Loading and setup are excluded from prefill/decode rates.

Prefill-to-sample includes completed logits and first sampling; it is not
isolated kernel time. Decode rate uses 31 inter-output intervals, with the first
output belonging to prefill. Capacity is 256K; executed prompt coverage here is
128K, with no claim of 256K/1M execution or long-context quality.

Native Debug and ASan/UBSan each pass four focused CTests. The GPU fixture
passes 12 full/tiled bitwise comparisons with nonzero synthetic data, both KV
formats, PP/TG, partial tiles, sparse selection and sticky-fault recovery. The
78-window synthetic graph regression passes; CUDA initcheck reports no errors.
The receipt retains an initial zero-output fixture assertion and the subsequent
build-controller failure; neither is silently replaced by the successful retry.

The pinned TensorFold service is stopped and restored under the own lease with
its configuration unchanged. Its initial raw-ID requests returned HTTP400
because the CUDA endpoint requires text. Those rejected requests supply no
reference timings. The subsequent text-roundtrip comparison is recorded below.

- [Measurements, all timings and memory fields](benchmarks/2026-10-03/dgx-attention-tiles/measurements.csv)
- [Exact outputs and per-token timestamps](benchmarks/2026-10-03/dgx-attention-tiles/measurements.json)
- [Qualification, source/binary identities and exit codes](benchmarks/2026-10-03/dgx-attention-tiles/verification.json)
- [Prompt construction and admitted window driver](benchmarks/2026-10-03/dgx-attention-tiles/model-window.py)

Source provenance: bounded attention organization follows MIT TensorFold
`families/qwen4_exp/cuda/forward.py` at
`191188075bca56a7c71074a79375eb4c1cb22e1c`; `third_party/TensorFold-LICENSE`
continues to apply. This change imports no new numerical dependency or model
weights. LIE owns device guards, lifetime validation and C17 orchestration.

Native multisequence batching, shared prefill workspace, next-chunk PLE
read-ahead and shared-client binding remain engine work. MTP and vision belong
to another fork.

## TensorFold reference, same physical input

The pinned service accepted the same 8192 physical IDs after lossless decode/
encode verification, and returned the same 32 raw output IDs as both LIE arms.
Greedy settings, int8 KV, chunk2048 and capacity262144 agree; MTP is off and
`cached=0`. TensorFold retains five allocated slots plus its existing MTP/vision
weights, while LIE allocates one base-model session. TensorFold timings come
from the HTTP response and LIE uses the direct client boundaries above. Neither
comparison has repetitions or controlled filesystem cache state.

| 8K workload | Prefill-to-sample s | Prefill token/s | Decode s | Decode token/s |
| --- | ---: | ---: | ---: | ---: |
| LIE, attention tiles | 7.623 | 1074.64 | 1.605 | 19.31 |
| TensorFold, no drafts | 3.1538 | 2597.50 | 0.8918 | 34.76 |

The measured base-engine target is **not met**: this exploratory observation
shows LIE slower in both phases. MTP cannot explain that gap because drafts
were disabled. Batching also does not explain a C1 gap by itself. Remaining
optimized host/kernel paths need measurement; no reactive scheduling speedup
can be inferred from these runs.

The 128K reference client was retired by the supervisor after ACPI temp1/temp6
reached **85.2 C** against the existing **85 C** limit; GPU temperature was
72 C. Supervisor exit125 and child signal15 are retained. The server later
reports healthy/idle with zero running requests. There is no completed 128K
reference response and no valid 128K reference rate. No thermal limit, service
configuration or host tuning was changed.

[Reference response, exact IDs, telemetry and failure receipt](benchmarks/2026-10-03/dgx-attention-tiles/tensorfold-reference.json).

![LIE before/after observations](benchmarks/2026-10-03/dgx-attention-tiles/benchmark.png)
