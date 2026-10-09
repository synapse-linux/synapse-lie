<!-- SPDX-License-Identifier: MIT -->
# GLM routed task capacity at the original 16K point

The compact expert dispatcher builds IQ2 and Q2 task lists on the GPU, then
launches a C17-bounded grid. It does not read the task count back to the host.
A temporary count-only probe on the original antirez GLM-5.3-Flash-Q2 model
observed 336 routed calls in a physical 16,384-token/TG128 request. Each
2048-token chunk has 16,384 expert assignments to 288 experts:

| Task list | Previous capacity | Observed live tasks, mean (range) | New capacity |
|---|---:|---:|---:|
| Paired IQ2 gate/up, tile 64 | 611 | 423.86 (366–458) | 539 |
| Scaled Q2 down, tile 48 | 719 | 505.09 (456–535) | 623 |

The probe synchronized for host inspection, so its timings are **not**
performance evidence. Its source is preserved as
[`experiments/glm53-routed-count-trace.patch`](../experiments/glm53-routed-count-trace.patch)
and is absent from the active kernel. The original-model count run exits 0,
matches all 128 saved greedy IDs, and independently strongly closes on .155.

For `A` assignments, `E` experts and tile width `B` divisible by the 16-row
bucket padding, at most `P=min(A,E)` buckets are occupied. The first task in
each occupied bucket consumes one assignment; each additional task consumes
at least `B` more. Thus `P + floor((A-P)/B)` bounds the task list even if IDs
repeat or all assignments land in one bucket. The C17 plan uses this bound
for both lists and their scratch extents. The old bound overallocated the
launch grid and scratch; the new one changes no numerical kernel or route
order. Focused Release CTest 2/2 and native ASan/UBSan 2/2 pass.

## Original-model comparison

The two saved vector-QK controls and the new capacity build use identical
physical IDs, eight 2048-token chunks, TG128 greedy, context capacity 32768,
cache off, no warmup and the installed ROCm profiler. The controls were not
rebuilt or rerun. The candidate binary SHA256 is
`a302c3f54ec1795a5535c96d7dcc32f44955d25c6f9ad8c936870fe8af5ab1f1`.
Its exact executable is saved at
`run/glm53-routed-cap-r1/candidate/synapse-lie-bench`, and the frozen source
archive is `evidence/glm53-routed-cap-source-r1/source.tar.gz` (SHA256
`f9a441ed6abf10584c116085f5180da1d9b1c87363091a7c35cb42bab56af4c6`).
All 128 generated IDs match the saved scalar parent.

| Measure | Saved r1 | Saved r2 | New capacity |
|---|---:|---:|---:|
| Prefill seconds | 64.193 | 68.676 | 67.483 |
| Prefill tokens/s | 255.230 | 238.569 | 242.789 |
| Paired IQ2 kernel sum, 336 calls, seconds | 11.523 | 11.207 | 10.550 |
| Scaled Q2 kernel sum, 336 calls, seconds | 6.671 | 6.837 | 6.807 |
| Prefill GPU kernel sum, seconds | 63.906 | 64.293 | 67.314 |
| Prefill GPU idle gap, seconds | 0.279 | 4.369 | 0.152 |
| Decode seconds, unchanged code | 17.710 | 29.683 | 15.079 |

The profiler verifies the paired launch grid falls from `32×611` to
`32×539` CTAs and scaled Q2 from `32×719` to `32×623`. The paired IQ2
component improves 0.657–0.972 s versus the two controls, but Q2 is within
their range. KDA, dense Q8 and mHC become slower in the candidate trace;
whole prefill remains inside the control interval. This is a retained,
format-preserving **kernel/dispatch** improvement, not a demonstrated
complete-prefill, decode, quality or .157 gain. The count probe also shows
about 115 paired and 118 down slots remain empty on an average chunk after
the bound reduction. A further dispatcher design must avoid those slots
without a host count synchronization or a new long-lived buffer; measure its
actual kernel and whole-model impact before promotion.

The two .155 runs exit child/runner 0 and have independent strong closure at
00:39:06 and 00:42:47 UTC on 2026-10-09: model stats unchanged, owned
processes retired, KFD empty and the original lease free. Four final peer
notices were attempted, but MCP transport failed; delivery is not claimed.
No .157 run or reactive-path change occurred.

- [Count plan](../config/glm53-routed-count-model16k-155-r1-plan.json) and [raw count output](../evidence/glm53-routed-count-model16k-155-r1/command.stderr)
- [Candidate plan](../config/glm53-routed-cap-model16k-155-r1-plan.json) and [trace attribution](../config/glm53-routed-cap-model16k-attribution.json)
- [Count closure](../evidence/glm53-routed-count-model16k-155-r1/strong-closure.json) and [candidate closure](../evidence/glm53-routed-cap-model16k-155-r1/strong-closure.json)
