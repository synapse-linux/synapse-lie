<!-- SPDX-License-Identifier: MIT -->
# GLM original-Q8 placement component on .157

The frozen [r1 plan](../config/glm53-q8-placement-157-r1-plan.json) ran one
original-model component comparison on `.157` after three exact peer NON USE
declarations and a fresh five-lease/KFD/registry admission. The retained Qwen
ROCm Q8 vector body, original Q8_0 bytes and deterministic F32 activation
were identical between arms. Only the weight address changed: registered
GGUF mapping versus one untimed `hipMalloc` copy. Both commands exited 0;
28/28 complete F32 output pairs matched bit for bit. The fixture emitted
126 HIP-event timings, including 28 warmups, across seven roles. This is
component evidence, not a model PP/TG or high-context memory-fit test.

The SHA-pinned remote bundle was copied **after** the three peer declarations
and read-only preflight but **before** the runner acquired the five original
FDs. This conflicts with the frozen plan's stricter "no remote stage until
admission" field. No GPU process, model registration, remote build or model
payload read preceded the five-FD admission. The [coordination record](../config/glm53-q8-placement-157-r1-coordination.json)
retains this process deviation; the timing data remain diagnostic rather
than a fully plan-conformant qualification.

The original report's seven retained rounds alternate which arm goes first.
With an odd number of rounds, each arm receives four first and three second
measurements, or vice versa. On the three shared-expert roles, the second
measurement is about 33–37% slower regardless of placement. Their naive
arm medians therefore suggest that copying is 31–34% slower, while comparing
arms **at the same order** gives only small, inconsistent differences. Both
order strata and all original samples are retained; neither is promoted to a
model speedup.

| Original Q8 role | Naive copied / mapped | Same order: first | Same order: second | One-time allocation + copy |
| --- | ---: | ---: | ---: | ---: |
| KDA output | 1.015 | 1.009 | 1.015 | 961.0 ms |
| KDA value | 1.001 | 1.000 | 1.001 | 3.5 ms |
| DSA output | 1.018 | 1.002 | 1.026 | 337.6 ms |
| Shared gate | 1.326 | 0.974 | 0.990 | 1.7 ms |
| Shared up | 1.308 | 0.955 | 0.991 | 1.4 ms |
| Shared down | 1.344 | 0.975 | 0.987 | 1.4 ms |
| Vocabulary output | 1.010 | 1.010 | 1.012 | 498.1 ms |

Each same-order arm median contains only three or four observations. One
mapped DSA-output timing is **265.030243 ms** while that arm's median is
1.389314 ms; the outlier remains in the raw log and the original report.
The report tool now emits a v2 schema for future runs: it labels the old
arm-wide ratio as **unstratified**, includes both same-order ratios and sample
counts, and flags a first/second median difference above 10%. Replaying v2
against these unchanged raw samples reproduces all seven rows of the
independent order review exactly; a truncated log still exits 1.
The frozen v1 report and its source hash remain unchanged in the original
window evidence. [Offline v2 replay and checks](../evidence/glm53-q8-placement-report-v2-offline-r1/receipt.json).
The registered 96.5 GB mapping took 20.901 s in this run; HIP-event kernel
timings exclude it, activation packing and the listed allocation/copy cost.
The largest copied weight set was 674,037,760 bytes. Peak observed CPU
temperature was 60.125 °C.

The result gives no consistent material kernel-time benefit from copying
the sampled original Q8 weights. It does not justify duplicating up to
5.006 GB of selected Q8 tensors in a full-model policy, especially before
128K/256K/1M memory-fit measurements. It also cannot exclude a full-model
residency interaction absent from a component loop. Native AMD integer dot
and WMMA instructions already execute in the selected paths; Q8 time alone
is not evidence that ROCm arithmetic is bypassed. The next Q8 optimization
should first separate per-shape activation preparation, packed-weight reads,
scale application and kernel time in the full graph, while preserving the
same output and canonical input contract.

The original [raw samples](../evidence/glm53-q8-placement-157-r1-remote/q8-placement.stdout)
and [report](../evidence/glm53-q8-placement-157-r1-remote/q8-placement-report.json),
[same-order review](../evidence/glm53-q8-placement-157-r1-order-review.json),
[independent review](../evidence/glm53-q8-placement-157-r1-independent-review.json)
and [strong closure](../evidence/glm53-q8-placement-157-r1-strong-closure.json)
are retained. The independent report reproduction is byte-identical to the
remote report; all 13 collection artifact hashes verify. Two closure scans
find no owned PID/start or process group and empty KFD; the original model
stat is unchanged, ports 8000/19880 have no listener, and all five original
lease identities are reacquirable. Three final notices were queued with exit
0. [Coordination record](../config/glm53-q8-placement-157-r1-coordination.json).
