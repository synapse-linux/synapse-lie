<!-- SPDX-License-Identifier: MIT -->
# HC deferred mix: retain low-chain registers — R540

Status: private source/CPU/static preparation complete; GPU numerical and
performance qualification pending. R509, its R520 full256K curve and the MTP
pause remain unchanged. No new inference, throughput or quality claim.

## Paid target and distinct mechanism

The retained R508 first2048-token diagnostic attributes 305.265933ms to HC
(24.975% of1222.283691ms). The actual deferred mixer owns46calls/40.796161ms;
this3.34% share is the target, not the whole HC family. Native entry
`lie_hip_qwen_hc_mix_deferred` uses original F16 weights M10240/K320, 2048rows,
null Q8 publication, and16x40 CTAs of512threads. Its neighboring48call normalized
Q8-view branch is distinct and is not changed. No new GPU profile was run.

Keep the low K16 chain in its original wave registers. Only the high chain
publishes gates to the existing padded LDS planes. Low-chain waves exchange
their two half-wave gate streams with wave32 shuffles, then compute the same
rounded low+high F32 sum, ordered four-stream F32 FMAs and original F32/F16
publications. Every lane executes its shuffle before choosing the writer.
The stage-entry/end matrix barriers remain; two epilogue barriers publish high
and retire all readers. Tail token predicates remain. The private borrowed-span
binding admits only the existing full2048/no-Q8 envelope, so this is not generic
shape or normalized-Q8-view qualification.

This differs from R204/R436: those publish both chains into separate doubled
LDS arenas and use the common consumer. R436 current-view latency regressed
0.2866%,3/6 favorable; it remains negative. R530 only narrowed the ABI; R533
retiled BM128. Neither axis is repeated here. No donor build, foreign source,
model conversion, quantization or precision reduction is introduced.

## Costs and tradeoffs

| Static field | Selected native | Register epilogue |
|---|---:|---:|
| VGPR |242|250|
| SGPR |33|30|
| LDS bytes |24576|24576|
| Scratch / spills |0|0|
| Explicit arguments |11|11|
| Kernarg bytes |344|344|
| Full-function packets |3817|6883|
| Static barrier packets |26|18|
| Static WMMA packets |16|16|

Source-level gate requests per CTA fall from524288 to262144bytes and source
CTA barriers44to36. These are logical requests, not measured physical traffic.
GEMM geometry, K16 chains and accumulation work are unchanged. The epilogue uses
half as many active writer lanes, doing more work per lane; new shuffles and
higher register/static instruction counts are material costs. Reduced LDS
requests/barriers alone do not establish faster execution or occupancy.
No measured bandwidth ceiling is available for this operator.

## Invariant and CPU checks

The exact R509 numerical compiler/options produce a native control and one
private candidate locally with GPU visibility masked, nice10 and sequential
HIP compiles. All24original full function bodies and metadata, and20public host
entry bodies are byte-identical in both objects. Full11argument layout and
workgroup ABI remain. Removing only the private preprocessor branches restores
the previous shared body exactly. Whole-function ISA extraction checks every
encoded byte, including all return blocks, and excludes padding. Two invalid
global private selections refuse compilation.

Four CTests pass: integer output provenance and native borrowed-span admission,
each normal and ASan/UBSan/LSan outside sandbox. The map covers5242880destinations,
41943040chain/stream identities and four deliberate mapping defects. Binding
checks retain8245refusals and640tile bijection. These are CPU integer/ownership
checks, not numerical inference or GPU parity.

The first CPU link exited1 because the new target omitted existing C17
`qwen_hc.c`/`qwen_token_ops.c`. Preserve that failure, add the two existing owner
sources, then complete the four tests without recompiling either HIP object.
Peak local CPU82.375C under98C. No remote command, model read or GPU use occurred.

## Remaining acceptance

Build the rejecting complete-array/FP64 fixture over this exact numerical
object. Bind actual full11argument graphs, loaded image, distinct poisons,
changed inputs and unsupported-Q8 refusals. Keep the isolated mixer test separate
from complete producer/down/mix/injection chain qualification. Measure balanced
AB/BA complete-chain latency and retain every warm/slow pair. A useful result
still needs the shared bench/server caller and matched original-model
PP2048/TG128 through256K with ordinary-AR guards before any default admission.
Approximately2300PP/37AR remains open; broader P05 is not closed.
