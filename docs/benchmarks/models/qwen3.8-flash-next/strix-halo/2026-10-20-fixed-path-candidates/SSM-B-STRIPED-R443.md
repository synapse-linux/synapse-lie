<!-- SPDX-License-Identifier: MIT -->
# Cooperative SSM B-owner — R443 measured negative

Keep native cooperative SSM input ownership. The private R442 candidate passes
the complete numerical gate, but complete projection-plus-boundary latency
regresses **9.7180%**, with zero favorable measured pairs out of six. Normal
shared R420/R421 bench/server selection and paused MTP remain unchanged.

## Complete numerical and runtime evidence

All 22 complete guarded raw/convolved output pairs are bit-identical; required
stores, zero/asymmetric operands, inactive tails and immutable inputs pass.
All 44 original encoded FP64 witness pairs and 22 one-bit rejection controls
pass. Three changed-input graph replays independently retain the same weights,
distinct input values and changed outputs. All 48 timed complete output-pair
comparisons match the retained full reference. No additional quantization or
precision conversion is introduced; original-F32 fidelity/task quality remain
separate open requirements.

All three actual graphs, 16 nodes, 136 explicit arguments and 13 dependencies
match the original bindings. Both loaded HSA storage roles contain the exact
complete audited R442 module. The numerical object was linked without
recompilation; original complete-array/store/tail/FP64/graph helper ASTs remain
unchanged. Six CPU CTests, including sanitizer and legacy reader controls,
plus 57 method and 16 fresh-state refusals pass.

## Matched complete-operator timing

Original Q8_0 weights/F16 input, M16384/K2560/N2048, 10240 convolution channels,
four taps. Three distinct weight allocations contain identical original
payloads, with separate output banks. Eight rounds alternate AB/BA; the first
two remain declared warmups. Before every arm, eight untimed three-bank graph
replays complete and synchronize. One three-bank replay is timed with events;
every complete timed output is checked. Copies, archive, graph creation, CPU
oracles and conditioning are outside the interval. Positive delta is slower.

| Order | Native ms/call | Private ms/call | Latency delta | Faster pairs |
|---|---:|---:|---:|---:|
| All | 4.782189 | 5.246924 | +9.7180% | 0/6 |
| AB | 4.738561 | 5.246984 | +10.7295% | 0/3 |
| BA | 4.825817 | 5.246864 | +8.7249% | 0/3 |

Every private measured sample is slower than every native measured sample.
All warm/slow samples remain in the CSV. These are complete synthetic operator
latencies, not PP/TG or a measured per-instruction explanation. Better source
address grouping does not establish fewer physical transactions or faster
execution. Extra registers/instructions and changed LDS writer behavior remain
possible costs; physical traffic, occupancy and clock-normalized causality
have not been measured. This rejects the tested ownership instance, not every
cooperative-fetch algorithm. No unchanged retry or normal-model run follows.

[All samples](SSM-B-STRIPED-R443-SAMPLES.csv).
[Means, ranges and order strata](SSM-B-STRIPED-R443-TIMES.csv).
[Frozen protocol](SSM-B-STRIPED-R443-PLAN.md).

## Independent replay and closure

Run `lie-ssm-b-striped-20261027-r443`, plan
`6afd9d50bc5d6b8988bad5f90089d91fba5db078d1e49c2ef430ddf3fb84672e`.
Admitted 2026-10-27T05:10:15.171850Z, supervisor116688/start47898458;
released 05:10:50.389563Z. Fixture, independent frozen review, keeper/SSH/driver,
external checker and separate GPU-masked full-array CPU replay all exit0.

Strong SHA256 `94f8b1fee10ff78f5d1e5554ed733ed978db17f2326ab5b33e45b7047152299f`.
Release SHA256 `68059414561004f972e3c9879f054ce5acf1f83f7b5ecd7c040478b854db517d`.

All 29 inventory hashes verify: 28 metadata/code files locally and the complete
1,462,789,143-byte gzip remotely. Uncompressed layout is 4,800,633,024 bytes.
The separate CPU replay rehashes all artifacts and rereads all original
complete arrays/witnesses, exactly reproducing the frozen review. Raw arrays
remain remote without a redundant local copy. Two external scans verify owned
PID/start/groups absent, KFD empty, boot/model metadata unchanged and exact
registry release tail. Observed CPU/GPU peaks81.250/63.000C. Standing owner
waiver is leases=[]/owner-waived-five-fds; no waived-lock operation or future
grant. Both actual tool handles are terminal.

Normal bench/server/model archive hashes remain exact. Reusing the current
saved attribution, routed experts and preparation cost377.731ms/28.726% at8K,
HC projection/mixing307.937ms/23.419%, SSM153.248ms/11.655%. The retained next
intake closes per-family/per-symbol sums at8K/16K/256K for prefill and ordinary
decode; it does not measure a new speedup or a physical bandwidth ceiling.
Audit a distinct high-cost source/ISA hypothesis before the next candidate.
Broader P01/P05/fixed/routed work,2300PP/37AR, original-F32/task quality and
serving/concurrency remain open. MTP stays paused.

[Full result receipt](../../../../../development/validation/qwen-ssm-b-striped-component-2026-10-27.json).
