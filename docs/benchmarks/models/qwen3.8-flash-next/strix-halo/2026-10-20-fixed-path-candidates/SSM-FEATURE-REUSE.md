<!-- SPDX-License-Identifier: MIT -->
# SSM useful-feature reuse — R157–R160

Both larger-feature candidates preserve complete output bits but regress the
complete projection/convolution operator. Neither has a normal model selector.
The selected R153 product, including its admitted HC epilogue, is unchanged.

|Synthetic component|Native ms/call|Candidate ms/call|Latency change|Favorable pairs|
|---|---:|---:|---:|---:|
|R158, bounded compiler schedule|4.368559311|5.784232883|+32.405960%|0/6|
|R160, original unfenced image|4.371428594|7.213913167|+65.024157%|0/6|

These are complete fixed-operand GPU operator measurements, not model PP/TG.
No throughput gain, task-quality result or MTP optimization is claimed.

## Reached shape and delivery hypothesis

The normal R154 trace of the selected product reaches the exact native stacked
SSM projection at149.508ms/36calls. Stored weights are original Q8_0, input is
F16 and ordered K16 WMMA accumulates in F32. Shape:16384features, K2560,
2048tokens,10240convolution channels and four taps. This is distinct from the
earlier same-output sixteen-wave and delayed-input experiments.

|Source design at2048tokens|Native|Larger-feature candidate|
|---|---:|---:|
|BM/BN/BK|256/128/2|512/128/1|
|WM/WN; threads|8/1;256|16/1;512|
|Unique output coordinates per CTA|32768|65536|
|Logical accumulators per thread|128|128|
|CTAs; total workitems|1024;262144|512;262144|
|LDS bytes|49152|40960|
|Source weight-load payload bytes|713031680|713031680|
|Source input-load payload bytes|671088640|335544320|
|Compute CTA barriers in source loop|80|160|
|Extra output-cohort retirement barriers|0|1|

An executed integer ownership proof checks complete output coverage, operand
fetch coverage, original per-output K16 order and safe scratch reuse between
two retired eight-wave output cohorts. Both weight and input lookahead remain.
The smaller K stage makes the larger useful-feature tile fit this chosen LDS
budget. The encoded weights and decoded values do not change.

Unique weight/input sizes are44,564,480/10,485,760bytes. The table's repeated
source payloads are not measured DRAM transactions, achieved bandwidth or a
hardware ceiling. Halving logical input payload did not yield a speedup here.

## Actual compiled images

|Resource|Native|R158 anchored|R160 unfenced|
|---|---:|---:|---:|
|VGPR|220|223|256|
|SGPR|19|18|18|
|LDS bytes|49152|40960|40960|
|Private frame bytes/thread|0|0|32|
|VGPR spills|0|0|7|
|Maximum workgroup|256|512|512|
|Kernarg bytes|160|160|160|

The first compiled larger-feature image spilled within the K loop. A retained
non-unrolled output-cohort trial still spilled and was not GPU-qualified.
The final source places an AMD compiler scheduling anchor after each token
fragment. It emits no extra device/CTA synchronization and removes private
scratch. Native device bodies remain identical. The anchored static instruction
count is6970 versus3877native; both contain64static WMMA instructions. Static
barrier counts are5versus2 because compiler CFG/tail copies differ; these are
not dynamic work counts or achieved occupancy.

An initial audit expected32WMMA/3barriers and correctly rejected those
assumptions before admission. The corrected audit retains source K-order and
requires complete GPU array comparison. Exact full-symbol matching binds the
parent to R154, avoiding a similarly named sliding-epilogue sibling.

R160 deliberately links the retained original unfenced numerical object rather
than silently recompiling current anchored source. Its immutable source image
and binary hashes are recorded separately. The explicitly admitted private
frame budget is32bytes/thread, at most8MiB over the complete grid; this is not
actual scratch traffic. All numerical and graph gates remain unchanged. This
second experiment tests whether the zero-scratch scheduling trade was hiding
a faster original image; it was slower still. Schedule, CFG and scratch differ,
so the comparison does not identify scratch as the exclusive cause.

Both actual fixture binaries contain23device functions:22byte-identical native
functions plus their exact candidate image. The ordinary compile without the
diagnostic gate retains all22GPU and9public host functions byte for byte and
has no candidate entry.

## Executed correctness and timing contract

Four focused CPU CTest executions pass: two normal and the same two under
ASan/UBSan/LeakSanitizer. The C17 descriptor is checked through8192rows and
leaves the destination intact on refusal. GPU evidence covers1024..2049rows,
including1025/1055/1056/2047/2048/2049tails; it does not qualify the larger
descriptor envelope. Eighteen checker controls reject malformed or poisoned
results, including matching unwritten/nonfinite outputs and incorrect graph
selection. The legacy input-late fixture contract remains valid.

Each GPU window passes11cases,22complete projection/convolution array pairs,
44independent FP64 witnesses,22one-bit controls and19invalid bindings. Required
Z/history/convolution stores, guards, inactive tails and three changed-input
graph continuations pass. The combined graph has exactly4nodes: three256-thread
nodes and one512-thread node, two distinct projection functions and candidate
grid16x32. Each arm still launches its projection plus the original boundary.

Timing uses three distinct44.56MB weight banks, separate outputs, two marked
warmups and six balanced measured pairs. Every complete output from all48timed
calls is compared before reuse. No sample is removed. Full round values and
array hashes are retained in the structured record below.

Each window verifies21artifact hashes:20local plus the full raw gzip retained
remotely. Independent GPU-masked CPU replay of all archived arrays exactly
matches the frozen review:2,400,316,160compared bytes per arm,1,462,789,143-byte
raw archive per window. Those raw archives are not claimed collected locally.
Workload, review and launcher exit0. Independent external scans verify owned
PID/start/groups absent, KFD empty, unchanged model metadata and exact release.
Standing original-five-FD/GLM-off waivers apply without a held-FD claim.

|Window|Plan SHA256|Strong SHA256|Release SHA256|
|---|---|---|---|
|R158|c441e7bc56d37dd03837646e1c5d42e32773f144bab21f16a002beb00d24d3d6|1d25572f7b686840355c5b9b8f598518a664036d11f9dff65ac03633ccc3dfae|4074598138d435bc1a72e6241f67c0cb14ab185819efe9a2ea926be2d4e720bf|
|R160|965cc0874f56d96f3db063afdb4062673d90b9245130cecb7f939398f704e4b6|23d7675492858aa893f9bdefeb1f02f6fcf4bce27be8afb4953d01f768341d1d|3cf4c00976aeb611b5b7f595502cfc6de41d27a2a424165a542cba58b2632a27|

No GPU work remains owned. No model inference/hash/change, remote build,
installation, tuning, foreign cleanup or future grant was involved.

Final source review found that the shared review entry passed the nonempty
feature-schema literal rather than comparing it with the actual plan schema.
That selected the correct mode for these two feature-reuse windows but would
misroute legacy reviews. The original reviewer/hash is preserved; the corrected
entry dispatch now checks all four schemas. Both frozen feature log/timing
reviews reproduce exactly, and all18rejection controls still fail as required.
The full-array numerical checker is unchanged. This is a post-window tool
correction, not a claim that a new reviewer hash ran in the frozen GPU windows.

## Remaining work

This closes this BM512/BK1 implementation and its two compiler images, not all
fragment reuse or P01. A BM512/BK2 design would require81920bytes of static LDS;
its compiler/device envelope has not been verified. The selected64KiB design
budget must not be presented as a measured hardware limit. Establish actual
support before proposing that route. The current Q2-down147.551ms and wide
IQ2136.702ms variants also remain material targets; decoded-fragment reuse,
routed live-row policy and larger HC projection/writeback remain open. MTP
optimization stays paused;2300PP/37ordinary-AR targets remain unmet.

[Structured qualification](../../../../../development/validation/qwen-ssm-feature-reuse-2026-10-21.json).
Local source/build/ISA/checker/closure records:
`evidence/q2-ar-prefill-recovery-20261019/r157-ssm-feature-reuse/`,
`r158-ssm-feature-reuse/`, `r159-ssm-feature-unanchored/`,
`r160-ssm-feature-unanchored/`.
