<!-- SPDX-License-Identifier: MIT -->
# Two-wave Q8 K-product delivery — R161/R162

The complete synthetic Q8 operator improves on both reached stacked-input
shapes, with exact original output bits and12/12favorable pairs at each shape.
Retain this positive candidate for actual shared-executor integration. It is
not yet a model default or a measured model tok/s gain; R153 remains selected.

|Original Q8_0 × Q8_1 shape, one input row|Native depth10 ms/call|Two-wave ms/call|Latency change|Favorable pairs|
|---|---:|---:|---:|---:|
|M16384/K2560|0.198961536|0.195072858|-1.954487%|12/12|
|M13312/K2560|0.163676238|0.160084946|-2.194144%|12/12|

No minimum percentage threshold discards this positive. Actual model dispatch,
prefill/MTP exclusion and canonical PP2048/TG128 guards are still required.

## Reached work and distinct mechanism

The retained normal-product R154 TG1 trace reaches the exact native
`mul_mat_vec_q8_ahead<10>` symbol36times at M16384 and12times at M13312,
totaling7.049420/1.915752ms respectively. This is current diagnostic attribution,
not a new throughput test. rocprof grid sizes are global workitems:524288 and
425984 correspond to16384/13312row CTAs of32threads, not that many CTAs.

Current paired-IQ2 prefill already decodes each A fragment once before reusing
it over the live token tiles. Reimplementing that existing loop would not
close P02. Cross-CTA decoded reuse needs a distinct traffic/lifetime design.
This experiment instead implements the separately open Q8 K-cooperation axis,
which prior independent-output-row wave grouping did not test.

Each original lane owns ten K8 dot products. Candidate producer waves0/1 own
alternating original step indices, five each, and fetch their operands before
computing. They publish individual rounded products and activation scales to
`products[10][32]` and `scales[10][32]`. After one uniform CTA barrier, wave zero
performs steps0..9 in the original lane FMA order and the original32lane
butterfly. Wave one does not form a floating-point partial sum. No reduction
reassociation, encoding change, requantization, atomic or extra kernel occurs.

An executed integer proof checks every K block/word owner exactly once and the
original consumer sequence. Both shapes keep one CTA per output row and the
same logical weight/input consumption. Waves/output double, and LDS adds
2560bytes plus5120source read/write bytes per row CTA and one barrier. The
design trades lower producer live ranges for this transport cost.

Stored weights are44,564,480/36,208,640bytes; unique Q8_1 input is2880bytes.
Physical block size is not the repeated load payload: each32-code block has
four K8 consumers of its scale. A post-window static-budget clarification
retains the original frozen record and reports code bytes and scale consumers
separately. Compiler scale-load width, DRAM traffic, achieved bandwidth and
occupancy were not measured and establish no ceiling.

## Actual code and CPU contracts

|Compiled resource|Native depth10|Two-wave candidate|
|---|---:|---:|
|VGPR|68|36|
|SGPR|14|11|
|LDS bytes|0|2560|
|Private scratch/spills|0|0|
|Maximum workgroup|32|64|
|Kernarg bytes|28|24|

The actual fixture binary contains96device functions: all95original functions
byte-identical and one exact candidate body. Ordinary compilation without the
diagnostic gate preserves all95device and124host function bodies byte for byte,
with no candidate entry. Those are static identities/resources, not occupancy
or standalone proof of efficient execution.

The additive C17 planner admits only original Q8_0 singleton non-prefill
M16384/13312,K2560 descriptors. Existing enum values/plan layout are preserved;
invalid inputs leave the destination intact. Its dedicated borrowed-buffer HIP
entry validates pointers/alignment, enqueues once and returns the actual HIP
enqueue error. There is no allocation, host drain or fallback after enqueue.
No normal model caller exists yet.

Normal and ASan/UBSan/LeakSanitizer vector-policy CTests pass. The initial
sandbox invocation preserves its actual exit8 and LeakSanitizer ptrace error;
the repeat outside that restriction passes without disabling leak detection.
Local masked compile/test peaks remain below the98C build margin. Nine
reviewer rejection controls and identical legacy fixed-K timing replay pass.

## Full GPU and independent CPU qualification

Thirteen numerical cases include both actual output widths, five encoded
patterns per width, scale extremes/subnormals/zeros and three changed-input
graph continuations. Six additional bank references give19encoded-operand
records and76independent FP64 witnesses. All103archived output pairs match
exactly, including84timed pairs. Required destinations begin as NaN, so an
unwritten equal output cannot satisfy the finite-output gate. Guards, inactive
tails, all encoded operands and16invalid/refused bindings pass.

The captured comparison graph has exactly two distinct kernel functions:
one native32-thread and one candidate64-thread launch, both on the16384row
grid. There is no additional projection or hidden reduction launch.

For each shape, timing rotates three distinct matrices with separate outputs.
Two warmup rounds are retained separately, followed by12balanced alternating
pairs of96calls/arm. Every round saves and compares all six complete bank
outputs:168timed arrays in total. All samples are retained. The structured
record contains each timing pair, not only the means above.

Workload, independent review and launcher exit0. All20artifact hashes verify,
19local plus the full719,534,664-byte raw gzip retained remotely. Independent
GPU-masked CPU replay of every encoded record and output matches the frozen
review exactly. The raw archive is not claimed collected locally. Two external
owned PID/start/group scans pass, KFD is empty, model metadata is unchanged and
the registry tail matches release. Standing original-five-FD/GLM-off waivers
apply without a held/released-five-FD claim. No owned GPU work remains.

Plan `5f66473ab86fc1bfdbb49630c7d8ab2a4c04823b57c55657bbbcd58f1a281834`;
strong `75e09dc38b0c824a29f97207a1ebf083708a1831cc9c090856131041f18989d0`;
release `c3bb691c8fc1fafcf44438b8f621bb0157edc2fb5dbad14e164f1f29039153c3`.
No model inference/hash/change, remote build/install/tuning, foreign cleanup,
task-quality claim or future grant. MTP optimization remains paused.

## Next actual-caller gate

The current executor's `ordinary_decode` argument reaches vocabulary selection,
but its stacked-input calls inside `LinearAttention`/`Attention` use the default
false argument. Gating this new input route on that unpropagated flag would
compile an unused candidate. Carry explicit ordinary, non-MTP session semantics
from `ForwardBody` through both functions into their Dense calls; retain native
prefill, MTP/speculative and other-shape paths. Qualify the shared bench/server
source binding and actual GPU launches, then the canonical matched AR corpus
walk through8K. Only that later evidence can admit a model default or tok/s gain.

[Portable qualification](../../../../../development/validation/qwen-q8-k-cooperative-2026-10-21.json).
Source/build/ISA/checker/raw replay and closure evidence lives under
`evidence/q2-ar-prefill-recovery-20261019/r161-q8-k-cooperative/` and
`r162-q8-k-cooperative/`.
