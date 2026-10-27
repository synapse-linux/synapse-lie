<!-- SPDX-License-Identifier: MIT -->
# Shared wave-owned final normalization fold for MoE HC — R494 preparation

No new GPU launch,model/default change or measured speedup. Selected R482
MoEhalf/register-even producer:306.242926ms/184calls,5.960591%of current8Kprefill.
[Current HCsource/ISA intake](CURRENT-HC-R493.md).

One axis:apply the already accepted Q8wave-owned final-scale evaluation to the
selected MoEproducer. Four lanes per wave perform the same ascending eight-
partial sum and original runtime normalization width;all32lanes broadcast after
reconvergence. Expert/shared FMAs,residual/square-sum contractions,F32anchors,
F16publication,next-injection dot/WaveSum/ascending-wave folds and four barriers
remain. No quantization,narrowing,reassociation or model-configuration change.

The exact accepted Q8fold is extracted into hc_wave_scale.inc and reused by
both paths. Default MoEbranch keeps its original tokens;the private new entry
changes only final-scale ownership. Recompilation proves all23normal HCdevice
function bytes/full metadata identical to selected R482,including the existing
Q8producer. All11private-parent functions stay exact;one candidate is added.
No normal model selector,CPUforward,public ABI,state/KV or reactive-owner change.

| Role | Static packets | VGPR | SGPR | LDS bytes | Reciprocal roots | Barriers |
|---|---:|---:|---:|---:|---:|---:|
| parent | 2945 | 91 | 38 | 20992 | 4 | 4 |
| wave_scale | 2921 | 77 | 38 | 20992 | 1 | 4 |

Private memory/both spill counters zero;complete112-byte ABI/16arguments.
Metadata permits up to1,024threads;the actual shared entry is fixed256/wave32.
Neither this maximum nor VGPR/LDS metadata proves achieved occupancy. Static
instruction/resource differences are not GPU timing or predicted PP/TG.

Six focused C17/C++ tests pass normal and ASan/UBSan/LSan,leak detection enabled
outside ptrace. The actual included entry checks all16kernel values,stream/
grid,borrowed-span refusals,exact in-place INJECT/NEXT aliasing and launch-error
propagation. Model shape/phase/context policy remains green. No device address
is dereferenced and no CPUmodel math runs. GPU-masked build,max2jobs/nice10,
CPU98C ceiling,peak80.750C.

Initial audits wrongly required metadata maximum256and then searched only for
barrier_signal. Both actual exits1are retained. Correct analysis separates the
inherited maximum1,024from actual256thread launches and counts the observed
s_barrier opcodes. No kernel,ABI,numerical or four-barrier gate was changed.

Remaining:complete original-format arrays/FP64witnesses,negative controls,
in-place continuations,changed-input graphs,all16actual arguments/functions/
grids and whole loaded-module binding. Then matched complete-operator GPU
events with equal conditioning,all warm/measured slow pairs,independent saved-
array CPU replay and full owned closure. Only a favorable qualified operator
proceeds to shared model selection and PP2048/chunk2048/TG128C1 testing.
Normal R482/MTP unchanged;2300PP/37AR remain open.

[Source,resource,actual tests and remaining gates](../../../../../development/validation/qwen-hc-moe-wave-scale-preparation-2026-10-28.json).
