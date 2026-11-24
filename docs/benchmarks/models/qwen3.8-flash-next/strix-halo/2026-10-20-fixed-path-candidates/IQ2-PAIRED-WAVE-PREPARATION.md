<!-- SPDX-License-Identifier: MIT -->
# IQ2 paired-wave prefill preparation — October 25

Follow-up: [R342/R343 component qualification is complete](IQ2-PAIRED-WAVE-RESULT.md).
BN64 is retained as a small positive component candidate for model testing;
BN128 stays OFF. The text below preserves the pre-run preparation scope.

R341 prepares a separate P02 operand-delivery experiment. The selected
R334/R335 normal product is unchanged. No GPU numerical result or speedup is
claimed by this preparation; the bounded successor comparisons are pending.

The saved selected R335 PP2048 trace spends 133.849105 ms in 48 BN128 paired
IQ2 calls and 83.521596 ms in 48 BN64 tail calls, 217.370701 ms combined.
These are diagnostic device durations, not new model throughput. Each call
computes gate and up for one expert. The actual shape is M640/K2560, stored
IQ2_XXS, F16 activations and F32 accumulators/output; BN64/128 are token tiles.
The input/output token maps and mixed-width ownership remain C17 contracts.

The selected kernel already reconstructs a weight fragment once and reuses
it across its live token tiles. The grouped-vector IQ2 fragment route also
exists for 2–8 Q8_1 input rows, outside this F16-input PP2048 path. Introducing
that input conversion is not part of this experiment. The wider repeated-
expert/vector proposal is not declared implemented or closed.

The current paired prefill uses eight wave32 groups: four gate waves and four
up waves. Matching gate/up waves load the same activation fragment from LDS.
The private candidate uses four wave32 groups; each owns both projections
and loads that activation fragment once. Its two F32 accumulator arrays keep
the original ordered K16 products. The original F32 SwiGLU product is formed
before the epilogue scatter, so LDS carries four result planes rather than
eight separate gate/up planes. This is the paired-ownership axis, not a second
dead-tile pruning experiment.

Unchanged: 64 logical output features per CTA, expert and token ordering,
BN64/128 tiles, original per-width IQ2 code/sign/scale commit, original F16
rounding, F32 accumulation and SwiGLU order, all stage/epilogue CTA barriers,
two-stage prefetch, and coalesced float2 global stores. No quantization,
weight-file layout, model access, normal dispatch or AR/MTP changes occur.

Source-request accounting per K32/CTA, excluding the epilogue:

| Logical operand request | Eight native waves | Four paired waves |
| --- | ---: | ---: |
| Compact weight LDS bytes | 8192 | 8192 |
| Scale LDS bytes | 1024 | 1024 |
| Activation LDS bytes per live 16-token tile | 16384 | 8192 |

Both arms request the same 102400 packed group/header bytes per feature CTA
over K2560. Header repetition is included; cache lines and physical DRAM
traffic are not inferred. Global activation reads and WMMA product counts
are unchanged. The paired product halves logical epilogue LDS values while
preserving the existing global store layout and barrier count. These are
source-coordinate counts, not measured transactions or an achieved-bandwidth
verdict. No measured bandwidth ceiling, occupancy limit or expected speedup
is asserted.

Full ELF-function audit, including all return blocks and excluding padding:

| BN | Arm | Threads | VGPR/thread | SGPR | LDS bytes | Scratch bytes | Static instruction packets | Static barriers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | selected native | 256 | 104 | 26 | 17536 | 0 | 1005 | 10 |
| 64 | paired | 128 | 173 | 30 | 17536 | 0 | 1555 | 10 |
| 128 | selected native | 256 | 142 | 34 | 25728 | 0 | 1662 | 18 |
| 128 | paired | 128 | 252 | 44 | 25728 | 0 | 2586 | 18 |

All arms use wave32 and the identical 96-byte argument ABI. More registers
and instructions per wave can offset operand reuse. Static packets are not
dynamic instruction counts; thread-count times VGPR is not an occupancy
measurement. The candidate has no compiler-reported spill in either width.

Private source: `tools/qualification/iq2-paired-wave-probe.hip`, with C17
borrowed bindings in its companion header. Derived numerical helpers retain
the MIT Gufo f783fedb notice and original LIE corrections. No normal selector
can choose these private entries. The unchanged original selector remains
256 threads; the private plan is 128 threads and refuses unsupported bindings.

Twelve CPU CTests pass, including four ASan/UBSan/LSan executions with leak
detection enabled. Logical tests compare all fetch/commit/output coordinates,
tail stores and inactive output slots; reviewer tests reject stale functions,
workgroups and timing distributions. Each linked qualifier retains the 43
actual selected control bodies plus one private body, all three numerical
images exact. Post-main HSA wrappers preserve the complete numerical fatbin.
Eight whole-image rejection controls per width include a changed container
with identical reached instructions. No old pre-rebuild image is substituted.

Each pending GPU comparison reuses the independent complete-array/encoded
FP64 oracle: 30 native/candidate pairs, 960 FP64 witnesses, three changed-input
graphs plus their base, 110 invalid requests, exact functions/workgroups and
actual loaded images. Width-specific uniform/nonuniform descriptor fixtures
match the existing mixed-map envelope; they are synthetic, not a measured
expert histogram. Two predeclared conditioning rounds precede six measured
AB/BA pairs per distribution. Timings cover the whole eager projection/SwiGLU
operator and synchronization, not GPU-only events or model token/s. Retain
every warm/slow sample. Only useful, correct instances may proceed to a
separate original-model PP2048/TG128 comparison and normal admission.

Local builds/tests use GPU visibility masking, nice10/j2 and a 98 C thermal
guard. The initial local audit parse failure is preserved; the corrected
audit exits 0. Selected archive hashes are unchanged. No .157 stage or job
has occurred under R341. Successor runs still require fresh boot/registry/
KFD/model-stat/memory/CPU gates, bounded owned groups, frozen review/replay
and independent external retirement. Standing waived leases remain `[]`;
no waived lock is claimed acquired, held, released or reacquired.

[Preparation receipt](../../../../../development/validation/qwen-iq2-paired-wave-preparation-2026-10-25.json).
