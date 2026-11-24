<!-- SPDX-License-Identifier: MIT -->
# R706: current HC AR source pricing and private two-output-row implementation

The private kernel is implemented, compiled and CPU/static tested. It has NOT
run on the GPU; there are no new operator timings, model PP/TG or quality
results. Normal R654 remains selected. MTP optimization remains paused.

## Current reached work, not a checkpoint-format estimate

The closed R702 profiles show97 F16 HC-down and97 fused scalar HC-up/mix
calls in their one actual decode step. The existing C17 host catalog identifies
48 attention-down,48 FFN-down and one output-head-down call, all M320/K10240,
original F16, native small-vector route. Actual GPU geometry/counts reconcile
in both arms. The up callee fixes hidden2560/rank320/streams4; its selected
source is byte-identical to the retained reference. This is source/caller
pricing, not a direct capture of every tensor argument.

| R702 ordinary-AR kernel | Calls/step | Control ms/step | Candidate ms/step | F16 weight bytes/call |
|---|---:|---:|---:|---:|
| HC down M320/K10240 | 97 | 2.986440 | 2.994565 | 6,553,600 |
| HC up/mix M10240/K320 | 97 | 3.210715 | 3.204765 | 6,553,600 |

Together these matrices read1,271,398,400 logical weight bytes per observed
step. Their6.197155ms control total is part of the7.023254ms HC family;
combine and optional injection work are not silently charged as zero bytes.
Q8/small-dense remains the larger19.0ms family; this intake does not establish
that its outstanding cost is solved or unavoidable. The arithmetic above
prices source requests, not physical DRAM transactions or a bandwidth ceiling.

The up kernel already reuses each low-rank input across four streams and
fuses gate/mix/injection. That existing reuse is not a new proposal. The down
kernel separately requests the same40960-byte F32 vector for320 output rows:
13,107,200 logical input bytes per call. The new instance shares each input
load between two OUTPUT rows. It does not batch two tokens, change MTP, narrow
activations, repack weights, alter the model file or remove the necessary LDS
publication barrier.

| Complete HC-down source boundary | Native | Private row pair |
|---|---:|---:|
| Output rows/block | 1 | 2 |
| Grid / threads | 320 /512 | 160 /512 |
| Original F16 weight requests | 6,553,600 B | 6,553,600 B |
| Logical F32 input requests | 13,107,200 B | 6,553,600 B |
| F32 output | 1,280 B | 1,280 B |
| VGPR / SGPR | 13 /14 | 16 /14 |
| LDS / scratch | 64 B /0 | 128 B /0 |
| Static instruction packets | 126 | 176 for two rows |
| CTA publication barriers | 1 | 1 |

The register and LDS increase, smaller grid and additional independent
accumulator can offset the input reuse. No occupancy, cache cause, expected
speedup or performance acceptance is inferred from static counts.

## Exact numerical owner and actual local tests

The probe includes the unchanged selected `small.hip` as its control. The
selected model archive is hash-bound, its original small numerical object is
extracted, and its image matches the selected normal executable inventory.
All32 native functions and their complete metadata are exact in both new
objects. Only one private numerical function is added.

Each lane keeps five K2048 groups, four original values/group and the native
F32 FMA order3,1,2,0 for each output. Each row retains the same wave32 reduction,
then the same16-wave reduction. The actual mixed-FMA machine operands and
packed-half selectors decode to two independent original-order chains. One
input128-bit load feeds both rows; two64-bit original-weight loads feed their
separate accumulators. Twenty-four corrupted machine-instruction controls
are rejected. These checks do not substitute for full GPU output comparisons.

Two focused CTests pass, normal and ASan/UBSan/LeakSanitizer1, GPU-masked and
serial. Each executes the actual shared C17 binding and actual HIP-entry source
through a CPU enqueue recorder:42 invalid bindings/regimes refuse before
enqueue, all320 output rows and every ordered10240-element row are covered,
pointer/grid/stream delivery matches, and HIP enqueue failure is retained.
The C17 selector requires original F16, M320/K10240/one row and explicit
ordinary non-MTP semantics, checks borrowed bounds/alignment/overflow/aliasing,
and leaves plans untouched on refusal. It allocates or synchronizes nothing.

C17/C++20/HIP compilation, tests and static audits all exit0. Local sampled
CPU peaks stay below98 C (highest87.125 C). No GPU is exposed to these tests.
No public/default dispatch or model caller is changed. The original ordinary
AR, prefill and speculative paths remain exact.

## Required next gates

1. Complete original-format GPU arrays against the exact selected control,
   independent FP64 checks, guards/input immutability, deliberately corrupted
   outputs and changed-input graph replay. Bind actual loaded code and graph
   arguments; preserve minimum-alignment and aligned allocation cases.
2. Matched complete-operator timings, warmups and both first-arm orders,
   preserving slow samples and hot-input/model-envelope limitations.
3. Only after a qualified benefit, connect the exact instance through the
   shared C17 bench/server caller with explicit ordinary-AR/non-MTP eligibility,
   then original-Q2 PP2048/chunk2048/TG128 corpus-walk comparison. Neither a
   positive component nor changed compiler metadata establishes model speed.

No new GPU plan/admission or future grant is implied. Any later scope needs
the current owner-waived lease policy and fresh boot/registry/KFD/model-stat/
resource checks. Previous prefill HC-down negatives retain their own2048-token
matrix regimes; they do not qualify or veto this distinct one-token operator.

[Typed source/object/test record](../../../../../development/validation/qwen-hc-down-rowpair-preparation-r706-2026-11-01.json).
[Latest actual GPU test R705](Q8-FIXED6144-COMPONENT-R705.md).
[Latest complete original-model test R702](SSM-GROUP8-MODEL256K-R702.md).
