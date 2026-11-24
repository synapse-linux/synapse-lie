<!-- SPDX-License-Identifier: MIT -->
# Q8 scale publication mask — R439 private preparation

R438's half-scale transport was numerically exact but slower at both reached
ordinary-AR shapes. This follow-up changes one scheduling axis: publish the
five independent scale values under one lane mask after product publication,
rather than opening that mask inside each unrolled product iteration.
It keeps the same already-half values, LDS indices, products, ten ordered
FMA steps, wave butterfly and CTA barrier. No new quantization, F32 narrowing,
global read/pass, mirror, allocation or model selector is introduced.

The selected R420/R421 trace reaches these K2560 operators 36 times at M16384
and 12 at M13312. In its saved single cold 8K diagnostic decode step they total
8.779094 ms/25.8237% of kernel duration. This is intake attribution, not a
sustained TG128 benchmark, physical bandwidth ceiling or a new model result.

## Compiled difference and retained costs

The producer initially loads all five `dx[j]` values. Product publication does
not consume them, so their half stores can be placed in a separate unrolled
loop under one `if (kqs == 0)`. Every writer and consumer still meets the same
barrier before scale reads; wave and K32 ownership remain unchanged. This
does not remove the barrier or change the numerical reduction.

| Static property | Selected native | R438 private | New private |
|---|---:|---:|---:|
| Instruction packets |175|218|199|
| Save-exec instructions |1|5|1|
| Exec-zero branches |2|7|3|
| Wait-count instructions |26|33|35|
| VGPR / SGPR |36 / 11|34 / 11|33 / 11|
| LDS bytes |2560|1440|1440|
| Private bytes / spills |0 / 0|0 / 0|0 / 0|
| CTA barriers |1|1|1|
| Kernarg bytes |24|24|24|

Against R438 the compiler emits four fewer mask saves/restores, four fewer
exec-zero branches and seven fewer ALU-delay packets, but two more waits.
The new path still has more packets and half conversion work than native.
This is actual ISA accounting, not dynamic instruction counts, occupancy,
clock-normalized cost or proof of a speedup. Live-register duration and the
extra waits can offset the reduced masking; the full operator must decide.

## Source, lifetime and numerical contract

The common `q8_k_cooperative_body.inc` keeps its native and R438 bodies unless
the component-only hoisted-writer capability is bound. A distinct private
function uses the original one-row/block64/wave32 geometry. The qualifier
probe retains the entire native plus R438 module and adds exactly one function.
All 96 selected native functions and the R438 private function retain exact
instruction bytes and full ABI/resource metadata in the new module.

The existing borrowed-span entry is parameterized by private function/kernel
identity instead of copying its validation and error handling. Original and
new entries share the same C17 shape/extent/alignment/disjointness checks,
three pointer arguments, queue and sticky launch error. Eight focused normal
and ASan/UBSan/LSan CTests pass: both actual entries cover the two reached
shapes and 40 pre-enqueue refusals per mode; original vector policy and the
exhaustive half-bit/address transport oracle remain. CPU transport checks
20,971,520 reads/5,242,880 unique writes per mode, not a GPU forward.

Compilation/CPU/ISA work is local, GPU-masked, nice10/max two jobs, peak
81.375 C under98 C. The original R420 bench/server/archive remain selected;
no new GPU admission or original-model run occurs in this preparation.

## Remaining acceptance

Bind the exact new object and actual private entry to the complete R438-style
operator qualifier, with its original full-array/encoded FP64 oracle, guards,
zero/subnormal/asymmetric cases, changed-input graphs and complete loaded-image
identity. Compare the selected native against this new function at both reached
shapes using identical three-bank operands, equal per-arm conditioning and all
warm/slow samples. Only a qualified positive shape proceeds to the common model
caller and canonical PP2048/chunk2048/TG128 corpus-walk/AR confirmation.

R438 stays a valid negative; no unchanged retry or normal performance claim
follows from static simplification. MTP remains paused. Original-F32/task
quality, serving/concurrency and the broader2300 PP/37 AR goal stay open.

[Preparation receipt](../../../../../development/validation/qwen-q8-scale-publication-preparation-2026-10-27.json).
[R438 measured evidence](Q8-COMPACT-SCALES-R438.md).
