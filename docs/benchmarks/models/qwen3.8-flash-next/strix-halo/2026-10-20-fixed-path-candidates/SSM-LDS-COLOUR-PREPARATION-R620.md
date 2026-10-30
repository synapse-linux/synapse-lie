<!-- SPDX-License-Identifier: MIT -->
# SSM K32-dependent LDS layout: R620 preparation

Preparation snapshot below. Its subsequent [actual GPU test R621](SSM-LDS-COLOUR-COMPONENT-R621.md)
passes full-array/FP64/graph checks after a separately retained CPU schema-reader
correction, and measures -1.646083% complete-operator latency. The original
frozen review failure is preserved;model PP/TG qualification remains open.

One private numerical variant changes only the physical slot of the second
K32 block in the existing matrix LDS arena. It preserves original Q8 codes and
scales, established F16 reconstruction, ordered K16 WMMA/F32 accumulation,
convolution, history, tails, two CTA barriers and the complete 160-byte ABI.
No model weight conversion, global mirror, extra launch or runtime allocation.
R584 remains selected and MTP remains paused. No GPU run or speed result yet.

The canonical numerical body remains the sole source owner. Four reversible
build-only edits replace the corresponding producer and consumer addresses:

```text
native_slot = word XOR ((row >> 1) AND 3)
new_slot = native_slot XOR ((k32 AND 1) << 1)
```

Each row still contains four 16-byte vectors; only their permutation changes.
The original C17 borrowed-span/shape plan validates the actual private entry
`lie_qualify_ssm_lds_colour`. The eventual full-array qualifier is its intended
runtime caller; the model does not select it merely because it compiles.

## Why this is a distinct experiment

R619 qualifies the selected current-buffer loop observation: remaining-loop
medians154.654–155.536us per wave versus epilogue21.441–22.723us. Those intervals
include operand delivery and arithmetic; they neither isolate WMMA nor prove a
bank conflict. R616's wider tile, R615's global activation addressing, R492's
compact/register-scale layout and R574's ineffective scheduling fence are
retained counterevidence, not this LDS-only permutation.

[AMD's architecture guide](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/patterns/examples/matrix-multiply-optimization.html)
distinguishes physical RDNA bank sets from per-wave access. Generic CDNA
examples alone do not qualify a gfx1151 service model. The pinned official
[ROCm model data](https://github.com/ROCm/hrx-system/blob/cc4cce8c3771ad2eca42c4c917f4cf11a82ccc94/loom/py/loom/target/arch/amdgpu/lds_bank_service.py)
provides gfx1151 wave32 b128 read/write phase masks and identical-read combining.
The pin is a Git tree identity; original files, SHA values and licence remain
retained as research evidence. No external source is executed, no compiler or
framework is installed, and no external engine becomes a dependency.

An independent coordinate enumerator calls the compiled first-party C17 layout
helper. Under that cited model, all96 store profiles need8to4 service rounds
per wave packet; all640 read profiles remain4to4. This is structural model
arithmetic, not measured cycles, actual conflicts or a speed prediction. The
old R191 hardware-counter failures remain relevant; no counter catalogue or
zero counter is used as evidence of a resource cause.

## Actual CPU/static checks

Five focused CTests pass, including normal and ASan/UBSan entry/layout tests.
Per mode:64 valid shape/alignment combinations,3200 refusals before enqueue,
128 sticky launch-failure checks,73728 raw-word stores,491520 independent
consumer comparisons and18 wrong-layout/K controls. Tail transport includes
zero,one,31,32,127and128 live token rows. Twelve missing/duplicate/precomposed
anchor changes are rejected by composition checks. These are integer
transport/ownership tests, not CPU model inference or GPU numeric proof.

| Full-function static property | Native | Private |
|---|---:|---:|
| Used VGPR |211|211|
| Descriptor-reserved VGPR |248|248|
| LDS bytes |49152|49152|
| Scratch/spills |0|0|
| Instruction packets |3868|3872|
| WMMA / CTA barrier sites |64 /2|64 /2|
| Kernarg / explicit parameters |160 /12|160 /12|

All25 original full ELF functions and metadata remain byte-exact in the new
26-function module. Original Q8 buffer loads, activation loads, matrix LDS
loads/stores and reconstruction instruction counts remain equal. No actual
occupancy or bandwidth conclusion follows from these static values.
Local GPU-masked build/test CPU peak77.500C remains below98C.

The next required gate is actual GPU full-array/FP64/tail/history qualification,
changed activation/coefficient graph replays, loaded-module binding and complete
operator timing using the retained protocol. Only an accepted component benefit
can justify original-model corpus-walk measurement. No model/default promotion,
frozen GPU admission or future grant follows from this preparation.

[Machine-readable source, ownership, ISA and model evidence](../../../../../development/validation/qwen-ssm-lds-colour-preparation-2026-10-30.json).
