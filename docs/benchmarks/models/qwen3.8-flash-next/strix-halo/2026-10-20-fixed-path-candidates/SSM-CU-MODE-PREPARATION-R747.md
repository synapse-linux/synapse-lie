<!-- SPDX-License-Identifier: MIT -->
# R747: prefill SSM CU-mode source and host preparation

Actual source/host tests pass. The candidate HIP object has NOT been compiled,
run on GPU or timed. No model speedup, default admission or task-quality claim.
The only active GPU workload remains the separately frozen R746 Q8 comparison.

## Measured target and actual current object

The selected R718 SSM projection is original Q8_0 storage with the existing
F16 reconstruction and ordered F32 WMMA/convolution arithmetic. It reaches
M16384/K2560,2048input rows,36times per chunk in the retained R720/R727 trace.
Its profiled aggregate is 156.917045ms/chunk,
10.272017% of prefill kernel time. These are saved,
instrumented phase costs, not new unprofiled PP/TG or a physical-bandwidth limit.

The exact selected archive is pinned through the R744 retained-link contract.
Its f16_projection.hip.o contains the reached fixed-grid function. The complete
image also occurs exactly once in the saved R746 executable; this is a static
embedding check, not a new runtime loaded-module census. Actual descriptor,
full-function bytes and disassembly coverage agree:

| Property | Selected native |
|---|---:|
| Used VGPR |211|
| Descriptor reserved VGPR |248|
| LDS bytes |49152|
| Private scratch / spills |0|
| Wave / block threads |32 /256|
| Argument bytes |160|
| Static WMMA / block-barrier packets |64 /2|

Image SHA `a8bda5a3f7ec77233d2e521bdcebf86174dfe6d4e33bea667d57776154464242`.
Function SHA `5191cbe2afcc10f95829ec25097ccce70c860e225bd383abab7033f5ffee8176`.
Both canonical helper/body files match the accepted R718 source inventory.
One original Q8 matrix is44564480bytes; the input F16 matrix is10485760bytes.
The candidate changes neither. Repeated shader requests are not DRAM traffic.

## Why this axis, not an assumed register fix

211used and248reserved are different facts. The pinned compiler computes the
reservation from actual usage and a lower bound for its maximum waves-per-EU
policy. A smaller used count alone did not lower the descriptor in earlier
experiments. No descriptor patch or presumed occupancy increase is selected.
[Pinned compiler policy](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/AMDGPUAsmPrinter.cpp#L988-L999).

Clang documents waves-per-EU as a hint; resource/workgroup constraints can
prevent satisfying it, and direct num-vgpr controls are deprecated. This
preparation therefore does not invent a register cap or assert it fixes speed.
[Official attribute contract](https://clang.llvm.org/docs/AttributeReference.html#amdgpu-waves-per-eu).

The distinct hypothesis is compiler CU versus WGP execution for this complete
SSM projection/convolution operator. It is not the smaller128x128 tile, wider
token tile, K32 unroll or group8 traversal already tested. All canonical values,
formats, order, tile geometry, borrowed spans and two-launch error behavior
remain. No new F32-to-F16 conversion or requantization is introduced.

## Concrete private source and tests

The composer reuses the accepted fixed4 body and original helpers; it strips
the unrelated projection exports instead of rebuilding the native module.
Only the two private kernel identifiers and qualifier entry are renamed.
The original native object will be imported unchanged for a future comparison.
The isolated numerical TU requires gfx1151 and explicit compiler `-mcumode`.
Projection and convolution boundary are both in that mode; the whole operator
must be measured, not just one half. The source is unregistered in normal code.

Ten changed source-anchor controls fail closed. The actual generated enqueue
code executes under a C++20 launch recorder with the real C17 shape/span owner.
Normal and ASan/UBSan/LSan modes agree:8valid alignment cases,456pre-enqueue
refusals,16sticky HIP-error cases,exact12argument/160byte projection frame,
both launch grids and every borrowed pointer/stream. Actual sanitizer library
links are checked. These are host control tests, not numerical GPU evidence.

Local CPU peak67C,limit98C;GPU visibility masked. The first source reader
wrongly sliced a renamed prefix at its old identifier length and failed; the
exact source/failure remain. The first audit used an absent snapshot directory
and failed; the corrected audit verifies the actual accepted source inventory.
No source gate was removed. Initial failures and actual exit codes remain.

## Remaining gates

- [x] Current phase/shape/caller and actual native descriptor/full-function audit.
- [x] Reversible source,actual C17/C++20 entry and sanitizer tests.
- [ ] Actual HIP compile,full module/ABI/mode/ISA/resource audit.
- [ ] Complete GPU arrays/FP64/guards/tails/history,changed graphs and loaded images.
- [ ] Warm/marked full-operator AB/BA timings,including convolution boundary.
- [ ] Shared-model PP2048/TG128 evidence and automatic admission if qualified.

No remote stage,build,job,lease or future GPU grant is created by this record.
R746 must strongly close/release first; any later compile or GPU scope needs
its own fresh frozen plan and live checks. NormalR718 and MTPpause remain.
No source,build or service outside this worktree is changed.

[Current phase costs](CURRENT-PHASE-COSTS-R727.md).
[Earlier smaller-tile negative](SSM-Q8-TILE128-COMPONENT-R608.md).
[Existing long-context test](Q8-CU-MODE-MODEL256K-R746-PLAN.md).
