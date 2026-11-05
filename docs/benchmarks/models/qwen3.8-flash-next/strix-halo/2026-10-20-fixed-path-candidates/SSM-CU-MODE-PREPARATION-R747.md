<!-- SPDX-License-Identifier: MIT -->
# R747: prefill SSM CU-mode source and host preparation

This is the retained CPU-preparation checkpoint. The later R749 actual HIP
build and R750 GPU numerical/timing test are now complete:exact full outputs,
but complete-operator latency+3.995355%;candidate stays OFF. The original
reviewer path failure remains recorded separately.
[Actual GPU result and all timings](SSM-CU-MODE-COMPONENT-R750.md).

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

## Complete-operator qualification binding

The next private fixture now imports the selected native numerical archive
and its original matrix-owner archive unchanged. A separately compiled CU
object supplies only the candidate. No native HIP numerical source is rebuilt.
Four audited symbols are required: native projection/boundary and candidate
projection/boundary. The native graph must reach the selected fixed4 function;
an older LDS-colour control is rejected. Both complete loaded images must be
verified independently, with distinct expected digests.

A static dependency audit checks both archive digests against the retained
R744 link contract. The operator resolves through11 original objects,four HIP
and seven C17,with no unresolved LIE symbol. The nine remaining symbols belong
to HIP/libc runtime linkage. This is archive inspection,not a successful HIP
link or loaded-module proof;those checks still require the later build/run.

The qualifier and readers are generated through reversible coordinate edits
over the existing complete SSM fixture. Full-array/guard/store/FP64 functions,
conditioning, event times, buffer spans and dependency-edge oracles remain
unchanged. The candidate is admitted only for2048 rows; all six native tail
controls remain separate. Whole-operator timings retain both kernel launches.

Five actual CPU test programs pass,26 unittest methods:four new methods plus
22 inherited regressions. Seventeen deliberately wrong graph/selection/timing
records and eight changed composition anchors are rejected. Separate wrong
module prefixes,wrong function roles and changed graph inputs are also refused.
These checks use synthetic CPU records;they do not establish GPU numerics.
The first negative dependency test assigned its existing value and failed;
the original source/log/exit1 remain. Corrected mutation and the complete suite
pass,local peak62.375C under98C. No frozen R746 input or normal default changes.
The new CMake recipe has not yet been configured or compiled with HIP.

[Qualification preparation record](../../../../../development/validation/qwen-ssm-cu-mode-qualification-preparation-r747-2026-11-05.json).

## Masked-build input and machine-audit preparation

The new auditor reads the actual selected native image and compares both full
kernel ABIs. Projection metadata has12 explicit arguments and160kernarg bytes.
Boundary metadata has7 explicit plus13 hidden HIP arguments and304kernarg bytes;
the seven host values alone occupy44bytes. Its declared maximum workgroup is
1024,while the retained actual launch is256. No metadata was rewritten to make
these different properties agree. Both native functions have complete ELF-byte
disassembly coverage. Candidate compilation and mode/resource measurements
remain pending;no candidate metadata is inferred from the native image.

Three new CPU methods reject33 corrupt mode/ABI/function envelopes. Their
candidate metadata is deliberately synthetic;these are reader tests,not a
compiled CU image. Resource differences are reported rather than called an
occupancy gain or used as an arbitrary rejection floor.

The local build export contains109 source files and the two unchanged native
archives,112 inputs total,7,991,142compressed bytes. Both composers and three
CPU test programs execute successfully from that exact isolated export.
The first79-input export omitted the canonical qualifier C++ file and failed
locally;its inventory,source,archive and actual exit1 remain. The corrected
dependency closure includes quoted non-Python source inputs as well.

The build driver will compile one private HIP TU,run six named CTests,inspect
both code objects and link the complete operator against the original archives.
It checks the embedded images and a masked build-info result. **That driver
has not run:**no HIP configure,compile,link or new remote stage is claimed.
R746 has now retired;the next build still needs its own fresh frozen scope/live checks.

[Build preparation and actual CPU export evidence](../../../../../development/validation/qwen-ssm-cu-mode-build-preparation-r747-2026-11-05.json).

## Remaining gates

- [x] Current phase/shape/caller and actual native descriptor/full-function audit.
- [x] Reversible source,actual C17/C++20 entry and sanitizer tests.
- [x] Separate-image complete-operator qualifier and26 CPU reader controls.
- [x] Actual native implicit ABI audit,three additional reader methods and isolated build-export CPU replay.
- [ ] Actual HIP compile,full module/ABI/mode/ISA/resource audit.
- [ ] Complete GPU arrays/FP64/guards/tails/history,changed graphs and loaded images.
- [ ] Warm/marked full-operator AB/BA timings,including convolution boundary.
- [ ] Shared-model PP2048/TG128 evidence and automatic admission if qualified.

No remote stage,build,job,lease or future GPU grant is created by this record.
R746 has now strongly closed/released;any later compile or GPU scope still
needs its own fresh frozen plan and live checks. NormalR718 and MTPpause remain.
No source,build or service outside this worktree is changed.

[Current phase costs](CURRENT-PHASE-COSTS-R727.md).
[Earlier smaller-tile negative](SSM-Q8-TILE128-COMPONENT-R608.md).
[Existing long-context test](Q8-CU-MODE-MODEL256K-R746-PLAN.md).
