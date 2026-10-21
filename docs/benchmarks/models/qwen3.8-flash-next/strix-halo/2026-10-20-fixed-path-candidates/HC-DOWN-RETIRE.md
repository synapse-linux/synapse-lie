<!-- SPDX-License-Identifier: MIT -->
# HC-down final-stage retirement — R179 build only

The selected R165 control charges82.619420ms/96calls to the existing fused
F16 HC-down/SiLU/half kernel in the R176 diagnostic PP2048 trace. This is about
6.67% of that trace's summed kernel time,not a predicted saving. The larger HC
family is290.924102ms(23.479%); this candidate does not cover that whole family.

One remaining ownership detail is implemented diagnostically: after the final
K256 stage, the two barriers protecting the next shared-buffer overwrite have
no next producer. The epilogue uses only accumulated registers and independent
global F32/F16 stores. The candidate exits before those two barriers. At
K10240,BK256,one LDS buffer:81dynamic barriers become79. All39actual reuse
boundaries retain both retirement and publication barriers.

Original weights/activations,64x32 geometry,256threads,the two ordered K16 F32
chains,SiLU/rounding anchors,half narrowing and row tails stay unchanged. The
C17 binding/grid/span/alias validator is shared with the selected control.
There is no normal model selector or default change.

The CPU ownership/index proof covers all A/B chunks,640ordered K16 terms,
2048unique output elements per tile and ten final-row frontiers. Two negative
cross-wave schedules demonstrate why neither inter-stage barrier can be
removed. This abstract proof is not actual device race/numerical evidence.

Two normal/ASan/UBSan host contract tests pass. The initial linker dependency
errors and sandbox LeakSanitizer initialization failure are retained; the
corrected build and untraced sanitizer run pass with leak detection enabled.
The shared CPU reviewer accepts both old3-vs1 and new1-vs1 graph contracts,
rejecting27deliberate defects. The new scope also checks the complete zero-input
F32/half output. The fixture is built,not executed on a GPU.

The exact retained R165 HC object is linked as control. Recompiling current
normal source with its original compiler command produces identical parent
GPU bodies and complete ABI/resource metadata. The final linked qualifier
contains those two unchanged parent functions plus one exact candidate.

|Static property|Selected control|Candidate|
|---|---:|---:|
|Instructions|674|690|
|VGPR|138|138|
|SGPR|26|26|
|LDS bytes|50688|50688|
|Private bytes|0|0|
|Static barrier opcodes|3|3|

Static barrier opcodes are not dynamic barrier executions. The added control
flow costs16static instructions; no latency,occupancy or bandwidth benefit is
claimed. An earlier nested-exit build had693instructions and is retained in
local evidence. Peak local CPU94.625C under98C margin; GPU visibility masked.

This small candidate is retained for later numerical/performance qualification.
It is not the main response to the PP/AR target gap. Before allocating its GPU
window, resolve the current dominant-family resource diagnosis described in the
[existing proposal inventory](../../../../../development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md#direction-audit--october21).
No GPU plan is frozen or admitted.

[Build/proof record](../../../../../development/validation/qwen-hc-down-retire-build-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r179-hc-down-retire/`.
