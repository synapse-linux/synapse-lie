<!-- SPDX-License-Identifier: MIT -->
# Shared C17/model SSM Q8 buffer entry — R579

Integrate the positive R578 buffer-only address path into the actual shared
SSM variant entry called by the model, not a bench-only call. A pure C17
selector accepts only original native geometry at2048rows with bounded Q8
addresses; decode, ragged, alternate-tile, unaligned and unsupported callers
keep native. Original convolution/history/state and all numerical operations
remain. C17 address helpers and typed HIP loads are centralized; qualification
headers forward to the same implementation and numerical body.

Normal/ASan/UBSan/LSan22CTest cases pass: selected and diagnostic products,
unset/OFF/ON/invalid/empty overrides, actual160byte enqueue arguments,
refusals/fallbacks/sticky failures and all1,310,720reached source offsets.
Normal products ignore the private override. The opt-in model comparison is
restricted to optimized gfx1151 and defaults OFF when the override is absent.

Native24device functions/fullmetadata remain exact. The added buffer kernel
is instruction/metadata-exact to R578. Other35complete GPU images stay exact;
bench/server/captured products share one identical fatbin and the same C17
owner, with no matrix-owner duplicate extracted. All original CPU planner
functions stay exact. The pre-existing R510 CPU-only diagnostic planner is
retained unselected. No new weights, precision narrowing, model I/O or GPU run.

Three initial audit exits1are retained. Disassembly resolves the compiler's
outlined wrapper/variant call; unused historical CPU helpers are enumerated;
the private GPU symbol is verified in the fatbin rather than the host link
map. All four accepted compilations and22tests are reused unchanged after
these audit corrections. Final linking/audit0;local GPUmasked,nice10,
max2jobs,CPUpeak95.25Cunder98C. Selected R509 binaries remain immutable.

Actual model selection, context/resource behavior and PP/TG are pending.
The next comparison uses the saved selected R509 reference, canonical
PP2048/chunk2048/TG128 C1 AR/noMTP through256K, with separate device traces.
The0.689%component latency result is not a model speed claim. MTP stays paused;
no .157 admission/reservation/futuregrant is inferred from local preparation.

[Receipt](../../../../../development/validation/qwen-ssm-q8-buffer-model-preparation-2026-10-29.json).
