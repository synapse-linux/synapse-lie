<!-- SPDX-License-Identifier: MIT -->
# Automatic normal SSM buffer preparation — R584

R580's small complete-model prefill benefit is retained. The normal source
now selects that same numerical body automatically for optimized gfx1151 and
the existing C17-qualified2048-row/Q8 SSM shape. There is no new user-facing
switch. The private comparison keeps its original OFF/unset/invalid behavior;
normal products ignore its environment variable. Native decode,tails,
alternate tiles,unsupported builds and unaligned requests keep the original
fallback. Original weights,arithmetic,convolution,history and state are unchanged.

## Verified locally

- 33 normal/ASan/UBSan/LSan CTests pass. They execute the actual shared entry
  using CPU enqueue recording,including exact arguments,shape/address refusal,
  native fallback and sticky HIP errors. They are not GPU execution.
- 11 explicit build-eligibility contracts pass. The actual production CMake
  binding block is also configured in six isolated projects:five successful
  source-command configurations and one expected unsupported-device refusal.
  Generated commands bind the flag to the owning numerical source,not the
  unrelated sibling source. This is not a full product configure or HIP compile.
- Normal, fallback and diagnostic HIP objects compile. Every old24device
  function and the accepted buffer function retain complete instruction bytes
  and full metadata. Diagnostic public host entries and fallback entries remain
  exact. Normal delivery changes only`lie_hip_qwen_f16_ssm_variant`;the outer
  wrapper is already identical. The normal object contains no private override.
- Bench, server and captured products link the same C17 owner and identical
  fatbin. The model archive preserves member order;other35complete GPU modules
  and the core/matrix owner archives remain exact. No duplicated numerical body
  or extra weight representation is introduced.
- Three accepted compilations are reused after the initial host-audit1:the
  checker had expected the wrapper to change too,but disassembly and complete
  function bytes show that only the shared variant changes. Exact initial
  source/failure and corrected passing audit are retained. CPUpeak89.625Cunder
  98C,nice10,GPUmasked. Product/object archive restoration hashes verify.

## Remaining delivery gate

These three products have not run original-model inference. The selected normal
artifact remains R509. Freeze a focused .157normal-delivery scope against the
R580release;check actual automatic selection,loaded normal image,original
output/frontier behavior and canonical C1AR PP2048/chunk2048/TG128 through8K.
Reuse R580's complete256K model comparison and exact accepted device body rather
than repeat that unchanged full curve. Preserve all signed PP/AR data. Server
linkage is not a new HTTP serving or task-quality qualification. MTP remains
paused;no new GPU admission,reservation or futuregrant follows from this build.

[Receipt](../../../../../development/validation/qwen-ssm-q8-buffer-normal-preparation-2026-10-29.json).
