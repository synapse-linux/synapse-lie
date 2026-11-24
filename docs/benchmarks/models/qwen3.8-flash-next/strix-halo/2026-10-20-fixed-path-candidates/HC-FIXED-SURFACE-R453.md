<!-- SPDX-License-Identifier: MIT -->
# HC fixed caller surface — R453 private preparation

One L1 caller-parameter axis, based on the [current ISA intake](FIXED-CALLER-ISA-INTAKE-R452.md).
`kernels/hip/qwen_flash/hc_down_fixed_surface.hip` compiles the same
`hc_down_f16_body.inc` with M320/K10240/T2048, both strides10240 and scale0.25
as constants. The private entry receives only the four original pointers.
No separate matrix algorithm, new quantization, model conversion or precision
reduction. No normal selector or model caller is connected to this candidate.

| Static property | Selected native | Private candidate |
|---|---:|---:|
| Instruction packets, exact ELF extent | 674 | 598 |
| Explicit arguments | 10 | 4 |
| Kernarg bytes | 60 | 32 |
| SGPR | 26 | 17 |
| VGPR | 138 | 138 |
| LDS bytes | 50688 | 50688 |
| Scratch/spills | 0 | 0 |
| Threads/wave width | 256/32 | 256/32 |

These are static resources, not a measured11.28%latency or model gain. Occupancy
and dynamic instruction costs remain unmeasured. BM64/BN32/BK256/NBUF1,
global/LDS transport, lookahead, all81source barriers/40stages, two ordered F32
K16 chains and both F32/F16 publications are preserved in the shared body.
Both explicit register rounding boundaries stay present. GPU equivalence still
requires a full-output numerical check; shared source alone does not prove it.

## C17 boundary and local verification

`lie_qwen_hc_down_fixed_surface_plan_make` adds exactly2048rows to the existing
chain's complete span, alignment, overflow and nonaliasing checks. It preserves
the output plan on refusal. This is numerical shape eligibility, not semantic
model admission: the existing ordinary-prefill owner must still exclude AR,
MTP, batched-session and other callers. Generic tail/other-shape execution is
unchanged. The HIP declaration is private behind its diagnostic compile flag;
the new file is absent from normal numerical source selection.

Three focused CTest cases pass: normal C17, ASan/UBSan and the reused native
integer ownership proof. The8212refusals are repeated under sanitizers, including
every other row count0..8193, invalid spans, aliases, alignment and overflow.
Three compile controls reject disabled, half-only and final-retirement mixtures.
Peak successful local CPU75.25C<98C, GPU visibility masked throughout.

The actual selected model's exact compiler/options are reused for both objects.
All two native functions and their complete metadata remain byte-identical to
the selected native module. The standalone RelWithDebInfo CMake build reproduces
those functions and the private candidate's exact function/full metadata.
The first CPU build's `-Werror` indentation failure, initial Release-control ISA
mismatch and publication's obsolete CTest literal assertion are preserved and
corrected; no check or sanitizer is disabled. No unsupported native-ISA identity
claim is taken from the initial Release build.

All14pinned inputs of active R450 rehash unchanged after this preparation.
No additional GPU window, model inference or normal R420/R421 change occurs.
MTP remains paused;2300PP/37AR, original-F32 fidelity and task quality stay open.

## Required next evidence

1. Build the discriminating GPU qualifier against the selected native object:
   complete asymmetric/random/subnormal F32/F16 arrays and FP64 witnesses,
   invalid bindings, changed-input replays, exact graph arguments and loaded
   full-module identities. The executable was not ready at the R453 checkpoint;
   [R454 now builds and CPU-checks it](HC-FIXED-SURFACE-QUALIFIER-R454.md), with
   GPU execution and qualification still pending.
2. Qualify numerics before interpreting complete-operator timings; keep warm,
   slow and both AB/BA signs, with no minimum-gain veto.
3. If useful, connect the shared ordinary-prefill model owner and run the same
   PP2048/chunk2048/TG128 corpus walk and AR guards through256K. No promotion
   follows compilation or static resource reduction.

[Preparation receipt](../../../../../development/validation/qwen-hc-fixed-surface-preparation-2026-10-27.json).
[Inherited algorithm and licenses](../../../../../../third_party/gufo/qwen-hc-fixed-surface.json).
