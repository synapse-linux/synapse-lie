<!-- SPDX-License-Identifier: MIT -->
# R751: normal shared Q8 CU-mode delivery source

The normal source now calls one C17 automatic owner explicitly from the shared
Qwen provider. Bench and server use that provider; no client switch or linker
interposition is added. Actual C17 host tests pass. The later [R757 build and test record](Q8-CU-NORMAL-TESTS.md)
closes normal CMake/HIP composition and all three client links. Their new
original-model comparison remains open.
The selected measured normal artifact remains R718, qualified by R720.

This delivers the small R746 ordinary-AR positive through the normal path.
It changes no arithmetic, storage, tile, reduction or context selector.
The separate SSM CU-mode regression from R750 remains excluded.

## Source boundary

`src/models/qwen_q8_cu_submit.c` owns the automatic enqueue. It reuses the
existing exact C17 shape planner and qualified borrowed-span binding. Unsupported
requests call the native entry before any CU module initialization. Supported
requests initialize once with C17 `call_once`; residency or enqueue errors return
without a native fallback. Stream, operand and output pointers remain borrowed.
No environment parsing occurs in this normal owner.

The existing provider gates preserve ordinary non-MTP/non-speculative decode,
one row, original Q8_0/Q8_1, K2560 and M16384 or13312. The new declared edits only
replace the leaf call and its observed route. Exact reverse projection against
the hash-bound R718 composed source restores every original byte. Both session
gate occurrences remain. Four missing/duplicate-anchor controls are rejected.
This is source projection, not execution of the full CMake recipe or inference.

The observer records `LIE_QWEN_DENSE_Q8_K_CU_MODE` separately from WGP cooperative
execution. C17 tests preserve rejection of prefill, multiple rows and wrong
bound roles for both route IDs. Existing enum values and ABI layout remain.

`cmake/qwen-q8-cu-mode.cmake` scopes the automatic source to optimized gfx1151
and isolates diagnostic/model-screen builds. It composes the existing exact
rounding helper and compiles the qualified numeric TU with its original CU
flags. It binds the real compiler-generated key and internal enqueue symbol;
normal checkouts require no externally retained object. The host-only residency
bridge queries the address of the key, never its stored value. Actual linker/key
checks for this normal composition remain required; the preceding R744 key
check qualifies the private predecessor only.

## Actual tests and remaining gates

- [x] Compile and execute the actual normal C17 owner in normal and
  ASan/UBSan/LSan modes:16 process runs, each with eight actual threads.
- [x] Check one initialization query per process, borrowed arguments, cached
  residency error, returned enqueue errors and13 native shape/null fallbacks.
- [x] Confirm the private diagnostic environment cannot disable this normal
  entry, for unset/0/1/invalid values.
- [x] Run the complete updated matrix-policy/observer fixture in normal and
  ASan/UBSan/LSan modes. Verify actual sanitizer runtime links and leak checking.
- [x] Reverse-project both exact caller edits over the retained R718 source;
  preserve ordinary session semantics and reject four broken source envelopes.
- [x] Execute actual CMake automatic-policy and provider-recipe CTests (R757).
- [x] Compile/audit the normal CU module and actual linked host-key bridge (R757).
- [x] Link the same provider into normal bench, server and captured client (R757);
  verify original native modules and the newly loaded CU image.
- [ ] Run the normal artifact with original-model corpus-walk,
  PP2048/chunk2048/TG128, C1 AR, through256K before artifact selection.

Local CPU peak79.875C under98C; GPU visibility masked throughout. The local
environment has no CMake or ROCm SDK. No install, remote stage, GPU forward,
normal performance claim or new GPU admission occurred in R751. The later
build must freeze a fresh scope against R750's released receipt, retaining its
original failed reviewer status and separately successful saved-output review.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r751-q8-cu-normal-preparation`.
Record: `docs/development/validation/qwen-q8-cu-normal-preparation-r751-2026-11-05.json`.
The R746 small positive remains retained; MTP optimization remains paused.
