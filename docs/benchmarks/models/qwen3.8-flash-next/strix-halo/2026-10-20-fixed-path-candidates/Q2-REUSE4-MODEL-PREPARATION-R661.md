<!-- SPDX-License-Identifier: MIT -->
# R661: shared C17 Q2 model caller, built and linked

The R660-qualified reuse-aware Q2 instance is now connected to a private model
comparison build through one C17 submission owner shared by bench and server.
Actual host compiles, three links, masked preflights and focused CPU contracts
pass. **Original-model GPU launches and PP/TG measurement are still pending.**
Normal R654 remains selected and unchanged; MTP optimization remains paused.

## Caller and preserved execution structure

Reference: `kernels/hip/qwen_flash/routed.hpp:RoutedQ2HalfStorageKernel`.
The shared `Executor::Moe` recipe builds the existing routed request and borrows
the original encoded weights, scaled activations, inverse, descriptor list,
bounds, row map and half output on the original stream. It calls
`src/models/qwen_q2_reuse4_submit.c:lie_qwen_q2_reuse4_model_submit`.
The C17 owner reuses the existing ordinary-2048-row phase/shape policy and
binding validator, then selects native or retained `lie_qualify_q2_reuse4`.

The existing immutable session scope preserves MTP/speculative, steering,
trace, vision and supported-context checks; dimensions alone do not infer
ordinary prefill. Unsupported phases/shapes take the original native route.
The private selector is `LIE_DIAG_Q2_REUSE4=0/1`, read once per process. This is
qualification control, not a user-facing tuning requirement or normal default.

Both arms query residency of the exact candidate specialization before
selection. There is no new allocation, synchronization, thread, mutable device
context cache or numerical packing. A rejected binding never enqueues; a failed
accepted enqueue returns failure without retrying native. Existing reactive,
stream and graph lifetimes remain with their current owners. Concurrency
performance, serving responsiveness and quality are not established here.

## Actual build and checks

| Gate | Actual result |
|---|---|
| C17 owner CTest | Normal and ASan/UBSan/LSan pass; exact borrowed pointers/stream, equal residency and sticky enqueue failure |
| Owner controls | 30 native fallback recordings and nine missing-binding refusals per mode |
| Actual source recipe | Pass; three wrong target/format/conflicting-axis refusals; normal generated executor and session signatures preserved |
| Actual runtime CMake configuration | Pass; selects the same executor, C17 submit owner and host-only residency wrapper; imports the pinned numerical object |
| Object controls | Five missing/relative/hash/malformed/symlink object cases rejected |
| Host compilation | Actual model executor, C17 submit and host-only residency wrapper pass |
| Three clients | Bench, server and captured bench link; masked build-info/help exit 0 |
| Numerical preservation | All 37 current R654 device images exact, plus precisely the already-qualified R660 image |
| Residency wrapper | No device module; undefined specialization reference matches the retained object |
| Archive preservation | Existing model members exact except the shared executor; core and matrix archives reused unchanged |

The R659/R660 numerical object is reused byte-for-byte, not recompiled. The
residency wrapper parses the exact generated declaration with an `extern
template` and is compiled host-only. All three clients have the same fatbin.
The private device ABI retains its original 12 arguments plus uint32 count,
100-byte frame. Public execution ABI remains 6. There is no precision or
reduction change, new weight mirror or CPU model forward.

This is an incremental build over retained R654 archives, not a clean full
product build or a new normal-build qualification. Actual runtime configuration
also checks the finalized include path and provenance membership added after
the first host compile checks; compiled executor/C17/residency source bytes
remain unchanged. Those source-finalization steps are explicitly recorded.

Two initial configuration failures are retained. The first fixture incorrectly
treated R648's three-file source overlay as a full provider tree. The second
omitted the existing `ENGINE_ENABLE_HIP=ON` forwarded by the build owner, so
the MMQ target was absent. Using the full retained source plus exact overlays
and the real configuration flag fixes both fixture errors. No model or GPU
numerical failure is hidden. Final actual configuration and object controls
pass. Local CPU sampled peak is 91.625 C, below the 98 C guard.

## Remaining gate

- [x] Shared C17 phase/binding/submission owner and exact provider recipe.
- [x] Focused sanitizer/fallback/failure controls and actual CMake binding.
- [x] Host compilation, bench/server/captured links and static full-image proof.
- [ ] Fresh frozen GPU scope and live admission against the latest release.
- [ ] Verify actual native/private OFF/ON launches and both loaded images.
- [ ] Original-model PP2048/chunk2048/TG128 C1 AR corpus-walk ABBA comparison,
      retaining all warmups and phase/context counterevidence.
- [ ] Full-context qualification and automatic normal delivery of a measured
      benefit; refresh normal identity/contracts as part of that delivery.

No new .157 stage, job, FD/lease, waiter or reservation is started by R661.
R660 remains the latest owned release. No future window is granted and the
larger P03/2300 PP/37 ordinary-AR objectives remain open.

[Bound source/build/test receipt](../../../../../development/validation/qwen-q2-reuse4-model-preparation-r661-2026-10-31.json).
[Actual R660 GPU operator comparison](Q2-REUSE4-COMPONENT-R660.md).
[R659 numerical source and CPU checks](Q2-REUSE4-PREPARATION-R659.md).
