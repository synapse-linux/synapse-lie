<!-- SPDX-License-Identifier: MIT -->
# Q8 weight-hint normal delivery: R872 source and CPU checks

The shared provider now binds the already qualified weight-load hint for the
existing gfx1151 optimized ordinary-AR envelope. This closes source integration
and focused CPU checks. **The normal artifact is not built or GPU-qualified yet.**
The active original Mini R871 continues on its unchanged saved R866 server.

R861 establishes operator numerical/graph/image parity and timing. R869 proves
the symmetric shared-owner model caller reaches the native and hint kernels.
R870 measures a positive AR delta in both orders at all128 contexts through256K.
Its PP guards are mixed; the cause is not isolated. This delivery still needs
its own normal-build identity, actual GPU route and PP/AR guard qualification.

## Closed source block

- [x] One provider CMake decision controls the numerical leaf and its pure C17
  capability. Optimized gfx1151 without diagnostic overrides selects the hint;
  other builds retain their existing numerical path. No frontend or runtime knob.
- [x] Both bench and server use that provider. The adapter queries its actual
  compiled capability before binding observer policy14, with observed route13.
  Existing IDs and kernel-plan ABI2 structures are preserved.
- [x] The numerical caller retains its explicit ordinary/non-MTP/non-speculative/
  non-prefill semantic gate. Shape alone does not enable the hint for MTP.
- [x] Only original Q8_0 stacked SSM/attention inputs at K2560 and M16384/13312
  are admitted. Prefill and native MTP/batch observations remain valid.
- [x] The C17 submit owner, borrowed spans, stream, once-only residency and
  error propagation remain unchanged. No retry or fallback after accepted error.
- [x] Normal composition consumes the exact previously qualified hint source
  and materializer. Only its host key and enqueue entry are rebound to the
  existing owner. Weight codes/scales, arithmetic, reductions and precision
  are unchanged; no new weight mirror is introduced.
- [x] Dispatch/contract identity includes the capability, composer, hint source,
  load helper and separate provenance record. Historical CU evidence is retained.

## Actual local checks

Clang23 executes29 commands and14 binaries/processes across normal and
ASan/UBSan builds with GPU visibility masked. The actual C17 observer runs1728
shape/role/storage/phase/row cases per build. It rejects unadmitted and late
selection, wrong phases/shapes/formats, null requests and invalid identities;
snapshots do not publish failed state. Both eligible roles change their plan
fingerprint once. Native MTP/batch/prefill routes remain observable.

The linked capability is checked separately for OFF, native CU and hint builds.
A hint-without-CU compilation is rejected. The unchanged automatic submit test
checks13 unsupported fallbacks before module preparation, eight-thread once-only
initialization, both eligible shapes, sticky residency failure and enqueue error
without double submission. Existing vector-policy tests also pass.
The source materializer restores the native body exactly and rejects six
missing/duplicated/already-modified anchors.

The first sandbox attempt exits1 because LeakSanitizer cannot operate under
the sandbox ptrace restriction. Its exact driver, commands, stderr and exit
remain in the evidence. A separately recorded host attempt, without that
restriction and with both sanitizers enabled, passes. No host tuning or
sanitizer suppression is used. Sampled CPU peaks are88.25C in the failed
attempt and85.75C in the passing attempt, below the local98C guard.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r872-q8-weight-hint-normal-source/`.
Passing receipt: `actual-host-2/host-checks.json`.

## Remaining delivery gates

- [ ] Actual CMake policy, source-composition and focused CTest execution.
  CMake/HIP are unavailable locally; no such execution is inferred from Clang.
- [ ] Fresh bounded GPU-masked provider/client build after R871 retires,
  preserving current MTP metadata and HTTP fixes; exact function/resources and
  unaffected numerical images verified in both normal bench and server.
- [ ] Actual normal model trace for selected hint, native fallback and correct
  eager/graph route. A host observation is not a GPU launch.
- [ ] Normal-delivery canonical PP2048/TG128 AR guards, with MTP exclusion
  and original numerical/quality scope preserved. No new performance claim yet.

No remote build, new GPU/model request, deployment or future grant in R872.
