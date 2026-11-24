<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 global32 shared-model preparation — R588

Source/host/build integration is complete; actual model selection and PP/TG
remain unmeasured. Normal R584 stays selected, MTP paused, buffer32 private/OFF.

The current model archive still uses its exact shared C17 phase/context caller.
Only its selected BN128 feature-wide entry gets the private process-static
`LIE_DIAG_IQ2_WEIGHT_GLOBAL32=1` replacement. OFF/unset/invalid retain native.
Original storage16/M640/K2560,ordinary2048-token prefill and physical2K..8K
remain mandatory; native BN64tails, AR/MTP, Vision/steering exclusions and later
contexts are unchanged. The new entry reuses the qualified numerical body;
original bytes, codebook, half rounding, ordered WMMA and F32 epilogue stay.
Both the existing binding plan and integration overhead are charged to the
future model measurement. A selected entry's failure cannot retry native.
Synthetic return-failure tests do not qualify an actual GPU fault/recovery.

27 focused unique CTests pass, including normal/ASan/UBSan/LSan actual-entry
recording:12exact arguments,9valid launches/22no-enqueue refusals and516phase/
context cases per process. Exact enable parsing, native mode isolation and
the unchanged5720private/2860normal existing context cases remain.
Ten invalid global32 build combinations fail closed. New normal/diagnostic
provider source compositions are identical, preserving the real model caller.
Two source recipes initially time out180.11s because invalid-config children
recompose full normal source; both failures/source versions remain. Moving
the same refusal checks before composition preserves all valid/invalid cases.
Only those two checks rerun,passing40.46/89.03s. A later reader1 expected a
different CTest summary spelling; actual CTest0 is retained and read correctly
without another test run. The original suite's exit8 is never rewritten.

Three shared products link and pass GPU-masked preflights. Their37whole GPU
images share one fatbin. All native function bytes/full metadata and35other
complete images are exact; global32 function/full metadata and tables match
R582/R587. The normal fallback public host entry also matches the selected
parent exactly. New complete code-object hashes differ from the old private
qualifier: future loaded-image capture must use the R588 hashes, not infer
whole-image identity from equal numerical instructions. Canonical CMake
configuration independently binds both correct HIP sources/flags; every
other model archive member, C17 owner library and selected R584 binary stays.

No GPU/model request, bandwidth/occupancy measurement, quality/default or
throughput claim. Local GPU masked,nice10,max2jobs,CPUpeak95.125C below98C.
Exact binary/object archive is stream-verified and all failures are retained.
Next is one fresh bounded actual-model OFF/ON diagnostic with full loaded
images/launches/outputs/native fallback checks and canonical PP2048/TG128.
The R587 component's small positive is retained, not promoted from static ISA.
