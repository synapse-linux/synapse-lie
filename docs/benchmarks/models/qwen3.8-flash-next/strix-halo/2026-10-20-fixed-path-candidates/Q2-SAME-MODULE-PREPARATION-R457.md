<!-- SPDX-License-Identifier: MIT -->
# R457 existing Q2 entries in one HIP module — CPU preparation

The retained R449 native and private Q2 functions now compile into one routed
code object in a separate diagnostic build. Every one of the 42 native device
functions and the private function has identical instruction bytes and full
ABI/resource metadata. Both reached functions retain their original argument
surfaces. No arithmetic, precision, weight representation or launch geometry
change is introduced.

This preparation addresses an experimental separation, not an identified AR
cause. The completed R455 diagnostic snapshots observe one more HSA memory
object in ON at all three paired depths:22/23 at8K,23/24 at16K and256K.
The required native/private images are verified, but the complete identity
inventory of all other loaded objects is not proven. Same executable bytes
alone did not remove this difference. R455 throughput/AR review remains pending.

## Exact composition

The generated source includes the unmodified native `routed.hip`, then the
exact canonical fixed-surface template span and exact canonical C wrapper.
The native declaration sees its original diagnostic-off signature; only the
appended private template sees the existing diagnostic-on signature. Shared
types/helpers are defined once. Source spans and all compiler commands are
retained with hashes. Canonical source files remain unchanged during R455.

The first preparation refused a non-unique template-prefix selector before
compilation. Keep its exit1, source and log. Extraction now anchors the unique
kernel declaration and refuses missing/duplicate declaration/end markers.
Four source-extraction and three whole-image/function-binding refusal controls
pass. The complete device symbol census contains precisely the42native
functions plus the existing private function. Native C entrypoints remain;
the existing fixed-surface C entrypoint is added to the same object.

## Shared model build

`build/q2-same-module-r457-retry1` contains bench, server and captured bench.
The model archive replaces only `routed.hip.o` and retires the separate
`q2_fixed_surface.hip.o`. All remaining archive members, including the R449
executor, are byte-identical. The retained R449 C17 core archive and every
other link input are unchanged. Link maps bind both native/private numerical
entries to the composed object.

The model contains35GPU images instead of36. All other34complete images
remain exact. Both numerical roles bind to the same complete composed ELF,
SHA256`8c61d7e48934306cb3cb26d109d80b88a5877ffbf588990489055a23a1f4e817`
(2,216,112bytes). All three executables have the same GPU fatbin. Masked bench
build-info/captured build-info and server help exit0; no model is opened by
these checks. Selected R420 binaries and all frozen R455 inputs/sources rehash
unchanged. Local CPU peaks75.5C(compile),66.25C(link),45.5C(audit), below98C;
GPU visibility remains masked.

The captured benchmark is
`build/q2-same-module-r457-retry1/synapse-lie-bench-captured`, SHA256
`69000504cc40f407df7dcab36cee627038c5cd07cbb6f3355e609b88059cfe1c`.
The [machine receipt](../../../../../development/validation/qwen-q2-same-module-preparation-2026-10-27.json)
binds all binaries, functions, metadata, source fragments and command results.

## Remaining gates

No R457 GPU scope is frozen or admitted. Normal R420 stays selected and MTP
stays paused. No loaded-module, model-numerics, speed or AR-cause claim follows
from this build. Production source composition has not changed.

Finish R455 collection, exact CPU replay and external retirement first. If its
result supports further packaging isolation, use a fresh actual module/launch
qualification and the unchanged original full256K C1 corpus protocol. Keep
R449 OFF/ON and composed OFF/ON as separate matched comparisons; their
interaction is not an automatically identified cause. Preserve all cell/pair
signs and the small prefill benefit, with no fitted context cutoff or minimum
gain veto. Original-F32/task quality and2300PP/37AR remain open.

No remote build/install/tuning, model payload operation, deployment, foreign
cleanup or future grant. R455 remains the sole active .157 scope. Existing HC
R456 method preparation is independent and has no GPU admission.
