<!-- SPDX-License-Identifier: MIT -->
# Private shared HC half-only model preparation — R370

Bench and server link one shared model caller and the same numerical modules.
The private selector uses original F32 arithmetic and RN half output; it omits
only activated-F32 publication for resolved RAW_Q8/RAW_F16/DEFERRED consumers.
The numerical entry is shared with the component qualifier and is identical
in code/ABI/resources to the R369 GPU-qualified entry. No copied matrix body
or new precision conversion was introduced.

The C17 scope admits only an explicitly enabled private ordinary2048-row
prefill call with physical frontier2K..8K. Decode, MTP, speculative verification,
aggregated/default-NULL calls, vision, steering, tracing/activation observation
and other shapes/types/contexts retain the original publication. A rejected
enqueue is sticky and cannot rerun the native leaf. F32 scratch allocation and
existing HC semantic counters remain; actual shader selection needs a device
trace, not an inferred host counter or an environment setting.

Seven focused checks pass, with ASan/UBSan/LSan. Per-mode C17 model testing
checks1,069,349phase/context/observer/consumer/override cases; existing consumer
checks cover327,775cases. With the option OFF, complete generated source/header
match selected R361. With it ON, only executor.cpp/hpp change. The normal and
format-only source owners do not gain the private caller.

A preliminary attempt to recompile a selected native C17 object at a different
optimization level failed byte-identity before link. That attempt is retained.
The final implementation isolates only the two new functions in a dedicated
C17 file; all selected native C17 objects stay intact. Provider archive changes
only executor and HC-down members. All1240selected native numerical functions,
their ABI/resources and every other whole module remain exact; exactly one
R369-identical entry is added. Bench/server/captured complete HIP images match.
GPU-masked build-info/help pass; no endpoint/model-serving claim follows.

The private override defaults OFF. Build, source and module proof do not
establish model launch, consumer correctness or performance. The next acceptance
is a matched shared-core corpus walk at PP2048/chunk2048/TG128/noMTP, actual
OFF/ON device traces and the retained normal R361 host/build guard. Preserve
all small/negative/warm results and decide before any automatic promotion.
MTP optimization stays paused; P05and the broader targets remain open.

[Source/build/CPU/module receipt](../../../../../development/validation/qwen-hc-half-only-model-preparation-2026-10-25.json).
