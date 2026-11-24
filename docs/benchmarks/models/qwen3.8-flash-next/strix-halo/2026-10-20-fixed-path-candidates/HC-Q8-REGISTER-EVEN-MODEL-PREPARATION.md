<!-- SPDX-License-Identifier: MIT -->
# Shared HC Q8 register-delivery model binding — R353

The positive [complete component](HC-Q8-REGISTER-EVEN-COMPONENT.md) now has a
private caller in the shared bench/server executor. One numerical definition
in `hc_q8_register_even.hpp` is included by both the component probe and the
model module. No alternative arithmetic implementation is copied into the
transitional executor.

The existing C17 projection eligibility, borrowed spans, half-stage identity
and single-use ticket retain ownership. Selection occurs only inside the
already admitted ordinary C1 2048-row normalized-view prefill path. Decode,
MTP, speculative verification, trace/steering and other shapes retain their
existing routes. The diagnostic build requires optimized gfx1151; only the
exact internal override `LIE_DIAG_HC_Q8_REGISTER_EVEN=1` selects the candidate.
Absent, malformed and OFF values keep native. This is not a new user option
or a normal product default.

Both native/private producers perform the same span/epsilon validation and
enqueue/error check. Failure after an accepted enqueue remains sticky; the
owner cannot retry a native producer over an already changed residual. Half
publication and the producer/consumer handoff are unchanged. No allocation,
thread, callback, synchronization or cache policy is added.

Three focused CTests pass: the actual C17 binding/lifetime/selector checks
normally and with ASan/UBSan/LeakSanitizer, plus canonical native-profile source
composition. The C17 test retains184malformed-span refusals, every admitted row
shape and one-use/failure cases. The source gate proves the exact single
producer-choice edit over the actual R334 source, format-only isolation and
the ordinary-prefill phase path. The default source remains unchanged.

Only `executor.cpp.o` and `hc.hip.o` change in a private copy of the original
model archive. All other archive members and original linker inputs are
rehashed unchanged, including reader, batch, lifetime and other numerical
paths. Bench, server and post-main captured bench link the same device module.
Static extraction verifies all1239native function bodies and complete ABI/
resource metadata, all32unmodified numerical images and one replaced HC image
with its22native functions unchanged. Exactly one function is added, with
machine bytes and full ABI/resource metadata identical to the R352-qualified
producer. VGPR73, static LDS20992bytes, no private scratch. Static proof is not
an actual model launch or occupancy measurement.

The initial CPU attempt failed because the new manifest used an abbreviated
upstream pin; it now uses the exact retained40-character pin. A separate
attempt with the historical grouped profile fails its existing IQ2 direct-
commit replacement before the new HC edit is applied. Both actual failures
are retained. This preparation qualifies the **actual selected native profile**;
it does not claim all historical MTP/provider compositions are repaired. That
legacy grouped-signature debt remains separate from this optimization.

One pre-existing `HcProjection` size_t-to-uint32_t narrowing warning remains
in the compiler log. No unrelated numerical or model-geometry change is made
to suppress it. Corrected CPU checks peak89.875C; model build81C; static audit
64.875C, all under98C with GPU visibility masked. The R334selected and protected
historical1570builds remain unchanged. No remote build/install/tuning or GPU
window is performed for this preparation.

Remaining: freeze a fresh original-model window, verify actual producer launch
and full loaded images, then run the canonical PP2048/TG128 C1 AR corpus walk
with declared warmups, ABBA pairs and native output witnesses. Preserve every
slow sample, ordinary AR guard, actual exit and independent replay/closure
before reporting model gains or selecting a normal default. Current-build
active-cache256K and broader P01/P05 targets remain separate open gates.

Subsequent [R354](HC-Q8-REGISTER-EVEN-MODEL8K.md) now completes this short model
comparison: actual48call/whole-image gates,26frontiers,148hashes, exact replay
and external retirement pass. All8PP pairs improve(+0.408..0.674%depth means).
The small negative AR guards are preserved for balanced diagnosis; supported
context and normal-default delivery remain open. The preparation identities
above remain historical CPU/static evidence, not a substituted model result.

[Exact source, binaries, CPU failures and complete static binding](../../../../../development/validation/qwen-hc-q8-register-even-model-preparation-2026-10-25.json).
Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r353-hc-q8-register-even-model/`.
