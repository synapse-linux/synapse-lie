<!-- SPDX-License-Identifier: MIT -->
# Wider-feature IQ2: private shared model binding prepared

R391 binds the favorable R389 BN128 producer into the same C17 ordinary-prefill
policy and transitional executor used by bench and server. R390's slower BN64
instance stays unselected. Model performance and actual model launch remain
unqualified; normal product selection is unchanged.

## Source and phase ownership

`lie_qwen_iq2_feature_wide_select` reuses the existing C17 shape/phase predicate.
The separately qualified width is explicit: selecting 128 never selects 64.
The private source recipe uses existing session semantics, including physical
2048-row prefill, qualified gfx1151, original IQ2_XXS M640/K2560, 512 experts,
ten selected experts, context/frontier eligibility and borrowed spans. Ordinary
decode, MTP, speculation, vision and steering keep their original paths.

The private CMake option is OFF by default, and the internal comparison flag
`LIE_DIAG_IQ2_FEATURE_WIDE` selects OFF/ON within the same private binary. It is
not a new user-facing optimization switch or a performance admission. Separate
width 64 remains a diagnostic capability only; its negative result does not
qualify normal selection. Conflicting private producers and unsupported widths
are explicitly rejected. Refusal retains the original native producer; failure
after accepted submission remains sticky, with no native retry.

The actual recovered R372 executor plus the three private edits is exactly the
canonical generated source. No model orchestration is duplicated in bench or
server. No model data, decoder, activation format, numerical K order, extra
quantization, allocation, upload or synchronization is introduced.

## CPU and complete binary checks

Eight C17 CTests pass, including four ASan/UBSan/LSan runs. The new selector
rejects 46 phase/width/shape defects per normal/sanitized mode. Four source
composition contracts pass, covering both widths, native/format-only isolation,
shared phase/failure rules and three conflicting/invalid configurations.
The initial aggregate CTest observation stops after eleven recorded passes,
without a terminal exit record. Its incomplete result and telemetry are retained;
no complete aggregate exit is invented. After both its handle and owned
processes are verified absent, only the unfinished feature recipe is resumed
and exits 0. The successful earlier checks are not repeated.

The build recompiles only the host executor, shared C17 policy and the private
BN128 numerical object. All other archive members, including batch/reader/state
and original numerical objects, remain exact. The executor compiler definition
set differs only by the one private diagnostic definition.

All 1240 native GPU functions and complete original code images remain exact.
The one added function has exactly the R389-qualified machine bytes, argument
ABI, resource metadata and original IQ2 reconstruction tables: 232 VGPRs,
34,944 bytes LDS and zero scratch. Bench, server and captured bench contain
identical GPU image multisets. Three masked build-info/help checks pass; these
are build delivery evidence, not model inference or HTTP serving evidence.
All original link inputs and protected parent products retain their hashes.

Build, source-resume and ISA-audit commands exit 0 under GPU-masked local
execution, nice 10, compilation parallelism at most two and a 98 C bound.
Maximum retained CPU temperature is 95.25 C. No remote stage/admission/run,
model access or precision/default change occurs in R391.

## Remaining gate

Freeze a fresh original-Q2 model comparison against the latest verified R390
release. Compare private OFF/ON with the same physical prompt, C1 ordinary AR,
PP2048/chunk2048/TG128 corpus walk, and guard against the unchanged normal
parent. Verify actual loaded images/producer calls, complete model outputs,
matched paired timings and strong/external retirement. Component milliseconds
cannot be converted into a model tok/s claim. MTP optimization remains paused;
2300 PP/37 ordinary AR and the original-F32 precision gate remain open.

[Build identities, exact source and receipts](../../../../../development/validation/qwen-iq2-feature-wide-model-preparation-2026-10-26.json).
