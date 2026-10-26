<!-- SPDX-License-Identifier: MIT -->
# IQ2 wider-feature normal delivery preparation — R393

R393 connects the R392-accepted BN128 producer to the shared normal bench/server
executor on optimized gfx1151. The source default is enabled only for ordinary
2048-token prefill chunks whose physical frontier, including restored prefix,
is within 2048..8192. Other contexts, BN64, decode, batch, draft/MTP, vision and
steering keep their previous producer. A private diagnostic can disable the
instance; it cannot extend the normal measured context envelope. Private wider
context/alternate-width qualification remains separate.

The executor passes borrowed prefix/chunk/capacity/phase metadata to the C17
selector synchronously. No session state, GPU argument, allocation or thread
local is added. Per-layer phase evaluation remains at its original call site.
The private C++ method signature changes, so both executor and batch consumers
are rebuilt; no public C executor ABI or session/KV layout changes. Refused
plans leave their destination unchanged, and an accepted launch failure remains
sticky rather than retrying a producer after partial mutation.

The numerical body moves verbatim to `kernels/hip/qwen_flash/iq2_paired_owner.inc`;
qualification wrappers include that single owner. The owned numerical entry is
`iq2_feature_wide.hip`; shared C17 policy owns geometry and admission. Original
IQ2 codes/scales, operand precision, accumulation and K/staging expressions are
unchanged. The machine audit preserves all 1240 native functions/whole modules
and the qualified added R389 function, ABI, resources and reconstruction tables.
Bench, server and captured bench have identical GPU image sets.

Eight focused C17 tests, including four ASan/UBSan/LSan executions, and four
source contracts pass. The first whole CTest invocation exits 8 because its
last expanded source contract exceeds 180 seconds; the first eleven tests
pass. Only that source contract and the small C tests are resumed after raising
its CPU-only timeout to 600 seconds. Both resumed commands exit 0. No aggregate
whole-CTest exit-0 claim is made. A separate local source-export mistake is
rejected before source copy/build; its exit 1 and logs remain. The corrected
export reads composed text instead of its fingerprint map, retaining the exact
comparison assertion. Final composition/build/module audit exit 0. GPU visibility
is masked throughout, local CPU peak 95.25 C under the 98 C bound.

Build: `build/q2-iq2-feature-normal-r393`, bench SHA256
`b6b1b0b2cdf0acc75b539abb299c452bd01c22cbc9e913954a1cf867998997c0`.
This is **local preparation**, not a new inference/performance result or actual
normal-default acceptance. R392 throughput remains attached to its private
artifact. Fresh no-override model launches, PP2048/TG128/AR guards and actual
native fallback beyond 8K are next. The original F32-to-F16 precision debt,
task quality, wider context, serving/concurrency and 2300 PP/37 AR stay open;
MTP optimization stays paused.

[Source identities, binaries, failures and exact evidence](../../../../../development/validation/qwen-iq2-feature-wide-normal-preparation-2026-10-26.json).
