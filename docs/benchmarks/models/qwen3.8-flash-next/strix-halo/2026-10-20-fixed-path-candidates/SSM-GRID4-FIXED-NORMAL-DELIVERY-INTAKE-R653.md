<!-- SPDX-License-Identifier: MIT -->
# R653 normal-delivery boundary intake

This is source-derived intake while the original R653full256Kcomparison is
active. No numerical/product source is edited,no new GPU request or default
is admitted. Current selected normal R648 still dispatches the LDS-colour
kernel. R652/R653use a separately qualified private host selector.

The actual shared boundary is `lie_hip_qwen_f16_ssm_variant` in
`kernels/hip/qwen_flash/ssm_q8_model_entry.inc`. It already calls the shared
C17shape/span/alias owner and keeps native buffer/ragged/tile128/decode
fallbacks. Its projection and unchanged boundary convolution must remain a
single ordered GPU operation pair with sticky enqueue failure.

The product currently has no automatic fixed4kernel or build selection.
The private comparator's renamed retained dispatcher and environment switch
are qualification mechanisms,not the normal product architecture. Adding a
second complete projection TU would also duplicate its native exports.

HC owns the complete projection module through
`cmake/qwen-hc-up-panel-delivery.cmake`:it replaces the original owning TU
with `hc-up-panel-view.hip` and copies its definitions/options/includes.
Future SSMnormal eligibility must follow that existing owner. A newly enabled
`LIE_*_DIAGNOSTIC` variable is a concrete compatibility risk:the current
`other_diagnostic` scan disables normal HC. Do not drop the HCoptimization
when wiring the SSMpath.

Only after the full R653evidence justifies delivery:reuse the C17eligible
2048/M16384/K2560/channels10240/taps4and checked-disjoint-span contract,
select the same qualified SSMbody without a user override,and preserve HC.
Verify all old numerical functions/full metadata,the qualified fixed4function
and36other complete images. Verify actual normal bench/server ownership,
other-profile fallbacks and automatic GPU selection before changing the
selected artifact. The existing alternate-source-profile build debt remains
visible;this intake does not qualify those profiles.

[Active full-context scope](SSM-GRID4-FIXED-MODEL256K-R653-PLAN.md).
[Completed short model result](SSM-GRID4-FIXED-MODEL8K-R652.md).
