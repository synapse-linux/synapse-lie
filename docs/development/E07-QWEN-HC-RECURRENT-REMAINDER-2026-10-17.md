<!-- SPDX-License-Identifier: MIT -->

# E07.QR2 reached-source map: Qwen HC and recurrent remainder

This is a source audit, not a model or GPU acceptance result. It fixes the next
implementation boundaries before another edit. The inspected selected executor
is `executor.cpp` in the GPU-masked `ref-e07-qwen-hc-proj-r1-20261017` source
tree, SHA256 `0e1ee92b67458bcaf0120ef77625e7064ae00db3304d1f1113632245e618d429`.
The C17 HC state and recurrent plans are in `src/models/qwen_hc_state.c` and
`src/models/qwen_recurrent.c`. No source was changed by this audit.

| Reached choice | Current owner | Next boundary | Preservation check |
| --- | --- | --- | --- |
| HC combine eligibility, pending MoE/F32 consumption and deferred norm identity | C17 `qwen_hc_state.c` | Keep in C17; audit the caller sequence before any further transfer. | The pending flags are consumed before fallback, and a deferred snapshot remains valid through both same-stream consumers. |
| HC F16 down/raw/scalar projection admission | C17 `qwen_hc.c`, E07.QR1 | Closed as a source/host slice; original-model acceptance remains E11. | Existing numerical calls and error order stay in the executor. |
| HC `consume_deferred`, F32 inject, vectorized epilogue and inject stride | C17 `qwen_hc.c`, E07.QR2b | [Closed source/host slice](validation/refactor-e07-qwen-hc-epilogue-2026-10-17.json); original-model acceptance remains E11. | Identity-mismatch and reconstruction errors, F16/Q8 stage invalidation/publication, exact epilogue calls and `inject_parts` stride used by the MTP tail remain in the executor. |
| HC next-layer norm and steering invalidation | Selected single and batched executor | E07.QR2c: [closed host slice](validation/refactor-e07-qwen-hc-next-norm-2026-10-17.json). C17 returns the next combine gamma, invalidation decision and `normed` flag from the caller-selected norm and existing steering predicate. | PLE/head pointer selection, per-session versus cohort steering detection, steering and observation error order, stage invalidation after success, borrowed state and the head tail-row renorm stay in the executor. E09 retains lifetime ownership. No numerical work moved into C. |
| GDN convolved projection, tiled Q8 versus F16 output and output projection | Selected executor `LinearAttention`; numerical launch sequence already planned by C17 `qwen_recurrent.c` | E07.QR2d: [closed host slice](validation/refactor-e07-qwen-gdn-output-2026-10-17.json). C17 selects the convolved-F16 probe, tiled/F16 output, row split and deferred output projection. | The executor retains the existing F16 dense-route probe, GDN/Ple HIP calls, F16 short-tail precision rule, snapshots, original errors and `project_output == false` buffer behavior. The batch-wide GDN remains its original F32 path. |
| Session recurrent/conv history, speculative snapshots, partial rollback and scratch ownership | Session/executor borrowed views | E09 lifecycle gate, with E07.QR2c/d auditing caller dependencies. | No second state registry, allocation policy or changed stream synchronization. |

E07.QR2a is this map; E07.QR2b and E07.QR2c are closed with bounded source/host
receipts. E07.QR2d is now closed as a source/host slice. The E07 parent still
needs GLM remaining dispatch, a consolidated selected/OFF check and E11
original-model acceptance. The phase-end historical performance check is E13.
