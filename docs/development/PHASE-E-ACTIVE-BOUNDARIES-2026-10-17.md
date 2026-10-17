<!-- SPDX-License-Identifier: MIT -->
# Phase E: live ownership boundaries after Vision preparation

This is a source and linked-symbol audit of selected Qwen r155 at Gufo pin
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. It is not a GPU or
original-model qualification. The authoritative source is the generated
provider under `.deps/gufo-state-access-ref-e-vision-prepare-r155-20261017`;
the linked-archive symbol check is retained at
`evidence/ref-e-vision-prepare-r155-20261017/remaining-model-session-symbols.txt`.
Its SHA256 is `705ca052a6580b1e3cbb3e0960202c09643513f399be7cecf236f5cc45f4b304`;
it contains 18 still-defined method signatures selected for the audit.
The audit distinguishes a C17 policy call from retirement of its C++ caller.

| Gate | Already owned by C17 | Still executed or owned by C++ | Exit evidence needed |
| --- | --- | --- | --- |
| 5a.2 numerical leaves | Selected launch plans, several owned HIP bodies, resource and graph contracts | Remaining reached routes and deferred original-versus-owned bit/tail/graph checks described in the roadmap | Exact operator and model witnesses for each reached route; no algorithm or precision change |
| 6.1 sampling | Dense distribution, scalar request policy, history storage, DRY adjustment, selected RNG/deferred-draw storage and several grammar components | The selected `SamplingConfig` inherits C17 scalar policy but still holds C++ constraint, DRY and bias loans. `SamplerState` holds constraint state and the adapter `lie_sequence` stores it. `Session::PrepareDecode` and `FinishDecode` call it directly. | Full supported sampling, grammar, tool, RNG/history and MTP residual parity before replacing the selected state; keep unsupported modes explicit |
| 6.2 model construction and lifetime | Model-root loans, close/retry policy, reader/catalog and several resource slots | `Model::LieLoad`, `Model::LieCreateSession` and `LieClose` still execute; device model, executor and their dependent graphs remain C++ objects. The slot owns their lifetime but does not retire their methods. | Partial-load, failed-close retry, device fault and original-model load/unload parity, then removal of selected `Model` object |
| 6.2 session and decode | Host token/logit storage; Reset/Sync/Evaluate sequencing; decode valid/invalid transition; batch admission/result policy; MTP length, batch width and head/body round order | `Session::PrepareDecode`, `FinishDecode`, `DraftReplay`, `DraftCatchUp`, `DecodeBatchImpl`, `EvaluateBatchImpl` and their `PendingDecode` C++ state still select and publish the live forward cycle. `Executor::Forward`, rollback, MTP head/body and snapshot device work remain numerical leaves. | Move one complete isolated/batched decode cycle to a C17 owner with borrowed numerical/sampler callbacks; verify cancellation, partial mutation, EOS, all output IDs, sampled residual RNG and MTP graphs before retiring `Session` |
| 6.3 Vision and state | Selected rendered Vision preparation, prompt tokens/grids/RGB8/identities, session layout, host snapshot header and immutable blob | Provider `Prompt` wrapper and device injection remain; standalone/format-only preparation is separate. GPU snapshot payload producer and restore order remain C++. | Original-image and snapshot restore/rebind/fault parity; remove the selected wrapper only after the encoder has a narrow borrowed C interface |
| 7.1/7.2 product contracts | Source-bound C17 modules and current feature/ABI ledger | Selected bench/server still link the pinned Gufo provider and expose delegated ownership in build-info | Remove obsolete selected provider links and sources only after gates 5a/6, then reconcile README/ABI/state/metrics/provenance and run the authoritative phase-end 2/4/6/8K and feature checks |

The next implementation boundary is the **complete selected sampling state**,
including constraints and residual draw policy. Existing C17 history
and distribution modules are reusable, but a new C17 owner must preserve the
current `SamplerState` copy, reset, accept, report, sample and rollback behavior.
Replacing only its three dispatch booleans or moving its fields into another
C++ wrapper would not close this boundary. After that, transfer the entire
isolated and batched decode cycle; its numerical executor calls can remain
borrowed HIP leaves while C17 owns decisions and error publication. The outer
`Model`/`Session` source and product dependency can retire only after those
operations and their resource-failure paths are qualified.

The selected r156 source-bound increment transfers the RNG word and deferred
residual token to `lie_sampling_draw_state` in C17. The provider retains its
`SamplerState` API and borrows the C state for draw operations; the format-only
path keeps its prior fields. Host tests cover a failed vocabulary check,
speculative copy isolation, consumption and reset. This is a storage and
transition transfer, not complete sampling ownership or model qualification.
The subsequent selected policy increment moves the scalar control fields,
their validation and greedy/random/penalty dispatch decisions into a C17
`lie_sampling_policy` base. The provider keeps its immutable grammar, DRY and
bias loans and the same public `SamplingConfig` facade. The full sampled
request state and Session decode cycle are still the next ownership boundary.

GPU work remains deferred until the phase-E implementation boundary is
complete, as directed by the owner. The local GPU ceiling is 100 C for any
later admitted check. The user handles merges; no merge or publication is
implied by this audit.
