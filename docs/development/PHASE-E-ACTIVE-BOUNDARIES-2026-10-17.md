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
| 6.1 sampling | Dense distribution, scalar request policy, one selected C17 request owner for history/DRY/grammar/draw, reporting-logit adjustment, full-row `Sample` and compact-distribution decision order | `SamplingConfig` still holds immutable provider constraint, DRY and bias loans. Provider `SamplerState` still lends mask lookup/report buffer and the ranked numerical leaf, exposes residual APIs and is called directly by `Session::PrepareDecode`/`FinishDecode`. | Full supported sampling, grammar, tool, RNG/history and MTP residual parity before retiring the facade; keep unsupported modes explicit |
| 6.2 model construction and lifetime | Model-root loans, close/retry policy, reader/catalog and several resource slots | `Model::LieLoad`, `Model::LieCreateSession` and `LieClose` still execute; device model, executor and their dependent graphs remain C++ objects. The slot owns their lifetime but does not retire their methods. | Partial-load, failed-close retry, device fault and original-model load/unload parity, then removal of selected `Model` object |
| 6.2 session and decode | Host token/logit storage; Reset/Sync/Evaluate sequencing; decode valid/invalid transition; batch admission/result policy; MTP length, batch width and head/body round order; selected `PrepareDecode` and `FinishDecode` decision/rollback/commit order; MTP replay, pending-chain and proposal-record storage, and batch-Evaluate host publication | `Session::PrepareDecode` and `FinishDecode` still provide borrowed numerical/sampler/device leaves. `DraftCatchUp`, `DecodeBatchImpl`, `EvaluateBatchImpl` and the `PendingDecode` C++ sampler/candidate-logit sidecar still select the live forward cycle. `Executor::Forward`, rollback, MTP head/body and snapshot device work remain numerical leaves. | Move the remaining isolated/batched decode control to a C17 owner with borrowed numerical/sampler callbacks; verify cancellation, partial mutation, EOS, all output IDs, sampled residual RNG and MTP graphs before retiring `Session` |
| 6.3 Vision and state | Selected rendered Vision preparation, prompt tokens/grids/RGB8/identities, session layout, host snapshot header and immutable blob | Provider `Prompt` wrapper and device injection remain; standalone/format-only preparation is separate. GPU snapshot payload producer and restore order remain C++. | Original-image and snapshot restore/rebind/fault parity; remove the selected wrapper only after the encoder has a narrow borrowed C interface |
| 7.1/7.2 product contracts | Source-bound C17 modules and current feature/ABI ledger | Selected bench/server still link the pinned Gufo provider and expose delegated ownership in build-info | Remove obsolete selected provider links and sources only after gates 5a/6, then reconcile README/ABI/state/metrics/provenance and run the authoritative phase-end 2/4/6/8K and feature checks |

The selected r180 6.2 increment moves the MTP catch-up replay token choice and
temporary replay storage to C17 for both single and batched decode. The
provider lends its current device MTP position and continues to execute the
numerical forward. `PendingDecode` and its chain, the active forward cycle,
model/session lifetime, and original-model parity remain open. Both linked
clients and the focused host checks pass; the exact receipt is in the roadmap.
The selected r181 slice moves pending-chain allocation and anchor/draft
mutation to C17 without moving proposal sampling or the device forward.
Normal/sanitized host checks, pinned provider compilation and both linked
clients pass. The C++ `PendingDecode` sidecar still holds proposals, sampler
and borrowed device facts; it is not retired by this storage transfer.
The selected r182 batch-Evaluate slice moves hidden-base and physical-token
publication after `SelectBatchLogits` to C17. The selected batch keeps its
original partial-mutation order on allocation failure; the shared batch
finalizer still owns host validity and retry. The provider retains the forward,
logit selection and live cancellation checks. Host/sanitizer and linked client
checks pass, but original-model parity and the outer Session remain open.
The selected r183 snapshot slice moves the final host token/logit-buffer move,
hidden base, draft policy, statistics and validity publication to C17 after the
unchanged provider device restore and position check. The provider still owns
pre-restore invalidation, mismatch reset and the GPU snapshot payload. Host,
sanitizer, source-bound provider and linked-client checks pass; original-model
restore and Vision fault parity remain open.
The selected r185 batch-completion slice gives C17 the per-row order after
`ForwardBatch` for both decode and Evaluate: prior error, live cancellation,
empty decode chain, logit selection and finish. The provider lends numerical
selection, sampled finish and the existing per-row error strings. Source-bound
and linked-client checks pass; original-model batch parity and the numerical
forward remain open.
The selected r186 pending-decode slice groups base, width, mode flags, draft
token and proposal RNG in one C17 value alongside the already C17-owned chain.
The RNG word is captured at its original point before borrowed sampler setup;
C17 now decides whether another speculative head/body round is needed. The
provider still owns the proposal vector, draft sampler, candidate logits and
numerical forward. Host/sanitizer and linked-client checks pass; original-model
speculative parity and outer Session retirement remain open.
The selected r187 proposal-storage slice also moves the request-local MTP
proposal allocation, growth and retirement to C17. A typed C++ view lends the
original trivially copyable numerical record without changing its sampling or
verification code. Growth uses the same 1/2/4/8 capacity progression and
preserves a borrowed source during reallocation. Host and sanitizer tests,
the pinned provider build and linked bench/server checks pass. The draft
sampler, candidate logits, active forward and original-model parity remain
outside this storage block.

The selected full-row `Sample` decision cycle is now grouped in C17: it
orders row/range checks, deferred-token checks, mask request and vocabulary
agreement before using the existing draw. The provider lends immutable mask
data and still exposes compact/ranked distribution and residual operations;
Session chooses when to commit or roll back. Preserve mask lookup, draw order,
errors and outputs while transferring those remaining decisions. Then transfer the entire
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

The next selected increment groups the mutable policy copy, history, DRY,
grammar snapshot and draw state under `lie_request_sampler` in C17. The
provider's `SamplerState` holds one C17 owner and borrows its views through a
private C++ facade; its immutable grammar/vocabulary and bias loans remain
provider objects. Normal ON/OFF and selected ASan/UBSan host checks pass,
including invalid grammar tokens, speculative copies and deferred draws.
This removes the split mutable-state owner, but the provider still implements
distribution/reporting and `Session` still drives sample/rollback. Gate 6.1
and original-model parity therefore remain open.

The following selected slice moves the reporting-logit adjustment into the
same C17 owner. The provider retains immutable mask lookup and output-buffer
allocation. DRY preparation remains before mask lookup; eligible values keep
the prior penalty, bias and temperature order. The OFF path keeps its C++
method. This is host-only ownership work and does not close the sample decision
cycle or original-model parity.

The following selected slice moves full-row `Sample` routing into the C17
request owner. The provider still validates its configuration and lends the
immutable constraint mask/bias and temporary probability workspace. Pending
tokens are validated before numerical work, greedy uses the existing C17
reduction, and random sampling uses the existing C17 distribution and draw.
Compact/residual sampling and the Session commit/rollback cycle remain outside
this slice; there is no original-model or GPU claim.

The subsequent bounded block moves the reached full-row decision order into
the same C17 request owner. It checks empty and oversized rows and a deferred
token before asking the provider to lend an immutable constraint mask. A
provider exception is preserved before any draw-state mutation; C17 then
checks mask size and executes the existing numerical path. Focused host and
ASan/UBSan checks, the source-bound HIP build and linked bench/server pass.
Compact/ranked distributions, residual sampling and the Session commit/rollback
cycle remain outside this block. No original-model or PP/TG claim is made.

The next bounded block transfers the selected compact-token distribution order
to the same C17 request owner. With a constraint it first requests the original
masked row, then checks the compact ID count and invokes the unchanged ranked
numerical leaf; without a constraint it checks ID count before ranking. The
provider still owns the mask loan and its existing request-state copy, so this
is not numerical or Session retirement. Host and sanitizer callback/error/RNG
checks pass; source-bound and linked-client checks are in the validation
receipt. Original-model parity remains open.

The following dense-distribution block moves the order used by reached
speculative verification to the C17 request owner. In the constrained greedy
case C17 validates before borrowing the original singleton leaf; in the
constrained random case it borrows the masked row before the unchanged
unconstrained distribution; in the plain case it validates before ranking.
The provider still holds mask and numerical implementations, and the C17
controller draws no RNG. E06 residual/facade retirement and model parity are
separate checklist items.

The next reached deterministic MTP draft block gives C17 the sample, stop,
comparison, mismatch-only original RNG/deferred-token reset and accept order. The sampler and EOS
observer remain borrowed provider leaves, including their exception behavior.
The selected sampled-proposal residual was already in the C17 verifier; the
generic provider `SampleResidual` facade remains for other or unqualified
paths. The new source-bound and linked-host checks close E06b1 only; proposal
entry guards, facade retirement and original-model parity remain open.

The reached MTP proposal-verification draw next uses the same request owner's
RNG. The existing C17 verifier still decides acceptance and residual correction;
the provider retains proposal validation order and target-distribution creation.
This moves the live RNG loan, not the MTP stop/rollback or Session cycle.

The next selected slice moves post-forward decode publication to C17. The
accepted host chain, hidden base, statistics and adaptive draft length are
committed there after the existing provider rollback. Sampler acceptance,
result-vector publication, rewind and correction deferral remain borrowed
leaves. `PrepareDecode`, verification and device execution still block 6.2.

The session has two boundaries. The shared C17 `lie_sequence`/`lie_core`
contract owns job attachment, resident KV reuse, cancellation, output credit
and retirement for bench and server; `core_resident.c` retains only complete
physical histories. The Qwen controller owns the model-specific MTP preparation
and pending chain behind that contract. Moving its reached `PrepareDecode`
decisions to C17 does not introduce another session registry or duplicate the
shared core lifecycle. GLM and later models must consume the same outer
contract while keeping their own numerical and speculative details private.
This selected preparation transfer is host/source-bound only; original-model
parity and the rest of gate 6.2 remain open.

The selected speculative `FinishDecode` path now asks a C17 controller to
choose the accept, stop and correction branches in the same order as the
pinned implementation. The provider still computes argmax or sampled
verification, performs the deterministic sampler check, observes terminal
tokens and rolls back device state before the existing C17 host commit. This
shares the outer session lifetime with bench and server without making
model-specific MTP state part of the common `lie_sequence` contract. The
source-bound provider and both linked clients build, and focused normal and
ASan/UBSan host checks pass. Original-model parity and provider retirement
remain open under 6.2.

The following finish-cycle increment also gives C17 the order between the
verification decision, stop publication, device rollback, optional host logit
copy and host commit. A failed rollback does not commit the physical history;
the former allocation exception projection remains after a C17 commit attempt.
The provider still executes the numerical and sampler leaves. Both products
link the reached controller; normal and ASan/UBSan host tests cover ordinary,
speculative, correction and failed rollback paths. This is still not a
qualified original-model decode or retirement of `Session`.

The selected MTP entry slice now lets C17 check candidate count before a
compact distribution and proposal envelope before borrowed spans or the target
distribution. Qwen supplies its capacity; the core preserves the original
error order without embedding that model-specific limit. The existing C17
exact-mass and sampled-residual verification remain unchanged. Focused normal,
sanitized, source-bound HIP and linked-product checks pass. The provider's
generic `SampleResidual` API and selected decision facade remain for E06c;
no original-model parity or performance result was obtained in this slice.

GPU work remains deferred until the phase-E implementation boundary is
complete, as directed by the owner. The local GPU ceiling is 100 C for any
later admitted check. The user handles merges; no merge or publication is
implied by this audit.
