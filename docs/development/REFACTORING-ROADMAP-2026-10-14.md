<!-- SPDX-License-Identifier: MIT -->

# C17 engine and HTTP refactoring roadmap

This is the single current work queue for the refactoring on
`feature/http-private-transport-header`. It covers both Qwen on Strix Halo and
GLM through the shared C17 core. The owner's latest instruction is to merge each
completed phase into `develop`, after its acceptance checks and delivery-end
benchmark. Partial phases stay on the feature branch. DGX Spark and other
owners' projects remain outside this work.

The original phase IDs and acceptance scope are retained. The
[source audit](REFACTORING-AUDIT-2026-10-14.md) is a historical inventory, not a
current branch description. The previous per-edit narrative is preserved in
[archived notes](REFACTORING-NOTES-2026-10-15.md); ongoing results belong in
[PROGRESS](../PROGRESS.md) and evidence. Do not append a second task list here.

## Architecture to preserve

```text
OpenAI HTTP ─┐
             ├─ request normalization ─ lie_core ─ model-family executor ─ HIP/CUDA
direct bench ┘                         │
Actuator ───── core snapshots/metrics ┘
```

The C17 core owns admission, reactive scheduling, cancellation, output credit,
KV/cache policy, MTP/vision lifecycle and observations. OpenAI HTTP owns wire
syntax, request/response compatibility and streaming. Actuator reads core
snapshots and controls explicitly admitted runtime settings. Bench chooses
inputs and records results. The model-family executor owns topology and tensor
binding; device modules own numerical execution. These are boundaries, not
independent engines or a general-purpose callback framework.

The owner requires a behavior-preserving refactor: do not change numerical
algorithms, reduction order, precision, kernel selection or sampling policy.
Split responsibilities and centralize shared mechanisms. Algorithm repairs and
performance experiments are separate work, even when discovered by these checks.

The implementation order is core first: settle job admission, owner
transitions, event publication and shared feature state before changing either
model executor. Qwen on Strix Halo and GLM must then consume the same core
contracts; provider-only cleanup does not complete a core phase. Work on this
feature branch is integrated into `develop` only at a completed phase boundary.

## Delivery status — October 15, 2026

There are two existing classifications. Do not add their counts or reset a
completed package when an architectural acceptance gate remains open.

| Original package | Recorded status | Boundary |
| --- | --- | --- |
| A — Actuator discovery | Complete | Discovery correction and API/management separation. |
| B — shared configuration | Complete | C17 profile loader and normalized startup settings in bench/server. |
| C — tool history and queue timing | Complete | Exact argument spans and the shared core queue metric. |
| D — HTTP/core boundary slice | Complete within its recorded scope | Shared request state, event-loan policy, borrowed HTTP views and resolved GLM matrix catalog; 20/20 normal and sanitizer checks. This did not close every architectural gate below. |
| E — model integration | Partial | GLM original-weight C1 and HTTP functional witness passed. Broader parity and model feature gates remain; the CUDA merge belongs to the user. |
| F — optional switching, compaction, NPU | Open, outside the current delivery | These future features do not authorize interrupting the core refactoring or changing another owner's source. |

Thus **A–D remain complete; E is partial; F is open**. The
[phase-D checkpoint](../../evidence/phase-d-completion-20261014/checkpoint-review.json)
and [GLM E receipt](validation/glm53-phase-e-integrated-2026-10-14.json)
retain their limits. D's saved-binary throughput check predates its source
changes and is not causal performance evidence for D.

The eleven architectural gates below are broader than those packages. Gate 4 is accepted within its owner/lifecycle boundary: eight gates remain
partial and two are open. This count describes remaining acceptance, not zero
implemented work or a new eleven-phase restart.

## Workstreams and acceptance gates

| ID | Current state and implemented scope | Exact remaining exit condition |
| --- | --- | --- |
| 0 — inventory and invariants | Partial. Source audit, HTTP ownership table and client feature matrix exist. | Reconcile the inventory with the current split sources: one owner and acquire/retire transition per mutable state; retain raw-ID/Chat distinctions and recorded build-cost baseline. |
| 0a — integrate completed slices | Partial. GLM and packages A–D are retained; failed variants are unselected. | Pin source identities/dependency order for the selected slices and report unresolved integration dependencies. Merge each accepted refactoring phase locally into develop; do not import another owner's unfinished work. |
| 0b — engine/kernel selection | Partial. GLM has a typed catalog and core snapshot. Qwen has typed output binding and C1 applicability checks. | Reconcile actual tensor types, policy, compiled support, selected variant and reached launcher for both clients. Qwen has no complete launcher witness yet. |
| 1 — HTTP protocol separation | Partial. OpenAI, Actuator, transport and wire projection have distinct owners and borrowed views. | Finish the remaining broad private request interfaces; preserve status/headers/JSON/SSE, query decoding, metric metadata and port/shutdown behavior. |
| 2 — one reactive request lifecycle | Partial. Admission, event loans, output credit, retained records and final release have common C17 owners. | Complete exactly-once terminal, cancellation and pending-write acceptance across Chat/Responses, single/multiple choices and replay, without a second event loop. |
| 3 — bench/server parity | Partial. Both link the same core and resolve the same profile; matched Chat counts/finish and synthetic feature paths exist. | Close the [feature matrix](BENCH-SERVER-FEATURE-MATRIX-2026-10-14.md), including physical/output ID and state parity for matched inputs, explicit unsupported modes, and model-specific feature evidence. |
| 4 — reactive core owner | Accepted within this boundary. One owner thread; separated admission, preparation, cache, scheduling, waiting, dispatch and retirement. | [Delivery record](REFACTORING-PHASE4-2026-10-15.md): lifecycle/sanitizer checks, preserved matched-source IDs/logit hashes, historical rate guard and separate owner CPU observation. Full client parity and numerical debt are not claimed. Local phase merge follows the coherent source commit. |
| 5 — shared state/features | Partial. Core policy/lifecycle is shared; model codecs and numerical work remain family-specific. | Qwen and GLM reuse KV/cache, concurrency, MTP and vision lifecycle without copied managers; preserve state identity and explicitly reject unsupported capabilities. Qualify supported model paths. |
| 5a — owned numerical dispatch | Partial. Owned GLM operators and Qwen binding work exist. | Migrate remaining projection, attention, indexer, recurrent and expert launchers into owned HIP/CUDA modules, preserving the existing algorithms, selection rules and arithmetic order, with actual-path qualification. New Gufo edit recipes do not satisfy this gate. |
| 6 — retire Gufo | Open. Product execution still depends on Gufo. | Replace remaining reader/model/session/forward/sampling/template/state/vision responsibilities on supported paths; remove each dependency only after its owned path is qualified. Keep numerical MIT provenance. |
| 7 — build/public contracts | Open. Obsolete dependencies/options cannot yet all be removed. | One source owner per target/feature, no stale product Gufo link, generic core headers free of family/upstream types; README, ABI, state, metrics and provenance match the delivered product. |

## Completed delivery boundary: gate 4

The next delivery is shared client/HTTP lifecycle acceptance (3/1/2). Do not
insert tokenizer or kernel optimization experiments into that delivery.
A completed functional subgate is reused; it is not rerun merely to record more
activity. Source changes after a witness require the affected checks, not a new
unrelated suite.

| Item | State | Evidence or next action |
| --- | --- | --- |
| 4.1 One C17 owner and explicit transitions | Implemented; focused checks passed | `core_owner_step`, `core_owner_schedule`, `core_owner_wait`, `core_preparation`, `core_owner_cache`, `core_prefill_execute`, `core_decode*`, `core_retire`; `worker.c` retains the only owner loop. Current source manifest is retained with the final acceptance evidence. |
| 4.2 Cancellation, prepared-input retirement and late I/O | Focused normal + ASan/UBSan evidence passed | [Preparation progress](../../evidence/refactor-owner-preparation-progress-20261015/verification.md), [dual-failure retirement](../../evidence/refactor-core-prefill-dual-failure-20261015/verification.md). Preserve initiating and close/release errors; retained I/O drains before model close. |
| 4.3 Original-Q2 live credit/cancellation and RAM/SSD restore | Functional observations passed; combined commands retained exit 1 | [Functional review](../../evidence/refactor-phase4-functional-20261015/verification.md): held-credit peer progress, cancel/recovery and five-stage full-8K RAM/SSD restore observed. Failure is the cross-chunk comparison in 4.4, plus a preserved corrected SSD runner setup failure. These are not fully passing numerical runs. |
| 4.4 Preserve numerical behavior during the core refactor | Matched-source preservation passed | Final current arms match both prior reader-OFF and reader-ON arms at all four frontiers: all 128 output IDs and both prefill/decode logit hashes. Historical output parity remains false and cross-chunk sensitivity predates this delivery. No numerical repair is selected. |
| 4.5 Final host cost and Q2 performance | Collected; limits retained | ABBA `corpus-walk-v2` at 2K/4K/6K/8K against the saved historical reference; no observed PP/TG decrease. Separate core-owner 8K CPU observation completed. Different historical/current client implementations prevent causal speedup claims. Gate 3 remains open. |

**Next concrete action:** commit this coherent owner boundary and merge it locally
into `develop`, retaining unfinished tokenizer/HTTP/provider work separately.
Then continue gate 3 and the shared HTTP lifecycle/interfaces (1/2) on the same
core. The [delivery record](REFACTORING-PHASE4-2026-10-15.md) retains raw rates,
source/binary identities and limitations. Final lifecycle checks pass 11/11
normally and with ASan/UBSan. The two initial failures were stale test
assumptions about byte-span JSON data and raw versus semantic termination;
all original failing exits remain preserved.

Acceptance correction: making an attention algorithm repair a prerequisite
for the owner split mixed two scopes. Matching current-source IDs and logit
hashes qualifies preservation at fixed geometry; it does not make the failed
historical or cross-chunk comparisons pass. Algorithm changes remain outside
this refactoring, including gate 5a's behavior-preserving ownership migration.

### Unresolved numerical issue: chunk-dependent Qwen attention

- **Observed before this refactoring:** the [historical same-input run](../../evidence/refactor-phase4-historic-chunk-20261015/remote-stage/independent-review.json)
  reproduces chunk sensitivity. The C17 row-reader ON/OFF functional comparison
  reproduces identical divergence; blaming the reader or source split is unsupported.
- **Localized mechanism:** batch-end selection chooses dense attention for the
  initial 2K chunk and sparse attention for a 4K chunk, including early rows
  whose effective causal key set is the same. The sparse path omits the scalar
  tail repair. The candidate aligns those component results.
- **What passed:** same-input FP64 component comparison; the candidate matches
  dense bits in the tested 221,184 values and removes the tested model's
  cross-chunk divergence. [Oracle assessment](../../evidence/refactor-q2-tail-oracle-20261015/assessment.json).
- **What failed/remains:** original-model candidate/control ID parity (first
  difference 35 at chunk2048, 19 at chunk4096); task quality is unproven.
  [Model assessment](../../evidence/refactor-q2-tail-model-20261015/assessment.json).
  The candidate switch was removed from the product recipe. Neither closer
  component arithmetic nor equal cross-chunk IDs is a quality promotion.
- **Ownership:** this is separate numerical debt, outside the refactoring.
  Gate 5a migrates the selected implementation without changing its algorithm.
  Item 4.4 checks preservation at the same geometry; cross-chunk sensitivity
  remains unresolved and its baseline is not changed.

### Other retained limits

The vision close-error source defect is fixed and synthetic tests pass.
Original-model vision remains unqualified under gates 3/5; text-only Terminal
Bench does not cover it. The hypothesis that suppressed close errors were an
intentional historical loop fix remains an investigation item, not an established
cause. Reactive ownership and output credit must remain intact throughout all
later migrations.

## Current execution order

1. Integrate the accepted core owner delivery (gate 4), retaining inventory and
   typed boundaries from 0/0b/5; keep partial work separate.
2. Complete matched client parity (3) and the remaining HTTP lifecycle/interface
   acceptance (1/2) on that core. Reuse existing evidence where applicable.
3. Complete shared feature and numerical ownership for Qwen Halo and GLM (5/5a,
   remaining 0b). Preserve functional behavior before removing a dependency.
4. Retire remaining Gufo responsibilities and obsolete build contracts (6/7).

New failures attach to an existing gate with a cause, evidence and next action.
They do not silently expand scope. A status update states: gate/item, completed
result, remaining blocker and next action. A completion cites source identity,
focused functional/sanitizer results and the required delivery-end benchmark;
it does not cite a count of moved files. No percentage or ETA is asserted from
package counts.

## How each change is accepted

1. State one invariant and one source owner before editing. Keep each patch to
   one boundary: routing, request lifecycle, core owner, state codec or numerical
   provider. Avoid a large directory move mixed with behavioral changes.
2. Check the existing tests that exercise that boundary. For parser, lifetime
   or metric changes, run focused CTest and ASan/UBSan. Compare OpenAI/Actuator
   status and payloads, SSE order, cancellation, process/FD retirement and
   confirmed output. Preserve failing command exits in local evidence.
3. Measure developer and runtime effects independently: touched lines/files,
   incremental build time, host control time/lock waits, HTTP latency, model
   prefill and decode. A source split improves navigability even when t/s does
   not move; a runtime optimization needs matched performance evidence.
   Run the matched performance benchmark after a whole roadmap phase meets its
   acceptance boundary, not after each intermediate source slice. Record
   baseline and candidate revisions, input, run order, raw results and noise;
   use the GPU coordination gate for original-model PP/TG. Intermediate slices
   receive focused functional and sanitizer checks where applicable.
4. Use the GPU/model coordination protocol in `docs/COORDINATION.md` for any
   original-weight or device measurement. CPU fixtures never establish model
   quality, numerical parity or GPU performance. A failed gate stops that
   slice and keeps the last qualified path selected.

## Engine-to-kernel contract

The source review found real selection drift in the CUDA branch and an
original-type binding failure in the GLM history. This work is therefore an
early architectural requirement, not just another test at the end.

1. **Describe the operation with actual types.** The model binder supplies
   tensor role, GGUF storage type, dimensions, strides and layout. The numerical
   plan separately declares activation, output and accumulation types. A model
   filename containing Q2 is never a dispatch type. Include phase, batch/chunk,
   mask, tail, split geometry, device architecture and workspace bounds.
2. **Resolve policy once in C17.** One resolver combines the model's supported
   operations, the built backend and the selected profile. Frontends supply
   request settings; they do not set independent kernel defaults. Resolve
   static bindings at load and dynamic shapes when a chunk/cohort plan changes.
   Keep generation, current bounds and completion checks at execution boundaries.
3. **Declare numerical variants in one place.** Use a bounded, typed table of
   stable operation/variant IDs, applicability rules, required scratch and
   launch functions. Generate or validate build metadata from that declaration.
   HIP/CUDA modules expose a narrow C ABI. Function pointers are suitable for
   coarse operation selection; resolve them before the inner numerical loop.
4. **Explain the selected path.** Retain requested policy, compiled support,
   selected variant and fallback/refusal reason as separate fields. Include a
   plan identity in bench results and Actuator snapshots. Aggregate launch
   observations per operator/phase; keep detailed tracing opt-in. Do not add a
   host synchronization, allocation or JSON log to every token/kernel launch.
5. **Bind state to numerical policy.** Preserve state/cache identity when
   precision, layout or state semantics require separation. A profile change
   must not silently reuse an incompatible checkpoint. Reuse existing state
   identity machinery instead of inventing a second cache manager.
6. **Qualify the reached path.** Cover valid and invalid type/shape combinations,
   partial chunks, sparse masks, empty splits and backend limitations. Then use
   a bounded original-model witness to check the actual launch from both core
   clients. Measure numeric error, task behavior and cost separately. A return
   code, symbol in an object, or build-info option is insufficient by itself.

For example, the current Q2 residual-WMMA recipe has an explicit 16K geometry
bound and retains scalar F32 fallback. Its enabled build option must not be
reported as proof that every context uses WMMA. The correct result for a
nonmatching context is the selected fallback with its reason, until a different
bound has its own source and qualification. Historical 32K fixture evidence
does not silently extend this recipe.

## Integration order after the review

The earlier A–F package sequence and its receipts remain in the
[archived integration record](REFACTORING-NOTES-2026-10-15.md#integration-order-after-the-review).
A–D closure is preserved. GLM E's bounded functional receipt remains valid for
that scope, not as proof of every feature or benchmark/server ID parity. No
work on another owner's branch is part of the current delivery. The latest
owner instruction adds a local `develop` merge after each accepted phase, with
the source commit, merge commit and verification receipt recorded here. It does
not authorize a push or release publication.
