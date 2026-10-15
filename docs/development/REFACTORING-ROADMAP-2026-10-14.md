<!-- SPDX-License-Identifier: MIT -->

# C17 engine and HTTP refactoring roadmap

This is the single current work queue for the refactoring. The source branch
is `feature/http-private-transport-header`; its accepted core slice is being
reconciled on `feature/core-owner-phase4-integration` in
`worktrees/refactor-core-integration`. It covers both Qwen on Strix Halo and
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

The eleven architectural gates below are broader than those packages. Nine gates remain partial and two are open. Gate 4 has passed integrated source, build and phase-end benchmark checks;
its local commit/develop integration is the only remaining delivery action. This count describes remaining
acceptance, not zero implemented work or a new eleven-phase restart. A phase
is delivered only after its local develop merge and integration checks.

## Workstreams and acceptance gates

| ID | Current state and implemented scope | Exact remaining exit condition |
| --- | --- | --- |
| 0 — inventory and invariants | Partial. Source audit, HTTP ownership table and client feature matrix exist. | Reconcile the inventory with the current split sources: one owner and acquire/retire transition per mutable state; retain raw-ID/Chat distinctions and recorded build-cost baseline. |
| 0a — integrate completed slices | Partial. GLM and packages A–D are retained; failed variants are unselected. | Pin source identities/dependency order for the selected slices and report unresolved integration dependencies. Merge each accepted refactoring phase locally into develop; do not import another owner's unfinished work. |
| 0b — engine/kernel selection | Partial. GLM has a typed catalog and core snapshot. Qwen has typed output binding and C1 applicability checks. | Reconcile actual tensor types, policy, compiled support, selected variant and reached launcher for both clients. Qwen has no complete launcher witness yet. |
| 1 — HTTP protocol separation | Partial. OpenAI, Actuator, transport and wire projection have distinct owners and borrowed views. | Finish the remaining broad private request interfaces; preserve status/headers/JSON/SSE, query decoding, metric metadata and port/shutdown behavior. |
| 2 — one reactive request lifecycle | Partial. Admission, event loans, output credit, retained records and final release have common C17 owners. | Complete exactly-once terminal, cancellation and pending-write acceptance across Chat/Responses, single/multiple choices and replay, without a second event loop. |
| 3 — bench/server parity | Partial. Both link the same core and resolve the same profile; matched Chat counts/finish and synthetic feature paths exist. | Close the [feature matrix](BENCH-SERVER-FEATURE-MATRIX-2026-10-14.md), including physical/output ID and state parity for matched inputs, explicit unsupported modes, and model-specific feature evidence. |
| 4 — reactive core owner | Integrated source/build checks and historical Q2 guard passed; local merge pending. One owner thread, explicit lifecycle modules. | Finish the accepted local merge in item 4.6, preserving current develop contracts. [Source record](REFACTORING-PHASE4-2026-10-15.md) retains lifecycle/sanitizer checks, matched-source IDs/logit hashes, historical rates and owner CPU observation. No completed merge is claimed. |
| 5 — shared state/features | Partial. Core policy/lifecycle is shared; model codecs and numerical work remain family-specific. | Qwen and GLM reuse KV/cache, concurrency, MTP and vision lifecycle without copied managers; preserve state identity and explicitly reject unsupported capabilities. Qualify supported model paths. |
| 5a — owned numerical dispatch | Partial. Owned GLM operators and Qwen binding work exist. | Migrate remaining projection, attention, indexer, recurrent and expert launchers into owned HIP/CUDA modules, preserving the existing algorithms, selection rules and arithmetic order, with actual-path qualification. New Gufo edit recipes do not satisfy this gate. |
| 6 — retire Gufo | Open. Product execution still depends on Gufo. | Replace remaining reader/model/session/forward/sampling/template/state/vision responsibilities on supported paths; remove each dependency only after its owned path is qualified. Keep numerical MIT provenance. |
| 7 — build/public contracts | Open. Obsolete dependencies/options cannot yet all be removed. | One source owner per target/feature, no stale product Gufo link, generic core headers free of family/upstream types; README, ABI, state, metrics and provenance match the delivered product. |

## Current delivery: gate 4 integration

First finish integration item 4.6. The next delivery is shared client/HTTP
lifecycle acceptance (3/1/2). Do not insert numerical experiments into either.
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
| 4.6 Local develop integration | In progress on the isolated integration branch; not delivered | Source commit `0ddfbcd8f18f04571cdf49f51036233d887d9074`, documentation checkpoint `0ec4b3ab`, base `d00352805684c8ba0b4bf16acce43b6a34768482`. The 43 original conflicted paths are resolved in the index; semantic review and acceptance remain open. The active merge must not be aborted or restarted. Develop has not received this phase. See 4.6a–e and the current reconciliation checkpoint below. |

**Next concrete action:** commit the accepted reconciliation and fast-forward
clean local develop, then record the exact commits. All affected integrated
checks and the required phase-end benchmark have completed. Do not repeat them
for documentation-only updates. Continue shared client/HTTP acceptance (3/1/2)
on the integrated core. Keep the 68 protected future paths separate. The
[delivery record](REFACTORING-PHASE4-2026-10-15.md) retains raw rates, source and
binary identities, command failures and qualification limits.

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

## Detailed remaining work ledger

This expands the existing gate IDs; it is not a new roadmap or an additional
phase count. Status is one of **open**, **local code / qualification pending**,
**source verified / integration pending**, or **merged and accepted**. A local
source file, a passing fixture and a merged phase are different states. For
each delivery, record the source commit, affected checks, benchmark receipt,
merge commit and remaining limits. Do not replace open entries with vague
percentages or remove them when another task starts.

### 4.6 — accepted reconciliation, local merge pending

**Status:** integrated source/build checks and phase-end Q2 guard passed.
The active reconciliation is on `feature/core-owner-phase4-integration`, base
`d00352805684c8ba0b4bf16acce43b6a34768482`, incoming
`0ec4b3ab2876c54b36031d08dc41d23794fed646`. All 43 original conflicts are
resolved and reviewed. The [original abort](validation/refactor-phase4-integration-2026-10-15.json)
remains historical. The [current checkpoint](validation/refactor-phase4-reconciliation-2026-10-15.json)
binds current source hashes, command exits, retained failures and final evidence.
Only the existing merge commit and local develop integration remain here.

| Item | Accepted result | Remaining boundary |
| --- | --- | --- |
| **4.6a Prepared-phase accounting** | Split owners retain the work-clock cohort union and `LIE_TIMING_PREPARED_PHASES`; cancellation, ticket release, shutdown capture and SSD checks pass. | Merge receipt only; no change to accounting units or numerical work. |
| **4.6b Existing core metadata** | Reasoning, budgets, complete forced-close suffix, whitespace state, tool planning, signed zero and initial plus retirement errors survive reconciliation. Core lifecycle/event/steering checks pass. | Merge receipt only; N2 remains a historical causal investigation. |
| **4.6c Model-neutral formats and binding** | Distinct MLX448/Qwen64 contracts and extended codecs remain; reader ON/OFF syntax passes; selected provider builds with F32 prefill OFF. All 147 numerical kernel files match the retained profile. | Merge receipt only. No reader-OFF runtime, full model feature or other model's numerical qualification is inferred. |
| **4.6d Flow and client contracts** | Shared core APIs bind GLM's actual literal tokenizer, vocabulary-type control metadata and existing Low reasoning markers. Forced-close stays explicitly unsupported. Five GLM sanitizer checks pass; existing flow, shutdown, HTTP and bench contracts pass. | Merge receipt only; full client/model feature parity remains 3.1–3.3. |
| **4.6e Build/provenance and delivery** | Root/standalone GLM share `cmake/model-storage.cmake`. Qwen and selected GLM bench/server link. Phase-end unchanged historical Q2 2/4/6/8K ABBA completes with preservation and external retirement checks. | Commit this accepted feature merge and fast-forward clean local develop; record exact identities, no push. |

**Final affected verification:** 40 distinct focused ASan/UBSan CPU checks pass
(row/ngram 3, core 18, clients 15 with one shared test, GLM 5). Standalone GLM
adds a separate 3/3 storage/tokenizer/executor configuration check. Normal
configuration passes 46 distinct checks across final affected runs: its first
run passed 45/46 and retained exit8; the configure-only source-path fixture was
corrected and reran 1/1 exit0. LeakSanitizer is disabled under ptrace; ASan/UBSan
remains enabled. No failure receipt was overwritten or relabeled.

**Original-Q2 delivery guard:** plan
`75ab085affa294a8e25a882e9896dcab258720cfa3d65e6eb50f46aeeaae634c`,
candidate `5101583668fc8926ccc84b9aa7d969eb25bb45218db5a8239bf09f9543a66285`.
Same historical reference and physical corpus-walk-v2 2K/4K/6K/8K protocol,
C1 AR, chunk2048, TG128, ABBA. All four requests, independent review, 27-file
collection and external closure pass. Mean candidate PP: 1587.583 / 1508.476 /
1496.270 / 1485.510 tok/s. Mean TG: 27.962 / 27.965 / 28.010 / 27.967 tok/s.
Both integrated arms match both accepted pre-integration arms' 128 output IDs
and prefill/decode logit hashes at every frontier. Historical output parity
remains false; no causal speedup, full client parity or task-quality claim.
See `evidence/refactor-phase4-integrated-delivery-20261015-r1/` and the
[phase record](REFACTORING-PHASE4-2026-10-15.md).

**Protected unfinished work:** all 68 pending-source entries were rehashed and
remain unchanged, including intended deletions. Their owners and next actions
remain in the inventory and ledger below. The decoded-NUL acceptance change is
excluded (2.2); the optional Python state's three stale-report failures remain
7.1. GLM product compilation is not new GLM model qualification. Source presence,
focused checks, original-model qualification and merge status remain distinct.

### 0 / 0a / 0b — inventory and binding

- **0.1 — open:** refresh the historical source audit against the actual branch.
  Record each mutable state and its acquire/release owner in the current core,
  HTTP and provider files. Include prepared row tickets, output loans and
  RAM/SSD state. Exit: no owner or retained resource left implicit.
- **0a.1 — integration pending:** retain the selected GLM source identity and
  packages A–D without reapplying changes already on develop. List uncommitted
  work by file, dependency and gate; do not merge it just because it builds.
  Exit: every included slice has a source commit and acceptance receipt.
- **0b.1 — local code / qualification pending:** `qwen_matrix.c` and its header
  describe output tensor binding but do not yet provide a complete reached
  launcher witness. Reconcile requested policy, actual GGUF types, compiled
  support, resolved variant and launch observations for Qwen and GLM. Exit:
  both clients report the same binding/selection for matching inputs and
  explicit unsupported shapes. No algorithm or selection-policy redesign.

### 1 / 2 / 3 — shared clients and HTTP

- **1.1 — local code / qualification pending:** finish the private HTTP
  interfaces around `request_lifecycle.c`, `stored_lifecycle.h`, transport and
  `telemetry*.c`. Separate OpenAI wire projection, Actuator and socket ownership.
  Exit: narrow dependencies and unchanged status, headers, JSON, SSE and query
  decoding; no second parser or lifecycle manager.
- **2.1 — local code / qualification pending:** complete the pending-write,
  replay, cancellation and terminal matrix for Chat/Responses, single and
  multiple choices. Reuse core event loans and output credit. Exit: one release
  per loan, one semantic terminal after retirement, no hidden close errors.
- **2.2 — local code / scope review pending:** the protected source worktree's
  `output_json.c` and `test_core_events.c` contain an uncommitted decoded-NUL
  behavior change. It was intentionally excluded from the owner commit. The
  integration review found that `output_json.h` describes embedded NUL bytes,
  while `string()` still calls `lie_utf8_valid(..., false)` and rejects them.
  A temporary assertion expecting acceptance failed and was withdrawn; the
  original parser and schema rejection assertions are retained. Preserve the
  actual existing behavior for gate 4. Reconcile this documented contract and
  the separate `schema_text_policy.h` admission guard under 2.2; do not silently
  widen protocol acceptance during extraction.
- **3.1 — open:** finish the [client feature matrix](BENCH-SERVER-FEATURE-MATRIX-2026-10-14.md).
  `--suite core` uses the common core; the current corpus walk still calls the
  executor directly. Keep the historical performance protocol authoritative
  while making product features available through one core. Exit: explicit
  path identity, matching physical/output IDs and state for matched requests.
- **3.2 — local code / qualification pending:** shared profile/CLI changes and
  `tools/core-bench.c` must preserve zero-valued cache thresholds, request TG
  versus generation-policy limits, tools, reasoning and image inputs. Exit:
  bench/server normalize identical requests identically, with explicit refusals
  for unsupported capabilities.
- **3.3 — open:** close model evidence separately for text, multiple choices
  versus independent users, cache/SSD restore, MTP and vision. Existing CPU
  fixtures and a bounded Qwen Chat counts/text witness do not establish all
  these paths. Record each feature's supported model and exact covered scope;
  do not rerun unrelated completed fixtures to inflate coverage.

### 5 / 5a — shared features and owned execution

- **5.1 — local code / qualification pending:** separate generic KV/state
  contracts from `kvc_qwen_state.h` and its codec. Reuse one core cache/storage
  lifecycle for Qwen and GLM; retain format identity, cache keys, invalidation,
  cancellation and restoration behavior. Exit: supported cold/hot and RAM/SSD
  sequences preserve IDs/state; unsupported providers refuse explicitly.
- **5.2 — open:** reconcile concurrency and MTP state/credit/rollback ownership
  in the common core. Keep each model's existing predictor and verification
  algorithm. Exit: independent C2 jobs, choices, MTP cancellation and bursts
  cannot duplicate output or retire another request's state.
- **5.3 — open:** finish vision ownership and image identity through the same
  admission/retirement path. The close-error source correction and synthetic
  checks exist; original-model vision has never been qualified by text-only
  Terminal Bench. Exit: supported image positions, state and retirement are
  checked; unsupported models fail explicitly before work.
- **5a.1 — local code / qualification pending:** GLM `session.c` has pending
  extraction into `session_prefill.c`, `session_decode.c`, `session_matrix.c`,
  `session_mtp.c` and `session_ops.h`. Preserve dispatch, math, accumulation and
  error order. Exit: one definition per operation, unchanged selected paths,
  successful focused checks and original-model phase-end guard.
- **5a.2 — open:** transfer remaining Qwen projection, attention, indexer,
  recurrent and expert calls to owned HIP/CUDA interfaces, preserving the
  selected algorithms and reduction order. Model C code owns topology and
  bindings; device modules own numerical execution. Exit: actual-path parity
  and ownership, not a renamed Gufo wrapper or a new edit recipe.

### 6 / 7 — Gufo retirement and build contracts

- **6.1 — local code / qualification pending:** C17 tokenizer, byte-BPE,
  Qwen split/token-text and adapter selection remain uncommitted and opt-in.
  Preserve tokenizer IDs, special markers, tool history, Unicode and image
  boundaries. Exit: full supported request paths use the owned tokenizer and
  sampler with matching history/RNG/output decisions; remove delegation only
  for qualified paths. Existing bounded oracles are retained, not generalized.
- **6.2 — open:** replace remaining Gufo reader/model/session ownership and
  forward orchestration with C17 owners. Exit: selected paths no longer retain
  upstream Model/Session objects, and error/unload/resource behavior is equal.
  Moving C++ into additional files is not retirement.
- **6.3 — open:** finish state codec, vision and template/sampling delegation
  removal wherever still reached. Exit: no upstream type leaks across the C
  contract and no hidden fallback to the old engine for a claimed owned path.
- **7.1 — open:** remove obsolete provider sources, product links, flags and
  duplicate recipes only after 5a/6 acceptance. Keep MIT provenance for copied
  numerical code. Exit: each feature has one build/source owner and no stale
  Gufo product dependency; HIP/CUDA C++ remains only where required.
  The optional Python state-report oracle is also stale: the unchanged
  `tools/state-bench.c` emits `first_frontier` diagnostics, but
  `tools/bench-report.py:read_state_result` requires the older exact event
  sequence. The integration's optional Python run passed 22/25 cases and
  failed three state cases; the native benchmark contract passed. Reconcile
  or retire this duplicate oracle against the native report without changing
  the authoritative measurement protocol or silently discarding diagnostics.
- **7.2 — open:** reconcile README, ABI/state/metrics/provenance and feature
  matrix with actual defaults and supported paths. Record final phase commits
  and local merges. No push or publication is implied.

### Deferred findings — not refactoring algorithm changes

- **N1:** chunk-dependent Qwen attention arithmetic and the unselected scalar
  tail repair above. Retain failures; do not make a new algorithm a merge gate.
- **N2:** investigate the historical hypothesis that suppressed close errors
  hid a loop defect. Preserve both error causes now; do not claim causality.
- **N3:** new kernel tuning, precision/reduction changes and speculative
  performance experiments stay outside this roadmap. Existing qualified
  algorithms must be preserved while their source ownership changes.

The [pending-source inventory](validation/refactor-pending-source-2026-10-15.json)
records every still-uncommitted path, its content hash and assigned gate at the
checkpoint. It is a snapshot to prevent lost work, not acceptance of those
changes. Refresh it at delivery boundaries; use this ledger for live status.

## Current execution order

1. Integrate the source-verified core owner delivery (gate 4), retaining inventory and
   typed boundaries from 0/0b/5; keep partial work separate.
2. Complete matched client parity (3) and the remaining HTTP lifecycle/interface
   acceptance (1/2) on that core. Reuse existing evidence where applicable.
3. Complete shared feature and numerical ownership for Qwen Halo and GLM (5/5a,
   remaining 0b). Preserve functional behavior before removing a dependency.
4. Retire remaining Gufo responsibilities and obsolete build contracts (6/7).

New failures attach to an existing gate with a cause, evidence and next action.
They do not silently expand scope. Update this ledger after each completed
item or newly discovered blocker, and before each handoff or delivery. Every
entry retains its stable ID, affected files, dependency, invariant, completed
result, remaining blocker and next action. A failing check is attached to that
entry with its actual exit and receipt; a superseded check is not erased. A completion cites source identity,
focused functional/sanitizer results and the required delivery-end benchmark;
it does not cite a count of moved files. No percentage or ETA is asserted from
package counts.

### File and dependency index for the remaining ledger

This is an index of the IDs above, not another task list. All entries are owned
by this refactoring branch; external CUDA work remains outside the delivery.
Qualification is tracked separately from implementation and local integration.

| Existing ID | Main source boundary | Dependency before closure |
| --- | --- | --- |
| 0.1 / 0a.1 | `worker_internal.h`, `core_owner_*`, `core_retire.c`; the protected pending-source inventory | Refresh after each accepted slice; preserve both merge parents and unfinished work. |
| 0b.1 | `qwen_matrix.c`, model bindings, `glm53/matrix_plan.*`, `core_kernel_plan.c`, dispatch snapshots | 4.6 and the reached operator ownership in 5a; source presence alone is insufficient. |
| 1.1 | `src/http/request_lifecycle.*`, `request_transport.*`, `stored_lifecycle.*`, `telemetry*.c`, OpenAI/Actuator private headers | 4.6; retain the same core event and transport owners. |
| 2.1 / 2.2 | `core_events.c`, `src/http/event_delivery.c`, `openai_single.c`, `openai_choices.c`, replay; `output_json.*`, `schema_text_policy.h` | 4.6 and narrow interfaces from 1.1; keep semantic corrections explicitly distinct. |
| 3.1 / 3.2 / 3.3 | `tools/core-bench.c`, `src/http/request_admission.c`, shared profile/options; feature matrix | 4.6 and 1/2; finish normalization before original-model parity. Raw-ID and Chat inputs must be matched explicitly. |
| 5.1 | `core_cache.c`, `core_owner_cache.c`, `cache_*`, state/store contracts, `models/kvc_qwen*` | 4.6; preserve family codecs and cache identities while sharing lifecycle. |
| 5.2 | `core_decode*`, admission/choices, `lie/mtp.h`, provider sequence state | Shared lifecycle from 2/4; retain predictor and verifier algorithms and qualify each supported provider. |
| 5.3 | `core_input.c`, `core_prompt.c`, `core_retire.c`, `lie/vision.h`, family image binding | Shared lifecycle from 2/4 and image mapping from 3.2; text-only evidence cannot close vision. |
| 5a.1 | `models/glm53/session*`, pending `session_ops.h` | 4.6 plus the selected GLM catalog; integrate only the preserved source split. |
| 5a.2 | Qwen projection/attention/indexer/recurrent/expert provider calls and owned HIP modules | 0b.1; retain precise dispatch and arithmetic before deleting upstream calls. |
| 6.1 | Pending C17 tokenizer/byte-BPE/token-text files, `gufo_prompt.hpp`, sampler/template bridges | 3's request identity and supported-path oracles; no delegation removal based only on compilation. |
| 6.2 / 6.3 | `gufo.cpp`, `gufo-state/access.hpp`, row/state/template/vision bridges | 5/5a and 6.1; prove owned model/session lifetime before unlinking the provider. |
| 7.1 / 7.2 | `CMakeLists.txt`, `cmake/provider/*`, client reports, README, ABI/state/metrics and MIT provenance | 5a/6 for dependency removal; update documentation and merge receipt at every phase boundary. |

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
