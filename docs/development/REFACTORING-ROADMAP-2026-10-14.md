<!-- SPDX-License-Identifier: MIT -->

# C17 engine and HTTP refactoring roadmap

This is the single current work queue for the refactoring. Active work continues
on `feature/core-owner-phase4-integration` in `worktrees/refactor-core-integration`.
The accepted owner slice is integrated locally into `develop` as `5a26a8de`.
The original `feature/http-private-transport-header` worktree retains 68
protected unfinished paths, each mapped to the ledger below. Scope is both
Qwen on Strix Halo and GLM through the shared C17 core. Merge each completed
phase locally into develop after its acceptance checks and delivery-end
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

The eleven architectural gates below are broader than those packages. **Gate 4
is merged and accepted; gates1/2/3/5 and the GLM session split now have accepted
delivery evidence and await the local merge below.** Nine detailed later work
items remain after that merge, plus three
explicitly deferred findings. Those are items, not nineteen new phases. A phase
is delivered only after its local develop integration and acceptance checks.

## Workstreams and acceptance gates

| ID | Current state and implemented scope | Exact remaining exit condition |
| --- | --- | --- |
| 0 — inventory and invariants | Partial. Source audit, HTTP ownership table and client feature matrix exist. | Reconcile the inventory with the current split sources: one owner and acquire/retire transition per mutable state; retain raw-ID/Chat distinctions and recorded build-cost baseline. |
| 0a — integrate completed slices | Partial. GLM and packages A–D are retained; failed variants are unselected. | Pin source identities/dependency order for the selected slices and report unresolved integration dependencies. Merge each accepted refactoring phase locally into develop; do not import another owner's unfinished work. |
| 0b — engine/kernel selection | Partial. GLM has a typed catalog and core snapshot. Qwen has typed output binding and C1 applicability checks. | Reconcile actual tensor types, policy, compiled support, selected variant and reached launcher for both clients. Qwen has no complete launcher witness yet. |
| 1 — HTTP protocol separation | Partial. OpenAI, Actuator, transport and wire projection have distinct owners and borrowed views. | Finish the remaining broad private request interfaces; preserve status/headers/JSON/SSE, query decoding, metric metadata and port/shutdown behavior. |
| 2 — one reactive request lifecycle | Partial. Admission, event loans, output credit, retained records and final release have common C17 owners. | Complete exactly-once terminal, cancellation and pending-write acceptance across Chat/Responses, single/multiple choices and replay, without a second event loop. |
| 3 — bench/server parity | Partial. Both link the same core and resolve the same profile; bounded original Qwen C1/n=2 and GLM C1 physical/output IDs and retirement match. | Close the [feature matrix](BENCH-SERVER-FEATURE-MATRIX-2026-10-14.md), including broader request/state parity, explicit unsupported modes, and model-specific feature evidence. |
| 4 — reactive core owner | Merged and accepted in `5a26a8de`; one owner thread and explicit lifecycle modules. | None within the recorded owner slice. Full client/features and Gufo retirement remain their own gates. The [delivery record](REFACTORING-PHASE4-2026-10-15.md) retains checks, preserved IDs/logits, historical rates and limits. |
| 5 — shared state/features | Partial. Core policy/lifecycle is shared; model codecs and numerical work remain family-specific. | Qwen and GLM reuse KV/cache, concurrency, MTP and vision lifecycle without copied managers; preserve state identity and explicitly reject unsupported capabilities. Qualify supported model paths. |
| 5a — owned numerical dispatch | Partial. Owned GLM operators and Qwen binding work exist. | Migrate remaining projection, attention, indexer, recurrent and expert launchers into owned HIP/CUDA modules, preserving the existing algorithms, selection rules and arithmetic order, with actual-path qualification. New Gufo edit recipes do not satisfy this gate. |
| 6 — retire Gufo | Open. Product execution still depends on Gufo. | Replace remaining reader/model/session/forward/sampling/template/state/vision responsibilities on supported paths; remove each dependency only after its owned path is qualified. Keep numerical MIT provenance. |
| 7 — build/public contracts | Open. Obsolete dependencies/options cannot yet all be removed. | One source owner per target/feature, no stale product Gufo link, generic core headers free of family/upstream types; README, ABI, state, metrics and provenance match the delivered product. |

## Current delivery: shared clients and HTTP (3/1/2)

**Acceptance complete; local merge pending.** The [delivery checkpoint](validation/refactor-client-delivery-2026-10-15.json)
binds all functional/source/sanitizer receipts, the final unchanged historical
Q2 guard and preserved IDs/logits. PP means are1590.408/1511.840/1496.309/
1483.793t/s; TG27.645/27.447/27.883/27.873t/s. Compared with saved phase4, PP
is within−0.116%..+0.223%; TG means are0.336%..1.853% lower with a slower first
candidate. Keep this variation and the anomalously slow first historical arm
visible; neither a causal speedup nor proven zero TG regression is claimed.
No algorithm, sampling policy or kernel selection changed. The recorded
functional scope closes this client delivery; broad quality and future engine
ownership are not inferred from it.


Gate 4 and item 4.6 are delivered locally in `5a26a8de`. The next delivery is
shared client/HTTP lifecycle acceptance (3/1/2). First reconcile 1.1 private
request interfaces and the protected changes mapped to it; then finish 2.1
lifecycle cases and 3.1–3.3 matched-client acceptance. Do not insert numerical
experiments into this sequence.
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
| 4.6 Local develop integration | Merged and accepted | `5a26a8de9dc2a6d64ab3fe35c7ad8bd791bf8f6a` preserves both parents (`d0035280`, `0ec4b3ab`). The existing merge was completed and clean local develop fast-forwarded; no push. Integrated checks, phase-end benchmark and exact limits are recorded below. |

**Current checkpoint:** local work based on `6c887bcdf53519711a0fbb63a1d9ea5806b57a5c`.
The connection parser/write/close bodies now reside in
`src/http/connection_transport.c`, unchanged from the integrated source.
`stored_transport.h` isolates libuv from the stored route contract;
`telemetry_detail.c` owns the extracted detailed projections. Replay observers
copy their wire options instead of modifying the stored owner's JSON. These
changes are local, not another completed phase or a develop merge.

The focused normal and ASan/UBSan runs each pass the same 11/11 HTTP checks, including real pending
libuv writes, repeated close, synchronous write failure, a rejected second
write and replay-options isolation. This is synthetic CPU evidence, not model
or performance qualification. Both preceding build failures remain recorded:
exit2 for the newly generated target not visible to the first make invocation,
then exit2 for the fixture's missing `lie_metrics` link. The corrected build
exits0. Receipts are under `evidence/refactor-http-lifecycle-20261015/`;
the [HTTP checkpoint](validation/refactor-http-lifecycle-2026-10-15.json)
binds the source and actual command exits. ASan/UBSan remains enabled with
LeakSanitizer disabled under ptrace. No GPU or benchmark was run.

The subsequent [client checkpoint](validation/refactor-client-parity-2026-10-15.json)
finishes the 1.1 include/owner review, records the concrete 2.1 lifecycle cases
in the HTTP contract and reconciles 2.2's NUL-free comment without parser changes.
The choice poll callback is transport-private. Shared profile resolution now
accepts the core's zero cache thresholds and reports them; only explicit bench
`--tg` overrides the shared generation ceiling. These are frontend normalization
corrections, not numerical changes. Synthetic matched-client checks compare
physical/output IDs, finish and retired metadata for text, two choices, Unicode
tool history, active reasoning and image mapping. Simultaneous live replay
observers retain distinct cursors/options and survive one observer's disconnect.

The [original-client receipt](validation/refactor-original-client-parity-2026-10-15.json)
now verifies bounded Qwen C1/n=2 and GLM C1 physical/output IDs, finish, counters
and retired metadata on source `fbc363b3`. All prompts have 18 physical tokens;
actual output is 1 per Qwen choice and 2 for GLM (including 1 reasoning token).
The first combined runner's incorrect GLM thinking-OFF request remains failed;
a GLM-only Low-mode retry passed. Both windows strongly closed, with 51 and 27
verified artifacts respectively. This is no long-context/state/quality or
throughput acceptance.

**Next concrete action:** the [current original-feature suite](validation/refactor-original-features-2026-10-15.json)
now passes Qwen RAM1140 cold/hot, independent C2, Qwen MTP, image-scoped state
and GLM embedded MTP/pre-split preservation. Both clients match complete physical
and output IDs, finish and retired metadata. The image case proves distinct
PNG hashes with identical physical IDs cannot alias cache scopes. The C2 and
Qwen MTP cases also pass original held-loan peer/cancellation witnesses.
All150 hashes and external retirement checks pass; exact geometries and limits
remain in the receipt. This is functional evidence, not a new throughput run.

The remaining functional scope for this delivery is now precise:

- Qwen durable state with RAM disabled: same-executable cold/write and independent
  restart through each client, identical physical/output IDs and finish, explicit
  SSD counters, drained writes, bounded store/staging and no fallback. The r1
  bench restart passed (1140 SSD tokens, zero prefill); its combined command
  exited1 because the test incorrectly expected the different HTTP executable
  to consume that checkpoint. `state_identity.c` and the existing SSD contract
  hash the complete executable/loaded libraries: HTTP correctly missed and
  produced its own checkpoint. This is not an inference or cache-retirement
  failure. Cross-executable SSD portability remains unsupported; do not weaken
  identity checks to make a test pass. Its future engine/build identity boundary
  belongs to6.2/7.1, separately from current feature parity.
  r1 strong/release and external checks passed; all29 artifacts verified.
  The r2 plan below reuses the passing bench rows and copies the sealed prior
  store into a new private directory before one identical-server restart.
  Previous payloads remain unchanged; no bench replay. Full model identity
  hashing is authorized once for that HTTP process only.
- Joint Qwen MTP+vision: explicitly admit this target/predictor/projector trio,
  preserve image-scoped cold/hot state and verified output through both clients,
  and record real accepted drafts. Separate image and MTP receipts do not alone
  establish the combination. Reuse the verified GLM unsupported-mode checks.

Current frozen functional retry: `lie-refactor-client-parity-ssd-joint-20261015-r2`,
plan `f2f899e10ea33d07e5074099a23d7de34a071d8b34d785c065a9687369cd875a`.
Its two original cases and independent review pass; all71 hashes are verified.
HTTP SSD restart restores1140 tokens with RAM disabled and zero prefill. Joint
MTP+vision uses99 physical tokens and32 outputs, with25 drafted/23 accepted;
red/blue cache isolation and matched client IDs/finish/counters pass. The
[checkpoint](validation/refactor-ssd-joint-2026-10-15.json) preserves r1 and the
first external bind failure; the unchanged external checker subsequently passed.
Evidence: `evidence/refactor-feature-qualification-20261015/ssd-joint-r1/`
and `ssd-joint-r2/`. The failed original r1 assertion is retained, not relabeled
as a passing suite. No product code or numerical policy changed for the retry.

The unchanged historical Q2 corpus-walk-v2 2/4/6/8K guard has now completed
once at whole-delivery end; the accepted delivery is ready for local merge. Do not repeat the
completed five feature cases unchanged. Preserve the same selected algorithms
and numerical profiles, the historical reference, and N1/N2. Broader Qwen
numerical/model/session ownership retirement remains5a.2/6; it is not closed
by these client witnesses.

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

For every entry, **implementation**, **focused verification**, **original-model
qualification** and **local integration** are separate facts. The file/dependency
index below supplies the source boundary; the actions below state what remains.
An unchecked action stays open even if another action in the same item passes.
Carry this ledger forward at every handoff, including the last failed command
and the next action. New findings attach to an existing ID; a new scope needs an
explicit scope decision. Do not turn a fresh documentation checkpoint into an
extra phase, a claimed completion or another performance run.

### 4.6 — merged and accepted

**Status:** merged and accepted. Integration commit
`5a26a8de9dc2a6d64ab3fe35c7ad8bd791bf8f6a` has parents
`d00352805684c8ba0b4bf16acce43b6a34768482` and
`0ec4b3ab2876c54b36031d08dc41d23794fed646`; clean local develop fast-forwarded
to it. All 43 original conflicts were reconciled without restarting the merge.
The [original abort](validation/refactor-phase4-integration-2026-10-15.json)
remains historical. The [current checkpoint](validation/refactor-phase4-reconciliation-2026-10-15.json)
binds source hashes, command exits, retained failures and final evidence.
There is no remaining commit or GPU task for this owner delivery. No push.

| Item | Accepted result | Remaining boundary |
| --- | --- | --- |
| **4.6a Prepared-phase accounting** | Split owners retain the work-clock cohort union and `LIE_TIMING_PREPARED_PHASES`; cancellation, ticket release, shutdown capture and SSD checks pass. | Closed in `5a26a8de`; accounting units and numerical work preserved. |
| **4.6b Existing core metadata** | Reasoning, budgets, complete forced-close suffix, whitespace state, tool planning, signed zero and initial plus retirement errors survive reconciliation. Core lifecycle/event/steering checks pass. | Closed in `5a26a8de`; N2 remains a historical causal investigation. |
| **4.6c Model-neutral formats and binding** | Distinct MLX448/Qwen64 contracts and extended codecs remain; reader ON/OFF syntax passes; selected provider builds with F32 prefill OFF. All 147 numerical kernel files match the retained profile. | Closed in `5a26a8de`. Reader-OFF runtime and broader model qualification remain outside this slice. |
| **4.6d Flow and client contracts** | Shared core APIs bind GLM's actual literal tokenizer, vocabulary-type control metadata and existing Low reasoning markers. Forced-close stays explicitly unsupported. Five GLM sanitizer checks pass; existing flow, shutdown, HTTP and bench contracts pass. | Closed in `5a26a8de`; full client/model feature parity remains 3.1–3.3. |
| **4.6e Build/provenance and delivery** | Root/standalone GLM share `cmake/model-storage.cmake`. Qwen and selected GLM bench/server link. Phase-end unchanged historical Q2 2/4/6/8K ABBA completes with preservation and external retirement checks. | Closed in `5a26a8de`; local develop fast-forward complete, no push. |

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
excluded (2.2); the optional Python state's three stale-report failures are
retained historically and resolved in the 7.1 checkpoint below. GLM product compilation is not new GLM model qualification. Source presence,
focused checks, original-model qualification and merge status remain distinct.

### 0 / 0a / 0b — inventory and binding

- **0.1 — open:** refresh the historical source audit against the actual branch.
  Record each mutable state and its acquire/release owner in the current core,
  HTTP and provider files. Include prepared row tickets, output loans and
  RAM/SSD state. Exit: no owner or retained resource left implicit.
  Remaining: map prepared-input tickets, event loans, stored-record references,
  state handles and backend scratch to the function that acquires and retires
  each one. Replace stale owner names after extraction. Reuse the gate-4 audit
  and HTTP lifecycle table; record gaps rather than create a parallel inventory.
- **0a.1 — integration pending:** retain the selected GLM source identity and
  packages A–D without reapplying changes already on develop. List uncommitted
  work by file, dependency and gate; do not merge it just because it builds.
  Exit: every included slice has a source commit and acceptance receipt.
  Remaining: review the protected 68-path inventory by its existing gate; map
  each accepted hunk to the integrating commit and leave other hunks untouched.
  Preserve failed variants and intended deletions. Rehash protected work at
  delivery boundaries. Local source and a green build alone do not authorize
  folding all pending GLM, tokenizer or JSON changes into this phase.
- **0b.1 — local code / qualification pending:** `qwen_matrix.c` and its header
  describe output tensor binding but do not yet provide a complete reached
  launcher witness. Reconcile requested policy, actual GGUF types, compiled
  support, resolved variant and launch observations for Qwen and GLM. Exit:
  both clients report the same binding/selection for matching inputs and
  explicit unsupported shapes. No algorithm or selection-policy redesign.
  Remaining: connect Qwen's binding description to its actual selected
  launcher; reconcile the corresponding GLM catalog observations. Cover actual
  GGUF types, phase, shape, mask/tail/split and workspace refusal. Compare the
  two clients' resolved and reached paths without adding per-token logging or
  synchronization. Preserve existing fallbacks and selected algorithms.

### 1 / 2 / 3 — shared clients and HTTP

- **1.1 — source verified / integration pending:** finish the private HTTP
  interfaces around `request_lifecycle.c`, `stored_lifecycle.h`, transport and
  `telemetry*.c`. Separate OpenAI wire projection, Actuator and socket ownership.
  Exit: narrow dependencies and unchanged status, headers, JSON, SSE and query
  decoding; no second parser or lifecycle manager.
  Implemented locally: connection transport extraction, one response/error
  declaration owner, stored transport/header split and detailed telemetry
  extraction. Focused normal and ASan/UBSan HTTP checks each pass 11/11.
  The include audit is complete: only five transport/bootstrap/diagnostic
  sources see the connection layout; route/lifecycle/pump contracts expose no
  libuv types, except the explicitly transport-facing stored handle view.
  OpenAI routes use llhttp method constants but own no parser. The choice poll
  callback is private to its registering transport module. Byte-preserved
  parser/transport and telemetry helpers plus HTTP protocol/lifetime checks
  retain status/header/JSON/SSE/query, metrics and shutdown compatibility.
  Remaining: whole 1/2/3 model acceptance, delivery-end guard and integration;
  do not repeat the completed source/interface audit without a relevant change.
- **2.1 — source verified / integration pending:** complete the pending-write,
  replay, cancellation and terminal matrix for Chat/Responses, single and
  multiple choices. Reuse core event loans and output credit. Exit: one release
  per loan, one semantic terminal after retirement, no hidden close errors.
  Implemented locally: replay options are observer-owned. The new transport
  fixture observes actual uv_write callbacks and loan retention/release, plus
  synchronous refusal and duplicate-close handling; its sanitizer check passes.
  The [HTTP lifecycle contract](HTTP-REQUEST-LIFECYCLE.md) now maps those cases
  to their actual tests and shared source. The missing two-observer replay case
  passes in normal and ASan/UBSan builds: independent cursors, one disconnect,
  one final terminal for the survivor and unchanged retained metadata/output.
  Existing streaming/buffered choice, invalid-output, cancellation and shutdown
  cases are reused. Responses has no multi-choice mode. TURN_END waits for
  retired metadata in the shared semantic stream.
  Remaining: whole 1/2/3 model acceptance and integration. Pending-write evidence
  remains the actual libuv callback fixture, not TCP queue-byte observation.
- **2.2 — source verified / integration pending:** the protected source worktree's
  `output_json.c` and `test_core_events.c` contain an uncommitted decoded-NUL
  behavior change. It was intentionally excluded from the owner commit. The
  integration review found that `output_json.h` describes embedded NUL bytes,
  while `string()` still calls `lie_utf8_valid(..., false)` and rejects them.
  A temporary assertion expecting acceptance failed and was withdrawn; the
  original parser and schema rejection assertions are retained. Preserve the
  actual existing behavior for gate 4. Reconcile this documented contract and
  the separate `schema_text_policy.h` admission guard under 2.2; do not silently
  widen protocol acceptance during extraction.
  The internal header now matches the parser, schema guard and public ABI.
  Both original parser sources and NUL/schema rejection assertions are unchanged;
  `core-semantic-events` passes normal and sanitizer checks. The protected
  acceptance-changing patch remains excluded. Remaining: whole delivery
  integration. Embedded-NUL acceptance needs a separate semantic decision.
- **3.1 — local code / qualification pending:** finish the [client feature matrix](BENCH-SERVER-FEATURE-MATRIX-2026-10-14.md).
  `--suite core` uses the common core; the current corpus walk still calls the
  executor directly. Keep the historical performance protocol authoritative
  while making product features available through one core. Exit: explicit
  path identity, matching physical/output IDs and state for matched requests.
  Synthetic matched Chat now compares complete physical/output IDs, finish,
  prefill/cache counts and retired metadata using the existing debug witness,
  including both choices. No new product instrumentation was needed.
  The bounded original C1/n=2 text witness is now accepted on source `fbc363b3`
  with complete physical/output IDs and retired metadata. Remaining: broader
  requests and serialized state under 3.3/5.1–5.3. Name raw-ID executor walk
  versus common-core Chat paths in every result.
  Keep corpus-walk-v2
  and its saved historical binary as the performance reference; replacing that
  protocol is not part of unifying product feature ownership.
- **3.2 — source verified / integration pending:** shared profile/CLI changes and
  `tools/core-bench.c` must preserve zero-valued cache thresholds, request TG
  versus generation-policy limits, tools, reasoning and image inputs. Exit:
  bench/server normalize identical requests identically, with explicit refusals
  for unsupported capabilities.
  Selected normalization changes pass matched frontend checks: zero-valued
  YAML/CLI thresholds and flags, explicit output ceiling override, request
  over-budget refusal, Unicode/spaced tool-result history, active reasoning
  and decoded-image physical mapping. The existing YAML upper bounds and CLI
  ranges are preserved. Bench help now describes the already implemented image
  path. Request/default policy divergence and YAML-only positive rejection are
  recorded corrections; parser, sampling and numerical algorithms are unchanged.
  The unrelated protected probe rewrites remain excluded.
  Remaining: shared delivery original-model acceptance and integration; do not
  generalize synthetic image mapping to original vision qualification.
- **3.3 — open:** close model evidence separately for text, multiple choices
  versus independent users, cache/SSD restore, MTP and vision. Existing CPU
  fixtures and a bounded Qwen Chat counts/text witness do not establish all
  these paths. Record each feature's supported model and exact covered scope;
  do not rerun unrelated completed fixtures to inflate coverage.
  Remaining: fill each feature-matrix row with the exact provider, client path,
  supported/refused status and evidence where original-model receipts are
  missing. The matrix now records actual source support: GLM admits C1 greedy
  text, refuses serialized state/vision/tools and gates MTP on its embedded
  predictor/build; Qwen's optional predictor/projector paths remain separate.
  Bounded original Qwen C1/n=2 and GLM C1 text now match physical/output IDs,
  finish, counters and retired metadata. GLM's supported Low/default template
  is explicit; thinking OFF and tool/assistant history remain refused.
  Keep model results separate; choices do not establish independent users.
  Reuse these witnesses where source and scope match. The
  5.1–5.3 ownership checks are now source/host verified at their recorded
  scope; the explicit current-delivery witness list above is the next action.
  Never substitute bounded text or CPU fixtures for original cache/MTP/vision/
  state acceptance, and do not repeat completed text/choice checks unchanged.

### 5 / 5a — shared features and owned execution

- **5.1 — local code / qualification pending:** separate generic KV/state
  contracts from `kvc_qwen_state.h` and its codec. Reuse one core cache/storage
  lifecycle for Qwen and GLM; retain format identity, cache keys, invalidation,
  cancellation and restoration behavior. Exit: supported cold/hot and RAM/SSD
  sequences preserve IDs/state; unsupported providers refuse explicitly.
  The generic/family boundary is now source verified: `lie_kvc` contains only
  envelope framing, and `lie_qwen_kvc` owns Qwen plan/decode/map/state. Current
  C consumers use `lie/kvc_qwen_state.h`; the old name forwards for source
  compatibility and the transitional adapter remains byte-preserved. One core
  state/cache/store owner serves both providers. All codec/capture/restore
  function bodies and cache policies remain unchanged. Fourteen focused normal
  and ASan/UBSan checks pass, including GLM RAM/SSD refusal before session/store
  creation, Qwen wire bytes, independent clones, domains, cancellation,
  auxiliary MTP/vision framing and mutating restore failure. The
  [checkpoint](validation/refactor-state-boundary-2026-10-15.json) retains source
  proof, symbol ownership and actual command failures/exits.
  Current original RAM cold/hot1140-token bench/HTTP IDs, full-prefix state
  and retirement now match. Same-executable SSD restart with RAM off now also
  passes through both clients at1140 tokens, with zero prefill and exact IDs.
  The executable-bound identity intentionally prevents cross-binary reuse; its
  future ownership boundary remains6.2/7.1. Remaining: the whole delivery's
  performance guard and integration.
  This source split does not qualify original MTP/vision or retire Gufo. Reuse
  the completed host contracts unless their code changes.
- **5.2 — local code / qualification pending:** concurrency and MTP share the
  existing C17 admission, budget, reservation, validation/publication and
  retirement owners. The [MTP ownership map](MTP.md#ownership-after-the-core-refactoring--october-15-2026)
  names each transition and the remaining provider-private checkpoint/rollback.
  Two identical failed-cohort clearing blocks now use one private helper;
  statement tokens/error order and all other inference tokens are preserved.
  Four distinct normal and ASan/UBSan checks pass. The new independent-C2
  core case cancels an in-flight burst while a peer retains a 13-token loan;
  initial confirmed IDs remain, late results/counters are suppressed, the peer
  completes, and both sequences retire once with no reservation left. Existing
  direct dispatch/frontier/error and joint synthetic MTP/vision cases are reused.
  The [checkpoint](validation/refactor-mtp-ownership-2026-10-15.json) retains the
  two failed test setups that overlooked automatic initial demand.
  Current original Qwen/GLM MTP and independent Qwen C2 now match clients;
  GLM27/23 drafts exercise rejection with preserved pre-split IDs. Original
  Qwen held-loan peer/cancellation also passes. Joint MTP+vision now passes
  cold/hot/scoped state and client parity at99 physical tokens,25 drafted/
  23 accepted tokens. Remaining: phase-end guard and integration under3.3; distinguish supported
  providers from explicit GLM C2/state/vision refusals. Preserve each model's
  predictor, sampling and acceptance algorithms. No new lifecycle manager is
  needed; Qwen private predictor ownership remains 6.2/6.3, not closed here.
- **5.3 — local code / qualification pending:** the [vision owner map](VISION.md#ownership-after-the-core-refactoring--october-15-2026)
  traces parser spans, one copied job arena, prepared layout, physical positions,
  scope/attachment and common retirement. No image-specific lifecycle manager
  is needed. A remaining truncation-retry close failure lost the initiating
  context/provider diagnostic; a failing regression reproduced it, and the
  corrected branch now retains both errors before any retry or prefill.
  Two focused normal and ASan/UBSan checks pass, covering rejection, post-attach
  close and truncation close failures, plus actual GLM vision/MTP+vision refusal
  before model/session creation. Bench/server for Qwen and GLM link. The
  [checkpoint](validation/refactor-vision-ownership-2026-10-15.json) retains the
  failure and source-preservation proof; image/position/numerical algorithms
  are unchanged. The ABI note now uses the existing flow operation's actual
  name, `lie_flow_return_empty`, and the vision note points to the current
  request ABI instead of its historical version.
  Current original image86-token and joint MTP+vision99-token physical mapping,
  scoped cold/hot state and matched-client retirement now pass. The final Q2
  guard also passes with saved-phase4 IDs/logits preserved; local integration
  is the only remaining action for this recorded feature slice.
  Text-only Terminal Bench and historical image builds do not qualify this
  current encoder path. Qwen vision delegation remains6.3; N2's historical
  causal question remains separate and open.
- **5a.1 — source verified / integration pending:** GLM session operations now
  have separate C17 owners in `session_prefill.c`, `session_decode.c`,
  `session_matrix.c`, `session_mtp.c` and private `session_ops.h`.
  All 57 function bodies/signatures preserve tokens modulo private operation
  names and linkage; seven public/state/catalog contracts remain byte-identical.
  The root and standalone builds share one six-source session list; numerical
  profile and compile guards are unchanged. Two lifetime/batch-graph tests pass
  in normal, ASan/UBSan and standalone sanitizer compositions, and both product
  clients link the same executor. The archive has one definition per operation.
  All 68 protected pending-source paths remain unchanged. The
  [checkpoint](validation/refactor-glm-session-split-2026-10-15.json) retains
  source proofs, actual exits and the standalone LeakSanitizer setup failure.
  Current original GLM MTP preserves all32 output IDs, physical IDs, finish
  and counts against the retained pre-split selected control. Remaining: the
  phase-end performance guard and integration. Reuse the focused
  checks unless affected source changes. No algorithm/tuning option was changed;
  a source split is not new numerical qualification or Qwen Gufo retirement.
- **5a.2 — open:** transfer remaining Qwen projection, attention, indexer,
  recurrent and expert calls to owned HIP/CUDA interfaces, preserving the
  selected algorithms and reduction order. Model C code owns topology and
  bindings; device modules own numerical execution. Exit: actual-path parity
  and ownership, not a renamed Gufo wrapper or a new edit recipe.
  Remaining: enumerate each reached Qwen operator and its upstream type/state
  dependencies; migrate one coherent boundary to the existing C contract while
  retaining the HIP implementation. Bind each removed call to a replacement
  symbol, caller and qualified shape. Keep C++20 for required GPU code, C17 for
  orchestration. Do not change precision, reduction order or dispatch policy.

### 6 / 7 — Gufo retirement and build contracts

- **6.1 — local code / qualification pending:** C17 tokenizer, byte-BPE,
  Qwen split/token-text and adapter selection remain uncommitted and opt-in.
  Preserve tokenizer IDs, special markers, tool history, Unicode and image
  boundaries. Exit: full supported request paths use the owned tokenizer and
  sampler with matching history/RNG/output decisions; remove delegation only
  for qualified paths. Existing bounded oracles are retained, not generalized.
  Remaining: review the protected byte-BPE, splitter, token-text and adapter
  selection hunks; compare supported tokenizer/history/control-marker cases.
  Cover Unicode, tool history and image boundaries, plus sampling state/RNG.
  Enable owned paths only with their exact oracle coverage and explicit refusal
  behavior. CPU tokenizer parity is not original-model quality evidence.
- **6.2 — open:** replace remaining Gufo reader/model/session ownership and
  forward orchestration with C17 owners. Exit: selected paths no longer retain
  upstream Model/Session objects, and error/unload/resource behavior is equal.
  Moving C++ into additional files is not retirement.
  Remaining: inventory every live upstream Model/Session/reader reference and
  constructor/destructor/forward call, assign its replacement C17 owner, and
  transfer lifetimes after 5/5a/6.1. Verify load failure, cancellation, unload
  and retained resource cleanup before deleting each bridge. Do not call an
  in-process adapter a completed autonomous backend.
- **6.3 — open:** finish state codec, vision and template/sampling delegation
  removal wherever still reached. Exit: no upstream type leaks across the C
  contract and no hidden fallback to the old engine for a claimed owned path.
  Remaining: follow actual state/template/sampling/vision callers, not just
  header names. Reconcile family codecs with 5.1, image ownership with 5.3 and
  token/template coverage with 6.1. Remove a fallback only after the replacement
  covers its supported cases; otherwise keep the unsupported scope explicit.
- **7.1 — open:** remove obsolete provider sources, product links, flags and
  duplicate recipes only after 5a/6 acceptance. Keep MIT provenance for copied
  numerical code. Exit: each feature has one build/source owner and no stale
  Gufo product dependency; HIP/CUDA C++ remains only where required.
  The optional Python state-reader drift is resolved in the
  [checkpoint](validation/refactor-state-report-2026-10-15.json): current native
  frontier/EOS diagnostics are validated and retained separately from pair
  timing records. The obsolete partial-chunk modulo refusal was also removed;
  native provider/state admission remains authoritative. Four affected cases
  pass with normal and ASan/UBSan synthetic producers, including the three
  previously failing RAM/generated/SSD report tests. Historical files remain
  readable; malformed diagnostics and failed/incomplete runs still refuse.
  The prior 22/25 suite and the newly exposed alignment failure remain saved.
  Native state/benchmark/numerical sources and the performance reference are
  unchanged. This resolves that subtask, not Gufo build retirement or7.1.
  Remaining: after dependency retirement, remove only unreachable product
  sources/flags/links and duplicate build declarations; keep numerical licenses.
  The current provider receipt also includes the transitional adapter's broad
  `access.hpp` in its row-reader inventory. A family-header include-only edit
  triggered source/archive drift in 5.1; retaining its compatibility include
  avoided a numerical rebuild without weakening the verifier. Remove that
  build coupling with the actual adapter/provider retirement, rather than
  regenerating unchanged numerical archives for unrelated host boundaries.
  Reuse the completed optional state-reader check unless affected source
  changes. Check root/standalone compositions and client build identities at
  delivery boundaries without changing the benchmark reference or accepting
  failed/incomplete records merely to make a test pass.
- **7.2 — open:** reconcile README, ABI/state/metrics/provenance and feature
  matrix with actual defaults and supported paths. Record final phase commits
  and local merges. No push or publication is implied.
  Remaining: at each phase closure, update the actual defaults, supported
  features and C ABI/state/metrics/provenance contracts, including limitations.
  Record source commit, focused checks, phase-end Q2 2/4/6/8K receipt and local
  develop merge. Preserve the historical ~1570 reference build. The final
  reconciliation must account for all stable IDs and protected pending hunks;
  do not mark the whole roadmap complete while Gufo ownership remains.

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

1. Gate 4 is delivered in `5a26a8de`; reuse its acceptance and preserve its
   core owners and typed boundaries. Do not reopen it to repeat passing checks.
2. Integrate the accepted matched client/HTTP/shared-feature delivery locally.
   Its checkpoint supersedes the earlier pending actions in the historical
   item descriptions below; reuse its completed evidence without replay.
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
