<!-- SPDX-License-Identifier: MIT -->

# C17 engine and HTTP refactoring roadmap

This roadmap covers source complexity, ownership and the one-engine rule for
bench and server. It starts from the [source audit](REFACTORING-AUDIT-2026-10-14.md),
which is a dated inspection of the Q2 worktree. Local `develop` integration
includes the [corrected GLM provider](../GLM53-CORE-INTEGRATION.md), HTTP
route split, shared opt-in profiles and the Actuator transport boundary.
The current reactive lookahead selection is a **test baseline**, not a change
to the production default. Numerical and task qualification retain their own
gates. Each phase below is a reviewable source change, not a request to launch
a GPU job or publish a release.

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

The implementation order is core first: settle job admission, owner
transitions, event publication and shared feature state before changing either
model executor. Qwen on Strix Halo and GLM must then consume the same core
contracts; provider-only cleanup does not complete a core phase. Work on this
feature branch does not include integration into another branch.

## Current execution order

The numbered phases below identify acceptance areas, not the order of the next
edits. Packages A-D are historical deliveries and do not authorize work on
another branch. The active sequence on this feature branch is:

1. **Core C17:** finish admission, owner transitions, event/credit publication,
   cancellation and shared state/capability contracts (phases 0, 0b, 4 and the
   core part of 5). Keep bench and server on the same core implementation.
2. **Client parity:** make matched bench and server inputs use those contracts;
   retain explicit raw-ID versus Chat differences (phase 3).
3. **HTTP boundaries:** finish OpenAI/Actuator separation and the request
   lifecycle on top of the core contract (phases 1 and 2).
4. **Model executors:** migrate Qwen on Strix Halo and GLM, one family and one
   operator at a time, to the typed core selection contract (phases 5 and 5a).
5. **Gufo retirement and build cleanup:** remove each upstream responsibility
   only after its owned path passes the applicable acceptance gate (phases 6
   and 7).

Each intermediate source slice receives focused functional checks. The matched
original-model performance benchmark is due when an applicable phase closes,
using the same reference and coordination protocol. A source extraction alone
does not close a phase or establish a speed change.

## Workstreams and acceptance gates

| Phase | Source change | Acceptance gate for this workstream |
| --- | --- | --- |
| 0. Inventory and invariants | Record the current `lie_core_request` path, connection/job/record ownership, preparation tickets, output publication and Gufo call map. Capture the present bench/server feature matrix and baseline build/test times. | Each mutable state has one named owner and a documented acquire/retire transition. The audit names intentionally different raw-ID and chat-template inputs. No speculative “duplicate” removal. |
| 0a. Consolidate completed work | Use the [cross-branch review](REFACTORING-AUDIT-2026-10-14.md#cross-branch-integration-review) to select functional slices. Separate committed changes from working-tree changes and distinguish existing source from missing Git ancestry. Preserve failed experiments and frozen baselines outside the selected product. | One identified integration base, a source hash for each selected slice, explicit dependency order and a resolved conflict review. A clean textual merge is not acceptance. GLM is integrated with its selected profile; negative experiments stay opt-in. CUDA, Q2 and NPU require separate review. |
| 0b. Define engine-to-kernel selection | Establish the [typed selection contract](#engine-to-kernel-contract) before importing further numerical variants. Give model binding, policy resolution and numerical launch distinct owners. Centralize applicability rules and expose the resolved plan through the shared core. | The tensor catalog, requested policy, compiled support, selected implementation and actual launch can be reconciled. Benchmark and server use the same resolver. Existing fallback bounds remain effective until a replacement is qualified. |
| 1. Separate HTTP protocols | Keep libuv listener/connection ownership in `server.c`. OpenAI routing, admission, stored-object lifecycle, model catalog, wire projection, Actuator telemetry and URL decoding now have distinct C modules. Continue shrinking `server_internal.h` to opaque handles and narrow accessors instead of exporting all `connection` and `server` fields. Keep metric type/unit metadata authoritative in `lie_metrics`. | Identical status, headers, JSON/SSE bytes, query decoding, management/API port separation and connection shutdown under focused HTTP tests. Monitor accepts exported metric types without a manual name update. No per-request heap object or virtual dispatch added just for routing. The route and lifecycle source-owner splits are in local `develop`; the private request header remains broad. |
| 2. One reactive request contract | Define a small C17 lifecycle used by HTTP clients: validated request -> core job/record -> event/credit -> confirmed output -> cancellation or completion -> release. Reuse `lie_core`, `lie_flow`, `lie_records` and existing worker events. Make a single implementation of backpressure, timeout/cancellation and terminal publication; Chat and Responses adapt only their wire representation. Keep Actuator outside this request stream. | One state/ownership table; no duplicated event loop for Chat and Responses; cancellation and slow-client tests establish exactly-once release. The interface is coarse per request/event, never a Spring-like dynamic object graph or per-token callback chain. |
| 3. Bench/server engine parity | Resolve defaults, capability gates and resource bounds in one C17 core configuration profile. Both frontends submit the same normalized `lie_core_request` and use the same job-event interface for matching input semantics. Add a feature matrix covering KV/cache, MTP, concurrency, vision, loop/reasoning and state restore. Label direct provider suites as numerical diagnostics. GLM now links the same core into both products, while model behavior still needs qualification. | For matched physical IDs and settings, bench and server report the same core options, confirmed IDs, finish reason, state and retirement. Explicit differences (chat template, HTTP streaming, raw-ID benchmarks) are visible in run identity. No feature is accepted on only one client. |
| 4. Simplify the reactive owner | Break `lie_owner_step()` into owner-only admission, preparation, numerical dispatch and completion operations with explicit ticket/frontier transitions. Keep one `lie_job` and one owner thread. Profile the repeated preparation progress/snapshot, core/store snapshots, slot gate locks and steering-boundary checks. Retain progress required for I/O retirement; publish accounting only when it changes if measurement justifies it. | Cancellation before/after numerical admission, late completion, cache restore and output credit preserve existing behavior under focused ASan/UBSan tests. Host control time and PP/TG are measured separately; no performance claim from removed lines alone. |
| 5. Shared state and features | Keep model-neutral KV/cache layout, persistence and concurrency in `src/state`/`src/engine`; put model-specific codecs/topology in `src/models/<family>`. Keep MTP and vision admission/lifecycle shared, while predictor/encoder math and tensor maps remain family-specific. Introduce a capability table selected once at model load, with coarse forward/state operations. GLM is now a second family in the common core; its unsupported cache/tool/vision modes refuse explicitly. | A second family can reuse admission, KV policy, MTP/vision lifecycle and HTTP without copying those modules. Existing Qwen state and cache semantics remain byte/ID compatible; no dispatch per scalar or tensor element. |
| 5a. Migrate numerical dispatch to owned modules | Apply phase 0b to one operator family at a time: projection, attention, indexer, recurrent layer and routed experts. Move retained launchers and kernels out of source-text replacement recipes into owned HIP/CUDA targets. Keep architecture-specific tuning separate from model topology. | One source owner and one selection rule for each operator variant. A path witness or GPU trace proves the intended kernel launches. Inapplicable shapes reject or fall back explicitly. A compiled kernel or standalone fixture alone does not qualify the model path. |
| 6. Retire Gufo responsibility by responsibility | Complete the owned C17 model binder and session executor, then replace remaining Gufo reader/model, forward, sampler/template, state and vision calls. HIP/CUDA modules keep kernels, streams and launches behind a narrow C ABI. Remove an upstream call and its link dependency only after that selected end-to-end path passes its acceptance gate. | The product path performs original-weight prefill/decode, state, vision/MTP as supported and cancellation without Gufo `Model`, `Session` or whole-engine libraries. Preserve MIT SPDX/provenance for independently ported kernels. No CPU model-forward fallback. |
| 7. Build and public contracts | Remove obsolete options/headers after callers migrate. Keep generic core headers free of Qwen/Gufo types. Simplify CMake target groups, update README, `docs/PROGRESS.md`, ABI/state/metrics contracts and build provenance. | Build graph has one source owner per feature, no stale product Gufo link, and docs describe observed behavior rather than intended behavior. |

The core event contract now owns the common release-then-credit operation used
by bench and HTTP. Each client retains the decision to grant credit, and the
single- and multi-choice pumps still own their protocol projections. This
removes one duplicated loan transition; it does not complete phase 2's
terminal-publication and slow-client acceptance gates.
The owner turn and decode planner now copy a compact internal core view under
the existing lock instead of the full public aggregate. Functional and
sanitizer fixtures pass; host-time and original-model PP/TG effects remain
unmeasured, so phase 4 is still open.
An HTTP rejection during a pending libuv write now leaves the event loan with
the write-completion callback. Synthetic HTTP checks pass in normal and
ASan/UBSan builds; an observed slow-client run is still required for phase 2.
A throttled foreground Responses reader now disconnects after a text delta;
the synthetic route confirms exactly one cancellation, job retirement and a
fresh request. A pending TCP write is not forced by that test, so phase 2's
full slow-client and route-matrix gate remains open.
Stored replay now supplies its record job and logprob setting through a local
wire view instead of assigning them temporarily to the live request. The
existing replay/stream contract passes in normal and sanitizer builds; this
narrows phase 2 ownership without changing its unresolved terminal gates.

Phase 5 source ownership: GLM session creation, weight binding, buffer
allocation and close now live in `session_open.c`; token execution remains in
`session.c`. Their shared layout is private to `session_state.h`. This removes
the setup path from the execution file without changing the executor ABI or
device dispatch. Lifetime and batch-graph CPU tests pass in normal and
ASan/UBSan builds; original-model behavior and phase-5 feature acceptance
remain open.

Phase 4 progress: the owner now collects decode-ready rows and resolves each
row's steering, MTP and reasoning-close budget before batch admission.
Numerical dispatch, batch-wide validation and output publication have separate
C17 operations in the same owner module. Slot traversal, cancellation and
credit order are unchanged. Measured host-control cost and the original-model
performance gate still keep phase 4 open.
Pre-dispatch logits failures now retire without reporting an executor call or
duration; a synthetic fault covers this boundary in normal and sanitizer
builds. This is an accounting correction within the still-open phase 4.
Queue timing,
pending cache capture, shutdown/cancel/failure gating, RAM/SSD restore,
sequence preparation and steering now have explicit continue/wait/progress
transitions inside the one owner. Prefill now separates frontier selection,
numerical dispatch/timing and completion/cache capture while retaining one
owner and the original order. This does not add a scheduler or per-token
callback. The worker's sweep and reactive slot selections are separate
operations; their decode ordering and FIFO/cursor rules remain unchanged.
Owner-side steering changes and scheduled boundary application now have one
core source owner, `core_steering.c`. Live and scheduled changes share the
provider-change/refresh/scale-confirmation rule; `core_admission.c` keeps job
preparation. This is a core ownership slice, not phase-4 completion.
Sequence configuration is being separated from admission publication within
`core_admission.c`; the extracted operation preserves the existing cache-scope,
vision, generation, constraint and logprob order. This remains a core source
boundary, not a completed phase or an original-model performance result.
Prompt preparation now has its own C17 owner, `core_prompt.c`, for input
selection, image and token budgets, truncation and token validation.
`core_admission.c` receives the prepared vision/tool view and still owns
sequence creation, configuration and publication. Bench and server link the
same module; this source split does not close the core phase.
The public job steering request, retained-policy refresh and schedule-boundary
lookup now live with steering application in `core_steering.c`. Job retain and
cancellation now live with retirement in `core_retire.c`. `worker.c` retains the
one owner loop, wakeups and core lifetime; this source move does not change
the cancellation latch, owner scheduling or numerical dispatch.
Unpublished admission failures now release job fields through the same
`lie_core_job_drop()` destructor as retired jobs. Admission initializes its
private gate and first reference before allocations that can fail. This
removes a second teardown list while preserving flow cancellation before
destroy. It is a lifecycle ownership change within the open core phase.
Model admission now has named C17 checks for the selected backend composition,
kernel plan, steering, MTP, vision and prefix-state support. Their original
order and failure messages remain unchanged before one publication under the
core gate. This clarifies the capability boundary for both model families; it
does not complete family-specific feature qualification.
The shared owner also rejects invalid executor metadata before READY: ABI,
requested context, vocabulary, native batch capacity and the speculative
capability bit. This closes a pre-existing fail-open admission gap; it does
not change either provider's valid capability record.
Raw flow completion now follows sequence and pending-cache retirement. The
owner reports a provider close failure as a backend failure rather than
silently publishing a successful terminal. A zero-token stop releases its
reservation without closing the flow early. Synthetic core, flow, cache, MTP
and HTTP checks pass; phase-4 host cost and matched original-model PP/TG remain
open.
Worker shutdown now also retains `lie_model_close` errors in the core snapshot
instead of silently reporting an error-free STOPPED state. The provider still
owns cleanup of its opaque model on failure; this core change does not claim
resource release for a provider that retains the handle.
Both product clients now consume that stopped snapshot before destruction:
bench writes a failed terminal and server exits nonzero on a model-close
failure. Synthetic client checks cover successful startup followed by failed
close; original-model parity and the phase-level performance gate remain open.
The typed kernel-plan witness now fails closed if the supported provider's
retirement snapshot cannot be read or its static selection differs from the
admitted plan. Only verified monotonic launcher observations update the core
snapshot. This is a host-launch consistency check, not a GPU trace or phase-0b
qualification of every selected operator.
Supported plans now also require nonempty provider and entry names at model
admission and retirement. A headless lifecycle fixture proves blank identities
fail before READY; the remaining work is an original-model launch witness for
each selected operator and a typed plan for providers that still report
`supported=false`.

Vision lifecycle correction: prompt rejection and sequence admission now check
`lie_vision_prompt_close`, which had been discarded since the first vision
input implementation (`2cb1130f`). A failed close becomes a backend failure,
keeps the earlier refusal reason in the diagnostic and stops admission; a
successful close leaves refusal behavior unchanged. The Gufo adapter can
return an owner error before deleting the opaque prompt, so a failed close
does not prove resource release. Synthetic job/core/flow and ASan/UBSan tests
cover propagation only. They do not exercise original image inference;
original-model visual parity, retirement and performance remain a separate
vision gate. The available history does not show this discarded result as a
fix for loop or malformed output.

Phase 4 acceptance needs a new causal comparison after Q2 integration. The
Q2 recovery worktree still uses a monolithic `lie_owner_step()` in
`core_prefill.c` with asynchronous preparation, execution frames and the
selected `prefill_next` lookahead path; this branch uses
`lie_core_owner_step()` and split C17 modules without those execution paths.
Use the selected Q2 owner as the functional integration base. Reapply the
phase-4 source boundaries to that owner, preserving its preparation,
execution-completion and lookahead contracts. Verify that exactly one owner
is linked into both bench and server before a performance comparison. Build
control and candidate from the same integrated numerical source, compiler
settings and model profile. In this branch, the phase-4 change since
`a82d61c8` touches only `core_decode.c`, `core_owner_step.c`,
`core_prefill.c` and `worker.c`; this is not a drop-in four-file replacement
for the Q2 tree. Re-derive the changed source boundary from the actual merged
tree. Run the same original Q2
`corpus-walk-v2` physical 2K/4K/6K/8K prefixes, C1, context 133760, chunk
2048, TG128 and cache off in control/candidate/candidate/control order, and
compare PP, TG and output
IDs. Measure host CPU buckets in a separate diagnostic run so instrumentation
does not bias PP/TG. The old saved historic/selected binary pair remains an
environment reference, not evidence that this source refactor changed model
speed. The original five-FD
GPU admission and closure protocol still applies.

Phase 3 progress: the server and native core bench now use one C17 loop-option
parser and both apply loop and generation policies to `lie_core`. Benchmark
identity and comparison include loop and reasoning policies. Matching raw-ID and HTTP
message inputs, reasoning, original-weight multi-choice, state and feature capability
gates still need their separate parity witnesses; this is not completion of phase 3.
The current [feature-path matrix](BENCH-SERVER-FEATURE-MATRIX-2026-10-14.md)
names the shared owner, both client entries and the missing acceptance witness
for KV/cache, MTP, concurrency, vision, loop/reasoning and state restore.
The bench now has an explicit `--chat-file` path through the server's Chat
parser and Chat-to-core conversion, with a separate report input kind and a
physical-ID witness. A matched synthetic HTTP-versus-bench run on the same
fixture agrees on prompt/output counts and finish reason. Original-weight
output-ID parity, streaming and feature gates are still required before
claiming end-to-end frontend parity.
The bench now routes Chat `n=2..8` through the same C17 choices
admission as HTTP and marks these as `chat-choices` rather than independent
users. A matched synthetic HTTP/bench `n=2` check covers both completion
counts and finish reasons. Seeded sampling has per-choice output witnesses,
but original-weight parity remains open.
The bench Chat path now also retains data-URL images decoded by the same
parser and mapped by `lie_chat_core_request`, with image hashes and placement
in run identity. The synthetic fixture proves the path and model-vision gate;
matched original-weight visual behavior still needs its own qualification.
The configured Chat output ceiling is also checked before admission in both
clients; a Chat JSON request no longer raises the bench's model-wide limit.
`src/core_config.c` now holds their shared startup options gate and defaults;
provider-specific capability admission still belongs to the owner after load.
Bench and server now also share the startup-only integer spelling/range
validator. The server accepts the core's documented MTP draft value zero and
the same zero cache-budget forms as bench. The model-profile parity test
checks these without inference; other frontend capability gaps still require
their own witnesses.

Phase 1 progress: the retained steering handler now receives a borrowed,
typed route view rather than including `server_internal.h`. The stored route
constructs this view on the stack and keeps connection/record ownership.
The three OpenAI route transport adapters now live in `server.c`, which owns
the `connection` and `server` layouts; `openai.c` retains route decisions and
the narrow borrowed view. The live wire-view constructor is now also owned by
`server.c` while `openai_wire.c` retains JSON/SSE formatting. Three HTTP modules
still include the broad private header: the OpenAI and Actuator transport
bridges and request transport. These are source-owner splits, not
phase 1 completion.
The server CLI parser and startup validation now live in
`src/http/server_options.c`; `server.c` receives one parsed value and keeps
the listener and request lifecycle. This removes 261 net lines from
`server.c` without adding a per-request object. Bench and server still use
the same core options validator and profile resolver; original-model parity
and the remaining broad HTTP layout consumers are open.
Single- and multiple-choice Chat now construct their terminal assistant JSON
message through one pure wire helper. Its data and reference ownership remain
the same, and it runs once per completed choice. The distinct SSE/Responses
terminal flows and the broader reactive request lifecycle remain open.
The OpenAI Chat/Responses parser and steering validation now also take a
borrowed, stack-only request view; the HTTP bridge retains the connection,
history and job/record transaction. This removes two layout dependencies;
the admission bridge, stored lifecycle and event pumps still require narrower
interfaces before phase 1/2 is complete. Stored record creation, option
projection and memory charging now use an explicit data-only argument boundary;
stored admission still owns the record linkage and job rollback.
Live and stored OpenAI admission now call one request-options projector; the
stored output projector no longer owns that input-side function.
Stored job attachment and its cancellation/refcount rollback now have one
C17 transaction with explicit borrowed references. The HTTP bridge still owns
the connection and record linkage; this does not complete the phase 1/2
request-lifecycle contract.
The Actuator telemetry bridge now borrows its view from `server.c`, the sole
owner of the full server layout, without including `server_internal.h`.
The retained-record module now owns its background timeout, expiry and
shutdown retirement; `server.c` only invokes it on timer and shutdown. The
same module now owns the foreground detach decision after the connection's
libuv handles close, including background continuation and failure cancel. The
stored lookup now pins a visible record once and matches that record's identity
to the retained request without per-request ID snapshots. The
stored admission and retained-record lifecycle now borrow transport-owned
views; the transport retains replay connection iteration. Request state
transitions and reference ownership now live in `request_lifecycle.c` without
the broad layout, while `request_transport.c` owns libuv polling and response
publication. The transport still requires the private connection layout, so
the phase 1/2 ownership boundary remains incomplete.
The OpenAI event pumps now use one owned output-state type for each request or
choice, with one init/dispose path for accumulated text, reasoning and tool
calls. Wire cursors and libuv handles remain with the transport. This is a
source-ownership slice within D; the broader lifecycle contract remains open.
Both pumps also use one inline event-to-output transition for progress filtering,
event borrowing and payload copy before credit release. Wire projection and
choice scheduling remain distinct; the full phase-2 lifecycle is still open.
Multi-choice admission now initializes only per-choice output owners; the
unused request-level buffer allocation and immediate disposal are gone.
The same response-state module now also owns the bounded text/reasoning append
and completed tool-call JSON copy for both live pumps. Their Chat/Responses
wire formatting and choice scheduling stay separate. This removes duplicated
payload ownership rules without adding another event dispatch layer; admission
and the broad private connection header still need their own boundary work.
The transport now also publishes the first SSE header/write for one-choice,
multiple-choice and retained replay through one operation. A matched
parent/current synthetic witness checks status, header order and frame counts
for all four routes. This consolidates a request transition, while their event
projectors and the wider connection layout remain separate work.
Both live consumers now ask the same output-state owner to apply a borrowed
event. That owner copies reasoning, completed tool calls and retained text once
per event-kind rule; each route keeps its wire projection and credit timing.
This narrows another phase-2 semantic duplication without changing the single
core job owner. Admission, terminal SSE projection and broad connection access
remain open.
For phase 0b, the GLM serving model now owns the resolved matrix catalog used
by both its core-facing plan snapshot and session numerical dispatch. The
standalone session API still resolves a catalog when no admitted model owns
one. Host contracts and a GPU-masked integrated HIP build cover the boundary;
original-weight GLM launch qualification is still open. This closes one
selection-ownership gap within
D, not the whole phase or the nonmatrix kernel families.
One server-owned terminal-failure decision now serves the one-choice and
multiple-choice pumps. It fixes the multi-choice malformed-tool response and
counter while leaving Chat/Responses SSE projection with their wire owners.
Admission and the broad request layout still prevent completion of phase 2.
Final connection close now delegates release of job, record, choices, wire
options and accumulated output to the request lifecycle owner. The transport
still closes libuv handles and frees its body/connection storage. This is one
once-per-request ownership transition, with no added token-path dispatch;
the broad private layout and admission interface remain open.
Telemetry still uses one synchronous stack view per call; the remaining HTTP
bridges and private request header need the same ownership review.
The one-choice OpenAI pump now keeps terminal JSON/SSE projection in a
once-per-completion helper and sends completed payloads through one transport
publication path. Its event loop still owns event loans and credit timing;
Chat and Responses wire formats are unchanged. This is an intermediate phase 2
source boundary, not completion of the shared request lifecycle.
The multiple-choice pump now applies the same boundary to its completed-choice
projection and final aggregate. Admission, event delivery and retained replay
still have distinct owners; the full phase 2 request contract remains open.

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

GLM source integration is committed locally on `develop` as `5e4e82bf`; bench
and server compile against the same core. The [receipt](validation/glm53-core-integration-2026-10-14.json)
records host, sanitizer and HIP build checks. It does not qualify an original
GLM model request, complete HTTP/tool/cache behavior or a throughput change.
The older `feature/glm53-dsa-decode-split` worktree remains clean at its source
head; future GLM work starts from updated `develop` to retain these ABI fixes.
The directly requested GLM merge was completed ahead of packages A–D; the
package order below records that earlier integration sequence.

The package table below records that earlier integration sequence. It is not
the current edit order: further GLM numerical changes wait for the shared C17
core boundaries listed above. This worktree is not the owner's merge branch.

| Order | Reviewable delivery | Acceptance boundary |
| --- | --- | --- |
| A | Port the existing Actuator discovery correction `2e2ee4a9` into `src/http/actuator.c`. | Distinct `llm-prefill` and `monitor` links; preserve API/management port separation. The source split retained the old mapping defect. |
| B | Import the committed startup YAML loader from `56059b06`/`e6863361` as the basis of common core profile resolution. | The parser's local Debug and ASan/UBSan probes pass, including current Q2 headers. Wire the same normalized profile into bench and server; keep uncommitted model switching outside this slice. |
| C | Reconcile the tool-history fix `5d6eb848` with its already-present Q2 source. Adapt Point queue timing `ebe279cd` to the extracted owner. | Preserve exact argument bytes and ABI. Queue time remains distinct from executor PP/TG. Do not reapply equivalent source or copy the older monolithic worker. |
| D | Finish HTTP separation and shared reactive request lifecycle; introduce phase 0b's typed numerical plan alongside it. | Narrow private HTTP interfaces, one cancellation/credit/terminal lifecycle, one profile and kernel resolver. Keep current source and device ownership boundaries. |
| E | Integrate one model-family provider at a time into that core. GLM's frozen benchmark-core product path is replaced by the canonical bench/server build in `5e4e82bf`. | Recheck GLM with original weights and a bounded HTTP request against the integrated ABI. CUDA's owner is completing corrections before a separate merge and qualification. |
| F | Add optional model switching, compaction and NPU execution after their outstanding gates. | Switching drains borrowed worker state; compact preserves necessary history and fits the real tokenizer; NPU reaches the server path and has explicit numeric/quality acceptance. Optional features remain independently selectable. |

The GLM slice of E passed its bounded original-weight C1 and Chat HTTP
functional witness on `.157` under the shared C17 core. The
[receipt](validation/glm53-phase-e-integrated-2026-10-14.json) records the
independent review and five-FD closure. Its raw-ID and Chat inputs differ, so
it does not prove bench/server output-ID parity or task quality. The CUDA
owner's corrections and separate integration remain open; E is not closed as
a whole. The phase-end Q2 corpus-walk performance check has not started.
For future `.157` coordination, the owner places Strix Point on `.161` and
Qwen DGX Spark on `.158`; this does not identify the historical Qwen
compatibility process. The GLM declaration exception remains in force only
while its agent is off, as documented in [coordination](../COORDINATION.md).

As of October 14, packages **A, B, C and D are closed; E and F remain open**.
D's bounded boundary is the common C17 request state and event-loan policy,
protocol-specific borrowed HTTP views, a single bench/server profile resolver,
and the GLM matrix catalog resolved once for both execution and the typed core
snapshot. Only the transport owner (`server.c`, `server_views.c` and
`request_transport.c`) includes `server_internal.h`. The normal and ASan/UBSan
phase-D route, cancellation, stored-request, metric, profile, matrix-plan and
index-plan regression matrix passes (20/20 in each build). The phase-completion
Q2 reference walk passed independent review and external five-FD closure;
its 8K saved-binary prefill medians were 1415.197 versus 1349.853 t/s.
These binaries predate D and do not causally measure its source changes.
The complete receipt is recorded in `docs/PROGRESS.md`.
E has the GLM common-core source merge and its bounded original-weight C1/HTTP
functional acceptance. The selected KyojinCandidate numerical packages
reproduce from pinned sources, and both products report one GLM core profile
identity. Output-ID parity across raw-ID and Chat clients, task quality and
the separately owned CUDA integration are still open. F has not
passed its feature gates. These six packages overlap the eleven ordered phases
above; adding package and phase counts would double-count work. The two latest
stored-route source slices (`b0ec8291`, `2fe0b339`) and their matched
`corpus-walk-v2` checkpoint are completed work within D, not a seventh package.
The GLM host-dispatch witness and HTTP server-view consolidation are also
intermediate D slices. D's closure does not claim completion of phases 0b, 1
or 2 across all future model providers: dynamic nonmatrix selection, device
launch witnesses and further transport opacity remain open. The Q2 corpus walk
already launched after the host-dispatch slice is preserved as an out-of-order
historical diagnostic; it is not a phase-completion gate and is not causal
evidence for that GLM source edit.

The initial phase 1 source slice now separates OpenAI, Actuator and URL routing
in `feature/refactor-http-protocols`. The discovery mapping is corrected and
focused host and ASan/UBSan route/serving checks pass. The metric registry
now publishes authoritative family types and the monitor consumes them.
The broad private header and common admission/response lifecycle remain the
next phase 1/2 work; these slices do not complete the phase.

Package B parser foundation is split into six C17 modules in
`src/config/`, with an explicit opt-in public API. Host and sanitizer fixture
tests pass. The server and canonical core bench now use the same loader and
produce equivalent normalized settings under `--config-check`; CPU fixture
smoke passes through both products. Package B's configuration slice is complete
for those two clients. The default corpus-walk and other legacy suites still
need phase 3 review, and no original-weight result is implied.

The latest phase 1 slice removes `actuator.c`'s dependency on the transport
structs: a borrowed route view replaces direct
`server`/`connection` field access. OpenAI still uses the broad private header;
its admission and response projection require a separate ownership refactor.

Package C queue timing is now adapted to the current shared core without
copying Point's older worker. It measures admission to first worker step and
publishes a separate validity bit in both core clients. The current integration
base still has a monolithic `worker.c`; extracting its owner lifecycle remains
open. The tool-history fix is reconciled as exact C17 argument spans through
parser, core, replay and renderer, with executor ABI 6 and focused host and
sanitizer tests. The queue metric does not measure
the entire capacity wait.

The OpenAI model catalog now has one protocol projection shared by list and
detail routes. Stored objects, tool-call JSON, option echoes and JSON/SSE
decoration now have separate stored and live formatters. Both borrow narrow
views; neither owns transport state or includes the libuv connection layout.
The stored Responses replay projector now uses a connection-owned state and
does not include the private HTTP layout. Stored-route cancellation and
admission still need a narrow request-lifecycle interface before the broad
private header can be retired.
The multiple-choice OpenAI pump is now source-owned by `openai_choices.c`;
its connection and write dependencies remain explicit in the private HTTP
contract. This reduces `server.c` without adding another reactor or job owner.
The one-choice pump is likewise source-owned by `openai_single.c`. The shared
event-loan boundary still handles credit, while `server.c` dispatches the two
pumps and owns libuv writes and shutdown. Both pumps still borrow the broad
private connection layout; phase 1/2 remain open.
The optional steering plan parser now has a separate OpenAI source file and a
single scale validator shared with the retained-choice control endpoint. The
core worker still owns steering state. The endpoint remains transport-bound;
this split does not change the shared core admission path.
The retained steering endpoint now hands core snapshots to a separate JSON
projector without the private connection layout. Its route still owns request
validation and HTTP errors. The broad layout remains in admission and
connection-owned delivery, so phase 1 is not complete.
The stored Chat/Responses router now also borrows a stack-only connection view
from the transport bridge. It handles protocol routing without including the
private layout; replay/cancel lifecycle operations and libuv writes remain
with their existing owners. Admission and event pumps still require narrower
boundaries.

The HTTP consumer now has one [event ownership boundary](HTTP-REQUEST-LIFECYCLE.md)
for event acquisition, loan release, credit return and foreground cancellation
across single- and multiple-choice streams. The core still owns credit and
records; libuv still owns writes and handles. This is a phase 2 slice, not
completion of the request contract: admission, replay and the broad private
header remain to be narrowed.
The event loan now owns only its event and borrowed-ticket bit; its C module
uses core types rather than the private libuv connection layout. Inline
adapters pass close/background/write policy without a new per-event call.
Retained record preparation, charge, attachment and rollback now have one
source owner in `stored_admission.c`. OpenAI admission keeps parsing, policy,
core submission and HTTP errors. A bounded synthetic test covers refusal
after an admitted job and reuse after record deletion; the broader private
request layout and timeout/terminal contract remain phase 1/2 work.

The first phase 0b operator slice puts GLM index-selection applicability in
the C17 planner. Its HIP launcher consumes the resolved strategy, rather than
overwriting the planner result. The selector records F32 score and I32 output
types, requested/selected strategies and the reason; undersized radix and
destructive preview requests are rejected. Host geometry tests and local HIP
compilation cover this source boundary.

The next phase 0b slice resolves ordinary GLM matrix projection routes once at
session open from the admitted GGUF tensors. It caches separate prefill/decode
plans, records the selected variant and fallback reason, and combines paired
projections only for compatible widths. The original KDA Q/K Q4_K and V Q8_0
grouping rule is explicit in the same C17 planner. Its next slice also selects
the existing mHC and KDA low-rank decode projection paths from exact admitted
types and shapes. Other specialized routes, compiled-support metadata,
shared-core plan publication and original-model launch witnesses remain open,
so phase 0b is not complete.

The optional Kyojin KDA F_A/beta/G_A grouped-decode eligibility now also has
one C17 type/shape rule. The session evaluates it once per admitted layer and
uses the cached result when decoding; the separate-projection fallback stays
in place. This adds a CPU-tested binding rule without qualifying an original-
model GPU launch or completing the remaining numerical selection contract.
The GLM batched prefill graph now resolves its single-matrix numerical family
through a typed C17 rule covering Q8 reconstruction/dense, Qwen MMQ, BF16 and
F32 router. The existing operator planners still enforce scratch bounds and
the HIP launches are unchanged. Paired projections, full plan publication and
an original-model path witness remain open.

The role/phase planner is now a pure C17 catalog builder consumed by the GLM
session and provider. It accepts admitted role tensors and one compiled profile.
The provider publishes its admitted static selection through a tagged ABI;
the shared core validates and copies it for both clients. The KDA Q/K/V group
has a separate composite entry. One JSON projection now serves direct bench
`core_ready` and the management Actuator endpoint. Nonmatrix operators,
dynamic shape selection and the actual launch witness remain open;
this slice alone does not complete phase 0b.
The native core bench reporter also refuses comparisons with different
admitted plan views. Historical pairs without the new field remain readable.

The next phase 0b slice records successful GLM host launcher returns by
role and phase for the admitted matrix, paired, grouped and batched projection
paths. The model owner publishes these counters to the shared core only when
a sequence retires; direct bench emits a final `kernel_dispatch` event and
Actuator reads the same core copy. The static selection fingerprint is unchanged
by observations. This makes missed host bindings visible, but a returned
launcher is not proof that the intended HIP kernel ran. An original-model
device trace, output parity and performance comparison remain open, so this
slice does not complete phase 0b or phase 5a.

The next phase 1 slice moves stored Chat/Responses routes, including replay,
history, metadata and cancellation, into `src/http/openai_stored.c`.
`openai.c` is now a short top-level dispatcher. Both modules still borrow the
broad private HTTP layout; admission and replay ownership must be narrowed
before phase 1/2 is complete. Synthetic host and sanitizer HTTP fixtures
pass; no model throughput is inferred from the source split.
Retained-request lookup, event polling and retirement now have one source owner
in `src/http/stored_lifecycle.c`, with a narrow three-operation caller header.
Connection ownership remains in `server.c`; phase 2 still needs its shared
lifecycle interface.
The next slice moves Chat/Responses parsing, policy checks, optional record
creation and core submission into `src/http/openai_admission.c`. `server.c`
now starts libuv polls only after that function admits the job. Admission
still borrows the broad private layout, so this completes the source-owner
split but not phase 1's opaque transport interface or phase 2's complete
request lifecycle contract.
The top-level OpenAI route now consumes a borrowed URL/method/model view and a
model snapshot only for model-catalog endpoints. Its source and the standalone
URL decoder no longer include `server_internal.h`. Remaining modules still
need the same narrow transport boundary.
Stored-object wire projection now consumes a borrowed record/JSON/model view
and has a separate source file without `server_internal.h`. The lifecycle
module constructs that view; live JSON/SSE decoration still reads the private
connection layout and remains phase 1 work.

Actuator's telemetry projections, publication and metric registration now
reside in `src/http/telemetry.c`, rather than the libuv transport file. The
module now owns a single mutable telemetry state and receives typed response,
rejection, connection, timer and worker events from the libuv transport. It
now receives a narrow synchronous borrowed view through
`src/http/telemetry_bridge.c`; the telemetry implementation and bridge no
longer include the private `server` layout. The owner in `server.c` constructs
the borrowed view. Metric schema registration and its label vocabulary now
live in `telemetry_registration.c`, separate from runtime snapshots and
publication in `telemetry.c`; the registry and state lifetime are unchanged.
Only `server.c` and its two transport-owned adapter modules include
`server_internal.h`. The private header now includes only its own layout and
event/telemetry dependencies; the adapters include their wire and lifecycle
contracts directly. This reduces transitive coupling without changing the
request path. The three files still share the full transport layout, so an
opaque transport handle and the complete phase-2 lifecycle contract remain
open. Four focused HTTP tests pass in both normal and ASan/UBSan builds; no
throughput claim follows from this include cleanup.

Shared response and error projection now lives in `src/http/response.c` for
OpenAI and Actuator. `server.c` retains libuv writes and connection retirement.
The response module now takes only response data through `response.h`; it no
longer includes the private connection layout. OpenAI admission, pumps and
stored lifecycle still borrow that layout, so the wider HTTP transport
interface is not yet opaque.

Documentation and offline conversion recipes can be reconciled separately;
they do not establish support for a new model family. The GLM merge was
separately requested and completed; the source review alone grants no GPU
window or deployment. The roadmap remains open: shared request lifecycle,
unified numerical selection and Gufo model/session retirement still require
implementation. Phase 2
supplies the requested reactive framework structure using existing C17 core
primitives and bounded, explicit ownership.

Phase 4 has begun with an in-file C17 `prepare_job()` boundary in `worker.c`.
Its wait/ready/finished result makes job retirement explicit to `step()` while
preserving the numerical and cache order. The later source-file splits use a
private owner-state interface; admission, prefill, decode and completion have dedicated C17
modules. The focused host/sanitizer tests passed. Three failures initially
reproduced in the baseline have since been investigated: one JSON parser
defect was fixed and two steering fixtures now assert the actual execution
contract. All three pass in the current normal and ASan/UBSan builds.

The first physical split now places public policy controls and snapshots in
`src/core_control.c`. A private owner-state header connects that module to the
single worker; no public layout or second scheduler was introduced. The owner
loop remains in `worker.c`; admission, prefill and decode dispatch are now in
`src/core_admission.c`, `src/core_prefill.c` and `src/core_decode.c`.
One-time provider open, capability validation, store admission and READY/FAILED
publication now live in `src/core_model_admission.c`, called by that same owner
before the loop. It retains the previous error and refusal behavior.
Control-path profiling is still open.

Client-side request copying, job allocation and slot publication now have one
source owner in `src/core_submit.c`; worker-side prompt and sequence preparation
remain in `src/core_admission.c`. The same `lie_job` and owner thread are used
by bench and server. This source split does not measure host-control cost or
remove any numerical backend dependency.

`src/core_cache.c` now owns the cache lookup, checkpoint, RAM capture/restore
and SSD completion path. The single worker still decides when those operations
run. `src/core_retire.c` owns the direct completion, flow and reference-release
path; the worker remains its sole inference owner. `src/core_decode.c` now owns
decode batch selection, the executor call and output publication, called by the
same worker turn loop. `src/core_prefill.c` owns input-chunk dispatch, call
metrics and confirmed checkpoint capture. `src/core_admission.c` owns prompt
preparation and sequence setup; the worker remains the only job-slot owner.
Phase 4 now has an opt-in owner-thread CPU ledger in the shared core. It
samples complete turns and selected snapshot, preparation, steering, slot-scan
and store call sites. Bench and Actuator project the same counters. The
categories are not additive and do not isolate GPU time. A matched original-
model profile and diagnostic on/off cost check remain necessary before phase 4
can close or a control-path performance change can be justified.
The per-slot owner step now lives in `src/core_owner_step.c`. Its body was
moved byte-for-byte apart from the exported private function name; `worker.c`
continues to own slot selection, polling, the sole thread and lifecycle.
This file split changes no dispatch, cache, steering or retirement order.
Read-only job/core observations now have a separate C17 source owner in
`src/core_observation.c`: snapshots, token/logprob reads and retention
estimation moved without changing their bodies. The worker remains the sole
mutable inference owner. The former `core-semantic-events` parser assertion
was traced to decoded NUL acceptance and fixed on this feature branch;
owner-path profiling remains open.
The job-facing semantic event adapter now lives in `src/core_event_client.c`,
separate from the event stream transformer in `src/core_events.c`. Its bodies
also moved without modification; cancellation now lives in `core_retire.c`.

The HTTP connection now embeds one C17 request state for job/record references,
event credit, replay and output, including each choice's accumulated result.
The connection retains socket/parser/libuv poll ownership; final request
retirement accepts the request state alone. This creates a concrete ownership
boundary without another allocation or token callback. OpenAI admission and
output pumps still include the private connection layout, so phases 1 and 2
remain open until those interfaces are narrowed and the shared lifecycle is
verified across the full route matrix.
