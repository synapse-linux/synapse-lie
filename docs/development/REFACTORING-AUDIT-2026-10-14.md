<!-- SPDX-License-Identifier: MIT -->

# Source-code refactoring audit

This audit concerns the maintainability and ownership of the inference source
in `feature/q2-prefill-recovery`. The target in
[BACKEND.md](../BACKEND.md) is an autonomous C17 engine with C++/HIP confined
to device-specific numerical code. Build and qualification times are secondary
signals. A large file is evidence of review cost, not proof of a runtime
bottleneck. The selected reactive test baseline is
[lookahead ON](validation/refactoring-review-2026-10-14/reactive-c1-test-baseline-snapshot.json);
this audit does not change the production default or GPU admission policy.

This is the preserved **pre-merge Q2 source snapshot**. It is useful for the
ownership and branch decisions below, but its worktree is not the current
`develop` tree. The current integration base is `develop` at `5e4e82bf`:
the corrected [GLM common-core integration](../GLM53-CORE-INTEGRATION.md) is
already present. That commit removes GLM's frozen worker from both product
builds and preserves the selected numerical profile. The Q2 HTTP route split
described below is still uncommitted in the Q2 worktree; `develop` still has
`src/server.c` and no `src/http/` directory. CUDA remains with its owner for
corrections before a separate merge. The [roadmap](REFACTORING-ROADMAP-2026-10-14.md)
uses this newer state when ordering the remaining work.

## Where source complexity is concentrated

| Area | Source observation | Change hazard | Proposed boundary |
| --- | --- | --- | --- |
| C17 prefill owner | `src/core_prefill.c` is 690 lines. `lie_owner_step()` spans lines 133-628 and handles cancellation, cache capture/restore, job and sequence admission, steering, vision, row preparation, lookahead and numerical prefill dispatch. `lie_owner_prefill_complete()` also publishes timing, retires preparation and advances the frontier. | A small change to when a prepared row becomes visible can affect cancellation, cache state and output publication. The control path is hard to inspect end to end. | Extract owner-only functions for admission, ready preparation, numerical dispatch and completion. Keep the single `lie_job` and `lie_core` state in `core_internal.h`; do not copy frontiers into a new manager. Each function should state which ticket/borrow it acquires or retires. |
| Reactive resource chain | `src/models/qwen_preparation.c` owns plan phases and tickets; `src/row_stage.c` owns row-stage slots; `src/row_reader.c` owns I/O tickets and borrowed output. `src/core_timing.c`, `src/core_prefill.c` and `src/core_retire.c` all call the same `lie_owner_preparation_release()` function for distinct success, cancellation and failure paths. | Three different ticket identities and lifetimes must be understood together. These layers are not duplicate implementations: each owns a different resource. | Write one explicit transition table for `submit -> ready -> bind -> complete -> release/invalidate`, including lookahead, cancellation and failed device work. Keep release centralized; make state transitions small and named. Do not merge row I/O, stage and model preparation into a generic callback framework. |
| HTTP server | Before extraction, `src/server.c` was 3,580 lines. Its `connection` holds parser, response buffers, job, records, choices, replay and streaming state; `server` holds listeners, worker and many metric snapshots. `route()` mixed OpenAI and Actuator. The first extraction moved these routes to `src/http/openai.c` and `src/http/actuator.c`, with shared URL decoding in `src/http/url.c`. | The private `server_internal.h` still exposes the full connection/server structs to both route modules. Request admission, wire streaming and metric publication remain in the transport translation unit. | Next isolate a small request/response API and narrow the private header, then move metrics/diagnostic publication and stream lifecycle without moving libuv handle ownership. Existing `responses.c`, `chat.c`, `records.c` and `worker_http.c` already own protocol pieces; use them instead of making a second parser. |
| Transitional Gufo engine | `adapters/gufo.cpp` is 1,394 lines and includes implementation-bearing `gufo_preparation.hpp` and `gufo_execution.hpp`. `Runtime` still holds a Gufo `Model`, and `lie_sequence` holds a Gufo `Session` and sampler. Model load, prompt rendering, prefill/decode, state and vision call Gufo types. The three files contain 137 preprocessor branch directives. The product target still links `libgufo_qwen38_flash_next.a`, its MMQ library and `libgufo_core.a`. | Splitting this bridge into more C++ files would make it easier to edit while keeping the whole-engine dependency and source complexity. C17 ownership helpers currently plan and guard operations but do not execute an autonomous model forward. | Replace each delegated model/session/executor responsibility with a C17 owner that calls a narrow device/numerical ABI. Remove that Gufo call and link dependency from the selected product path only after whole-path parity. Independently port useful HIP kernels with recorded license/provenance; do not transplant the whole engine. |

The core has already been split into `core_owner.c`, `core_execution.c`,
`core_prefill.c`, `core_decode.c`, `core_retire.c` and other modules. The
remaining problem is not simply the number of files. It is the breadth of
`lie_owner_step()` and the amount of mutable lifecycle state exposed through
`core_internal.h`. A new framework or more function pointers would add another
control layer without clarifying who owns a ticket, frontier or cancellation
latch. The Gufo bridge is a separate architectural debt: its removal, not
its redistribution into more `.cpp` files, is the target.

### Exact Gufo retirement gap

| Delegation still reached from `gufo.cpp` | Existing LIE C17 work | Missing owned boundary before removal |
| --- | --- | --- |
| `gufo::core::GgufReader::OpenFile` and `qfn::Model::Load` | `gguf*.c`, `model_files.c`, `qwen_model_load.c` and `qwen_model_host.c` own validation, file identity and the load plan. | A C17 model object must bind every required tensor, topology, device allocation and teardown without retaining a Gufo reader or model. |
| `qfn::Model::CreateSession`, `qfn::Session` and `lie_gufo::SessionForward` | `session_control.c`, `session_forward.c`, `qwen_forward_plan.c`, the C17 core and preparation chain own many policies, frontiers and tickets. | An owned C17 session/executor must carry all recurrent/KV state, execute the Qwen layer plan and expose prefill/decode completion without an upstream session. This is the central blocker. |
| `gufo::sampling::SamplerState` and `QwenChatTemplate::RenderAndTokenize` | LIE has C17 sampling, grammar and Qwen text rendering. Its C17 byte-BPE tokenizer accepts `glm4` metadata only; the selected Qwen `qwen35` path still calls Gufo `Encode` after native rendering. | Implement and qualify an owned Qwen tokenizer against exact GGUF token IDs, including NFC, Unicode splitting, merge order and special markers. Then wire the complete request path through it and the owned sampler, including RNG/history and output decisions, before removing either upstream object. The existing renderer byte oracle alone does not establish token-ID parity. |
| `qfn::LieStateAccess` and Gufo vision prompt/prepare | LIE has state/KV and vision contracts and ownership checks. | Native state describe/read/write and vision preparation must cover the same admitted modes and retirement rules before the corresponding Gufo calls disappear. |

The first migration patch should choose a bounded call group with a complete
C17 implementation and remove that group's Gufo calls, not just rename types.
The owned C17 model/session/executor is a larger follow-on slice and cannot be
claimed complete from the current host planners. No CPU forward fallback is
allowed. GPU kernels may stay HIP/C++ behind a narrow C ABI, with copied code's
MIT provenance and numerically qualified behavior recorded.

## Functional modules shared by present and future models

Split by **ownership and feature**, not by arbitrary file length. These are
logical modules to establish incrementally; moving every file at once would
create a large, unreviewable diff. Existing C17 implementations should become
the shared source of truth rather than being wrapped by a second framework.

| Shared C17 responsibility | Existing starting point | Model-specific part | Device/backend part |
| --- | --- | --- | --- |
| Admission, concurrency, cancellation and output credits | `core_owner.c`, `core_job.c`, `core_decode.c`, `scheduler.c`, `flow.c`, `worker.c` | Capability and physical geometry supplied at model admission | One coarse prefill/decode submission and completion interface; no per-token callback scheduler |
| KV/cache and persistence | `kvc.c`, `state*.c`, `prefix_cache.c`, `store.c`, `cache_policy.c` | Component layout, tensor roles, positions and compatible codec in `models/kvc_qwen*.c`; each future model supplies its own codec | Copy and allocation for active device buffers, with completion and borrowed lifetimes explicit |
| MTP | Shared burst admission, target-output credit and cancellation in `core_decode.c` and `include/lie/mtp.h` | Predictor topology, residual/hidden state and rollback semantics in the model family | Batched proposal/verification kernels, not policy ownership |
| Vision | `vision.c` input bounds plus core-owned prompt/cache identity | Image placement, physical positions, encoder identity and state components in the model family | Decode/encoder/projector numerical operations and memory |
| Tokenizer, sampling and tool/reasoning behavior | `tokenizer_*.c`, `sampling*.c`, `chat.c`, schema/grammar and core output modules | Vocabulary, chat template and model-declared special tokens in `models/qwen_*` or a future family | No HTTP dependency or numerical-device policy |
| Layer execution | `session_forward.c`, `qwen_forward_plan.c`, `core_execution.c` already describe parts of the control flow | A Qwen implementation supplies layer topology and recurrent/attention/PLE state; a future family supplies its own plan | HIP/CUDA kernels, streams and events behind narrow C ABI; no Gufo `Model` or `Session` |
| HTTP and direct bench clients | `server.c`, `responses.c`, `records.c`, `worker_http.c` | None: both clients use the same model-neutral core request and event contracts | None |

The current shared core contains no direct Qwen or Gufo references in its main
`core_*.c`, scheduler and worker files; this is a useful boundary to preserve.
One public leak remains: `include/lie/executor.h` still declares
`lie_gufo_open()`. Retire it from the generic API when the owned provider
replaces that entry point. `include/lie/kvc_state.h` includes a Qwen-specific
header and declares Qwen state functions despite its generic name; keep these
with the Qwen codec while the generic state layout stays model-neutral.

Use one small model-family capability table selected **once at model load** for
configuration, state codec and coarse forward operations. It may contain
function pointers at those boundaries; avoid dispatch for every tensor element,
token or kernel instruction. The common engine owns scheduling, budgets and
resource retirement. A family module owns Qwen/GLM-specific tensor maps and
algorithms. HIP or CUDA owns only device execution. This lets a new model add
a family module and, if required, a numerical kernel without copying the
worker, cache, MTP controller, vision admission or HTTP server.

The current transitional provider still has several build-time numerical
switches in `cmake/BuildTarget.cmake` and `cmake/provider/Source.cmake`, plus
model-shape-dependent selection downstream. A kernel being present in a binary
does not prove that an original-model request reaches it. The refactor must
make the option -> compiled source -> admitted geometry -> selected launch
chain observable for both bench and server. Keep the dispatch choice at a
coarse execution boundary; do not add per-element function-pointer dispatch.

The target source layout is functional, while installed public headers remain
under `include/lie/`:

```text
src/engine/       admission, owner, prefill, decode, retirement, scheduler
src/state/        model-neutral layout, KV/cache policy, RAM/SSD storage
src/features/     shared MTP and vision admission/lifecycle
src/models/qwen/  Qwen binding, topology, tokenizer/template, state codec
src/models/glm53/ GLM binding, topology and model-specific state
src/http/         transport, route, request, stream, observability
adapters/hip/     ROCm memory, streams, launches and numerical kernels
adapters/cuda/    CUDA equivalents when implemented
```

This is a destination, not a command to rename files before extracting
responsibilities. Each move should remove an obsolete declaration, duplicate
rule or Gufo call from the selected path; a pure directory shuffle is not a
completed refactor.

## One engine for bench and server

The primary `synapse-lie-bench --suite core` already creates `lie_core` with
`lie_core_create_prefill()` in `tools/core-bench.c`; the server creates the
same core in `src/server.c`. Both submit `lie_core_request` and observe the
same job/worker contracts. **That does not yet guarantee feature parity.**
The clients independently parse and validate many options, construct different
inputs and apply different per-core controls. The bench's raw text/physical-ID
mode explicitly omits a chat template, whereas server requests pass through
Chat/Responses parsing. `--suite state` and the separate `lie-executor-bench`
call provider model/sequence APIs directly, so their success cannot by itself
prove that a feature works through the server's engine path.

The first source inspection found these concrete exposure differences:

| Feature | Server | Core bench | Consequence |
| --- | --- | --- | --- |
| Loop detection and model-wide reasoning/output policy | `server.c` sets `lie_core_set_loop_policy()` and `lie_core_set_generation_policy()` from CLI options. | The core bench now uses the same loop option parser and sets both core policies before readiness. Its raw-token samples still have no chat template; reasoning is meaningful only for message input. | Compare matched policy values and input semantics. Raw-token success does not qualify server chat-template or reasoning behavior. |
| Multi-choice request | `server.c` submits one request with `lie_core_submit_choices_steering()`. | The bench samples multiple users as separate core submissions. | C2 separate jobs do not establish the behavior of one HTTP request with multiple choices. |
| State capture/restore | Server reaches prefix cache and SSD through `lie_core`. | The core suite exercises cache probes, but `--suite state` calls `lie_backend_open()` and `lie_sequence_state_*()` directly. | State-suite success is a provider codec result, not proof of shared-core cache lifecycle or serving behavior. |
| Raw numerical executor | Server never calls the provider sequence API directly. | `lie-executor-bench` calls `lie_backend_open()`, `lie_sequence_prefill()` and `lie_sequence_decode()` directly. | Keep this as a kernel/provider diagnostic; use the core suite for engine throughput claims. |

`worker.c` already performs final core admission validation, so the issue is
not two independent inference engines in the primary paths. It is different
client exposure, duplicated option translation and direct-provider suites that
can be mistaken for engine qualification.

| One authoritative place | What the clients may still do |
| --- | --- |
| `lie_core` owns model admission, scheduling, prefill/decode, MTP, vision, cache, cancellation, loop/completion policy and resource accounting. | Bench chooses a workload and records timings; HTTP parses JSON/SSE, manages sockets and renders errors/events. |
| One C17 configuration validator resolves defaults, capability combinations and resource bounds into a canonical `lie_core_options`/prefill/policy profile. | Each frontend parses its own CLI or wire syntax, then submits the same normalized profile. Frontend-only options such as ports or benchmark repetitions stay local. |
| One canonical `lie_core_request` admission and one job-event/confirmed-output contract. | HTTP converts Chat/Responses input through `lie_chat_core_request()`; bench supplies raw IDs or an explicit chat request. The difference must be recorded in the run identity, never silently treated as equivalent. |
| State/cache/MTP/vision probes that claim engine qualification use the core path. | Direct-provider probes remain available as low-level diagnostics and are labelled as such. |

Before changing a feature, record a client matrix: feature, common core entry
point, bench exposure, HTTP exposure, any deliberate protocol-only behavior and
the test that proves both reach the same engine implementation. The current
matrix needs an audit; this document does **not** claim complete parity. A
feature is implemented in the engine only when both clients can exercise it
where their input semantics permit it. Adding an HTTP-only fix or a bench-only
shortcut is not completion. Compare normalized options, physical input IDs,
confirmed output/state, cancellation and resource snapshots for matched cases;
compare HTTP framing separately.

## DRY and ACID in this codebase

Apply DRY to **authoritative rules**, not to unrelated code that happens to
look similar. One owner should define preparation-ticket retirement, numerical
completion publication and connection shutdown. The C17 core owns scheduling
and resource policy; the adapter only binds the backend and its borrowed state.
Keep separate validation at ownership boundaries: the core and adapter may
both check a generation because they protect different resources. Combining
those checks into one generic callback would weaken the contract.

ACID describes database transactions; it is not a source-style directive. A
useful **analogy** is a bounded inference transition:

- **Atomic visibility:** do not publish a successful frontier/output before
  device completion, preparation retirement and metadata claim have succeeded.
  The current execution path attempts this order in `gufo_execution.hpp` and
  `core_execution.c`; a source extraction must preserve it.
- **Consistency:** validate generation, frontier, capacity and ticket identity
  at the owner/adapter boundary; poison a failed backend rather than publish
  success from partial state.
- **Isolation:** retain one inference owner for model/sequence mutation. Metadata
  gates and cancellation latches must not hold a GPU step or a blocking wait.
- **Durability:** this applies to external run evidence, not every token in
  memory. Immutable hashed receipts record completed and failed windows.

There is no general rollback for a GPU command, cache write or Mini/Harbor side
effect. Cancellation must retire owned resources and preserve an error record.
Do not introduce database-style locks, allocation, callback dispatch or copying
per token to imitate ACID.

## Control checks and possible runtime cost

The code has several layers of checks. Their cost depends on frequency, not
on their line count. This is a source-level hypothesis, not a measured
explanation for the reported prefill or decode slowdown.

| Frequency | Observed path | Ownership decision |
| --- | --- | --- |
| Model admission | `core_owner.c` checks the preparation ABI and required methods before use. | Keep these one-time compatibility checks. They are outside the token loop. |
| Each owner turn | `core_owner.c` calls `preparation.progress()` and then `preparation.snapshot()` when no execution/probe is pending. The Qwen progress path drains/reaps row work and scans stage slots; describe reads stage and reader counters. The owner then snapshots SSD and copies cache/store info. | Profile call counts and host time first. If unchanged state is copied repeatedly, publish on revision/change or at a bounded observer interval while retaining progress for required I/O retirement. Do not confuse a progress operation with a passive metrics snapshot. |
| Each decode attempt | `core_decode.c` clears the decode frame, copies `lie_core_info` under the core gate, then locks/unlocks the gate for each of up to eight job slots. It evaluates each candidate's steering boundary twice. | Measure gate hold/wait time, scan count and frame size. A single short snapshot of candidate identities and policy could reduce repeated gates, but only after proving job lifetime and cancellation remain valid outside the lock. Cache a steering boundary within one owner turn if its inputs cannot change during that turn. |
| Each prefill chunk or device completion | Frontiers, ticket generations, row binding and completion gates are checked in core and backend adapter. | Keep independent checks that defend distinct ownership boundaries. Build one normalized per-chunk plan to avoid recomputing immutable geometry, but do not drop the final completion validation. |
| Each token/output event | Credit, stop, loop/reasoning and confirmed-output checks run in the decode/flow path. | Keep behavioral checks; measure CPU service time and event count. Only consolidate checks with identical inputs and lifetime. Never defer cancellation or output-credit enforcement solely to save a branch. |

Instrumentation should report calls and host nanoseconds per owner turn for
progress, accounting snapshot, gate acquisition, slot scan, request admission,
and response serialization. Compare ON/OFF on matched C1 inputs and report
prefill, decode and HTTP response latency separately. A change is promoted
only if the control state, confirmed IDs, cancellation and resource retirement
still match. The source inventory cannot by itself establish a speedup.

## Refactoring sequence

1. **Unify client admission and configuration.** Inventory the actual options
   and feature gates in `tools/core-bench.c`, `src/server.c` and the direct
   provider suites. Move common option validation/default resolution into C17
   engine code while leaving CLI/JSON parsing in the clients. Require matched
   profiles to reach the same `lie_core` path. Mark the direct-provider benches
   as diagnostics until their claimed feature has a core-path witness.
2. **C17 prefill owner, one extraction at a time.** Document the current
   preparation/continuation state transitions and identify the sole owner of
   each ticket. Extract pure chunk/lookahead planning and then the preparation
   admission/retirement block from `lie_owner_step()`. Keep `lie_job`, the
   scheduler and public ABI unchanged. Compare the current and extracted
   paths for cancellation before admission, during row I/O, during GPU work,
   after completion and on cache restore. This addresses the reactive code
   whose edits are currently hardest to review.
3. **HTTP ownership.** Move metrics and diagnostic serialization first because
   they do not own libuv handles. Then extract request admission and response
   formatting. Move transport lifetimes only after a private connection API
   states who frees each buffer, record, job and poll handle. Check identical
   response bytes, error codes, streaming order and cancellation at each slice.
4. **Retire the Gufo engine, responsibility by responsibility.** The existing
   C17 GGUF/file, tokenizer, model-host/load, Qwen forward-plan, sampler and
   session-control components are a starting point, not proof of an owned
   executor. First map every remaining Gufo `Model`, `Session`, reader,
   renderer, sampler, state and forward call to an owned contract and name the
   missing implementation. Then replace one path at a time while retaining the
   C ABI. The numerical/device boundary may remain C++/HIP. It must expose
   operations and buffers to the C owner without exporting an upstream
   `Model`/`Session` object or adding per-token virtual dispatch. Each slice
   removes its Gufo delegation from the selected request path. Only when no
   selected path needs it should the product stop including Gufo headers and
   linking the three upstream static libraries; keep a pristine comparator in
   separate test artifacts. This is the T1-to-T2 exit gate in `BACKEND.md`.
5. **Simplify build wiring and documentation after the source boundaries are
   stable.** Preserve historical evidence and its hashes. Do not rewrite
   frozen runners as part of a source refactor.

Each slice should be reviewable on its own. For changes to lifetime, parser or
metrics code, run focused CTest and ASan/UBSan as required by `AGENTS.md`.
Measure compile time and PP/TG separately, and require no regression in output,
state or resource retirement. This is a safeguard, not the reason to refactor.

## Secondary timing evidence and limits

Two recent `gufo.cpp` object rebuilds in `build/strix-halo/.ninja_log` took
3.20 and 3.26 seconds; the recorded `server.c` object build took about 0.77
seconds. `gufo.cpp` has 561 recorded Ninja dependencies. These samples show a
wide edit/rebuild dependency surface but cannot explain a multi-minute update
by themselves. An r11 original-Q2 C1 window took 244.90 seconds end to end:
171.53 seconds for the session, 1.10 seconds to five-FD release and another
72.27 seconds to its external receipt. Four model commands took 21.07, 20.67,
64.42 and 64.43 seconds. That is qualification work, not source complexity.
No controlled measurement yet attributes developer edit time to any one file.

## Engine-to-kernel wiring findings

The observed wiring risk is supported by source, not just by the number of
failed experiments. The review covers the checked-out source and retained
receipts on October 14; it does not rerun original-model experiments.

| Finding | Concrete evidence | Architectural correction |
| --- | --- | --- |
| Numerical defaults can differ between clients. | At committed CUDA head `9ae87c22`, the direct diagnostic enables `packed_joint_decode` with fused decode, but `src/cuda_qwen4exp_executor.c` omits the field from its initializer. Its own SP17 audit reopened the common-policy gate. The current uncommitted `src/qwen4exp_execution_policy.c` is a useful correction: both callers use one default/resolve function and a focused regression covers the missing selection. | Reuse that pattern at the common model-plan boundary, after its exact source is frozen and qualified. Do not promote the old head's claimed default parity or a later uncommitted fix as the same artifact. |
| A model's marketing quantization is not its tensor type. | GLM's retained KDA QKV r1 candidate failed its Q8-only binding. The actual catalog has Q4_K query/key and Q8_0 value weights. The corrected `src/models/glm53/prefill.inc:batch_kda_qkv_half()` explicitly accepts type 12/12/8 and different projection paths. The corrected r2 ran but had no demonstrated prefill benefit. | Select by bound tensor role/type/shape. Keep weight storage, activation type and accumulator type distinct. Validate static bindings when constructing the model plan instead of discovering a type mismatch in the first forward. |
| A build option can be enabled while a request reaches a fallback. | Q2's `qwen-residual-wmma-attention-edits.json` enables only heads24/KV2/d256/ratio4, bounded mask geometry and an end position at most16384. Outside those conditions the launcher returns false and retains the scalar F32 path. The include's introductory comment still describes a diagnostic-only origin while the recipe now injects it into a selected path. | Expose selected variant and reason at runtime. Align source comments with selected-path provenance. A previous 32K fixture or a WMMA-enabled build does not establish this recipe's 32K dispatch. |
| Build transformations are another implementation layer. | `cmake/provider/Source.cmake` composes many ordered JSON source edits and injects the residual include; `Build.cmake`, `Verify.cmake` and `BuildTarget.cmake` propagate identities/options independently. Existing hash checks protect source identity, but do not prove the requested model path launches. | Preserve those checks during migration. Move one operator family into an owned numerical target, with one typed declaration driving both dispatch and build metadata. Retire the corresponding source rewrite only after its caller migrates. |
| A shared-core name can hide a different revision. | GLM's `cmake/glm53/ExistingBench.cmake` imports `.deps/glm53-lie-bench-core`, verifies a frozen manifest, generates patched bench/worker files and replaces the `lie_core` worker source. It forces vision and runtime cache off for this composition. This is a reproducible benchmark composition, but not the current Q2 core or proof of the current server's feature parity. | Adapt the GLM provider to the canonical executor/state ABI, then link the actual shared core and both clients. Keep the frozen capsule as historical comparison evidence. Do not import its worker as a second product engine. |

The minimum proposed contract is a typed operation descriptor plus a resolved
plan: model family, tensor role, storage/activation/output/accumulation types,
layout/strides, phase, shape, backend architecture, workspace, variant ID and
fallback reason. Static resolution belongs to model admission; dynamic shape
resolution belongs to chunk/cohort planning. Launch functions consume that
plan and borrowed buffers through a narrow C ABI. Detailed profiling remains
opt-in, with no added device synchronization or per-token allocation required
just to identify the selected route.

Function pointers are appropriate for those coarse operations. They do not
repair missing type/shape contracts by themselves. Likewise, splitting a
kernel file without centralizing its selector leaves the original wiring
hazard in place. The [roadmap](REFACTORING-ROADMAP-2026-10-14.md#engine-to-kernel-contract)
makes this a prerequisite for further numerical integration.

## Cross-branch integration review

### Scope and method

The inventory covers 19 worktrees in this repository, plus local unmounted
branches not already contained in `develop`. It excludes DS4 and sibling
workspaces. Reference heads are `develop=60686141` and
`feature/q2-prefill-recovery=05f7374f`, with the Q2 working changes recorded
separately. Other owners' files and branch refs were not changed.

The local [inventory](validation/refactoring-review-2026-10-14/inventory.json)
records heads, merge bases, ancestry, changed paths and dirty source hashes.
[Merge previews](validation/refactoring-review-2026-10-14/merge-preview.json)
cover 38 source/target pairs: 15 are textually clean and 23 have conflicts.
They use `git merge-tree` with a temporary object directory and do not change
refs, indexes or worktrees. They compare committed trees only: none includes
the Q2 HTTP/reactive working changes, NPU pilot working changes, model-manager
working changes or CUDA's ongoing policy correction. A zero exit means no
text conflict, not a qualified product composition.

### Completed slices to integrate or reconcile first

| Slice and source | Reviewed completion boundary | Decision and remaining integration work |
| --- | --- | --- |
| Actuator discovery, `2e2ee4a9` (`feature/actuator-discovery-docs`) | A small existing correction replaces parallel name/path arrays with one route table and tests distinct prefill/monitor links. Current Q2 `src/http/actuator.c` still has 10 names and 11 paths, yielding `monitor -> /actuator/llm/prefill` and no `/monitor` discovery link. [Static witness](validation/refactoring-review-2026-10-14/actuator-discovery-observation.json). | **First integration candidate.** Port the correction to the newly extracted module and bring its focused assertions. Whole-branch previews conflict in shared documentation; retain current metric tests rather than copying their old fixed count. No source correction is applied by this review. |
| Startup YAML profiles, `56059b06` + `e6863361` (`feature/model-config-profiles`) | Committed C17 parser, recursive bounded path resolution, typed startup settings and configurable directory. The exact committed existing fixture now passes a fresh Debug probe, ASan/UBSan probe and ASan/UBSan probe against current Q2 dependent headers. | **Ready as the startup-loader slice.** Centralize application of the profile for bench and server; account for the libyaml dependency. Its clean merge into develop still conflicts with Q2's build/server changes. This does not accept runtime model switching. |
| Exact tool-argument history, `5d6eb848` (`feature/sampling-penalties`) | The branch has recorded host/renderer/API qualification. Its last commit is not a Q2 ancestor, yet 23 of the 25 source/build/test files touched by it are byte-identical in the current Q2 tree; only CMake and `core_input.c` differ. [Comparison](validation/refactoring-review-2026-10-14/tool-argument-overlap.json). | **Reconcile source/history rather than applying twice.** Preserve the already-present argument spans and ABI; inspect the two differing files. Product preview is largely compatible, but documentation conflicts. A branch label alone would incorrectly count this as wholly missing work. |
| Core queue timing, `ebe279cd` (`feature/strix-point-ud`) | A bounded monotonic admission-to-first-owner-step interval, separate from executor PP/TG, with recorded host/sanitizer coverage. Current Q2 has no `queue_admission_ms`/`queue_ns` implementation. | **Useful completed source to adapt next.** Move its hook into the extracted owner/job modules; do not restore the older monolithic worker. Update core snapshot, bench, JSON/SSE and validity semantics together. Merge previews have worker/build/bench conflicts. |
| Parametric memory, `b88cf73d` | Documentation of a future feature, with no runtime implementation. | **Ready as a backlog document**, after reconciling progress text; not model-memory support. |
| Qwen3.6 recipe, `b0dce521`, and Gemma recipe, `fc7dad79` | Qwen3.6 records completed conversion and layout/integrity audit, while runtime/quality remain open. Gemma records a bounded header-backed quantizer dry-run, not completed conversion or inference. | **Integrate only the accurately scoped offline tooling/docs.** Do not advertise a new supported engine/model. Gemma's conversion/quality work is not complete. No conversion or model hashing was repeated here. |

The [fresh YAML receipt](validation/refactoring-review-2026-10-14/profile-host-review.json)
retains all actual commands. The initial manual link probe omitted the cache
policy and RoPE objects; the original CMake already declares those dependencies.
The corrected probe passes without source edits. LeakSanitizer is disabled
under this environment's ptrace wrapper; AddressSanitizer and UBSan remain on.
This proves the parser fixture and current-header compatibility only, not a
complete HTTP merge or original-model behavior.

### Work held at the pre-merge review

| Branch/head | Current evidence or implementation | Why a whole product merge is premature; next usable slice |
| --- | --- | --- |
| `feature/glm53-dsa-decode-split` / `153f6baf` | Owned C17 GLM model/session plus HIP numerical ports; extensive original-model C1 performance receipts and several selected improvements. Many other variants regressed and remain OFF. | **Resolved after this snapshot:** merge `5e4e82bf` connects the GLM provider to the current executor/state ABI and the same C17 core for bench and server. The frozen benchmark worker is historical; selected profile and negative experiments are retained. The new composition still needs original-model/HTTP/quality qualification. The older GLM checkpoint branches are ancestors of this source head. |
| `feature/qwen38-antirez-dgxspark` / `9ae87c22` | Native CUDA executor, real C1/core and prefix-state evidence; a near256K progressive run is explicitly exploratory. `feature/dgx-spark` / `89eb38d9` is already an ancestor of this branch. | The committed SP17 policy mismatch remains relevant to that head. Its shared resolver is uncommitted; C2's retained first-prefill failure and SP12/quality gates remain open. The branch adds 5,348 changed files from its develop base and conflicts with Q2 in core/build/GGUF integration. Reuse the policy resolver and device ABI pattern after freezing them, then integrate the provider against the current common core. A clean merge into old develop does not close these gates. |
| `feature/model-config-profiles` working changes | Model catalog, manager leases, queued selection, drain/rollback and synthetic HTTP tests; untracked manager sources are outside the two committed startup-profile commits. | Successful switching between two distinct working original models is unqualified. The working server diff adds 882 lines and removes 23 at the inspected snapshot, reintroducing substantial lifecycle code into `server.c`. Extract manager and request-lease ownership through the planned HTTP/core interfaces before integration. Do not label the clean committed head as including these changes. |
| `feature/npu-compact-roadmap` / `36b38af7` | C17 compact lifecycle, cancellation and YAML policy; original NPU preservation diagnostics exist. The later statement diagnostic removes two of five irrelevant groups while preserving all 18 necessary groups in that set. | Production remains disabled. Coherent provider build, real destination-tokenizer/GPU+NPU HTTP coexistence and downstream task quality remain open. Core/HTTP lifecycle conflicts must be reconciled; integrate bounded history/service primitives separately, preserving model-specific decision semantics. |
| `feature/gufo-npu-prefill` / `7feae956` plus working changes | The committed head is a pilot plan. Working files contain the actual integration and a 28-request Point curve: no NPU work at2K, NPU prefill events from4K, modest mixed performance and differing OFF/ON IDs beyond2K. | The measured implementation is uncommitted; original-model HTTP/NPU and task quality are not qualified. One append-only console hash mismatch remains explicitly recorded in its collection. Keep this optional pilot separate from the owned C17 engine work and require an exact source/evidence binding before integration. |
| `feature/q2-prefill-recovery` / `05f7374f` plus working changes | Residual attention evidence, C17/reactive development and the first HTTP split; user-selected lookahead ON test baseline. | Many implemented changes and validation files are not in HEAD. Full Gufo retirement, complete common HTTP lifecycle and broader reactive fault/resource/task gates are open. Freeze reviewable source slices before merging other branches into this worktree; do not represent HEAD or one host pass as the complete working product. |

### Already present, historical or auxiliary branches

| Branch/group | Disposition |
| --- | --- |
| `feature/antirez-compat-audit`, `feature/integrate-antirez-qwen` | Heads are already ancestors of develop. No additional feature merge is needed. |
| `feature/perf-diagnosis`, `feature/cache-token-identity` | Heads are already ancestors of Q2 recovery. Preserve their evidence, but integrate one reviewed descendant chain rather than treating them as independent new features. Older F32/default choices must not overwrite the selected residual/reactive baseline. |
| `feature/dgx-spark` and the nine older GLM model/checkpoint refs | Already contained in the respective newer CUDA or GLM branch. They are historical comparison points, not additional independent deliveries. |
| `feature/pi-dynamic-discovery` / `cec2f872` | Optional Pi client integration with recorded tests and an earlier model/tool round trip; textual previews are clean. It is independent of the engine refactor. Reconcile the evolving catalog/capability schema before recommending it as complete current discovery. Its response-size check runs after `response.text()`, so it is not a bound on network-read allocation; that needs correction if a bounded catalog read is promised. No Pi tests were rerun in this review. |
| `feature/eval-yaml` / `b6198315` | Design document only, with clean textual previews. Keep it as an optional evaluation backlog; it does not implement a YAML evaluator or solve engine complexity. |
| `feature/reactive-completion-plan`, `feature/reactive-sequence-policy`, `feature/terminal-bench-lite` | Historical plans/diagnostics and older code/report deltas need per-change reconciliation with the current reactive roadmap. Preserve their evidence without replacing current status, thermal policy or server/core source wholesale. Git non-ancestry alone does not prove their fixes are absent. |
| `feature/initial-runtime` / `7f947d39` | Only two old documentation commits remain outside develop; recover any still-relevant pin/reference text individually. Do not merge its old live coordination statements. |
| `gh-pages` / `13b78db2` | Independent publication history with no common merge base with develop. Keep it outside source integration. This audit performs no publication. |

The practical integration unit is a completed functional change, not a clean
worktree or a count of benchmark passes. Before accepting each slice, bind its
source, shared ABI, enabled profile and evidence to the same revision. Keep
documentation-only completion, CPU contracts, numerical correctness, measured
performance and task quality as distinct claims. Most observed merge conflicts
concentrate in `server.c`, core/worker contracts, CMake, shared headers and
progress/coordination documents: these are precisely the ownership boundaries
the refactoring roadmap must narrow.
