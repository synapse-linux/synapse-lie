<!-- SPDX-License-Identifier: MIT -->
# Reactive execution inside pure inference — investigation, not a speed claim

## October 19, 2026 — map/reduce and synchronization boundary

The current source audit separates host scheduling from GPU synchronization.
`src/worker.c` has one device-owner worker. It collects retained preparation,
schedules available work and waits only after a turn makes no progress.
`src/core_owner_wait.c` waits on existing work, preparation, store and flow FDs
using `poll`, rather than periodically spinning. `src/row_reader.c` distributes
read batches over a fixed pool, decreases each request's outstanding count and
publishes one completion when that count reaches zero. Its ordinary `collect`
is nonblocking; explicit `wait` is a separate API. This already provides a
map/completion pattern. The source audit does not show that fewer host threads
would accelerate C1; reducing readers could delay data readiness instead.

Device block barriers are a separate dependency. The ordinary HC F32/F16
combine maps chunks to lanes, reduces partial sums within each wave, then uses
one block barrier before reading all eight wave partials. The reactive owner
cannot replace that barrier: it orders memory accesses inside a running kernel.
A separate reduce kernel would introduce a launch and intermediate traffic;
neither that split nor fewer barriers is inherently faster.

The R68/R69 diagnostic keeps this required barrier and assigns the four final
scales to four lanes per wave, followed by four wave broadcasts. It removes
duplicated final arithmetic without changing the reduction order. Static code
uses 65 versus 84 VGPRs, with the same 128-byte LDS, zero private scratch and
one block barrier; all 17 existing HC kernels retain their encoded bodies and
resources. This is not a measured occupancy or model-speed claim. CPU contract
and sanitizer checks pass. R68's finite-sentinel fixture failure is retained;
R69 changes output poison to NaN and reuses the exact numerical object.
Qualification and timing are recorded in
`evidence/q2-ar-prefill-recovery-20261019/r69-hc-wave-scale-nan/REPORT.md`.
R69 now passes the complete local replay and improves component latency
1.716299 to 1.694306 ms (-1.281409%, six of six improving pairs). R70
integrates this only in gfx1151 ordinary N2048 prefill, preserving native
decode and other-shape fallbacks. R71 completes48 original-model jobs with matching output/cache witnesses,
but large PP timing variation also affects the unchanged R45 third arm.
R72 verifies48selected prefill calls and zero decode calls; HC trace time
is72.416468→72.019362ms in one diagnostic pair. The component-positive
prefill default is retained without claiming a stable whole-model speedup.
A full rebuild changes two unrelated DenseF16 instruction schedules and ten
routed-table addresses, so the same-source native-HC control is essential
for attributing the HC change. No reactive-thread speedup is inferred.

The user asks whether reactive execution can improve **model inference itself**,
not only networking, multi-agent scheduling or responsiveness. This is a separate
experimental track feeding the requirement-driven [backend evolution](BACKEND.md).
A first direct-ABI C1 timing baseline is recorded separately in
[C1-BASELINE.md](archive/C1-BASELINE.md). The C readiness/credit dispatcher now drives scalar or native batch decode
from both worker and benchmark. Numerical kernels and their synchronization
are unchanged; an internal-forward optimization or profiler-derived speedup
is not established. The later
[Strix Point three-arm result](STRIX-POINT-BENCHMARK-RESULT.md#concurrent-161-lie-reactive-direct-gufo-and-lie-serial)
confirms C2–C8 native batch dispatch and a C8 decode gain over serial on
`gfx1150`, with matched frontiers; it does not change the C1 conclusion.

A later [direct C-core original-weight gate on Strix Point](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#direct-reactive-core-and-q8-vision-gates)
tests output-credit behavior without HTTP: one job keeps a borrowed text loan
and receives no replacement credit while a peer finishes, then the held job
cancels. The r5 AR and 8K MTP runs pass full-byte loan stability and
completion/cancellation counters; the latter drafts 100 tokens and accepts
64. A short MTP run with zero accepted drafts fails its stricter gate and is
retained. This establishes bounded ready-row progress on the tested GPU path;
it does not measure an internal-forward speedup or replace the matched
reactive-versus-serial performance experiments below.

The later [cold served HTTP Point comparison](benchmarks/2026-10-04/strix-point/http-depth/README.md)
adds two full-prefill C1 measurements per engine and mode at 8K, 32K, 128K
and near 256K. LIE and independently served official Gufo follow almost the
same AR prefill curve: 484.214/476.398 token/s at 8K and 386.128/384.685
at near 256K. MTP changes decode according to accepted drafts, but does not
make long-context prefill constant; at near 256K its faster decode accompanies
about eight seconds *higher* total wall time in both engines. This is evidence
about the C1 serving path, not an A/B of reactive dispatch switched on/off
inside one identical executor. It neither proves an internal reactive speedup
nor blames the C17 flow for the shared high-context decline. The separate
[4K multi-client HTTP campaign](benchmarks/2026-10-04/strix-point/http-multi/README.md)
measures C1–C8 serving throughput and must not be conflated with this C1
prefill curve.

## Completion plan — source audit of develop, October 9, 2026

This plan audits `develop` at `9e793a64`. It changes documentation only, on
`feature/reactive-completion-plan`; it does not replace the runtime executing
Core-19. The [source receipt](development/validation/reactive-source-audit-2026-10-09.json)
records the audited files and verifies five consulted pristine Gufo files
against the independently pinned source inventory. Source inspection identifies
dependencies and candidate changes; it does not measure GPU idle time or prove
that a synchronization is redundant.

**Present boundary:** reactive demand and ready-row scheduling reach the shared
C core and native AR/MTP batch dispatch. GPU forwards, prefix transfers and
model preparation still complete synchronously on the device owner. The owner
clarifies that the destination is **one owned LIE C17 engine for both the models
currently run through Gufo and the models from the Antirez paths**. Gufo's
Model/Session/Executor must disappear from the final product execution path.
The next architecture work extracts that control into LIE, then completes its
dependency, completion and resource ownership. Building a permanently reactive
wrapper around Gufo would not satisfy this requirement.

### One engine, model families and numerical devices

| Boundary | Final responsibility |
|---|---|
| Shared C17 core | One request/session lifecycle, readiness scheduler, execution-plan runner, demand, batching policy, resource reservations, prefix-cache policy, RAM/SSD lifecycle, sampling/constraints, MTP/vision scheduling and metrics. HTTP, bench, chat and eval all use this core. |
| Owned C17 model-family module | Weight/layout binding, tokenizer/template semantics, layer topology, attention/recurrent state layout, RoPE and model-specific MTP/vision/math. It describes operations to the shared executor; it does not introduce another scheduler, cache policy or serving engine. |
| Narrow numerical device interface | Allocate/copy/execute/complete GPU operations, with opaque C handles and owned tensor descriptors. ROCm/CUDA details and any transitional HIP/C++ kernels remain behind this boundary. Model control does not depend on Gufo classes or headers. |
| Client adapters | HTTP JSON/SSE or direct client presentation. They submit normalized core requests and consume core events; they do not own inference policy. |

Gufo and Antirez identify implementation origins, not two selectable final engines.
Resolve the actual architecture/weight format to an owned model-family module
and the hardware to a numerical device. Share a family module only when its
semantics match; distinct attention or recurrent equations require distinct
model operations. Model-neutral state/cache contracts retain family-specific
layouts and complete continuation state rather than forcing every model into
Qwen's layout. DS4 source and the other owners' branches remain untouched.
Permitted upstream numerical ports retain their provenance/licenses and move
into selected device components; copying or renaming a whole C++ executor is
not the C17 ownership transition.

### Observed gaps and their consequences

| Source boundary | Current behavior | Consequence to address |
|---|---|---|
| `src/server.c`, `src/flow.c`, `src/core_events.c` | Write callbacks return loans and credits; terminal events wait for retirement | Preserve this ownership and ordering when device completion becomes asynchronous. Semantic tool events already exist; the older full-turn tool buffer is historical, not the current general contract. |
| `src/worker.c`: `work`, `step`, `decode_ready` | A sweep executes up to one synchronous prefill chunk for every active job before collecting decode rows | With several long prompts, ready decode can wait for several chunks. Scan order is not a latency or fairness guarantee. |
| `src/worker.c`: preparation in `step` | Template rendering, tokenization, constraints and vision preparation run on the device owner | CPU-only preparation can delay dispatch. Vision preparation may also execute the GPU projector, so the whole operation cannot move to a CPU pool unchanged. |
| `src/inference.c`: `lie_inference_run` | Reserves confirmed-output capacity, then waits for scalar/native AR or MTP completion | Backpressured rows do not consume decode work, but the owner cannot react to another device completion during the call. |
| `include/lie/executor.h`, `adapters/gufo.cpp` | Owner-thread ABI; successful return means completed work, including sampling/frontier confirmation | A future or callback around `DecodeStep` would preserve a blocking forward. Real async execution needs an additive contract and a split inside the provider. |
| `src/prefix_cache.c`, `src/worker.c`: `cache_step`, `ssd_collect` | RAM capture/restore and compression run on the owner; SSD file I/O already has one independent bounded worker | File I/O is asynchronous; GPU state transfer and host packing can still delay peers. Preserve the DS4 payload and cache identity. |
| Pinned Gufo executor/batch | Compute stream, scratch, pinned staging, mutable selected-logit views and batch descriptors are shared | Independent sequences do not automatically permit overlapping forwards. Completion must protect every shared buffer and host view. |

Two upstream details constrain the implementation. The
[MoE route path](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/src/models/qwen38_flash_next/kernels/rocm/executor.cpp#L1519)
already queues shared-expert work after downloading routing counts and waits on
a precise event before CPU dispatch preparation. The
[batch path](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/src/models/qwen38_flash_next/kernels/rocm/batch.cpp#L949)
drains its stream before updating positions or reusing descriptors. Its
[resource declarations](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/src/models/qwen38_flash_next/kernels/rocm/executor.hpp#L488)
make this sharing explicit. The same executor already captures/replays some
decode graphs and splits a PLE prefix/suffix to defer an existing wait.
Additional events, graphs or streams must target a demonstrated remaining gap.

### Ordered implementation slices

Each slice is a separate reviewable change from `develop`. All policy and
contracts belong to C17 `lie_core`, used by server, bench and future clients;
HIP/provider types stay behind the device adapter. Ownership of model control
precedes the complete internal async implementation. The synchronous qualified
path remains an explicit migration control and independent upstream reference;
it is not the destination architecture. A failed operation poisons the instance
and must never silently retry through another engine.

| Slice | Implementation | Completion gate |
|---|---|---|
| R0 — observe completed work | Add bounded, opt-in owner traces for queue/ready time, preparation, prefill, decode, state transfers, submission/completion, output-credit stalls and resource retention. Record batch membership and thread roles. | Existing outputs and counters remain unchanged. Trace overflow is explicit; disabled tracing has no per-token allocation. Separate profiled diagnosis from unprofiled timing. |
| R1 — schedule prefill and decode fairly | Extract an explicit ready-work policy from the fixed sweep. Dispatch existing ready decode immediately, admit at most one prefill chunk before reconsidering it, rotate prefill jobs and guarantee prefill service under sustained decode. Bound cache/preparation work at safe frontiers too. | Deterministic order, no starvation or lost wakeup; C1 has no peer-collection delay. Mixed short/long arrivals improve the selected latency objective without hiding throughput cost. |
| R2 — own model/session execution in C17 | Introduce owned model/session descriptors, weight binding, family execution plans and a shared C17 runner over narrow GPU operations. Port the current Qwen path incrementally: preparation/binding, state/frontiers, forward/layer control, scalar/native batch, then extended state. Reuse existing C17 sampling, grammar, state/cache and numerical ports. Initially keep completed synchronous execution. | Each slice passes original-weight frontiers and continuation. The admitted owned path no longer calls Gufo Model/Session/Executor; no whole-engine Gufo archive is required for it. No CPU model forward. |
| R3 — add real async execution to the owned runner | Add device capability discovery and a C submit/collect/retire ticket contract with bounded retained resources. Split numerical submission from owner confirmation for AR and prefill and qualify event-to-owner wakeups. Preserve the existing completed-return ABI for migration clients; start with one compute batch in flight. | CPU pending/delayed/stale-ticket, cancellation, partial-failure and drain checks pass under CTest/ASan/UBSan. Original-weight logits, IDs, state/restore and continuation match the declared control. The owner processes other ready messages while compute is in flight. A future around a blocking forward does not pass. |
| R4 — pipeline preparation and cache work | Define a thread-safe immutable CPU preparation context; move only CPU work to a small bounded pool. Separate completed GPU capture/restore from CPU packing and existing SSD I/O. Preserve cache formats and semantic scope. | No provider entry from an unqualified thread, mutable-session race or uncapped staging. Slow I/O/cancellation cannot corrupt a held loan or block an unrelated ready row indefinitely. |
| R5 — complete model-neutral region readiness | Expose coarse execution regions and their read/write dependencies: staging, attention/recurrent update, MoE routing/shared/routed branches, residual joins and final logits. Reuse fused kernels and graph replay where valid. Complete MTP verification/rollback, vision and steering in the owned runner. Exercise an Antirez-origin family through the same core contracts with its owner's implementation. | Every region has explicit liveness/completion. No premature state/scratch/descriptor reuse. Both model paths use the same scheduler, resource accounting and cache lifecycle. AR/MTP/vision and supported combinations pass before overlap is enabled. |
| R6 — qualify and retire the Gufo engine dependency | Compare identical completed work using serial scalar, native batching without the new policy, and the owned reactive runner. Isolate internal async changes, then remove the transitional whole-engine adapter and its canonical build dependency after feature/state/performance parity. | Publish C1, concurrency, serving, memory and thread costs separately. The final product builds/runs without Gufo engine source, headers or archives; upstream is an independent comparator only. Select additional overlap where measured benefit justifies overhead. |

R0/R1 and the R2 C17 contracts/fixtures can be developed while Core-19 runs. Hardware
profiling, remote compilation and GPU gates require a subsequent independently
admitted window. R4's pure CPU contract can be developed alongside R2, but its
GPU lifetime changes depend on R3. Multi-stream overlap depends on R5 resource
isolation and device evidence; it is not required to complete R1/R3. No extra
async controller is built into Gufo as the long-term implementation.

The `feature/reactive-core-inference` implementation begins **R0 plus R1** with
the shared C17 scheduler policy and bounded opt-in traces. FAIR reconsiders
ready decode between rotated active owner actions; queued admission remains
FIFO, and full cache restores trigger readiness reconsideration. SWEEP retains the historical
control. Deterministic fixtures distinguish mixed-arrival order and exercise
batch records, cancellation and failed frontiers. Preparation/cache remain
synchronous and can share an action; ready-time/resource/GPU-event observation
and matched original-weight latency/cost acceptance remain open. This addresses
an observed ordering limit without rewriting numerical kernels.
Prefill native batching is a separate provider capability and experiment; R1
does not pretend interleaved scalar chunks are a fused prefill batch.

R2 needs explicit replacement boundaries, not one large undifferentiated port:
owned tensor/model metadata and binding; owned sequence/frontier and complete
state; owned layer-plan runner; owned scalar/native-batch finalization; owned
MTP/vision/steering continuation. For each boundary, record what still invokes
upstream and remove that dependency only after its replacement gate passes.
The first model-family slice extracts Qwen text rendering into C17. Exact
bytes/refusals pass 919 cases against independently pinned pristine source,
normally and under unsuppressed sanitizers. The adapter binding compiles as
CPU-only objects in both ON and OFF configurations. This does not yet own
tokenization, multimodal rendering, model/session state or layer control, and
does not establish original-weight numerical or performance parity. The
[slice receipt](development/validation/c17-qwen-chat-host-2026-10-09.json)
records these boundaries and actual commands.
Selected numerical kernels can remain a narrow disclosed transitional component
under the existing policy. Full C++ source/toolchain removal is an additional
required gate in [BACKEND.md](BACKEND.md#c17-milestone-and-complete-c-removal),
and cannot be claimed from a C ABI or removal of the whole Gufo controller.

The next local R2 slice extracts cumulative physical-prefix validation,
scalar/batch admission, cancelled-row compaction and completed AR/MTP frontier
checks into `lie_sequence_policy`, a C17 library shared with `lie_inference`.
The adapter supplies copied neutral frontiers and retains the same numerical
calls. C1/C2/C4/C8 control fixtures, reasoning/HTTP regressions and sanitizers
pass without GPU use. Session storage and numerical operations still belong to
the provider; this is not R2 completion or a repair of the optimized Q2 C2 drift.
The next local increment also checks completed prefill position, retained token
count, model/sequence identity and geometry before publishing success. A completed
but cancelled operation retains its numerical frontier and reports cancellation;
malformed completion fails the backend. The inference dispatcher now rejects an
absent row array or impossible cohort size before reading rows. Focused sanitized
frontier, core and HTTP controls pass; these checks neither add device asynchrony
nor repair the outstanding optimized-provider C2 divergence.
Original-weight checks are deferred while the frozen Core-19 runtime runs.

### Next-chunk prefetch in the shared core

**Row planning and I/O are implemented locally; core/GPU overlap remains open.** Roadmap
[G4/G5](BACKEND.md#gufo-improvements-to-integrate) incorporate the next-chunk
reader and boundary corrections from Gufo
[#470](https://github.com/gufo-org/gufo/pull/470), at audited main `a41e88da`.
While the GPU computes prompt chunk N, the reader prepares the n-gram weight
rows for the already-known prompt chunk N+1. This overlaps independent work;
it does not require speculative output tokens or CPU model forward.

The local C17 slice now provides immutable n-gram plans, exact BF16/IQ4_NL row
expansion and a bounded resident reader with demand/prefetch priority, generation
tickets and eventfd completion. The production binding and independent pristine
oracle pass [CPU controls](development/validation/ngram-reader-host-2026-10-10.json).
Those initial held-read fixtures prove that another I/O request can complete.
The later owner and lookahead integration below connects this readiness to core
scheduling. Live history is still committed only by the numerical call site.

The subsequent [staging slice](development/validation/row-stage-host-2026-10-10.json)
retains two copied row plans in C17, independently of executor scratch. It checks
caller-supplied model/sequence/generation/revision/frontier keys and exact rows
at claim. A discarded plan remains charged until its issued I/O retires. The
private binding can copy an explicitly selected ready plan into the existing
pinned executor buffer; required reads keep their own admission slot. This
consumer is CPU-tested. The Qwen integration below supplies authoritative
keys, current-chunk wakeups and one bounded future plan. Sequence changes
invalidate those keys before a stale plan can be selected.

The owner integration must also preserve the canonical PP ledger: moving demand
reads outside `lie_sequence_prefill` cannot silently remove their exposed wait
from the reported prefill scope. Track prepared/consumed/discarded bytes and I/O
wait separately, and do not add overlapping preparation and GPU intervals.
The core and the planned phased corpus-walk probe must use the same timing
contract. GPU execution remains synchronous until the separate R3 submission/
completion boundary is qualified.

The internal C17 `work_clock` ledger supplies a tested prerequisite for that
contract: bounded, domain/serial-tagged active intervals; individual elapsed
times; and the union of overlapping intervals counted once. Failed and
cancelled work retain their time, and invalid samples/overflow cannot become
valid measurements. Read-only snapshots do not advance or reset the ledger.
An independent unit-cell coverage oracle and serial-throughput parity pass
[host checks](development/validation/work-clock-host-2026-10-10.json).
The inference owner now uses it for the optional
[preparation capability](reference/ABI.md#owner-preparation-abi-3), tested with
synthetic eventfd completions. Pending preparation permits peer progress;
cancelled reads retain storage until retirement, including late I/O failures.
Its wall-time union must **not** replace the serial service-time
sum in `diagnostics_service`: an I/O interval may span other jobs' compute.
The owner must publish preparation wait, numerical service and their overlap
as distinct observations before a model enables the prepared path. Core cohort
union and serial call service are now distinct. The model binding below adds
per-read observed wait and staging byte accounting. This also
prevents a faster-looking PP value caused only by moving reads outside a call.

The [Qwen preparation binding](development/validation/qwen-preparation-host-2026-10-10.json)
now connects the actual n-gram reader to this owner capability. C17 owns bounded
plans, copied physical IDs/history, authoritative sequence identity and retirement.
The private consumer keeps its pinned address and numerical forward. Pending
reads allow peer dispatch; no additional inference owner or per-request thread
is created. Preparation info ABI 1 publishes read/byte/memory accounting to direct
clients and the server from the same core snapshot. Observed read wait includes
planning and owner dispatch delay, can overlap compute, and must not be added
to the cohort union or serial call service.

The host gate covers the real private row consumer, pristine byte oracles,
held reads, exact token checks despite hash collisions, stale restore identities,
cancellation and late errors. The provider reservation must fit bounded reader
and stage limits before enabling the capability. GPU/model quality and cost,
including the additional staging copy, remain unmeasured.

Preparation ABI 3 adds a next-chunk hint issued by the core after the current
chunk is ready and before its numerical call. The C17 manager derives the
future history from the copied parent's expected tail and retains revision + 1
without changing live state. Only one chunk may be ahead. An exact next demand
promotes it after successful parent confirmation and release; no repeated
planning/read is needed. Current peer demands take priority. Immediate cache
and steering boundaries suppress the hint; later mutations invalidate it.
Cancelled or failed parents discard dependent plans but keep issued buffers
until I/O completion, including late errors.

The hinted read is included in preparation bytes/wait/storage, but does not
open a second timed phase. The next demanded phase starts at submit/promotion;
remaining I/O wait is included, and overlap with the preceding phase is not
summed twice. [CPU controls](development/validation/qwen-lookahead-host-2026-10-10.json)
cover chained promotion, immutable chunk settings, pending peer priority,
cache boundaries, restored identities, parent failure and cancellation.
The production row consumer also checks two chunks with order-3/EOS history.
No GPU speedup or original-model parity is established by these controls.

Default corpus-walk still calls the backend directly; only `--suite core`
exercises this owner path. Its future phased core migration remains open.

The upstream implementation retains blocking `WaitRead()`/`FinishPrefetch()`
joins. Current LIE numerical `lie_sequence_prefill()` also returns after GPU
completion. Its prepared rows are already ready at bind; the shared owner can
dispatch other ready jobs while waiting for row I/O. This completes the CPU
readiness path, while asynchronous device submission/completion remains R3.

| Responsibility | Contract |
| --- | --- |
| Model planning | Produce an immutable, bounded row-read plan from physical tokens and n-gram history. Bind weight identity and required output geometry; do not mutate live sequence history when speculation starts. |
| Core admission | Reserve staging bytes and a ticket before reads begin. Start with one bounded next-chunk buffer per admitted executor operation and one compute batch in flight. No per-request thread creation or unbounded read-ahead. |
| I/O completion | A shared, bounded pool posts completion to the core wakeup queue. Readers perform I/O and byte preparation only. Model execution, state mutation and GPU submission remain with the single inference owner. |
| Consumption | Claim rows only when tokens, history, weight identity and ticket generation match. A late prefetch makes that job pending; unrelated ready work can progress. An absent hint uses normal current-chunk preparation; an accepted mismatched plan is rejected. Providers without the capability retain their synchronous path. |
| Cancellation and restore | Invalidate the claim on cancellation, rewind, restore or model replacement. Retain buffers until in-flight reads and device consumers retire; discard stale completions without changing current state. |
| Budget and fairness | Demand reads take precedence over optional lookahead. Preserve decode progress and runtime chunk changes. A cache hit or changed next chunk must not leave a speculative buffer indefinitely charged. |

The C17 reader retains the pinned baseline default: at most **32** readers,
bounded by online CPUs, with explicit C API configuration and 8 MiB encoded
cache. The audited main changes cache capacity to 128 MiB; that tuning is not
silently imported. For the integrated Halo experiment keep **32**, and expose
any later tuning as an engine policy shared by direct clients and HTTP. The
128-reader figure in the original PR prose is superseded by its merged source;
DGX's separate SSD participant count is not a Halo default. Worker count,
request concurrency and GPU batch width are distinct observations.

Acceptance is layered:

- CPU CTest and ASan/UBSan: delayed/failed reads, bounded admission, reused and
  stale tickets, cancellation/restore, runtime chunk changes, interleaved
  sessions, shutdown and exactly-once buffer retirement. Use deterministic
  fixtures, not timing sleeps, to prove the owner can service another event.
- Original weights: identical input IDs, required rows, full logits and output
  IDs with prefetch on/off, including tails and the dense/sparse attention
  boundary. Preserve RAM/SSD state and the complete optimized Q2 provider.
  C2/C4 acceptance depends on resolving the known provider parity failure.
- Matched performance: separate cold/warm I/O, useful and discarded prefetched
  bytes, exposed data waits, peak staging, owner delay and mixed-request latency.
  PP/TG use the existing completed-work ledger; overlapping I/O and GPU intervals
  are not added together. Qualify 2048/4096 chunks only after numerical boundary
  checks, and retain per-model regressions even if another workload improves.

### Proposed completion and resource contract

Names below describe semantics, not APIs or options already implemented.

```mermaid
flowchart LR
  Input[Copied core request] --> Prepare[Bounded preparation]
  Prepare --> Ready[Ready policy in C17]
  Credit[Output demand and capacity] --> Ready
  Budget[State and workspace budget] --> Ready
  Ready --> Submit[Device submission ticket]
  Submit --> Device[GPU execution regions]
  Device --> Complete[Completion message]
  Complete --> Confirm[Validate frontier and confirm state]
  Confirm --> Publish[Commit confirmed output loan]
  Publish --> Client[HTTP or direct core client]
  Client --> Credit
  Confirm --> Retire[Retire operation resources]
  Retire --> Budget
```

Ticket states are `reserved -> submitted -> completed -> confirmed -> retired`;
publication or suppression occurs after confirmation. Cancellation before
submission prevents device work; cancellation after submission suppresses output
and retains resources until completion and retirement. It does not preempt a
running kernel. Physical work completed after cancellation remains observable.

Tickets bind instance epoch, sequence generation, batch membership, starting
frontier, expected limits and all operation references. Collection is exactly
once. Partial or malformed results publish no unconfirmed row and poison the
affected shared executor, preserving its actual failure. Completion and borrowed
output loans are separate lifetimes; closing a sequence waits for both to retire.
MTP publishes only verified target tokens and preserves RNG/history, grammar,
accepted-frontier and rejected-draft rollback semantics.

Begin with one compute stream and one outstanding shared-scratch operation.
This permits host/control overlap, not simultaneous independent GPU forwards.
The device owner alone submits and mutates model/session state. First evaluate
a single completion waiter allowed to wait on retained provider events only;
it posts immutable results and never runs model forward, restores state or frees
the event. This thread-role exception must be explicit in the new contract.
HIP provides recorded-event completion and stream dependencies; an event must
be recorded before its completion result is meaningful, and reused only after
its ticket retires. [HIP event documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/event_management.html).

A host callback is an alternative to qualify, not an automatic improvement:
HIP stream callbacks delay later work in their stream until the callback returns.
Use notification only, without inference, blocking I/O or application callbacks.
For independent GPU regions, use event dependencies rather than replacing every
wait with a global barrier. [HIP stream documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/stream_management.html).
The queue is authoritative and wakeups may coalesce. libuv already documents
coalesced async notifications; the HTTP loop remains a consumer of core events,
not the device scheduler. [libuv async documentation](https://docs.libuv.org/en/v1.x/async.html).

Budget retained weights, session/recurrent/KV state, speculative rollback,
workspace, mapped descriptors, CPU preparation, cache payloads, transfer staging
and output loans. Shared-memory host/device aliases represent one physical
allocation. Admission needs provider estimates validated against measured peaks;
free RAM or GTT aperture alone does not establish fit. Refuse new work before
mutation if its resource reservation cannot be acquired.

Keep `--prefill-chunk` as the existing engine option, bounded by reserved
capacity. Its current setter applies to newly admitted jobs; queued/in-flight
jobs retain their recorded configuration and cache scope. A future adaptive
slice policy must explicitly version any change in physical partitioning and
cache compatibility. A time budget can reconsider work only after completion;
it cannot promise to interrupt an oversized chunk or running kernel.

### Qualification and performance acceptance

**Preserving the performance of both model paths is mandatory.** Qualify every
ported slice against each model's current qualified implementation, on the same
platform; one model's gain cannot offset another model's regression. Preserve
weights/quantization, mathematical work, kernel precision and existing fast
paths, including native batching, graph replay and greedy selection where
supported. Model loading and state-cache restore need their own matched timing,
in addition to PP/TG, concurrency and serving latency. Do not conceal transfer,
preparation or cache overhead by moving it outside the selected total boundary.

C17 is the ownership/language requirement; a source-language change is not
performance evidence. Target measured avoidable allocations, copies, host
dispatch overhead and dependency stalls. Keep efficient numerical paths until
their replacements pass both correctness and matched performance. An optional
overlap optimization can be rejected independently while the owned C17 engine
continues toward full feature/performance parity.

| Gate | Required workload and evidence |
|---|---|
| CPU contract | Zero credit, held output, coalesced wakeups, full queues, malformed/duplicate completions, cancel before/after submission, poisoned batches, delayed cache I/O, fairness under repeated arrivals and close with retained tickets. Focused CTest and ASan/UBSan; synthetic checks remain labeled NOT-INFERENCE. |
| GPU correctness | Original Q2 and UD-Q4 AR first, then supported MTP and vision combinations. Full finite logits, physical input/output IDs, positions, recurrent/KV state, sampling/RNG/grammar state, chunk tails, capture/restore and continuation. Scheduling-only changes require the declared exact control; numerical changes need a separate predeclared tolerance. |
| Isolate batching | C1/C2/C4/C8 with identical prompts and a fixed-membership native-batch control. Serial versus batched throughput alone cannot identify the contribution of reactive scheduling. |
| Serving fairness | Long prefill arriving during short decode; sustained decoders plus a new prompt; short jobs behind long arrivals; one held-credit consumer while a peer completes; cancellation/deadline during every owner phase. Test direct core and HTTP with the same requests. |
| Context scaling | Cold physical PP at 8K/32K/128K/near-256K, then 512K/768K/near-1M only where the frozen model/platform configuration passes fit and correctness. Test cache hits separately. Existing recall results do not qualify a new async executor. |
| Cost and latency | Completed PP/TG and common-window output throughput; queue/ready delay, p50/p95/p99 TTFT and inter-token gaps, prefill starvation, batch occupancy, credit stalls, submit/completion delay and peak retained/staging bytes. Include CPU, GPU and SSD temperature observations plus established guards. |

Freeze settings, run order, repetitions, warmup, EOS/output budgets and timing
boundaries before admission. Use paired/interleaved unprofiled measurements and
report variability, all failures and actual completed work. Measure baseline
variability before fixing per-model non-regression bounds and a fairness
objective. Require parity within those declared measurement bounds; a material
regression blocks replacement. The old 5% C1 gate is historical and is not
permission to accept a 5% slowdown in either model's owned replacement.
If a latency target is missed because one nonpreemptible chunk is too long,
report it and evaluate smaller chunks with their real throughput/cache costs.
Keep the previous path when the evidence fails the selected gate.

Thread count is reported by role: direct caller or core device owner, HTTP loop,
optional preparation workers, optional completion waiter, SSD worker and runtime
threads. More threads are neither a requirement of reactive scheduling nor proof
of a speedup. Reducing host stalls may improve C1 only when they are on the
critical path; on shared-memory GPUs, extra overlap can also increase bandwidth
contention. Nothing in this plan promises constant fresh prefill through 1M.

Completion of this plan requires **the owned shared C17 model executor and
removal of the Gufo engine from the canonical product path**, explicit device
outcomes, resource-safe retirement, measured fairness and original-weight
qualification on each admitted model/platform path. Optional overlap is accepted
per measurement. Report controller ownership, reactive lifecycle and numerical
performance as separate gates; all must pass, and none substitutes for another.
CUDA/DGX and GLM implementations remain on their owners' branches; this root
plan defines reusable contracts without taking their tasks.

## Three different questions

The owned sparse-prefill recipe now has a separate 8,192-word WMMA workspace
through 1M visible tokens, while short spans retain their existing kernel.
`LIE_LONG_CONTEXT_WMMA=OFF` preserves the short-workspace/scalar-fallback control.
This is a numerical-dispatch/workspace change; it adds no thread, callback,
stream, scheduling barrier or reactive worker. Long-depth original-weight
correctness and matched performance remain pending. It cannot establish a
reactive speedup or constant end-to-end prefill by itself.

1. **C1 inference:** can the same completed prefill/decode work become faster or
   use less live memory without HTTP, SSE, token rendering or slow consumers?
2. **Concurrent inference:** can readiness/resource-driven dispatch improve true
   shared batching, aggregate completed-token throughput and per-sequence latency?
3. **Serving:** can admission, fair scheduling, streaming and cancellation improve
   TTFT, queueing and behavior under slow clients?

Measure and report them separately. A gain in aggregate throughput or HTTP TTFT
is not proof of a faster C1 decode step or faster numerical kernels. `lie_flow`
implements output flow control; its CPU tests answer none of these GPU questions.

## What reactive can mean within the executor

Use explicit readiness, completion dependencies and resource ownership at useful
execution-region boundaries, not an allocation/callback object for every tensor
or tiny kernel. Admit a region when its inputs and buffer budget are ready;
release/reuse storage only after all GPU/host consumers have completed. Keep the
number of outstanding operations bounded.

The intent is to remove avoidable critical-path stalls and schedule genuinely
independent work, **not** to make the mathematics faster by calling it reactive.
Autoregressive token t+1 depends on the confirmed frontier at t. Recurrent state,
attention positions, residual joins, shared scratch and MTP verification impose
additional dependencies. Changing dispatch must preserve these edges and any
required numerical reduction order. Reactive execution cannot preempt a running
kernel or manufacture independent decode work in a single AR sequence.

| Hypothesis | Evidence needed before changing code | Candidate experiment / main risk |
|---|---|---|
| Avoidable host/device or stream-wide synchronization leaves GPU bubbles | API/kernel timeline identifies a wait broader than its real dependency, including any downstream host read | Replace one proven redundant wait with a precise completion dependency; risk of stale logits/state or premature reuse |
| Host dispatch/launch overhead is on the critical path | CPU submission spans and GPU gaps, separated from kernel service time | Bound/coalesce ready work; consider a prebuilt command plan or HIP graph only where supported; extra scheduler/event overhead can erase the gain |
| Independent branches, staging or work from other sequences could overlap | Explicit dependency/resource graph, measured device/library capability and contention | Schedule only independent regions/copies with events; shared-memory bandwidth, scratch and occupancy can make overlap slower |
| Buffer liveness is unnecessarily conservative | Completed-consumer frontier and actual peak allocation/live-range trace | Retire/reuse scratch on proven completion; memory reduction alone is not a throughput gain and cannot reclaim recurrent state still needed |
| Ready rows miss a native batching opportunity | Arrival/readiness trace and real batch API/operation behavior | Bound batching windows and schedule ready rows; waiting for peers can regress C1 and tail latency |

Graph capture, stream concurrency and fewer launches are techniques to evaluate,
not requirements or benefits inherent to a reactive design. Do not split an
already efficient fused kernel into callbacks. If existing execution already
queues work efficiently, the result may be **no gain or a regression**.

## Why the bootstrap adapter is not enough to prove an internal gain

The current experimental Gufo ABI exposes synchronous completed operations.
Moving them off the HTTP thread improves isolation, not necessarily the time
spent executing the same forward. An outer callback cannot remove barriers
hidden inside upstream Model/Session/Executor.

First obtain the working, pinned T0 baseline. If a trace identifies an internal
opportunity, isolate that execution region in the refactoring path or a clearly
versioned test fork; retain pristine Gufo separately. Do not silently edit the
reference tree or present an instrumented/modified engine as pristine. A future
async ABI must distinguish admitted/enqueued work from **completed** outcomes,
with tickets, retained buffers and failure/partial-batch rules; do not silently
change the meaning of the current ABI's successful return.

## Bounded experimental sequence

1. **Working correctness baseline.** Original immutable weights, real short AR,
   pinned sources/binary/runtime/settings and explicit engine ownership. Pristine
   Gufo remains an independent comparator; a wrapper and its direct API are not
   two independently implemented numerical backends.
2. **Trace, separately from timing runs.** Under the agreed lease, inspect CPU
   dispatch, GPU operations, synchronization, transfers, allocation lifetimes and
   idle gaps. Attribute the completed-step critical path, not the sum of spans
   that may overlap. Capture enough context to distinguish launch starvation,
   compute saturation and shared-memory bandwidth contention. No profiler/tool
   installation or machine tuning is implied.
3. **One falsifiable change.** State the dependency or idle gap to eliminate,
   expected effect and adverse cases. Preserve kernels, dtype/quantization,
   dimensions, physical tokens and operation order where the experiment allows.
   If these also change, record a combined experiment, not a pure reactive gain.
4. **Correctness before throughput.** Check complete finite frontier logits,
   expected token sequences, positions, recurrent state, tails/chunk boundaries,
   isolation and future continuation/restore where supported. Require exactness
   when only scheduling independent operations changes; any permitted numerical
   tolerance needs a predeclared justification, not relaxation after a failure.
   Add cancellation-during-flight and poisoned/partial-outcome tests for new
   asynchronous behavior. MTP requires its own acceptance/rollback checks.
5. **Matched unprofiled A/B.** Same model, precision, context/capacity, chunking,
   MTP mode/budget, sampling, physical inputs, completed output work and runtime.
   Fix warmup, run/pair order, repetition count, stop/EOS policy and timing scope
   before measurement; preserve all observations. Do not compare a fresh prefill
   with a cached-prefix delta, alter clock/power settings, or omit slow samples.
6. **Accept or reject by scope.** Report C1, concurrency and serving outcomes
   independently, with variability and memory/overhead costs. A useful C2/4/8
   improvement may remain a concurrency optimization even if C1 is unchanged;
   a C1 regression cannot be hidden by an aggregate throughput gain. Keep failed
   experiments/evidence, and retain the simpler path when added scheduling costs
   are not justified. Architectural need and speed claims are separate decisions.

## Required measurement boundaries

- **Pure PP:** completed processing of a recorded physical prompt/delta to a usable
  frontier. State fresh versus cached explicitly. Exclude model loading, input
  preparation, HTTP, text rendering and artifact writes from the interval.
- **Pure TG:** completed generation for recorded output work/context, including
  the required sampling and dependency transfers at the agreed step boundary.
  Publish actual completed tokens and EOS policy. Do not time enqueue-only work.
  GPU-only operation time is a separate diagnostic, not the same TG metric.
- **Async paths:** final completion synchronization is mandatory. Do not insert
  a global barrier after every candidate operation just for timing; that would
  destroy the behavior being tested. Both arms must reach the same usable output
  boundary. Use compatible host/device timers and avoid mixing their clocks.
- **C1 metrics:** PP/TG rates, completed-step latency distribution, CPU dispatch
  cost, launch/synchronization counts and actual peak/live memory accounting.
  No CPU model forward. Sampling/metadata/scoring on CPU must be identified.
- **Concurrency/serving metrics:** common-window confirmed-token throughput,
  per-request/sequence latency, queue time, fairness and blocked-output behavior;
  TTFT/SSE spacing are not kernel throughput. Decode/prefill interference matters.
- **Strix Halo memory:** RAM/GPU allocations share physical memory; do not add
  VRAM aperture and GTT as independent capacity or infer fit from an available
  byte counter. Track measured allocations/staging and system pressure without
  reintroducing an arbitrary 32 GiB reserve as a user requirement.

A concrete manifest must pin workload points, timing boundaries, safety/ownership
checks and acceptance rules before a hardware run. The initial investigation can
begin with a small C1 workload; concurrency and long contexts follow correctness
and measured admission. Existing DS4 results, synthetic frames and upstream
published performance cannot serve as measured LIE reactive-inference results.

## Ready-row implementation (2026-10-01)

The explicit operator request admitted the shared C inference dispatcher. It
uses existing output reservations as readiness/resource gates and never waits
for peers. `--execution serial` retains the prior direct benchmark path for
matched A/B; default `reactive` records scalar/batch dispatch and selected rows.
CPU fixtures cover zero credit, scalar fallback, different row positions,
cancellation in flight, invalid peer frontiers, all eight worker slots and
seeded heterogeneous HTTP requests against serial results. GPU validation is
recorded separately after fresh lease admission. This is the concurrent-inference
hypothesis above, not evidence of faster single-sequence numerical kernels.

The completed `reactive-suite-r2` comparison on `.157` now provides that evidence:
three measured repetitions per point, exact physical/output IDs and PP/TG frontier
hashes across arms, 4.11× C8 aggregate decode and C1 median differences within
0.35% through occupied 128K. Production HTTP also observes native batch dispatch
with seeded per-sequence output equality. Prefill remains sequential; no internal
kernel/graph or HTTP latency speedup is inferred. Full timings, variability and
retirement receipts are in [REACTIVE-INFERENCE-RESULT.md](archive/REACTIVE-INFERENCE-RESULT.md).

## Implementation audit: how far the reactive flow reaches

The implemented flow reaches **selection and execution of ready decode rows**,
inside pure inference as well as the HTTP worker. It does not yet reach the
operator dependency graph inside a forward. Spring-style responsibilities are
implemented in C17; there is no Spring/JVM runtime or Reactive Streams TCK claim.

| Layer | Implemented mechanism | Established benefit / remaining measurement |
|---|---|---|
| HTTP reactor (`src/server.c`) | libuv callbacks, bounded admission, write completion and disconnect notifications | Network handling remains independent of synchronous model calls; correctness/lifecycle tested. No matched p99/TTFT speedup measured. |
| Flow ownership (`src/flow.c`) | Explicit demand, eight bounded token loans per job, cancellation and completion | A slow consumer bounds outstanding storage and cannot expose a cancelled token. Correctness/resource property, not faster arithmetic. |
| Shared core owner (`src/worker.c`, `step`, `decode_ready`, `work`) | One device owner; eventfd/poll wakeups; completed prefill chunks; ready-row collection | Avoids periodic token polling. Backpressured rows are excluded from decode selection. Prefill calls are still sequential. |
| Inference dispatcher (`src/inference.c`) | Reserve output credit before execution; zero rows do no work, one uses scalar decode immediately, multiple use native batch up to eight | Both production serving and direct benchmark use this code. No peer-collection timer penalizes an isolated request. |
| Adapter (`adapters/gufo.cpp`) | Per-sequence state/sampling; `lie_sequences_decode` invokes upstream `DecodeBatch`; complete and validate outcomes before publication | Enables the measured aggregate throughput gain. Numerical code is the unchanged pinned engine; LIE does not own those kernels yet. |
| Inside a forward | Synchronous provider operations and upstream synchronization | No tensor readiness graph, asynchronous ABI, HIP-event lifetime graph, kernel preemption, new fusion or overlapping independent forwards has been implemented. |

### Thread topology of the retained tests

Thread count, active requests, native batch width and GPU kernel threads are
different quantities. The following separates source-established application
roles from sampled OS process totals; neither establishes CPU utilization.

| Test path | LIE application threads driving the model | Other established roles / scope |
|---|---:|---|
| Direct C1/C2/C4/C6/C8 serial and reactive benchmark | 1 (benchmark main/device owner) | C8 is eight sequences; both arms retain one caller. Reactive uses native batch dispatch; serial interleaves scalar calls. |
| Direct full-prefill through 258794 | 1 (benchmark main/device owner) | C1; one sequence at each point. |
| Production HTTP server | 1 device-owner worker | Separate main HTTP event-loop thread: two LIE application roles in the server, plus backend/runtime threads. |
| Reactive HTTP pair (`reactive-suite-r2`) | Same single server device owner | Server `max_active=2`; client harness uses two request threads for the concurrent pair. |
| Full-prefill/shape/conversation HTTP (`reactive-suite-r5`) | Same single server device owner | Server `max_active=1`; client requests/turns run sequentially. |

The older `performance-http-r1` observer actually sampled **36 server process
threads in all 693 observations**, after warm-up, with `max_active=2`. The count
comes from `/proc/<server-pid>/status:Threads`, excluding the separate observer
and load-generator processes. It is a process total, not 36 model schedulers or
evidence that 36 cores were busy. The pinned Gufo `NgramTable::Open` creates a
resident pool of `max(1, min(32, hardware_concurrency))` PLE table reader workers;
additional backend/runtime threads can exist. No per-TID role census was saved,
so the exact attribution of the observed total is not established.

The later `reactive-suite-r2` and `reactive-suite-r5` telemetry records memory,
GPU and client ownership, without a process `Threads` field. Do not transfer
the older measured 36-thread total to those runs or invent a direct-benchmark
OS total from the single caller. See the [derived thread receipt](benchmarks/2026-10-01/thread-audit.json)
and [original resource report](archive/PERFORMANCE-RESULT.md#sampled-resources-and-retirement).
Future campaigns should record process thread totals and CPU time by role where
available alongside model-owner count, active requests and actual batch width.

The current native 128K recall window on `.161` saves a contemporaneous process
snapshot with **28 OS threads**, one active sequence and one outstanding prefill
call (496 started / 495 returned). `/actuator/llm` and `/actuator/llm/prefill` return
HTTP 200 in 4.877/0.316 ms while the owner remains in prefill. The
[receipt and saved snapshot](development/validation/recall-native-128k-ar-point-2026-10-07.json)
bind actual PID/start/cgroup, all per-TID names and CPU tick counters, and the
later verified whole-container retirement. These two GETs demonstrate that
management remains accessible during this workload. They are not a latency
distribution or evidence of faster arithmetic, more model owners, batching or
reactive speedup. The older 8K control did not save thread counts; this snapshot
does not retrospectively supply them or attribute each runtime thread.

The near-256K recall window records the same 28-thread process total and one
active sequence, with 77/76 started/returned prefill calls at its snapshot.
Management HTTP 200 GETs complete in 1.517/0.224 ms. The
[receipt](development/validation/recall-native-near256k-ar-point-2026-10-07.json)
retains per-TID CPU ticks and exact process identity, without inferring thread
roles, utilization distributions or reactive speedup from those two requests.
The new optional activation diagnostic preserves the same device owner and
scheduler; it adds row copies and stream waits when explicitly used. Such
capture timings cannot substitute for ordinary inference performance.

The shared-core extraction preserves this reactive inference policy for
direct clients and HTTP alike. `--suite core` adds one device-owner thread plus
the benchmark consumer thread, the same two application roles as HTTP without
its network loop. Historical direct-executor thread counts above remain unchanged.
Headless credit/cancellation, HTTP regression and the subsequent
[original-weight core GPU gate](archive/CORE-GPU-RESULT.md) pass on `.157`. This run
samples 35 executor / 36 core-or-HTTP OS threads during inference, with 51/52
also observed during loading. C8 uses the same single owner and records 128
native eight-row batches per repetition; no thread-per-request pool is added.
Matched executor median changes stay within 1%, HTTP first-text increase within
0.35%; this is preservation through extraction, not a new reactive speedup.
It does not require an operator callback graph. Increasing host thread count is a
separate measured change; it is not an explanation for the 4.11x batch result.

### What improved in the measured experiment

`reactive-suite-r2` retained one warm-up and three measurements for every point.
Its serial arm uses scalar interleaving; its reactive arm combines the C dispatcher,
flow reservations **and native GPU batching**. Therefore this is a combined change,
not an experiment isolating the cost/benefit of callbacks alone.

| Concurrent sequences | Serial TG, aggregate tok/s | Ready/batch TG, aggregate tok/s | Ratio |
|---:|---:|---:|---:|
| 1 | 26.05 | 26.02 | 1.00 |
| 2 | 26.06 | 45.67 | 1.75 |
| 4 | 26.07 | 69.17 | 2.65 |
| 6 | 26.06 | 94.76 | 3.64 |
| 8 | 26.08 | 107.15 | 4.11 |

At C8, the older direct upstream observation was 107.03 tok/s. Its agreement with
107.15 is consistent with removing the missing-batch bottleneck, but that older
single observation was from another session and is not a new matched comparison.
It is not evidence that LIE reactive scheduling outperforms native Gufo. C8 means
eight concurrent sequences sharing one GPU-owner worker, not eight CPU forward
threads. A native-batch control and mixed-arrival latency measurements are still
needed to isolate reactive-specific value; see the
[test closure matrix](development/TEST-COVERAGE-LONG-CONTEXT.md#isolating-reactive-value-from-native-batching).
At C1, the largest observed median difference through occupied 128K is below
0.35%. This is evidence of no material regression under the predeclared 5% gate,
not statistical equivalence or faster single-sequence mathematics.

Prefill does **not** improve in these measurements. Multi-user PP medians are
0.34–1.87% lower in the ready/batch arm; it still executes each prefill serially.
The arms ran in order, not randomly interleaved, so temperature/clock drift and
other session effects cannot be separated from scheduler overhead by these data.
All physical inputs, output IDs and full PP/final-TG frontier hashes match.

### Important limits of that evidence

The direct benchmark starts decode after all homogeneous prompts are prefilled.
It does not measure arrivals, short/long prompt interference, the HTTP queue,
slow receivers or prompt-cache reuse. The real HTTP pair established native batch
activity and per-sequence seeded output equality, but both prompts happened to
be 32 tokens. Unequal positions have deterministic CPU coverage, not a distinct
original-weight mixed-position GPU qualification in that campaign.

The worker processes up to one prefill chunk for each admitted active job before
collecting decode rows on a loop iteration. Several long prompts can consequently
delay already-ready decode by several 2048-token synchronous calls. Reactivity is
at **completed chunk/decode boundaries**, not GPU-kernel preemption. Cancellation
suppresses publication and retires state after the current call completes.
Tool-enabled turns additionally buffer a full valid tool message before emitting
its arguments, so their observed first output differs from ordinary text SSE.
Per-request batch durations overlap; summing them is not total GPU elapsed time.

The next useful experiment is mixed short/long arrivals with a slow consumer:
record queue delay, p50/p95/p99 first output and inter-token gaps, batch occupancy,
credit stalls and time spent in prefill. Only that evidence can justify a new
prefill/decode fairness policy or different chunk size. Operator-level profiling
is separately needed before changing internal synchronization or scratch reuse.
At the time of that baseline, MTP, PP batching and asynchronous forwards were
missing. MTP has since entered the shared core; PP batching and asynchronous
forwards remain open. RAM prefix reuse
has now been added explicitly in the C core; it was not supplied by the existing
reactive dispatcher.

The later [full-prefill/HTTP campaign](archive/FULL-PREFILL-HTTP-RESULT.md) supplies
absolute serving timings, but no before/after HTTP scheduler comparison. Its
100K follow-up still re-prefills the entire history (71.79s): the implemented
ready-row flow does not confer state-cache reuse.


The RAM increment adds owner phases for completed capture/restore, bounded
immutable storage and cancellation-safe retirement. HTTP still runs independently;
no new inference worker or hidden per-request thread is introduced. A transfer
can delay peer dispatch until it completes, just as a prefill chunk can. Reuse
can improve TTFT and aggregate wall throughput by avoiding PP, while cold capture
adds cost. Neither observation establishes faster fresh PP, parallel kernels or
an asynchronous dependency graph within a forward. The state experiment keeps
copy paths, executed PP and client wall separate.


The [completed RAM experiment](archive/STATE-GPU-RESULT.md) isolates this effect: core
C8 complete-wall throughput rises 51.14→106.02 tok/s, while per-job TG stays
13.40→13.42 tok/s. Inference process threads stay 36 for core/HTTP. This is
avoided prefill with unchanged batching/forward, not evidence that callbacks or
additional CPU threads accelerate the numerical kernel. At 128K TTFT falls
98.384→0.225 s for a full hit; fresh PP remains about 1335 tok/s in the off arm.

## Original-weight MTP demand and cancellation check — 2026-10-03

The direct-core probe at frozen checkpoint `bec0955` uses actual target and
predictor weights without HTTP. Both rows exhaust their initial eight confirmed
token credits. The consumer borrows a block from one row and drains the other
to 128 tokens; the stalled row stays at eight and its loan bytes stay unchanged.
Cancellation preserves those bytes until release. Separate cases observe an
in-flight prefill or decode call, cancel that row, verify no additional confirmed
output is published, and complete a new peer. Final active/queued/failed counters
are zero; both cancellation-phase counters are positive.

This validates credit-based scheduling and retirement inside inference. It
does not measure GPU preemption, forward overlap, tail latency or throughput
improvement. One device owner remains. The process reports 1–52 OS threads over
load/run/retirement, including runtime helpers; that range is not the number of
inference workers. The [GPU receipt](development/validation/vision-mtp-gpu-2026-10-03.json)
retains the raw events, CPU-fixture consumer check and original failed verifier.

### R73: retained data dependency and intermittent latency

The six-walk diagnostic in
`evidence/q2-ar-prefill-recovery-20261019/r73-prefill-stall-diagnostic/REPORT.md`
keeps all selected GPU modules unchanged and observes the actual C17
preparation/executor boundaries. All24jobs and exact interval closure pass.
In the slowest8K sample, prefill increases by580.184ms; row copy_finish adds
582.344ms and all other intervals together decrease2.160ms. Readiness after
copy entry grows26.981→609.266ms, while the actual20MiB copy stays near1ms.
This identifies the waiting dependency for that episode, not a bad reduction
barrier or a CPU model-forward path. Removing the wait would consume data
before they are ready. An alternative must provide the same rows earlier or
hide their preparation behind independent work without crossing cache/history
ownership boundaries. The exact I/O/reader cause still needs attribution.
System pressure and sysfs frequencies are supporting observations, not a
causal filesystem diagnosis, effective-clock measurement or bandwidth ceiling.
No performance gain is claimed from this instrumented diagnostic. Ordinary
decode remains unchanged; phase-specific HC prefill selection is preserved.

R74 tests retaining more original encoded PLE rows in the selected C17 owner
instead of deleting the readiness dependency. Twelve unprofiled core walks
keep all48output/cache witnesses and identical GPU code. The64K capacity has a
positive6K prefill cell, but mixed2/4/8K results; AR intervals overlap with
small negative aggregate deltas. It remains a private experiment pending
phase/context-aware qualification. The generic16K default and all required
waits remain. See [the capacity evidence](Q2-PLE-CACHE.md); a historical or
single-context benefit does not establish a whole-scheduler improvement.


## Queued cancellation under full capacity — October 20, 2026

The shared owner includes cancelled queued jobs in its runnable set even when
all device slots wait for I/O or consumer credit. Cancellation needs no new
sequence. CPU fixtures cover SWEEP/FAIR, one/two active slots, blocked active
work and a live queued FIFO head before the cancelled rows. This is lifecycle
correctness, not a GPU throughput claim.
