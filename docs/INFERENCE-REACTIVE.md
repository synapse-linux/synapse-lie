# Reactive execution inside pure inference — investigation, not a speed claim

The new collective core advances I/O, a complete mixed layer, GPU completion
and full-window acceptance outside the HTTP layer. It uses one inference
owner, one compute queue, the shared PLE pool and the existing event/notification
bridge. Its actual C1 8K/256 outputs now match original TensorFold, but this run
has no mixed layers and establishes no concurrency benefit. Raw decode remains
slower; no reactive speedup or causal attribution follows. The remaining
startup/request/memory differences precede a fair throughput comparison.
[Current collective result](CUDA-QWEN-COLLECTIVE.md#first-gpu-integration-result).

The [current source audit](ALGORITHM-PARITY.md) identifies remaining algorithm/
execution choices to align before further throughput comparisons. Extra LIE
fault, credit and completion work stays explicit and preserves reactive safety.
Existing native/original rates cannot isolate its cost or a language effect.

The selected Python `sample_streams` performs a GPU-to-HOST result readback;
its `MultiDecoder.round` then queues `forward.commit`, updates HOST positions
and may start the next round on the same ordered CUDA queue. The native
collective now updates HOST positions at commit enqueue and may admit another
round on that queue while a separate post-commit completion retains the old
GDN cycle's table/count loans. The removed pre-round wait is a latency
hypothesis for the deferred matched campaign; no speedup is claimed.
The GDN-active path now avoids one duplicate four-byte status readback at each
numerical and acceptance frontier: the GDN owner already copies and validates
that same sticky status, while the completion bridge still records its event
and signals its FD. Prompt-only/no-cycle work keeps its own readback. This is
source-level removal of redundant transfer, not removal of the retained
fault/completion result or a measured decode improvement.

The selected collective now gives each GDN/PLE State window and its accepted
prefix directly to the existing guarded CUDA shift body. This removes three
one-thread control launches that previously built an indirect GPU table for
every individual window; the kernel still runs on the same inference queue
and retains its State/source loans through completion. It does not change the
reactive completion frontier or establish a measured latency gain.

Prompt GPU State commit now follows the pinned `_absorb` order for every
selected prompt, even with drafting disabled. Prompt-only and mixed rounds
now publish prompt HOST position, PLE history and absorbed MTP length at
commit enqueue; first-token sampling still waits for the checked DEVICE
completion. A prompt-only
round no longer arms a second status copy/event at acceptance. Mixed decode
retains its GDN acceptance completion for decode State. This removes a
redundant prompt-only reactive frontier at source level; latency is unmeasured.

For decode, the pinned Python round can queue its successor after submitting
commit and advancing HOST State. The C collective now publishes HOST position
and PLE history at that enqueue point, then may start the next round on the
same queue while retaining the earlier ticket, table/count loans and fault
result until FD-driven retirement. This source change still needs current-
build fault, cancellation, numerical and timing qualification; simply
skipping the event would not preserve those lifetimes.

The GDN cycle stores its mutable ticket, tables, counts, transient loans,
event and status in one `lie_cuda_gdn_round` (`b1c8023e`). The pending core
now freezes accepted counts in `COMMITTING`, then publishes replay bases and
scratch parity when `accept_seal` has queued the complete commit and its
event (`d96f15aa`). Its `queued_generation` retains the unresolved GPU result
while a successor cohort may begin on the same ordered queue. A second
acceptance refuses until `accept_poll` retires the first round's tables and
settles that result; failure poisons dependent work. The shared owner now
retains two cycle records (`98597923`), and the collective routes complete
cohorts through them alternately (`993bde5a`). GDN acceptance now arms its
own completion bridge, while an `epoll` FD aggregates both bridges' notice
and watchdog FDs (`bb902005`). The collective retains the old acceptance
ticket while the next cohort selects the other cycle (`95592392`), with no
additional compute stream. Cancellation and fault paths must still be
qualified, including exact retirement after a dependent forward.
GPU performance and failure behavior remain unverified.

## Queued GDN fault and cancel source ownership

Source review after `621288b6` covers five cases. A healthy prior acceptance
retains its own GDN cycle, table loans, generation ticket and completion bridge
until `retire_queued_gdn` observes both results; the successor uses the other
cycle on the same stream. A nonzero old GPU status makes
`lie_pending_rows_settle_queued_accept` fail and poison the dependent core;
`lie_qcol_owner` makes the collective terminal before further publication.
If table retirement fails before `accept_poll` reports `done`, checked close
drains the stream and aborts that unsettled old generation. If the GDN result
is already settled but bridge retirement fails, its separate settled bit makes
a close retry handle only the bridge. Cancellation and the first checked-close
attempt make the collective terminal, including when later cleanup returns an
error. After drain, close retires or aborts the old result, then aborts a live
successor, then releases State/Scratch through slots and shared GDN ownership;
shared GDN close visits the newer generation before the older one. The
source audit does not claim current-build fault injection, CUDA sanitizer,
numerical equality or timing evidence; those remain a separate open gate.

## Actual pending-model equality passes; C1 rates measured without causal isolation

The C17 state/session/execution/shared-generator path now passes the actual
128K/256-output AR model comparison: all984 fields, 256 full logits/sample/IDs
and final accepted pending metadata match unchanged TensorFold. Acceptance
remains WAIT_GPU until its second actual completion, retaining sampled token/
credit, with one inference owner and16 I/O workers. No additional inference
thread/compute stream or per-round allocation supplies this integration.
The standalone complete cycle also passes ordinary/all four CUDA sanitizers.

Three measured native/original C1/128K medians are1873.72/2351.55 prefill and
27.49/32.31 AR decode token/s. Native's complete R1 control is retained; original
fresh R2 includes30-second between-request cooling after a preserved thermal
stop. Source, prompt, numerical parameters and complete outputs match, but
thermal/filesystem history and fixed order prevent stable or causal attribution.
This measures whole-path rates; it does not isolate scheduler overhead, prove
a reactive speedup or qualify concurrency/serving responsiveness. Correct final
state/output ownership is established; performance parity remains open.
[Exact model result and every uninstrumented timing](CUDA-QWEN-CYCLE.md).

## Pending model acceptance is reactive; historical preparation checkpoint

The new original C1 path returns WAIT_GPU during its second acceptance frontier,
uses the existing completion bridge, and keeps sampled output/credit until the
actual device event completes. No inference thread or compute stream is added.
This establishes an asynchronous ownership/state machine, not increased kernel
throughput. CPU waiting/cancellation fixtures do not measure PP/TG or concurrent
serving gains. The later C1 numerical/timing controls are recorded above;
a causal reactive speedup remains open.

The [selected decode/state follow-up](DGX-DECODE-FRONTIER.md) preserves all179
qualified production source hashes, including shared C17 inference scheduling.
Demand/credit still gates numerical submission, session advancement remains
bounded and nonblocking for GPU/I/O, and cancellation retains submitted work
through completion. Native first/second decode captures are exact; later
second-layer incoming state differs. Complete decode/performance remains open.
Read-only observer copies/waits are confined to diagnostic targets. The final
production shared-core provider and a reactive speedup remain separate gates.

The [RMS FMA correction](DGX-HC-NORM.md) now makes the captured64-token initial
native prefill bit-exact against both originals, including full-vocabulary
logits. It preserves C17 credits/demand, guards, pins and completion without
adding inference waits, allocations or threads. Current-v0.6.1 full256-output
AR quality then failed at ordinal20; the later MoE policy correction moves
the retained complete-output mismatch to ordinal97. Selected logits differ despite
identical input history. This numerical investigation remains separate from
reactive gain and production shared-provider acceptance.

The [native branch FMA correction](DGX-HC-BLEND.md) preserves C17 demand,
device lifetime pins, stream/guard ownership and completion. No inference
host wait, allocation or thread is added. Diagnostic observers add waits
only in dedicated capture tests. First DeltaNet/projection/writeback equality
is qualified; the later RMS correction closes captured48-layer initial prefill.
Full decode and matched native performance remain open. Numerical error
correction does not demonstrate reactive gain.

The [native HC arithmetic correction](DGX-HC-ORDER.md) preserves the shared
C17 stage/stream/guard, credit and completion ownership. All11 first original
HC fields now match the retained original GPU capture exactly; one native
build and12 GPU arms pass. No inference host wait, allocation or thread is
added. This closes a numerical difference, not a reactive performance
hypothesis or whole-model numerical/performance acceptance gate.

The complete TensorFold v0.6.1 C/Python baseline now preserves all200 original
full token witnesses through64K, and the reverse-order8K prefill repetition
differs by0.022%. These are baseline continuity controls using the unchanged
upstream scheduler, not measurements of the new C reactive gate.

The shared [confirmed-window gate](ROUND.md) now controls original TensorFold
admission/round calls. The matched original-weight campaign completes61 requests
per arm through64K, preserving all122 full original IDs and14 demand-control
prefixes. No work dispatches during the checked zero-credit hold; partial
credits preserve complete speculative windows. CPU fixtures cover bounded
confirmed residuals, empty steps, cancellation, error retirement and lifetime
pins without adding C threads. [Full measured values](TENSORFOLD-REACTIVE.md).

Original/reactive prose C1 decode is53.63/53.53 token/s, code64.96/65.01,
fresh64K prefill2404.78/2445.57 and occupied64K decode44.70/44.90. Observed
median differences remain small; no reactive speedup or serving gain is
established. Original numerical batching supplies the concurrency gain.
The first integration gates the whole original batch, so a row without demand
can still block ready peers. Independent ready-row selection, production core
jobs and autonomous C17 numerical ownership remain subsequent gates.

The [small-row HC fusion](DGX-HC-FUSION.md) preserves the C17 reactive flow,
one inference owner and16 I/O workers. All41 native checks and13 original-model
output sequences pass, but repeated8K/C1 medians change1997.05→1991.58 prefill
and28.54→28.16 decode token/s, without an established speedup. The CUDA trace
confirms fewer HC submissions and substantial fused-kernel cost. This is
functional numerical-port evidence; it adds no reactive or concurrency gain.
The earlier baseline profile comes from another campaign, so cost differences
cannot isolate a scheduler penalty or causally explain the measured medians.

The [exact HC writeback tree](DGX-HC-WRITEBACK.md) halves four-stream block
barriers inside a numerical kernel, with no change to the C17 reactive flow,
inference owner, fixed I/O pool or completion policy. Original 8K resident
medians change 1986.80→1999.40 prefill and 28.18→28.61 decode token/s across
five measured trials per arm. This small observed difference does not establish
a stable gain, a reactive advantage or TensorFold parity. The profiled
writeback cost is about 10% of prefill and 1.3% of decode; projections and
grouped experts remain larger costs. No concurrent-serving result is added.

The user asks whether reactive execution can improve **model inference itself**,
not only networking, multi-agent scheduling or responsiveness. This is a separate
experimental track feeding the requirement-driven [backend evolution](BACKEND.md).
A first direct-ABI C1 timing baseline is recorded separately in
[C1-BASELINE.md](C1-BASELINE.md). The C readiness/credit dispatcher now drives scalar or native batch decode
from both worker and benchmark. Numerical kernels and their synchronization
are unchanged; an internal-forward optimization or profiler-derived speedup
is not established.

The separate owned CUDA engine now has an original-model 8K/C1 trace on GB10.
Before the attention memory-layout change, the prefill GPU interval is 7.850 s,
with a 7.279 s union of kernel execution; attention chunks consume 3.866 s.
Decode has 1.674 s over 31 intervals, 1.241 s of kernels and 0.400 s of attention
chunks. These exclude weight loading and include profiling overhead. The
non-kernel remainder includes copies, host work and instrumentation; it is not
a measured scheduler penalty or achievable reactive speedup. This evidence
prioritizes numerical-kernel work for C1 while preserving the existing bounded
owner/I/O/completion path. See the [profile and comparison](DGX-ATTENTION-LAYOUT.md).

The later [vector cache reads](DGX-ATTENTION-VECTOR.md) raise observed 8K rates
from 1085.49 to 1853.10 prefill token/s and 18.84 to 24.12 decode token/s, without
changing that owner/I/O topology. This is a numerical-kernel improvement, not
evidence of a reactive speedup. The new decode trace has 0.230 s of gaps at the
PLE boundary across 31 intervals; read latency and scheduler contribution are
not yet isolated. LIE reads gathered spans serially on one I/O worker; the
upstream SSD table uses bounded parallel read batches. This provides a concrete
I/O hypothesis for the shared core. The five-slot TensorFold reference is eager,
so its current advantage cannot be attributed to graph replay.

The [fixed C17 PLE pool](DGX-PLE-POOL.md) now gives a measured I/O-policy
increment: the same 8K executable raises observed prefill/decode rates from
1781.33/21.75 to 1983.58/26.95 token/s at 1 → 16 I/O workers. The inference owner
stays single; the fixed helpers perform file reads/scatter, with a completion
barrier before buffer release. The trace directly records 16 simultaneous preads
and overlap with kernels. Kernel time is nearly unchanged while the PLE boundary
gap shrinks. This supports the read-concurrency mechanism within the existing
reactive core; it does not establish an advantage over an equivalent nonreactive
I/O pool. Repetitions and context/concurrency matrices remain required.

## Three different questions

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
retirement receipts are in [REACTIVE-INFERENCE-RESULT.md](REACTIVE-INFERENCE-RESULT.md).

## Implementation audit: how far the reactive flow reaches

The [shared C17 generator](GENERATION.md) now extends this chain through prompt
chunking, completed-logit sampling, input acceptance and output-credit publication.
One caller drives both requests in the GPU fixture, while one I/O worker serves
their sparse reads. Held output blocks further dispatch despite demand; late
cancelled results do not reach the consumer. There is no new inference thread,
per-step allocation or normal GPU wait. The production threaded worker/HTTP path
is still separate. Synthetic token equality and memory checks establish correct
composition, not a speedup. Intermediate prefill now requests validated state
without logits, preserving completion, resource loans and output demand. In the
[synthetic qualification](benchmarks/2026-10-03/dgx-prefill-state/verification.json),
two prompt15/chunk7 requests reduce vocabulary-head calls and vocabulary D2H
copies from 14 to 10 each, with all output IDs unchanged. There is still one
caller and one shared I/O worker. This is elimination of unused work enabled by
an explicit execution mode, not measured scheduling overlap or reactive speedup.
Full-vocabulary CPU sampling/readback and notification costs still need matched
original-model measurements.

The [shared C17 sampler](SAMPLING.md) now keys draws by absolute position and
token ID without advancing RNG state. Reordered and repeated candidate positions
match the same reference choices; no thread or per-choice allocation is added.
This supports future cancellation/MTP integration but establishes neither GPU
overlap nor a throughput gain. The generator couples sampling to completed logits, accepted input and output
credits; production worker integration remains work.

The [shared C17 CUDA session](CUDA-QWEN-SESSION.md) now combines bounded graph
advancement, PLE scheduling, completion/error observation and asynchronous
host-logit readback under one owner. All current-window sparse reads are
submitted before graph work; the owner yields on I/O/device dependencies and
retains buffers through cancellation. Two sessions share one I/O worker and
consume only their own tickets. They have separate streams and graph scratch;
this is interleaving, not native GPU batching. No session/inference/completion
thread or normal per-window wait/allocation is added. The synthetic GPU fixture
validates lifetimes and exact final-row equality, not faster C1/concurrent
inference. The generator now supplies keyed sampling and output credits;
next-chunk read-ahead and production core dispatch remain integration work.
Logits-producing windows use two completion stages; intermediate state-only
prefill uses one while retaining decoder status validation. Full-vocabulary
readback, completion/notification overhead and per-session memory cost must be
measured.

The reusable [CUDA completion bridge](CUDA-COMPLETION.md) now connects a stream
to poll/epoll notice and watchdog FDs. A CUDA host function only signals the
generic C17 wake component; the creator observes the event. The timer covers
context errors that suppress callbacks and is disarmed when work completes.
The graph fixture now waits on these FDs before state/logit use. It adds no LIE
completion worker, while CUDA may use runtime callback threads. Notice/timer
syscalls and a second event have unmeasured cost; this is no throughput claim.

The [C17 CUDA text graph](CUDA-QWEN-GRAPH.md) now reaches from embedding through
PLE and every decoder layer to the final head. One-stage submission uses the
state compute stream without a GPU wait or per-stage allocation. PLE yields
until a caller-owned sparse read supplies its pinned rows; the synthetic GPU
fixture submits that read before graph stages on one persistent I/O worker.
Device guards cover the chain, and logits/retirement/acceptance follow checked
state completion. Shared scratch is reused in stream order. There is no new
inference thread, native multi-sequence batching or full-model capture/replay.

The fixture still drains its later inspection transfers. Production model/core
scheduling and committed-output integration remain pending.
Synthetic PP/TG and rollback checks establish neither actual I/O/GPU overlap
nor a throughput gain. Full-window attention scratch and unfused small-row HC
also remain performance differences to resolve before a matched comparison.

The [CUDA session-state owner](CUDA-QWEN-STATE.md) separates asynchronous staging,
sealed device completion and explicit accepted-frontier publication. It creates
no inference/completion thread. Event query does not block, while initialization
and final retirement drain the stream. The reusable completion bridge now
supplies wake/error observation; byte-state lifecycle checks alone establish no serving
responsiveness, overlap or throughput gain.

The shared [C17 I/O queue](IO.md) now supplies bounded off-owner dispatch and
eventfd completion for sparse PLE reads. One I/O worker serves a fixed-capacity
queue; it is not a new inference worker per request. Cancel/stop preserve loans,
including results borrowed by an H2D consumer. Barrier fixtures show that the
creator continues while a read is blocked, and original-row/staging checks pass.
The shared session connects current-window reads with its GPU work; next-chunk
read-ahead and production core scheduling remain work. No measured model
overlap or throughput gain follows from the fixture.

The DGX path now has [cross-layer device guards](CUDA-LAYER-GUARDS.md): a linear
or attention layer can consume the preceding layer's outcome on its CUDA stream,
without a CPU status read between layers. Nonzero suppresses numerical work;
zero preserves qualified arithmetic. This is an operator dependency mechanism,
with no new inference thread. The graph now connects guards to the session
owner; production reactor and output integration remain pending. Guard and
status-scan overhead has not yet been measured in full-model throughput.

On the separate DGX Spark port, the [C17 CUDA weight owner](CUDA-MODEL-WEIGHTS.md)
now supplies bounded initialization and consumer pins independent of HTTP.
Loading uses blocking transfer drains; it is outside steady-state inference.
Pins prevent early resource retirement; the shared session now connects them
to device/I/O completion and cancellation. This change adds no inference
thread and establishes no reactive throughput improvement. The measured `.157`
results below retain their original adapter/batching scope.

In the measured Gufo-backed path, the flow reaches **selection and execution of
ready decode rows**, inside pure inference as well as the HTTP worker. It does not yet reach the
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
and [original resource report](PERFORMANCE-RESULT.md#sampled-resources-and-retirement).
Future campaigns should record process thread totals and CPU time by role where
available alongside model-owner count, active requests and actual batch width.

The shared-core extraction preserves this reactive inference policy for
direct clients and HTTP alike. `--suite core` adds one device-owner thread plus
the benchmark consumer thread, the same two application roles as HTTP without
its network loop. Historical direct-executor thread counts above remain unchanged.
Headless credit/cancellation, HTTP regression and the subsequent
[original-weight core GPU gate](CORE-GPU-RESULT.md) pass on `.157`. This run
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
[test closure matrix](TEST-COVERAGE-LONG-CONTEXT.md#isolating-reactive-value-from-native-batching).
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
MTP, PP batching and asynchronous forwards remain missing. RAM prefix reuse
has now been added explicitly in the C core; it was not supplied by the existing
reactive dispatcher.

The later [full-prefill/HTTP campaign](FULL-PREFILL-HTTP-RESULT.md) supplies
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


The [completed RAM experiment](STATE-GPU-RESULT.md) isolates this effect: core
C8 complete-wall throughput rises 51.14→106.02 tok/s, while per-job TG stays
13.40→13.42 tok/s. Inference process threads stay 36 for core/HTTP. This is
avoided prefill with unchanged batching/forward, not evidence that callbacks or
additional CPU threads accelerate the numerical kernel. At 128K TTFT falls
98.384→0.225 s for a full hit; fresh PP remains about 1335 tok/s in the off arm.

## Resident-trial interpretation — 2026-10-03

The [original8K repeat campaign](DGX-RESIDENT-BENCH.md) keeps the same reactive
generator/session path and one inference owner, with fresh state each trial.
Five measured observations at1/16/64 I/O workers give prefill medians
1997.920/1995.162/1991.177 and decode29.622/28.654/28.341 token/s. More read workers
do not increase warm throughput on this repetitive C1 workload. The earlier
single-run gain and actual profiled read concurrency remain scoped to that
window; they are not a general reactive or inference-thread speedup. Warming
includes filesystem, GPU and allocator effects, with no accepted-prefix reuse.
No randomized order, cold-cache control, concurrency or nonreactive control is
added. Keep I/O overlap, numerical C1 gains and serving responsiveness separate.
