# Actuator / Micrometer-inspired contract v1 (implemented subset)

`/actuator/llm/expert-stream` and the bench `expert_stream` records
share the core's admission and completed-call snapshot. An admitted
streaming model reports slots, planned and occupied bytes, completed
loads, file reads, copies, evictions and per-phase region/window counts.
The first ready observation includes the initial cache counters.
Unavailable counters are null. Reads of the snapshot do not advance file
or device work. These counts are distinct from device throughput and
kernel launch metrics.

R872 adds Q8 matrix-plan policy14/observed route13 for weight-hint delivery.
These provider-scoped IDs distinguish static selection and successful host
submissions from the old CU leaf. Native MTP/batch/prefill observations remain
valid. Metric names, units and PP/TG token/time boundaries are unchanged;
host dispatch counts, including graph construction, do not count replayed GPU
kernels. Normal GPU delivery remains unverified by the local CPU checks.

R556 adds the explicit `consumer` field (`native` or `panel`) to the private
ready diagnostic. Prepared-native pays the same allocation/preparation/loan
accounting but does not claim a panel consumer launch. The field is metadata,
not a new public metric or throughput denominator;actual launch requires a trace.

The R553 private model comparison emits one `LIE_Q2_PANEL_MODEL` JSON diagnostic
at load:ready slots/pack calls,additional mirror bytes,preparation wall ns and
validity,full future-session/deferred scratch reservation and observed memory
headroom. A native reason is explicit for unsupported or unavailable views.
This is not a public metric or a token-throughput denominator. CPU fake-SDK
fixture values are not model load,pack performance or physical memory evidence.

The private Q2 panel owner's introspection reports additional allocated bytes,
budget,ready publications,pack/reuse counts,borrowers and preparation wall ns.
Allocation accounting includes failed partial allocations and remaining storage
after a partial close. Ready publications are historical once closing begins;
they are not accessible views or a live-memory counter. Preparation includes
allocation/enqueue/drain,including failed attempts;it is not GPU kernel time or
PP/TG. A failed/nonmonotonic host clock invalidates preparation timing explicitly.
These fields are not exported as HTTP/Prometheus metrics. R555 records actual
model preparation/allocation and sampled memory;an exact device high-water
claim is separate. Existing public metric names/timing boundaries are unchanged.

Actuator metric registration and projections are owned by
`src/http/telemetry.c`. Its reactor-owned state holds metric handles,
publication cursors and debug observation flags. `server.c` reports response,
rejection, connection, tick and worker events through typed functions while
retaining libuv, the registry and connection ownership. This source split does
not change metric names, types, units or timing boundaries. The telemetry
implementation receives a synchronous borrowed view with only the registry,
worker, observation state and metadata it reads; `telemetry_bridge.c` builds
that view from the private server layout. No allocation is added per event.

## GLM53 metrics scope

GLM53 bench and server use the same core token, timing and retirement ledger.
The GLM attention-dispatch snapshot currently reports `supported=false`; it
does not report invented zero kernel counts as observations. No performance
claim follows from host fixtures or from linking the common ledger.


Pipeline diagnostics are published on regular server ticks and completed jobs.
`--debug-pipeline` and standalone Prometheus scrapes do not require a preceding
management JSON request. Job completion flushes the last human summary even
within the one-second output interval. Time counters sum the same canonical
nanosecond deltas converted to seconds; floating addition may differ from the
JSON integer total divided once by a rounding unit.

## Reasoning token accounting

Job `reasoning_tokens`, Chat `usage.completion_tokens_details.reasoning_tokens`,
Responses `usage.output_tokens_details.reasoning_tokens` and aggregate
`llm.tokens.reasoning` / Prometheus `llm_tokens_reasoning_total` use the shared accepted-
token ledger. `/actuator/llm.scheduler.reasoning_tokens` exposes its lifetime sum.
These tokens are a subset of output, never added again to throughput. Closing
markers and tokens spanning the close belong to the channel active at token
start. Byte length is not token count; MTP counts accepted target tokens only.
Answer logprob arrays exclude reasoning. API/stdout prefill/decode still use
one canonical throughput snapshot including all confirmed output.

## Reasoning completion diagnostics

Four additional core-lifetime counters classify retired physical jobs and
confirmed forced tokens. API fields live in `/actuator/llm.scheduler`:

| API / core field | Prometheus counter |
| --- | --- |
| `reasoning_only_stops` | `llm_responses_reasoning_only_total` |
| `length_in_reasoning` | `llm_responses_length_reasoning_total` |
| `length_in_answer` | `llm_responses_length_answer_total` |
| `forced_reasoning_tokens` | `llm_tokens_reasoning_forced_total` |

Thought-only means STOP with reasoning tokens and no answer bytes passing the
stop filter. LENGTH is classified by whether the reasoning frame remains open.
These physical retirement counts precede final semantic tool/schema validation;
they are not quality scores or replacements for `output_validation_errors`.
Forced-close tokens are a subset of existing output counts. Tokens after the
reasoning close marker belong to the answer even when they are forced model
separators; they do not inflate reasoning usage. API,
Prometheus's periodic projection and human `--debug-timings` lines read the
same core counters; samples at different times can differ. Chat `lie_timings`
also exposes per-job `reasoning_token_limit` and `forced_reasoning_tokens`.

## Exact token repetition

`/actuator/llm.token_loops` projects `lie_core_loop_snapshot`. Its current
`policy` applies to new admissions; an existing job retains its earlier copy.
The counters are lifetime totals of accepted output IDs only, excluding prompt
tokens, restored prefixes and rejected drafts. They are independent of the
optional pipeline clock ledger. Default mode is `report`; `off` skips scanning.

| API field | Prometheus |
| --- | --- |
| `observed_tokens` | `llm_loop_tokens_total` |
| `detected_jobs` | `llm_loop_jobs_total` |
| `episodes` | `llm_loop_episodes_total` |
| `stopped_jobs` | `llm_loop_stopped_total` |
| `reasoning_episodes` | `llm_loop_reasoning_total` |
| `answer_episodes` | `llm_loop_answer_total` |
| `last.period_tokens` | `llm_loop_last_period` |
| `last.repetitions` | `llm_loop_last_repetitions` |
| `last.end_offset - last.start_offset` | `llm_loop_last_tokens` |

`last` is null and latest-value gauges are unavailable before the first hit.
It is a bounded latest observation, not a per-request event archive. It names
the core job ID, captured mode, phase at detection, zero-based start and
exclusive detection/end offsets. `active_suffix` describes the last generated
suffix; it does not imply the job is still running. One continuing run counts
once; after a mismatch the next run must independently meet the thresholds.
`last.job_retired` explicitly marks retirement of that same recorded job,
including cancellation and failure. `last.live_active_suffix` is true only
when its last suffix matches and that job has not retired. A later unrelated
completion cannot retire a still-live repeating job; a new detection resets
the recorded lifetime. Historical `active_suffix`, offsets and cumulative
counters remain intact after retirement. These fields come from one core
snapshot, rather than joining independently sampled completion/job counters.
Snapshots retain these observations after retirement while the job is pinned.
`--debug-loops` prints the same core snapshot without logging prompt/output text.
Requests explicitly stopped by this guard count as cancellations, not natural
EOS or executor failures. These are repetition heuristics, not quality scores.

## Completion observations

`/actuator/llm.completions` and `--debug-completions` project
`lie_core_completion_snapshot`. `last` contains one latest retired job,
identified by the same job ID as the scheduler trace; it is null initially.
Direct clients can retain each job and call `lie_job_completion_snapshot`.
The snapshot describes physical retirement, before any later semantic
validation. A tool marker is answer bytes at this layer. `terminal_token` is
null when unavailable and is never added to generated-token usage.

`empty_open`, `empty_closed` and `empty_no_reasoning` count natural STOPs
without answer bytes, separating an unclosed thought, a seen closing marker,
and disabled reasoning. Immediate EOS is included, even with zero output.
`pending_close_bytes` identifies an incomplete closing marker.
`last.answer_whitespace_only` distinguishes a nonempty answer containing only
ASCII space, tab, CR, LF, vertical tab or form feed. `has_answer` retains its
byte-presence meaning. The `whitespace_only` aggregate counts natural stops
with that property; user stop strings, cancellation and length exhaustion are
excluded from this aggregate. Split output and MTP bursts use the same core
classification after reasoning and stop-string filtering.
`stop_token_known`/`stop_token_unknown` classify native STOP observations;
stop-string matches, length limits and cancellation are excluded. An unknown
ID can mean an unsupported provider or a non-token provider stop such as a
capacity boundary; it is not proof of a tokenizer failure.

Prometheus exports these five counters as
`llm_completion_observations_total{kind="empty_open"}` (and the other five
names). Logs, API and metrics share the core snapshot. The log prints the
latest record at each update, not a lossless per-request journal. No output
text, sampling override or extra inference worker is introduced.

## Prompt-preparation budget observation

`/actuator/llm.prompt_budget` projects the shared C17
`lie_core_prompt_budget_snapshot` (ABI1). It retains the latest retired job's
prompt-preparation result, including refusals. `job_id` identifies that job;
match it before joining the separately sampled `completions.last`. Neither
snapshot is a complete per-request journal. Before a retirement, job_id is0.

`observed` says preparation reached the tokenizer/context check. Early refusals
can have a job ID with observed=false; unavailable budget/status fields are
JSON null. `prompt_tokens_valid` is true only for the provider's returned OK
or BUFFER_SMALL requirement. `prompt_tokens_required` can exceed allocated
prompt storage; it never grants access to unprepared physical token IDs.

`context_tokens` is the configured core capacity. `requested_output_tokens`
preserves zero for an automatic request; `automatic_output` distinguishes it
from an explicit caller reservation. `output_limit` is the captured cap on a
refusal and the resolved cap after successful context preparation. Automatic
clamping, explicit-budget refusal and opt-in history truncation are unchanged.
`tokenizer_status` is the numeric LIE status, not a new HTTP error code.

`fits_context_budget` describes this preparation check only: subsequent
sequence creation, inference, cancellation or retirement can still fail.
The field contains no prompt, token IDs, error text or client identity and
does not run tokenization on GET. It is available only in a newly built server;
the active R871 Mini and frozen R874 source capsule do not contain this block.
Synthetic CPU validation does not establish a rejected original-model prompt's
physical count or solve the observed R871 recovery cycle.

## Optional pipeline diagnostics

`--diagnostics` enables the shared-core ledger without printing.
`--debug-pipeline` enables the same ledger and readable stdout summaries,
including normal `--debug-timings`. Both default off. Direct clients use
`lie_core_diagnostics_enable` / `lie_core_diagnostics_snapshot` (diagnostics ABI
3); changing mode requires no admitted or preparing jobs. Snapshots do not
reset counters. The mode can change only across job boundaries; incomplete
owner turns/polls crossing a mode change are excluded.

`/actuator/llm.diagnostics` publishes the exact ledger used by stdout and the
periodic Prometheus projection. `enabled` distinguishes unmeasured zeroes from
observed zeroes; `valid` describes clock/counter validity. Completed `prefill`
and `decode` calls reuse the canonical throughput timestamps. Prefill size
buckets count **new tokens per call**: 1–32, 33–128, 129–512 and 513+. Each has
calls, accepted tokens, durations and weighted rates. The last prefill also
records prior context, reused tokens, job ID and the selected chunk limit.
`prefill_shapes.full_chunk` and `.remainder` partition those same calls by
whether new input equals the admitted chunk limit. Their token/duration sums
equal the prefill ledger; a remainder does not identify why a boundary occurred.
Prefill timing begins after metadata/trace publication and ends immediately
after the executor returns. The earlier timer included the pre-call lock and
trace; no numerical throughput improvement is implied by correcting that scope.
Each job also records a separate monotonic admission-to-first-worker-step
duration. `queue_timing_valid` and `queue_ns` are in core snapshots and
direct core benchmark job rows; successful Chat timing JSON projects
`queue_admission_ms`. This is pickup latency, not the full wait for an
available model slot. It is excluded from executor PP/TG and has no GPU event
interpretation. A failed or regressing queue clock leaves the request running
and publishes a null queue duration.

`owner_other_ns` measures completed owner-turn wall time outside the separately
timed PP/TG/restore/capture calls. It includes preparation, token rendering,
validation and other unclassified owner work, potentially provider work: it is
not a pure scheduler or CPU-only cost. Active and idle owner polls are separate.
The opt-in `owner_cpu_ns` and `owner_cpu_turns` use the owner's thread CPU clock,
not wall time or GPU events. `host_cpu_valid` reports that clock separately
from the existing wall-clock `valid` flag. The `owner_snapshot_cpu_ns`,
`owner_prepare_cpu_ns`, `owner_steering_cpu_ns`, `owner_slot_scan_cpu_ns` and
`owner_store_cpu_ns` fields time selected call sites in that same thread. They
are independent observations and **not an additive partition** of
`owner_cpu_ns`: uninstrumented owner work remains, and a category can include
CPU spent in provider API calls. They do not measure GPU execution, GPU idle
time, blocked wall time, or CPU work in a different thread. Clock reads are
disabled with the ledger and add no device synchronization. Compare diagnostic
on/off overhead with a matched workload before using these values to guide a
performance change.
`decode_gap_ns` sums each job's previous decode end to next decode start;
`gap_other_service_ns` identifies intervening timed executor/cache work from
other dispatches. `blocked_ns` records completed output-credit/slot stalls.
Per-job gaps and blocked intervals overlap at concurrency and with each other;
they are **not additive wall-time partitions**. Ongoing blocked intervals are
not yet charged. These are host observations, not GPU event or kernel timings.
RAM capture/restore and SSD owner upload are separate from PP/TG; asynchronous
SSD file reading remains in the existing store counters.

Prometheus exposes `llm_diagnostic_time_seconds_total{phase="..."}` for
`owner.other`, `poll.active`, `poll.idle`, `decode.gap`, `gap.other_service`,
`output.blocked`, `cache.restore`, `cache.capture`, and
`llm_diagnostic_prefill_{calls,tokens,duration_seconds}_total{input_tokens="..."}`
for each input-size bucket. The equivalent
`llm_diagnostic_prefill_shape_{calls,tokens,duration_seconds}_total{shape="full_chunk"}`
and `shape="remainder"` project the second partition.
`llm_diagnostic_host_cpu_time_seconds_total{phase="turn|snapshot|prepare|steering|slot_scan|store"}`
projects the selected thread-CPU observations; `llm_diagnostic_host_cpu_valid`
is their validity gauge. Enable/validity are gauges. Counters accumulate only
observed enabled intervals; the owner never prints or performs network work.
Measure enabled/disabled overhead separately; do not infer a scheduling
slowdown from these counters without a matched workload.

## Shared core throughput

`lie_core_throughput_snapshot` copies one C17 ledger used by direct clients,
HTTP, metrics and optional `--debug-timings` stdout. `lie_throughput_rate` alone
calculates both rates; the HTTP layer formats and publishes them. Scraping does
not reset an interval. The same snapshot feeds registry projection and stdout;
separate HTTP requests can naturally observe different completed work.

The `throughput` object in `/actuator/llm` has `scope=completed_executor_calls`,
`mean_scope=core_lifetime` and
`instant_scope=current_one_second_service_chunk`. Each `prefill`/`decode` object
contains `calls`, `tokens`, `duration_ns`, `failed_calls`, `chunk_calls`,
`chunk_tokens`, `chunk_ns`, `valid`, `instant_tokens_per_second` and
`mean_tokens_per_second`. `cached_tokens` and `cache_count_valid` are separate.
No configured core means a null throughput object; a loaded but idle core has
zero completed counts and null rates.

Prefill counts only newly confirmed input tokens. RAM and SSD restoration add
to `cached_tokens`, never to prefill tokens or time. Decode sums confirmed
emitted tokens from valid selected rows, including accepted MTP output, and
counts each actual shared executor call's duration **once**. Rejected draft
tokens and non-emitted EOS do not count. Confirmed work may later be discarded
by stop handling, cancellation, token-text/protocol validation or transport;
these are executor-work rates, distinct from delivered-output rates and the
existing `llm.tokens.generated` counter.

The clock is the existing monotonic host completed-call timer. No extra
inference clock, thread or per-token allocation is introduced. Queueing,
preparation, client/credit waits, cache transfers, token rendering and network
writes are excluded. These are not device-event kernel times. The mean is total
tokens divided by total phase service time since core creation. The current
interval accumulates completed calls until reaching at least one second of
phase service; the next completed call starts a new interval. A single prefill
call may itself exceed one second. Idle wall time changes neither rate.

Throughput ABI 2 also admits `scope=prepared_phase_union` on the prefill
record when a provider implements owner preparation ABI 3. The outer scope is
then `per_phase`; decode retains `completed_executor_calls`. Both records expose
`active`. The prepared interval starts at accepted I/O submission and ends at
completed prefill or job cancellation. The core publishes complete overlapping
cohorts, counting their interval union once. Until all phases in a cohort end,
prior cohort counters remain visible and rates are unavailable. Per-job
`lie_timings.prefill_scope=prepared_phase_elapsed` identifies individual elapsed
times, which must not be summed. Initial request/capacity queues, cache transfers
and post-cancellation buffer draining are excluded. Ready dispatch delay is
included. Optional pipeline diagnostics continue measuring serial call service,
so their prefill time can differ from the prepared-phase union.

An optional next-chunk hint does not start another timed phase. It issues while
the current chunk's phase is active; the next phase starts at demanded submit
or promotion and includes any remaining exposed read wait. Its early I/O can
overlap the current chunk and must not be counted a second time in the next
chunk. Cache or steering work between phases remains outside PP. Prepared-row
wait/bytes below include hints, even when discarded; promotion is not a second
read/submission. The owner, API, stdout and core bench share these counters.

Prometheus `llm_prefill_prepared_scope` is 1 for this mode and 0 for completed
calls; `llm_prefill_active` counts unfinished phases. API, gauges and readable
stdout use the same core snapshot. The Qwen binding now admits this capability
when its reservation fits bounded row staging. Previously qualified binaries
retain their recorded clocks; the new binding has only CPU qualification.
Compare equal scopes before claiming a model prefetch speedup.

Empty, zero-time or invalid intervals render JSON `null`, Prometheus `NaN` and
stdout `n/a`, never an invented zero. Counters saturate; overflow, invalid clock
or a failed/uncertain executor call invalidates that phase's rates for the rest
of this core instance. Known confirmed counts and valid elapsed portions remain
visible. The ledger resets only with a new core. A full cache hit adds no PP
measurement; it leaves any previous aggregate PP measurement intact.

DS4's [server progress logging](https://github.com/antirez/ds4/blob/main/ds4_server.c)
uses delta tokens/delta time for its interval rate and accumulated tokens/time
for its mean. LIE uses the same ratios and readable presentation, with the
explicit executor-service/core-lifetime scope above; DS4's per-request wall
elapsed scope is different. No upstream logging code is copied.

The [host receipt](../development/validation/core-throughput-host-2026-10-09.json)
checks raw core counts, weighted arithmetic, shared batch duration, queue/credit
exclusion, RAM/SSD reuse, invalid clocks/overflow, unavailable gauges and
API/stdout parity. These fixtures are NOT-INFERENCE. Original-weight cost and
numerical qualification remain pending; Core-19 uses its frozen earlier binary.

## Prepared-row accounting

`lie_core_preparation_snapshot` (preparation info ABI 1) returns a copy published
by the existing inference owner. The `preparation` field of `/actuator/llm`, Prometheus,
`--debug-timings` / `--debug-pipeline` stdout and the core bench use this copy.
An unavailable provider reports `available=false`; zero counters in this state
do not mean measured zero I/O. A server without a core reports JSON `null`.

| Metric family | Meaning |
| --- | --- |
| `llm.preparation.available`, `.valid` | Capability availability and counter/clock validity |
| `llm.preparation.io_pending`, `.tickets` | Actual reads awaiting retirement and retained logical plans |
| `llm.preparation.volume{kind}` | Cumulative prepared, consumed or discarded F32 bytes; `read` counts encoded physical read bytes |
| `llm.preparation.memory{kind}` | Current owned plan/stage/reader allocations; `reader_output_borrow` aliases stage storage and must not be added again |
| `llm.preparation.wait` | Seconds summed from accepted submission to the first observation of completion, including discarded reads |

Prometheus maps dots to underscores, appends byte/second units and adds `_total`
to counters (for example, `llm_preparation_wait_seconds_total`). JSON and
core bench additionally expose submitted/bound/consumed/discarded plans, I/O
failures, encoded read calls/cache hits, allocation peaks and observed wait in
nanoseconds. Counts are cumulative over the core lifetime, including warmups.
Memory excludes thread stacks, allocator overhead and device/runtime allocations.
Peaks include reserved allocation attempts and are not process RSS.

Observed wait includes row planning, dispatch and owner observation delay. It
can overlap another request's compute and other reads: never add this sum to
prefill phase-union or serial executor-service time. A discarded plan retains
its memory and wait accounting until actual completion, even after its sequence
is gone. Counter overflow or invalid clocks make `timing_valid=false`; known
counts remain visible. This is host resource accounting, not a GPU kernel timer.
The [CPU receipt](../development/validation/qwen-preparation-host-2026-10-10.json)
does not establish original-weight performance or model continuation.

## Scheduler observations

The initialized `lie_core_schedule_snapshot` exposes policy/revision, owner
turns, progressing preparation/prefill actions and actual decode dispatches.
These describe scheduling, not throughput or device utilization. Counters
saturate rather than wrap; `counters_exact=false` identifies saturation.
Trace counters include attempted records, pending records and dropped records.
A nonzero drop count or invalid clock prevents a complete timing interpretation.

Opt-in scheduling traces use monotonic nanoseconds and per-admission identities,
including every selected row of a decode batch. Begin records describe intended
work; end records describe validated completed frontiers/tokens and per-row
status. Call durations retain the existing host completed-return meaning, not
GPU event elapsed time. Batch durations overlap across participating rows and
must not be summed. Tracing adds clock/metadata work when enabled and belongs
to diagnostic runs, separately from unprofiled performance comparisons.
The ring retains 128 records and drops excess records without blocking the
device owner. Disabled tracing performs no additional trace clock read or
per-token allocation. No HTTP/Actuator projection is added by this slice.

## Private initial-target diagnostic counts

R1180 keeps source callbacks separate from serialized records: the source
ceiling becomes16777216 after rebuild, while the record ceiling remains4194304.
`source_max_events` records the actual immutable budget. Source overflow,
missing callbacks and final I/O faults still invalidate capture and cause a
nonzero diagnostic exit. Existing historical failed receipts stay failed; no
public metric or throughput claim is added.
[Executed HOST checks and qualification limits](../development/validation/mini-sampling-source-budget-r1180-2026-11-16.json).

`--debug-sampling-initial-targets` is off by default and requires a private
sampling directory. `--debug-sampling-initial-only` selects the same records
as a standalone capture. In both modes the close line reports anchor/job counts, source
coverage, final-close status and numeric status. IDs, seeds, RNG words, row
fingerprints and prompt content stay in owner-only artifacts; no Actuator,
Prometheus or HTTP download projection is added. Capture source/cap/I/O failure
makes the diagnostic process exit nonzero without vetoing or retrying inference.
A footer can precede a later fsync/close failure: bind the actual server exit,
close log and artifact inventory independently. First-target hashing and I/O add
diagnostic overhead; these runs cannot qualify a throughput improvement.
[HOST qualification and remaining original-model gate](../development/validation/mini-initial-target-anchors-server-r1124-2026-11-15.json).

## Prefill configuration

`lie_core_prefill_snapshot()` and `lie_job_prefill_snapshot()` expose selected
chunk, immutable capacity and revision independently of timing/counter ABIs.
The management endpoint `/actuator/llm/prefill` projects the core's current
selection; it applies to new requests. A queued or active job may retain an
earlier revision. Native core JSONL records `prefill_chunk`, `prefill_capacity`
and `prefill_revision` per job, with chunk/capacity also in the run identity.
Capacity describes reservation, not executed tokens or throughput. Existing
PP/TG clocks and counters retain their meanings; changing the chunk performs
no numerical work. See [configuration](../guides/USAGE.md#context-and-concurrency).

Explicit native `--prefill-probe live|ram|ssd` results are functional records.
`prefill_transition` binds before/after owner-call counters and queued/admitted
chunk/capacity/revision; `prefill_live_result` binds completed calls and the full
peer output. `prefill_cancel` records actual cancellation during prefill and
retirement without output or engine failure. Cache probes emit five ordered
`prefill_cache_step` records with full-prefix cold/hot reuse and SSD drain status.
`prefill_probe_complete` retains all baseline output IDs. Sample timings remain
observations, and report readers refuse this run identity as performance input.
AR batch counters and MTP drafted/accepted counters describe different executor
paths; a successful MTP credit probe need not increase AR `decode_batches`.
See [native qualification commands](../guides/BENCHMARKS.md#full-prompt-prefill).

## Prefill attention dispatch

The independent `lie/dispatch.h` C17 observer counts actual host selections of
matrix/scalar, dense/sparse attention. The pinned producer records only trunk
prefill: decode, graph capture/replay and predictor attention are excluded.
One transaction encloses a changing `lie_sequence_prefill`; successful numerical
completion confirms its staged calls. A refusal/exception before completion
retains them as unconfirmed. Cancellation after numerical completion retains
confirmed physical work even when no output is published. Counts describe
attention calls and rows summed across layers, not launched-device completion
proof per kernel, prompt tokens, graph launches, throughput or reactive speedup.

The core publishes only after the owner returns; an in-flight client sees the
previous view without waiting for the device. Model-cohort deltas require the
same epoch, available endpoints, monotonic counters and no pending/overflow
flag. Additions saturate instead of wrapping; saturation makes exact deltas
unavailable. Maximum rows/mask words are lifetime maxima, including unconfirmed
calls, and are labelled accordingly. Geometry and mask-pitch refusals come from
the actual matrix-helper refusal. The original 2,048-word guard is unchanged.

Native core samples emit `prefill_attention_dispatch` with scope
`model-cohort-delta`; progress emits `model-cumulative`. Unsupported or non-exact
windows carry a reason and null totals. Fully cached supported cohorts may
validly have zero new attention calls. Standard synthetic fixtures and the direct Gufo-reference
client report unsupported; this does not imply zero GPU work. No HTTP meter,
inference thread or scheduling policy is added. `LIE_ATTENTION_DISPATCH_STATS`
is default ON; OFF disables production observer binding/recording. Its cost and
actual GPU dispatch still require final integrated qualification. Public C17
and C++17 contracts and focused host controls pass; the producer recipe is only
source-verified, with a coherent HIP rebuild deferred.

`dense_sampling` is a build/backend identity in actuator and benchmark metadata,
not a timer, counter or proof of GPU execution. Values distinguish the owned
C17 dense selector, Gufo control, unavailable backend and synthetic fixture.
It changes no inference-worker count or existing timing/count semantics.

Signed integer-bound compilation uses synchronous C17 construction work and
bounded stack scratch. Its reader work budget is a refusal bound; it is not PP,
TG, latency or a speedup metric. Builder allocation remains under the existing
builder accounting. The new contract introduces no serving metric or worker;
HOST parity does not establish whole-process or GPU cost.

The `1bff953` [Point GPU receipt](../development/validation/c17-sampling-point-gpu-2026-10-05.json)
records 37 AR/37 MTP controls and six fixed-TG128 sessions. Up to 44 observed
process threads include provider/runtime helpers; this is not a reactive-worker
count or speedup claim. Native `--progress-ms` snapshots are emitted on stderr,
independently of final measurement JSONL. `prefill_started`/`prefill_returned`
and confirmed per-job token counts remain progress, not completion or a finished
throughput sample. Sampled GTT/temperatures are observational resources, not
allocation-exact or device-fault qualification.

The matching `20777005` [composition/codec GPU controls](../development/validation/c17-binary64-point-gpu-2026-10-06.json)
observe up to 44 whole-process threads in both AR/MTP, including runtime helpers.
No inference worker is added. GTT/temperature samples remain observational;
these functional results establish no matched timing, allocation-exact cost or
reactive speedup.

C17 binary64 text/work bounds are admission limits, with no new HTTP timing,
counter or inference worker. Codec scratch is bounded stack storage; allocator
hooks in the [host oracle](../development/validation/c17-binary64-host-2026-10-06.json)
observe zero heap calls only during the selected public formatter/parser calls.
The complete QA process, provider containers, ICU, MPFR/GMP, model/device and
allocator-exact resources are outside that scope. No throughput or matched
original-weight cost improvement is inferred from host parity.

C17 immutable grammar composition reports construction `work`, `owned_bytes`
and `peak_owned_bytes` through its local view, without adding HTTP counters,
timers or inference workers. Byte accounting includes the C object, requested
array capacities, temporary quotes/symbols, tables and lexeme-origin storage;
it excludes allocator metadata, provider templates/predicates, ICU, process and
device memory. Work is an admission budget, not elapsed time or throughput.
[Host accounting/refusal checks](../development/validation/c17-composition-host-2026-10-06.json)
leave original-weight allocation-exact resources and matched cost open.

The C17 compiled-schema cache adds no HTTP metric, inference worker or timing
claim. Its optional inspection reports resident entries and key bytes only;
opaque handles, programs and transient insertion storage are excluded. Matching
allocation-exact resources and cost remain separate qualification gates.

The new sampler-history extraction adds no counter/timer or worker. Its selected
source/header/glue and exact integration recipe are bound in the provider build
receipt; this does not extend older dense-selector GPU qualification to history.
The new compact/speculative probability extraction likewise adds no worker or
metric. Its additional source/header/glue and exact recipe are receipt-bound;
`dense_sampling` still identifies the dense selector, not complete sampler or
model ownership. Caller storage includes transient bulk and probability scratch;
allocation-exact provider cost remains a separate gate. The new byte-grammar
runtime adds no worker or metric; its copied program tables, owned snapshots
and vector marshalling are extra bounded storage, still requiring measured
allocation-exact resources and matched cost. Schema/predicate/trie/cache
ownership is not implied by `dense_sampling`.

Numeric grammar extraction adds no metric or worker. Its copied policy and
per-call arithmetic workspace count as additional bounded allocations. The
current 45-file provider inventory and numeric edit recipe bind its selection;
`dense_sampling` does not identify complete grammar/compiler ownership. Actual
allocation cost and original-weight GPU comparisons remain separate gates.

The Unicode extraction adds no metric/worker. Copied DFA tables, unique graph
edges and optional reachability scratch are owned C allocations. The provider
retires transitional construction vectors after sealing; this is not a measured
GPU memory or speed claim. State canonicalization touches only a copied mask key.
The 45-file inventory and owned recipes bind the source selection. Vocabulary
trie/transition/cache policy and regex expression/derivative/partition/BFS
algorithms and regex syntax/assertion expansion are now C17. Unicode-set registry,
range translation and input buffers are C17 using ICU C APIs. ICU remains the
property/set/conversion dependency; JSON Schema compilation and provider container
storage remain transitional. Snapshot bridge planning/validation/copies use C17.

Vocabulary queries expose optional local counters for visited nodes, advances,
interned states (including dead/input slots), direct nodes, transition hits and
peak depth. These are not new
HTTP metrics or inference worker counters. Failed queries leave caller counters
unchanged. Fixture allocator peaks count requested payload only; they do not
establish whole-process allocations, GPU memory fit or provider latency.

Regex compilation adds no HTTP metric or inference worker. Its counted work
budget is a construction admission limit, not elapsed time or throughput.
Expression/derivative hash tables and temporary partition/BFS storage belong to
the C17 compiler. Fixture allocator peaks exclude helper headers, the provider,
whole-process and GPU allocations; original-weight resources and cost remain
separate gates.

Parser AST/expansion vectors are bounded C17 transient allocations and are retired
on success/refusal. The Unicode context owns UTF16 input, handles and registry arrays; ICU
allocates its own set internals. Own allocator hooks exclude ICU allocations. Counted work and fixture peaks do not establish whole-process
cost, GPU fit or speedup. No HTTP metric or inference worker is introduced.

Snapshot bridge planning adds bounded transient C storage for writable frame
views and input/output intervals. Heap-sort work is a construction budget,
not timing or throughput. Import states retire on any callback refusal;
private provider vector/string staging retires at the exception boundary.
No inference worker, HTTP metric or DS4 tensor/cache identity changes. Actual
whole-provider allocation cost and GPU continuation remain separate gates.

Grammar construction adds bounded C rule/class/table and
productivity/cycle scratch allocations. Its 64-million-unit default work budget
is admission accounting, not elapsed time or throughput. The provider retains
typed provider templates/predicates and leaf translation. The independent
fixture peak counts requested owned payload only, excluding helper headers,
provider/ICU/process/GPU allocations. No new HTTP metric or inference worker
is introduced; original-weight allocation-exact cost remains unqualified.

Schema equality/reference/conjunction adds bounded C scratch and private provider
staging, with no HTTP metric or inference worker. Sixteen inline equality pairs
avoid heap storage for small comparisons; larger frontiers use bounded growth.
The 64-million-unit work limit is a refusal budget, not timing or throughput.
Own allocator checks exclude provider/ICU/process/GPU allocations. Original-weight
allocation-exact resources and matched cost remain separate gates.

Finite-value/container construction adds a separate bounded C scratch stack,
quoted-byte/symbol buffers and required-name sorting. Sixteen inline traversal
frames avoid scratch allocation for shallow values; deeper values grow only
up to their declared limit. Shared property/character counts include nested
visitor work. Callback staging, cached predicates, binary-double serialization
and builder allocations have distinct ownership; the C refusal checks do not
measure their whole-process cost. This adds no inference worker or HTTP metric,
and its 64-million-unit work budget is not elapsed time or throughput.

This is a C registry and an Actuator v3 JSON shape, not a JVM or a full Spring
implementation. The official Actuator reference and Micrometer timer source
were retrieved; URLs, hashes and timestamps are in local evidence. Default
management listener: `127.0.0.1:19880`.

The HOST grammar handoff probe reports C++ calls and requested peak bytes only.
It excludes C buffers, whole compilation cost and model/device performance; the
private object size is host ABI specific. Existing runtime metrics/worker
accounting are unchanged. See
[ownership](../development/C17-SAMPLING.md#immutable-grammar-table-ownership).

`lie_json_store_describe()` reports live roots, cumulative accepted roots,
collection requested live/peak bytes and successful allocation calls. Byte
accounting includes the collection context, identity table and growth overlap;
it excludes root-domain heap, private projection allocations and allocator
overhead. Taking a root reduces live roots without refunding cumulative
admission. These synchronous diagnostics add no HTTP metric or inference worker
and measure no model cost or GPU speed. See
[derived value ownership](../development/C17-SAMPLING.md#derived-schema-value-ownership).

`lie_schema_prompt_describe()` reports exact prompt bytes, retained capacity,
requested live/peak owned bytes and successful allocation calls. Context,
terminating NUL, capacity and geometric growth overlap are charged; input,
builder/program heaps and allocator overhead are excluded. These diagnostics
add no HTTP metric or inference thread and establish no model speedup or whole
compilation cost. See
[prompt ownership](../development/C17-SAMPLING.md#schema-compilation-and-prompt-publication).

## Registry

Types: Counter (nonnegative increments), Gauge (explicit sampled value), Timer
(nonnegative finite seconds). Logical names use lower-case letters/digits,
underscores/dots; labels use lower-case letters/digits/underscores. `le` and
`__*` are reserved. Descriptions, units and tags are copied and owned. Values
are controlled at instrumentation sites, never prompt/request/conversation IDs.
Capacity is 64 metric families / 128 series / 4 tags / 12 finite histogram
bounds, explicit compile-time safety limits, not inference concurrency limits.

A metric name fixes its type, description, unit, tag-key set and histogram
configuration. Registration with reordered tag pairs returns the same series
handle; conflicting metadata/key sets or Prometheus name/suffix collisions are
refused. Families/series have registry lifetime; no stale handles from eviction.
Actuator detail exports the registered `meterType` (`COUNTER`, `GAUGE` or
`TIMER`) with each family. The monitor validates measurement statistics using
this field rather than maintaining a second name-to-type table. A gauge with
no available value remains JSON `null` and Prometheus `NaN`; Prometheus
metadata must identify it as a gauge.
Registration, updates and snapshots are mutex-protected. Shutdown must join all
registry users before destruction. JSON/export serialization runs on a detached
copy, not under the mutex. No GPU call or hardware query occurs in a scrape.

Counters/counts and finite bounds accumulate since process start; no per-request
reset. Counter growth beyond exact double integer range is refused. Invalid,
negative or nonfinite updates do not change the series. Timer sum overflow is
refused. Gauge aggregation overflow returns an error, not invalid JSON.

Timer MAX: three rotating 60-second buckets on the monotonic clock, maximum of
all nonexpired buckets. A recorded maximum lives between 120 and 180 seconds
according to its position in the rotation; after 180 seconds without new
observations it is zero. This is the declared Micrometer-style expiry=60s,
bufferLength=3 bounded maximum, not lifetime MAX and not an exact rolling
180-second event log. Count, sum and histogram buckets do NOT expire with MAX.

## Actuator JSON

`GET /actuator/metrics` -> `{"names":[...]}`.

`GET /actuator/metrics/{name}?tag=backend:hip&tag=model:qwen` uses AND filters.
URL-encoded colon and values are accepted. Duplicate keys/malformed filters are
400. Unknown metric or no matching series is 404. Only repeated `tag` parameters
are accepted. The result contains `name`, `description`, `baseUnit` (null if
unset), `measurements` and `availableTags`. Filtered keys are omitted from
availableTags; remaining values come only from matching series.

- Gauge: `VALUE`, sum of selected series; null if any selected series is explicitly unavailable.
- Counter: `COUNT`, sum of selected series.
- Timer: `COUNT` and `TOTAL_TIME` summed; `MAX` is the maximum of selected maxima,
  not their sum. Timer baseUnit is `seconds`.

JSON is `application/vnd.spring-boot.actuator.v3+json`. It does not contain
histogram buckets or invented p95 values. Header behavior is documented in
HTTP.md; no blanket Actuator compatibility claim.

## Prometheus mapping

Replace dots with underscores. Timer adds `_seconds`; bytes/seconds units add
that suffix to other types unless already present. Other units remain metadata.
Counter adds `_total`. Timer count/sum/max/bucket namespaces are reserved against
other meters, even when buckets are disabled.

Examples:

| Logical name/type | Prometheus series |
|---|---|
| llm.tokens.generated / Counter | llm_tokens_generated_total |
| llm.prefill.tokens / Counter | llm_prefill_tokens_total |
| llm.decode.tokens / Counter | llm_decode_tokens_total |
| llm.prefill.duration / Counter | llm_prefill_duration_seconds_total |
| llm.decode.duration / Counter | llm_decode_duration_seconds_total |
| llm.prefill.throughput / Gauge | llm_prefill_throughput |
| llm.decode.throughput / Gauge | llm_decode_throughput |
| llm.prefill.throughput.instant / Gauge | llm_prefill_throughput_instant |
| llm.decode.throughput.instant / Gauge | llm_decode_throughput_instant |
| llm.requests.active / Gauge (future) | llm_requests_active |
| llm.request.duration / Timer (future) | llm_request_duration_seconds_count, _sum, _max, _bucket |

Counter/Gauge have HELP/TYPE plus samples. Timer with bounds has TYPE histogram,
cumulative `_bucket{le="..."}` including `+Inf == _count`, `_count`, `_sum` and
separate TYPE gauge `_max`. Without bounds it uses TYPE summary for count/sum
(no quantiles) and a separate max gauge. Labels escape `\\`, quote and newline;
HELP text escapes backslash/newline. No exemplar/timestamp/OpenMetrics claim.
Content-Type is exactly `text/plain; version=0.0.4; charset=utf-8`.
Explicitly unavailable gauges emit `NaN`; finite updates make them available
again. Counters/timers retain their existing finite-value requirements.
The native monitor accepts canonical `NaN` only in the four optional
throughput series and the three latest-loop series with `TYPE gauge` metadata,
and JSON null only in their VALUE
measurements. Required readiness, uptime, counters and histograms remain finite;
negative rates, infinities, payload NaNs and incorrect types refuse. The new
phase token/duration, loop, completion and prefill-shape meters are recognized
as counters. Inventory validation uses the registry's bounded 64-family limit.
NaN-to-finite changes
retain the series layout identity. Both formats and the complete live native
monitor path have [focused host/sanitizer coverage](../development/validation/prometheus-throughput-host-2026-10-09.json).
The [October 10 controls](../development/validation/core-preparation-host-2026-10-10.json)
also cover the expanded inventory and unavailable loop gauges. The rejected
scrape and original command failures are retained in that receipt.

## Instrumentation actually wired now

| Name | Type/unit | Tags | Update point |
|---|---|---|---|
| runtime.uptime | Gauge/seconds | none | 250ms CPU loop tick, monotonic since start |
| runtime.ready | Gauge/dimensionless | none | model/executor open and non-poisoned; zero without model; worker notification / loop tick |
| http.connections.active | Gauge/connections | none | accepted TCP connection / completed close callback |
| http.server.requests | Timer/seconds | method=GET,POST,OTHER; status=2xx,4xx,5xx | from TCP accept until response enqueue (NOT network write completion); bounds .001,.01,.1,1,5,+Inf |
| llm.requests.rejected | Counter/requests | reason=backend_unavailable,queue_full,invalid_request | framed request refused at HTTP admission |
| llm.tokens.generated | Counter/tokens | none | worker's successful bounded decode/text results, sampled into registry on the 250ms loop tick; zero without model |
| llm.responses.tool_errors | Counter/responses | none | completed generation rejected by C17 tool-output validation; one observed failure per HTTP response, including multiple-choice Chat; no request/tool-name labels |
| llm.prefill.tokens / llm.decode.tokens | Counter/tokens | none | confirmed executor tokens from the shared core ledger |
| llm.prefill.duration / llm.decode.duration | Counter/seconds | none | completed executor time from that same ledger, counting shared batch time once |
| llm.prefill.throughput / llm.decode.throughput | Gauge/tokens_per_second | none | shared-core weighted lifetime mean; null before valid measurement |
| llm.prefill.throughput.instant / llm.decode.throughput.instant | Gauge/tokens_per_second | none | shared-core current service interval; null before valid measurement |

Throughput projection refreshes on worker notifications, the 250ms loop tick,
and before metric-detail or Prometheus reads. `/actuator/llm` serializes and
projects one copied throughput snapshot. Stdout reads that same copy. Registry
duration units are seconds; the source ledger retains integer nanoseconds.

A scrape's own HTTP timer is updated after its snapshot; different endpoint
responses are not a cross-request atomic transaction. Incomplete/time-expired
connections do not enter the response timer. These are truthful, deliberately
limited metrics, not substitutes for inference latencies. Streaming records
first header/role enqueue, not TTFT or stream duration; nonstream records final
response enqueue. Runtime readiness is not hardware/quality qualification.

The worker summary reports queued/active and completed/cancelled/failed generation
outcomes. These are not client receipt counters: transport may abandon queued
output after generation completed. Confirmed-token count can include later
abandoned queued output; executor-suppressed late cancellation is not counted,
nor is un-emitted EOS. Tool protocol validation occurs after generation:
`completed` can therefore coexist with an increment in `llm.responses.tool_errors`.
Such protocol failures suppress successful HTTP usage/timings/tool deltas, but
do not poison the executor or erase work already completed. This is not a GPU
compute-work or client-delivery meter.

Job terminal state/output notification and aggregate core retirement counters
are separate publications. A terminal job snapshot does not promise that a
simultaneous core snapshot already includes its completion/cancellation delta.
Clients checking retirement must consume core notifications and wait within
their deadline for the counters; the direct reactive probe does so while
preserving the held output loan. No additional inference worker is introduced.

Synthetic test executables have explicitly synthetic provider identity and may
exercise these counters. Their values never constitute inference throughput.
Original-weight observations are retained in [T0-LIFECYCLE.md](../archive/T0-LIFECYCLE.md),
the later tool/Responses checks in [OPENAI-GPU.md](../archive/OPENAI-GPU.md), and the shared
batch dispatcher measurements in [REACTIVE-INFERENCE-RESULT.md](../archive/REACTIVE-INFERENCE-RESULT.md).

## Required inference instrumentation (pending, not emitted as fake zero)

Engine counters, resource accounting and execution snapshots belong to the
shared C core, regardless of whether HTTP, benchmark or a future chat/eval client
submitted the job. JSON/Prometheus serializers and transport counters are client
projections. Current `lie_core_snapshot` and `lie_job_snapshot` expose the same
execution counters/durations to direct clients and HTTP. `--suite core` measures
client wall time from before submit to observed output/terminal and labels it
separately from per-job prefill/decode call time. It includes copying, preparation,
queueing, inference and consumption; its first-token clock is not first SSE write.
An internal core queue-duration clock and complete resource accounting remain
pending. Direct-core and HTTP results must label these different timing scopes.

`lie_job_info.output_token_limit` records the generation budget resolved after
full prompt preparation; zero means the job is not prepared yet. A direct
`max_tokens=0` or omitted/null HTTP limit selects min(remaining context, the
captured runtime ceiling, default 16,384). Explicit limits remain exact. This is a
budget, not an executed-token count; EOS, stop and cancellation may end earlier.
Chat projects it as `lie_timings.output_token_limit`; completed Responses and
stored replay use `max_output_tokens`. Model list/detail metadata advertise
configured `context_length` and the engine `max_output_tokens` ceiling so an
evaluation client can discover its actual limits.

The native direct-core client can sample these metadata with `--progress-ms N`.
Its stderr JSONL schema `synapse-lie.core-progress.v1` records per-job completed
prefill tokens/calls, cached tokens, confirmed model output, consumer-observed
tokens and executor-call durations. Global execution phase and started/returned
counters come from the core snapshot; each job has its own metadata lock, so
the collection is not a single atomic snapshot across all jobs. An in-flight
call contributes no new completed-input count until it returns successfully.
A failed call can increase the returned-call count with zero completed input.
`final_snapshot` marks the client's last observation before job release, including
deadline/failure; `retired` separately reports the job's retirement state.
These observations are not the credit-bearing `LIE_EVENT_PROGRESS` output event,
GPU kernel clocks or benchmark samples. Interval `0` disables them by default.
Result identity records `progress_interval_ms`; paired native reports require
the same value, treating a missing historical field as zero.

Independent steering-policy snapshots report completed retained target positions,
revision, effective history epochs, at most two outstanding plans, policy bytes
and staged bytes. The shared bank's vector bytes are separate. These are host
policy/resource metadata, not executed-token counters, GPU timing or evidence
that a numerical steering edit occurred. `lie_job_steering_snapshot` projects the
latest owner-confirmed policy, submitted/completed tickets, pending status,
application status and retained application position. The semantic image scope
is separate from the combined scope. The retained-request HTTP `/steering`
extension projects these snapshots without waiting for inference. Its optional
`/{choice}` suffix identifies one independent child. `schedule` reports a
creation-time plan's declared scales, attempted/applied status, actual positions
and terminal completion; an unreached step has a cancellation status and null
actual position. Extra stored-choice retention is charged to the record budget
only with an admitted bank. Native core
identity carries the complete binary32 scale schedule; every planned job reports
attempted/applied steps, actual positions, final scales and confirmed history/scope.
Optional progress includes the same schedule snapshot. Reports refuse unfulfilled
or crossed steps and compare the complete plan, treating absent historical plans
as empty. These host projections do not qualify numerical changes.
[Core/provider/cache binding](../development/STEERING.md).
The direct C model query reports immutable bank geometry/host vector bytes and
the private provider's owned device vector allocation separately from model
weights; allocator overhead and workspace are not included. The sequence query
reports the C17 policy metadata. `lie_core_steering_snapshot`, the backend's
`steering` object in actuator info/LLM snapshots, and native `core_ready.steering`
project the READY model admission. `host_vector_bytes` and `device_vector_bytes`
are vector-data counts, not allocation peaks or additions to reported weight
residency. Bank file/geometry hashes and initial FFN/attention scales identify
the admission; a synthetic fixture correctly reports zero device bytes.
No public GPU steering counters or performance
samples are qualified by the activation descriptor or syntax checks.
The 192-byte policy metadata serializes semantic history/scales/frontier only;
it does not restore source revision, capacity, allocation or executed-token
counters. A restore uses the destination's capacity and advances its own local
revision once. Typed policy/scope tails use ordinary retained RAM/SSD accounting;
the source binding adds no tensor scratch copy or runtime thread. Shared-worker
HTTP/bench live-policy projection is wired; GPU continuation remains pending. Host state
roundtrips and checksum validation are not numerical or performance samples.

The native core report requires positive prefill time and call count when new
prompt tokens are processed. Decode time and call count must agree, and confirmed
output requires a decode call. Prefill plus decode time must fit inside the
individual job's total wall time; durations from different jobs may overlap in
a batch. These checks include warmups. A fully cached prompt still has zero
executed prefill time/calls and no PP rate. An EOS decode may have no confirmed
output while retaining its actual call time. Invalid phase records are refused
before a summary or graph is written.

Core result identity additionally records `eos_policy`. The default `stop`
can end with an un-emitted EOS while retaining the completed call time.
Explicit `ignore` treats EOS as a confirmed token, including zero text bytes,
and requires the full declared output budget and a length finish. It does not
remove EOS from the sampling distribution. Paired reports refuse different
policies; a missing historical field means `stop`. This policy is independent
of the generation filters and progress interval.

The direct `single`/`multi`/`fresh` benchmark records `timing_clock` as
`CLOCK_MONOTONIC`. A sample carries `sample_begin_monotonic_ns`,
`sample_begin_wall_time_ns` (CLOCK_REALTIME, correlation only),
`prefill_begin_monotonic_ns`, `prefill_end_monotonic_ns`,
`decode_begin_monotonic_ns` and `decode_end_monotonic_ns`.
The two phase differences equal `prefill_ns` and `decode_ns` exactly; ordered
bounds exclude prefix construction, frontier copies and flow setup from the
timed GPU calls. These host bounds do not identify individual device kernels
or constitute preemption evidence. They are optional only for older raw
records with no clock declaration; partial or contradictory new bounds are
rejected by the native report. `prefill_seconds`/`decode_seconds` distributions
and `pp_*_s`/`tg_*_s` CSV columns expose measured duration separately from rate.

The default direct `corpus-walk` uses `measurement_contract=corpus-walk-v2`.
Each input row binds an exact physical-token frontier, its previous depth,
the corpus-prefix hash, and `concurrency`. `prefill_tokens_per_user` is the
frontier difference. Its common serial-prefill rate is
`users × prefill_tokens_per_user / prefill_ns`; this aggregates serially
prepared sequences, not parallel prefill. Its decode rate is confirmed output
from all users divided by one common reactive decode interval. The identity
sets `eos_policy=ignore`; every reported sample must fill `output_limit` and
must not stop early. `decode_batches` and `decode_batch_rows` witness the actual
ready-row dispatch for users >1. Checkpoint capture and restore/replay have
separate bounds outside the PP/TG intervals; one immutable state may be
restored to each independent sequence. The native reporter validates the
frontier geometry, physical prefix hashes, concurrency, EOS budget, dispatch
counts and phase ordering before CSV/graphs. Historical `ds4-walk-v1` retains
its fixed-step C1 natural-EOS interpretation and is never relabeled v2.
The producer refuses incomplete v2 output even when only raw JSONL is requested;
it writes a failed terminal event without accepting the partial sample.
Geometry factors must be finite JSON numbers in the CLI's accepted range;
coercible strings and booleans are refused.

At admission: accepted/rejected counters, active/queued gauges, input tokens.
On worker start: queue duration. TTFT starts at full HTTP request admission,
including tokenization and queue time, ends at first confirmed token ready for
output. Separately measure first actual SSE write and inter-emission gaps.
A speculative step may emit multiple tokens; SSE spacing is not per-token time.

On completed steps: prefill/decode durations and processed tokens, executor step
and batch-size distributions; on terminal outcome: request duration/completion,
cancellation and deadlines exactly once. Separate drafted/accepted tokens and
cycles/cost; AR is the reference. Zero/one-token requests produce no invalid
inter-token division.

On backend allocation/accounting snapshots: weights, active state, retained
prefixes, workspace, MTP/rollback and I/O buffers (shared RAM, no double count).
On cache/store events: hit/miss by RAM/SSD, eviction, failed/incompatible restore,
read/write bytes, save/restore duration and occupancy/budget. On queues/network:
backpressure, output bytes, paused rows and disk queue depth.

For prefix reuse distinguish physical prompt usage, reused frontier tokens and
new tokens actually processed. Count avoided prefill separately from executed PP;
cache hits must not inflate GPU prefill throughput. Record capture, serialization,
SSD read/write and upload costs separately from lookup and HTTP total latency.
Charge checkpoint storage, cloned active state and in-flight staging to their
actual owners; shared allocations count once. For vision account image/pixel/
patch work and encoder storage explicitly. None of these pending cache/modality
meters exists merely because the numerical dependency supports the feature.

Add these meters only with real update sites. Future percentile estimates must
use interval histogram deltas with a documented window and bucket interpolation;
no p95 is implemented or claimed today. Instrumentation overhead has not been
benchmarked on inference.

Responses uses the same admission/invalid-request counters, tool-output error
counter, worker generation and retirement counters as Chat Completions. Wire
text deltas/done projections are not additional generated tokens. Sampling
options configure per-sequence draw state; they do not redefine physical token
usage or executor-call timing. No modality or reactive-speedup meter is invented.

## Reactive inference dispatch

The scheduler mode is `single-owner-reactive-ready-batch`. `max_active` admits
1..8 independent sequences; `native_batch_capacity` reports allocated adapter
capacity. `decode_started/returned` count dispatch calls, including a shared
batch once. `decode_batches` counts calls with more than one selected row,
`decode_batch_rows` sums those selected rows, and `decode_single_calls` counts
scalar calls. These are dispatch observations, not successful-token counts;
setup failures before the numerical call do not increment them or per-job
`decode_calls`/`decode_ns`.
`generated_tokens` retains validated completed output accounting. Cancellation
during dispatch counts each affected request once, and cannot prove kernel
preemption.

Each participating request receives one completed decode call and the shared
call duration. Per-request durations overlap; summing them is not GPU elapsed
time or aggregate throughput. Credit stalls, prefill peers and network writes
remain excluded. The benchmark reports aggregate confirmed tokens over a common
wall interval, including the C inference dispatch and its flow bookkeeping.

## Implemented RAM prefix accounting

Core snapshots own `cache`: byte budget, retained and peak logical bytes,
lookups, hits, misses, reused tokens, captures, evictions, skipped captures and
entry count. `retention_policy` identifies utility-v1 or LRU;
`checkpoint_compression` identifies the build capability; `checkpoint_codec`
identifies the current writer (`byte-plane4-zstd1-v1` or `none`). Historical
reports may still name `lz4-blocks-v1`; current builds cannot read codec 1.
`expanded_bytes` is
the raw equivalent of currently retained states; `compressed_captures` counts
successful packs and `compression_attempts` counts eligible capture-path calls
(including calls refused by size/budget or the bounded benefit probe). A true
build capability does not imply any state was packed: current admission requires
at least 50% retained saving. These are not active GPU KV savings.
Exact DS4/KVC states, including semantic-scope bindings, remain raw and are
excluded from this generic aligned-state packer. The original-weight
RAM/SSD chunk-namespace probes record zero compressed captures even though
the build capability is ON
([functional receipt](../development/validation/prefill-cache-original-point-2026-10-07.json)).
`/actuator/llm` projects this object and reports the actual
`ssd_enabled` flag, false by default, plus a separate `ssd` object.
The budget covers the immutable descriptor/payload allocations, including the
in-progress capture after pre-eviction; it excludes allocator/driver overhead,
active sequences and model scratch. It is not total RSS or a memory-fit proof.

Per-job `cached_tokens` is the restored physical prefix, not newly executed PP.
Successful completion satisfies `prefill_tokens + cached_tokens = prompt_tokens`.
Chat usage reports `prompt_tokens_details.cached_tokens` on a hit; Responses
always reports `input_tokens_details.cached_tokens`. Prompt usage remains full
physical input length. Pure PP tokens/s uses only executed tokens and time;
a full hit has zero PP calls/time and no PP throughput value.

`cache_restore_ns` (HTTP `cache_restore_ms`) covers lookup plus completed restore,
including a cheap lookup on a miss. `cache_capture_ns` includes planning,
deduplication, eviction, allocation, completed capture and optional packing.
Restore includes full expansion when needed. These are whole cache
path durations, not isolated DMA bandwidth. Client total wall/TTFT includes them.
Counters reflect actual core events, independent of HTTP. Capture/restore do not
increment prefill/decode call counters; faults/cancellation can leave lookups
without a successful hit or miss. These timers do not establish kernel overlap.

## Implemented optional SSD accounting

`lie_core_info.ssd` and `/actuator/llm.cache.ssd` report quota, logical and
allocated file bytes, entries, pending operation, staging cap/reservation and its
peak, lookups, checksum-valid file hits, misses, durable writes, evictions,
skipped writes, errors, cancelled reads and successful file bytes/read/write
durations. Staging byte counters are **reservations**, not RSS/allocation peaks;
reads reserve the cap and keep it through owner upload/result release. A file hit
can still fail the provider geometry check and is distinct from actual reuse.

Job `ssd_cached_tokens` is a subset of `cached_tokens`; `ssd_read_ns` (HTTP
`ssd_read_ms`) is lookup/read/checksum and optional host packing time. GPU restore remains separately in
`cache_restore_ns`, and no avoided PP is credited as executed PP throughput.
Write completion may outlive its originating job, so write timing is store-wide.
The bench emits `ssd_drained` after graceful shutdown and adds SSD columns to
JSON/CSV. The precise [store contract](SSD-PREFIX.md) defines exclusions.
[Original-weight C1 SSD comparisons](../archive/SSD-GPU-COMPLETION.md) now report those
intervals at 8K/128K; full hits retain undefined executed-PP throughput. HTTP
with SSD enabled and concurrent SSD performance remain separate measurements.

Core bench identity and CSV include both build options; sample rows include raw
equivalent and retained bytes. Ordinary comparisons refuse differing build
features. `bench-report.py --compare-cache-build --compare ...` explicitly
permits only those feature differences, reports them, and still requires matched
workload/runtime settings and output tokens. This is an ON/OFF ablation, not an
unqualified model/server comparison.

## Direct-core reactive probe

Core benchmark identity includes the optional `reactive_probe` boolean. When
true, the client emits a `reactive` event instead of measured job/sample rows.
`scope=direct-c-core-held-loan-peer-cancel` identifies the check: one borrowed
text block remains held while a peer completes, then the held job is cancelled.
All bytes of that block must remain unchanged until release. The event records
peer and held output counts, borrowed token count, blocked rows, completion and
cancellation deltas, decode batch deltas and MTP draft/acceptance deltas.

These are functional assertions, without elapsed-time or throughput estimates;
the regular benchmark report requires measured samples and does not export this
probe as a performance comparison. The `synthetic` field retains its usual
meaning. Historical normal core records without `reactive_probe` remain readable.

The consumer waits for core-wide completion/cancellation counters after job
terminals. A successful row requires one completion and one cancellation; an
MTP probe also requires accepted drafts. A failed gate emits its actual error
and exit code. [Point GPU examples](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md#direct-reactive-core-and-q8-vision-gates)
retain both passing and failing gates.

## Prepared HTTP multi-user benchmark

`synapse-lie.http-multi-bench.v1` contains identity, prepared cohort records and
a required successful terminal record. Each cohort retains every participant's
request SHA, usage/cache counts, assistant output, raw SSE chunks and monotonic
client bounds for both preparation and measurement. All participants share
their phase's client start gate; all preparations finish before measured decode.
Payloads are greedy, thinking off, with distinct stable `X-Client-ID` headers.
Preparation generates one token; measured reuse may replay at most four prompt
tail tokens. Every participant, including warmups, must complete its budget.

`sum_request_decode_tps` is the sum of individual output/server-decode-time
rates. LIE `timings` and Gufo `usage.gufo` are distinct accepted timing profiles;
neither falls back to request-wall throughput. This rate sum is not GPU elapsed
time or delivered cohort throughput. `aggregate_output_tps` uses all output
over the interval from the common measured start to the last complete HTTP
response. `first_output_seconds` is the mean participant HTTP TTFT, distinct
from the direct core's first-token clock.

`preparation_wall_seconds` and `measured_wall_seconds` report the two common
intervals. `preparation_prefill_tokens` sums executed preparation tokens;
`executed_preparation_pp_tps` averages executed per-request PP rates, excluding
full hits. All-hit preparation has a null PP distribution. These are not cache
compression metrics. CSV/JSON contain measured median/min/max/count; four graph
panels keep executed PP, the two decode rates and TTFT on independent scales.

The native report revalidates usage, physical prompt counts, timings, request
hashes, phase gates, session IDs and complete output budgets before export.
Paired comparisons additionally require matching controls, payloads and physical
counts. Output hashes determine eligibility; unequal output yields no speed ratio.
Failed cohorts remain raw evidence and never contribute partial averages.

## Shared progressive cache policy

With `--kv-cache-ram-mb 0`, serialized host-RAM snapshots are disabled while
idle live-session retention remains enabled. `--kv-live-session-cache off`
disables the latter independently. Without RAM or SSD snapshots,
`cached_tokens` can therefore still contain `live_cached_tokens`; it cannot
contain restored snapshot tokens. Active attention KV is not disabled.
Only the combination `--kv-cache-ram-mb 0 --kv-live-session-cache off`, with no
SSD tier, requires `cached_tokens`, `live_cached_tokens` and
`ssd_cached_tokens` all to be zero.
`--suite corpus-walk-core` records the cache-OFF variant under
`core-cold-corpus-walk-v1` when live-session reuse is also disabled, with
complete-prefix prefill at every point. Its
`prefill_tokens` is the physical frontier, not the difference from the previous
point. The unchanged cache-ON `core-corpus-walk-v1` records exact prefix reuse
and incremental work. Different contracts/counts must not be treated as a
matched prefill comparison. Literal catalog inputs additionally expose
`prompt_type`, `prompt_catalog`, `prompt_catalog_sha256`, `prompt_text_sha256`
and `prompt_text_bytes`; these identify data, not a calibrated pp2048 recipe.

`/actuator/llm.cache.checkpoint_policy` reports kind (`ds4`/`legacy`), text-prefix
and finish-capture booleans, minimum/cold/continued/trim/alignment limits. Both
cache tiers expose `index_bytes` and `index_budget_bytes` separately from their
payload/staging pools. `cache_capture_ns` accumulates all completed captures of
a job, including periodic frontiers; asynchronous disk write duration remains
store-wide. SSD hits update persisted timestamps and hit counts. Build flags
and every core-bench policy setting are comparison keys. Historical records
without checkpoint-policy fields retain legacy interpretation. No hit metric
asserts DS4 file interoperability or a numerical/performance improvement.

The prompt-retention repair counts complete-prompt captures in the same counters.
Budget refusal to preserve a prompt increments RAM/SSD `skipped`; it is not a
backend or disk error. The SSD worker may refuse after candidate capture/staging,
so `cache_capture_ns` can remain nonzero even when no new file is written. No
metric reclassifies reused tokens as executed prefill. Source/build identity
distinguishes the repaired schedule from earlier `ds4` policy results.
Core benchmark samples also expose `cache_skipped`, `ssd_evictions`,
`ssd_skipped` and `ssd_errors` as cohort deltas. The final `ssd_drained` event
reports cumulative skips/evictions and durable entry/allocated-byte counts,
including writes that finish after a request becomes observable. Older records
without these optional fields remain readable.

The offline [KVC tool](KVC.md) reports `memory_bytes`, text/payload/trailer sizes
and optional Qwen structural-validation fields in its own JSON. These are not
runtime cache hits, throughput or device qualification. Its completed operations
do not change actuator/Prometheus counters or add inference threads.
The detached Qwen component mapper likewise adds no runtime counters. Its
caller accounts borrowed source/auxiliary buffers and output bytes; export
additionally budgets `16 * tokens` bytes of temporary position storage.

## Runtime state format

Backend diagnostics, server `--build-info` and core/state bench identities expose
`state_format`: `ds4-kvc-payload`, `lie-aligned-components`, `none`, or an explicit
`synthetic-*` fixture label. Core comparisons reject differing formats unless
`--compare-cache-build` is selected; the report records that difference. State
ABI-2 capture/read records also contain the representation version. Historical
ABI-1 reports remain readable as legacy evidence.

State SSD writes emit `ssd_prepare.render_and_admission_ns` separately from
`capture_ns` and worker `write_ns`; preparation renders text and admits the async
write. KVC retained/expanded bytes are equal and restore workspace is zero.
Full index allocation is included in provider session accounting; retained host
bytes do not describe total device memory. No new worker, speedup or compression
ratio is inferred from these format changes.

## MTP development observability

The lookup source candidate additionally owns internal copied and
copied-accepted cycle counts. Existing drafted/accepted counters still count
all proposals, including copied ones, as in the donor. Neural length-policy
feedback separately excludes rejected copies from neural failures. These
internal fields are host-tested only and add no public metric series or
throughput claim until the candidate is qualified and selected.

Completed MTP calls report `decode_mode`, `max_decode_output_tokens`,
`mtp_drafted_tokens` and `mtp_accepted_tokens` in Chat `lie_timings`.
The actuator executor snapshot includes aggregate draft/acceptance counts.
`decode_calls` counts per-row calls; `decode_tokens` counts confirmed output,
which can exceed calls. Proposed/rejected tokens never enter output throughput.
Counts exclude suppressed cancelled results. Core clients access the same job
snapshots. These are host completed-call timings, not GPU event measurements.

MTP cache reuse uses the existing `cached_tokens`, `ssd_cached_tokens`,
capture/restore timing and RAM/SSD accounting fields. `backend.prefix_state`
and the admitted MTP capability advertise complete predictor state only for a
state-capable composition. A true capability is implementation availability,
not original-weight qualification or a throughput claim. No new inference
worker or metric label is introduced by predictor transfers.
## VISION development observability

Vision prompt counts include image-expanded physical tokens. Executor prefill
time includes encoder work inside the provider prefill call; CPU image decoding,
resizing and prompt preparation occur before that interval and contribute to
client latency. Existing metrics do not isolate encoder time or image memory;
those measurements remain a qualification gate. Never label this combined
prefill rate as text-only prefill throughput.

Joint MTP/vision uses the same draft/acceptance and cache timing fields. Actuator
`backend.prefix_state` requires complete support for every admitted capability.
Core benchmark identity records `mode=mtp+vision`, predictor, draft request,
projector and encoded image hash. Comparisons require matching image and physical
input; differing AR/MTP policies remain visible so their costs can be compared.
Image semantics used for cache identity still come from prepared provider input,
not the benchmark's encoded-file hash. No additional device owner was introduced.

## Semantic output observability

The shared core counts `output_validation_errors` when a semantic client rejects
a complete turn. `/actuator/llm.scheduler.output_validation_errors` exposes that
count for direct clients and HTTP together. The existing HTTP tool-error meter
counts errors projected to HTTP; physical completed/failed executor counters
remain separate. Provisional starts and argument deltas contribute no additional
token credits or committed tool-call count. Their copied journal payloads count
toward the response record quota. No semantic parsing time is relabelled as GPU
decode time.
Job fields `semantic_checked`, `output_invalid` and `tool_calls`, plus the typed
terminal reason, are specified in the [event contract](EVENTS.md).

## OpenAI controls and response lifetime

Multiple Chat choices share the same worker, batching and token counters.
Wire usage counts the prompt once and sums all choices' physical output tokens.
Stop-hidden tokens still count as completed model work; they are excluded from
returned content/logprob bytes. Reporting probabilities copies adjusted target
logits on the device owner and normalizes them in C; it is an opt-in cost,
not a GPU-time metric. Explicit stop, bias and logprob requests use AR steps
while retaining native batching; ordinary requests keep their MTP width.

History lookup, stream replay and observers add no generated tokens, decode
calls or inference threads. Background cancellation waits for the same physical
retirement barrier as foreground cancellation. JSON/schema violations use
`output_validation_errors`; successful object compilation and host sampler
checks do not mark `hardware_qualified` true. Response history has its own
conservative RAM quota and TTL, independent of the KV cache statistics.

## Canonical cached conversation benchmark

`synapse-lie.http-curve-bench.v1` records the pinned Gufo recipe separately from
the simplified direct-executor and prepared-cohort protocols. Its identity binds
model alias, declared context, depth list, task, seed, output/prompt budgets,
warmups, repetitions, endpoint profile, requested AR/MTP mode and tolerance.
`request` events retain calibration, warmup, non-streaming prefix preparation and
streamed measured attempts, including the complete request, payload hash, actual
assistant text, raw response chunks, usage and monotonic HTTP bounds. The client
is a single curl-multi event loop and introduces no worker per request.

Each accepted `point` references its measured request index and records physical
prompt/cached/new-prefill/output counts, completion hash and draft counters.
`pp_tps = (prompt_tokens - cached_tokens) × 1000 / prefill_ms` and
`tg_tps = output_tokens × 1000 / decode_ms` use executed server phases.
`timing_source` identifies validated LIE `synchronous_executor_calls` or Gufo
`usage.gufo` phases; their implementations retain their distinct boundaries.
HTTP wall time, client TTFT and output over HTTP wall are separate metrics.
Phase sums cannot exceed complete request wall time. Measured output must fill
its budget; an EOS-shortened response fails the curve. Preparations retain their
actual reply even if their 8-token budget ends early, matching the Gufo recipe.

The offline report reconstructs calibration and all expected prompts, replies,
attempts and accepted points before aggregation. It requires the final successful
request/point counts and rejects missing events, altered payloads, output budgets,
terminals, timings and point aggregates. Statistics expose every sample, mean,
sample standard deviation, median and min/max. Unexecuted phases remain JSON
null and plot gaps. PP, TG, HTTP wall and TTFT use four independent plot panels.

Comparisons require matching protocol declarations and disclose exact request,
completion and physical-count equality per depth. Gufo's adaptive history may
differ between model quantizations; such a comparison is a workload comparison,
not numerical equivalence or an inference-quality certificate. These records do
not measure server cold loading or peak allocation. CPU fixture values remain
explicitly `NOT-INFERENCE`; they must never be published as GPU results.

Native HTTP benchmark identities retain the effective `timeout_seconds` for
each complete request. The configurable maximum is 86,400 seconds. The `http`
long-context preset defaults to 14,400 seconds; ordinary HTTP, curve and
multi-user defaults retain their documented values. A larger deadline does not
change PP/TG timing boundaries, inference workers or throughput, and does not
configure the server or the supervising campaign deadline.

C17 [root schema admission](../development/C17-SAMPLING.md#root-schema-admission)
adds no serving metric or inference thread. Its bounded work counter is a
construction refusal budget; it is not prefill/decode throughput or GPU cost.

## Spark packed expert diagnostics

The direct Antirez Q2 benchmark reports `packed_gate_up_prefill` and
`packed_gate_up_bytes`, plus the independent SP04
`packed_down_prefill`/`packed_down_bytes`, in its plan. Its trial
`execution_profile` reports
`packed_expert_bytes` actually resident and
`packed_gate_up_prefill.direct_enqueues` / `capture_enqueues` from the C17 MoE
dispatch, with the same two counters under `packed_down_prefill`. Direct
counts are submitted host calls; captured counts describe
graph construction, not replayed GPU calls. A nonzero resident byte count
alone does not prove kernel selection. The `.158` SP03 trace joins demangled
CUDA names to kernel duration for that proof; PP-only excludes initial sample
while PP-through-first-sample includes it. Fixed-route operator milliseconds,
traced kernel milliseconds and whole-window PP are separate measurements.
The SP04 matched trace selects the packed down kernel 192 times and reduces
its summed GPU duration from 1,792.80 to 1,309.17 ms; the single unprofiled
8K trial improves PP from 654.49 to 671.76 tok/s. Decode used original Q2_K
in that retained trial. The SP06 candidate adds separate
`packed_gate_up_decode` and `packed_down_decode` enqueue counters. They
distinguish decode selection from prefill; captured enqueues still describe
graph construction, not replayed GPU calls. The combined SP01–SP06 8K/C1
comparison passes with identical 256-token outputs, median PP
887.701→888.194 and TG 8.114→9.120 tok/s. Fixed-route instrumented
operator timings and the uninstrumented model rates remain distinct evidence.

The SP01–SP06 correction adds `packed_resident_mask` to the plan and trial
profile. `replaced_raw_expert_bytes` in the plan identifies the original GPU
storage avoided when both phases use packed operands. `packed_expert_bytes`
still counts actual packed storage; it is no longer necessarily an **extra**
copy. Trial `weight_resident_bytes` includes base weights, packed storage and
staged FP8. `fp8.stages`, cache hits and selected dense shapes distinguish
registered fused GDN/QSA FP8 usage from the previous native-Q8 fallback.
These are owner/dispatch counters, not performance or quality claims.

The corrected all-feature 8K/C1 comparison verifies GDN N16384 (144 calls)
and QSA N13952 (48 calls) select FP8, with144→336 cache hits and no staging
failures/denials. PP medians887.753→1018.771 and TG9.107→9.319 tok/s include
changed prompt state/output IDs; they do not isolate a decode kernel effect.
The observed process peak78,544→45,500 MiB is sampled from NVIDIA's process
allocation report, while exact avoided raw bytes are36,616,273,920. Neither
value is total host RSS. Both graph halves retain2 captures/253 replays.

SP07 adds `packed_dense_decode_bytes` to the direct Antirez-Q2 plan and
execution profile. The `q8_packed_k32` dense path label proves that an actual
decode enqueue borrows the aligned code/F16-scale planes; `q8_mma_k32`
continues to identify the original raw path, including joined GDN/QSA
fallback. These bytes are additive to raw dense residency and distinct from
`packed_expert_bytes`, which may replace original experts. `direct_enqueues`
and `capture_enqueues` are host records; graph replays are reported separately
and do not increment them. The same-binary C1/8K/TG256 review records a
9.299→10.259 tok/s decode median with identical output IDs and no material
prefill change. These are end-to-end trial rates, while the exact-head
CUDA-event comparison is an isolated operator diagnostic.

SP08 adds `packed_joint_decode_mask` and `packed_joint_decode_bytes` to the
direct plan, and `packed_joint_decode_bytes` to the execution profile. These
bytes are additional to `packed_dense_decode_bytes`; no child sidecar is
silently reused as a joined layout. The original-model 8K/C1 comparison
records `q8_packed_k32` for N16384/N13952 with the same direct/captured counts
as raw joined K32, unchanged generated IDs and 10.309→11.441 tok/s median
decode. Synthetic all-column equality and boundary oracles provide the
separate operator-level numerical check.

The phase-E C17 GPU resource inspection reports registered resource count,
metadata bytes, device/pinned bytes, refused creation requests and failed/
closing/drained state. These are owner accounting fields, not GPU utilization,
model residency, completed inference or exported throughput. Successful release
decrements the owned counts; a failed release retains them. No per-token JSON,
new public metric series or timing-definition change is introduced. Existing
session byte estimates retain their role; during a partial rollback trim they
remain conservative until the checked trim completes.

Vision input inspection separates device bytes/capacity, retained host staging,
committed prefix/delta and failed/closing/pending/retired state. Pending records
borrowed transfer sources, including an uncertain failed enqueue; it is not a
new throughput measurement. Device bytes stay accounted on failed close and
drop only after successful release. Input bytes preserve their existing device
meaning; retained host staging is a separate observation. No per-token metric
callback, HTTP series or PP/TG timing change is introduced.

Vision matrix plans reuse C17 matrix-runtime cache/submission/close observations.
These counts describe metadata ownership and accepted SDK submissions, not GPU
completion, numerical equality or throughput. The optional legacy vision Lt
trace keeps signed algorithm IDs, selected shape, workspace0, solution/kernel
names and first-plan/cache-hit identity. Names are callback-borrowed, and enabled
trace may query vendor names at execution. Such diagnostics must remain separate
from matched performance benchmarks. No public metric series is added.

The reduced MTP proposal-head candidate adds no public metric series or timer
boundary. Its device row/ID allocations are charged to the existing speculative
session estimate and actual resource bytes. The C17 host-owned-byte query
includes its bounded vocabulary body, bitset and ID table. Draft/accept counts
retain physical token semantics. The synthetic fixture's 27 cases/82,962
elements are correctness counts, not model tokens or PP/TG measurements.


Temporary checkpoint requests add per-job `checkpoint_replayed_tokens`,
`checkpoint_replay_calls`, `checkpoint_replay_ns`, `checkpoint_capture_ns`,
`checkpoint_restore_ns`, `checkpoint_payload_bytes`, `checkpoint_prefill_ns`
and `checkpoint_decode_ns`. They do not add a public metric series. The last
two are whole owner-phase elapsed windows, including readiness/orchestration;
`core-corpus-walk-v2` uses them for PP/TG. Existing per-call/prepared-phase
job timers remain separate. Snapshot capture/restore and prefix replay are
excluded from new-suffix PP/TG and retained in client total latency. Replay
counts as real physical work in core throughput/diagnostic counters. For these
explicit requests, `prompt_tokens = cached_tokens + checkpoint_replayed_tokens
+ prefill_tokens`; replayed tokens must never be labeled cache hits. Historical
non-checkpoint requests have zero added counters and unchanged accounting.

## Automatic host snapshot budget

The cache snapshot publishes `budget_mode` (`auto`, `explicit`, `off`),
`budget_status`, `desired_bytes`, `largest_state_bytes`, `observed_tokens` and
`context_tokens` alongside effective `budget_bytes` and retained bytes. Auto
status distinguishes waiting, sized, pressure, unknown memory, unsupported
complete state and overflow. Core bench identity stores a null
`prefix_cache_bytes` for automatic requests and numeric zero for explicit off;
samples carry the effective budget and status. Cached tokens never contribute
to measured new-token prefill rate; full hits report no prefill rate.

## Private encoded-row request-retention counters

Qualification-only `lie_row_request_retention_info` copies bounded-request,
successful-publication and bypassed-publication totals under the reader's
existing mutex. A bounded request may hit above the bound or bypass nothing;
the request count is not a count of useful speedups. Totals do not attribute
hits,service time or physical I/O to a phase/context. No public metrics ABI,
HTTP field or benchmark clock changes. Normal builds omit these private fields.

The private C17model owner also counts accepted limited/native plans and records
two128-depth bitsets. These are requested policy choices,not effective cache
publications or t/s: a plan below1024distinct rows is native at the reader.
Lookahead records once at admission,not again on promotion. A later original-
model qualification must reconcile owner choices and reader-effective counts;
neither counter attributes physical I/O,wait time or phase hit rates by itself.

R557records separate three-state load/preparation,72measured frontier timings,
12predeclared warmup frontiers and3diagnostic profiles. Allsixpair samples and
slow runs are retained. The measured short-context PP benefit does not change
public timing fields,normal admission or claim exact device highwater.

R558private load diagnostics may identify `consumer:short-prefill`. This declares
the fixed context policy,not a claim that every later forward uses panels.
Actual short and native-late call counts need separate GPU launch qualification.
No public metric/timer field or numerical count definition changes.
