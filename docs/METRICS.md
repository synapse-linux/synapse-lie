<!-- SPDX-License-Identifier: MIT -->
# Actuator / Micrometer-inspired contract v1 (implemented subset)

Shared GDN source admission (2026-10-10) now budgets two concurrent DEVICE
round-table sets, two pinned cycle controls and three cached HOST table blocks
per power-of-two size bin. These are planned upper bounds, not observed GPU
allocations or throughput. The collective alternates successive rounds between
two cycles and now accounts for two completion bridges. One Linux `epoll` FD
aggregates their notice/watchdog FDs; this adds descriptors, not inference
threads or a runtime throughput counter. Build and resource checks
are deferred.
Source-level acceptance now retains one old round's cycle/tables/status while
the next round uses the other cycle. The two-table admission is therefore a
possible concurrent ownership bound, not a measured peak or speedup. No new
latency series is attributed until the deferred matched GPU comparison.

The ModelOpt benchmark plan JSONL records `prefill_fp8` as `0` or `1` and
`kv_bits` as external `16`, `8` or `4`. With FP8 selected, the estimated weight
and cache-workspace bytes include resident BF16 group scales and FP8 row
scratch before context admission. These remain estimates until the opt-in
CUDA path is built and run against original weights.

`ple_fp8_tables` and `ple_nvfp4_tables` add physical format counts beside
`ple_bf16_tables`. FP8/NVFP4 effective storage remains mapped. The mapped
gather's `source_bytes` counts copied encoded rows; `staged_bytes` counts
the produced BF16 rows, so they differ for these formats. NVFP4 mapping
snapshots include both code and block-scale extents, without inferring
resident memory or storage traffic. This source is unbuilt and unmeasured.
[Mapping](ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

The BF16 PLE increment makes `ple_storage` an effective route: `mapped-ram`,
`ssd`, `mixed` (different table formats) or `legacy`. The additive
`ple_on_ssd_requested`, `ple_bf16_tables` and `ple_ssd_tables` report the request
and metadata selection separately. BF16 with requested SSD still has mapped
virtual bytes, copied-row accounting and `prefetch_schedule: none`; the request
suppresses cold reads/locks. Affine4 SSD retains unique-row accounting. A pure
BF16 mapped event uses `original-per-shard-balanced`; mixed events use
`ple_mixed_gather` / `original-per-table` and `per-table-format` byte scope.
Aggregate future lookup is true only when a table actually uses SSD read-ahead.

The original indexed capacity estimate still follows its requested
`mapped_tables` flag, including the BF16/SSD-request case. It is an upstream
estimate, not actual mapping/residency; mapping snapshots retain the real mapped
extent. No page-cache residency, disk traffic or performance improvement is
inferred. Source/report fixtures remain unbuilt/unrun.
[Mapping](ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

PLE reports now identify `ple_storage` (`mapped-ram`, `ssd`, or the older
`legacy` path) and `future_lookups_enabled`. Serial/collective RAM records use
`prefetch_schedule: none`; SSD retains `original-selected-prompt`. Reserved
future queue/worker fields still describe existing ownership, including the
RAM cold-start queue; they do not imply future gathers occurred. Successful
SSD gathers count unique row source bytes and all staged duplicate bytes.
`ple_ssd_gather` records `unique-rows-per-gather` and zero mapped virtual bytes;
`ple_mapped_gather` retains copied-row accounting. Neither reports physical
disk traffic or kernel page-cache residency. SSD indexed capacity omits table
payload from resident/mapped weights; the separate conservative owner bound
includes scratch, queue and worker storage. No new timing or performance
result is claimed; report and accounting fixtures remain deferred.
[Source mapping](ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

An optional PLE table scale contributes its actual checkpoint scalar bytes to
catalogue/group payload accounting. Its F32 value resides in model metadata;
native conversion uses the existing accounted temporary/source owners. Mapping
before scale loading does not increment table startup `started` or imply that
page reads have run. No timing or reactive gain follows from this source
conversion. Build, lifetime and numerical acceptance remain deferred.
[Source mapping](ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

KV4 source accounting now uses `positions*832 + ceil(positions/4)*256` bytes
per attention cache, including K/V, both F16 scale planes, raw index keys and
pooled keys. Cache count still includes the existing auxiliary head when loaded.
Allocation/reservation fields remain allocator observations, separate from this
logical payload formula. CLI JSON retains the requested `kv_bits=4`; admission
propagates that format to the actual engine. No measured memory fit or PP/TG
result follows from this source change. Focused accounting/CLI checks are
prepared but deferred. [Scope](ALGORITHM-PARITY.md#four-bit-kv-source-conversion).

Shared FP32 numerical source adds no metric, HOST worker or measured PP/TG
result. Pinned math correspondence is source progress; generated resource
use, throughput and reactive benefit await the postponed grouped campaign.
[Scope](CUDA-TRITON-F32-SOURCE.md).

Paired selected HC declares9856/down and6144/up bytes as sums of private
shared arrays. Raw input prefetch, current normalization and register loans
are source changes, not compiled footprint/occupancy or measured reactive/
PP/TG gains. No new metric or HOST thread is added.
[Current scope](CUDA-HC-DECODE-PAIRED-SOURCE.md).

At `6a21b77d`, selected HC declared6400/down and4608/up bytes of private shared scratch,
following direct post-dot parameter/XS reads. Those declarations establish no
compiled footprint, timing, thread/reactive or throughput improvement; no new
metric is added. [Scope](CUDA-HC-DECODE-STAGING-SOURCE.md).

Tiled HC decode selection changes source weight extents and omits internal-only
global NORM_SUMS/UP writes. It adds no metric, PP/TG result, allocation, event,
wait or thread. Existing resident weights and common scratch stay; no measured
memory/throughput/reactive gain is inferred. Build/model/performance acceptance
is deferred. [Source scope](CUDA-HC-DECODE-TILED-SOURCE.md).

Prompt-message snapshots expose admitted arena bytes, native nodes, normalized
message/output counts, JSON-materialized state, converted argument objects and original numerical scratch
peak. Arena payload includes reserved input/decoded/output capacities and native
indices; allocator overhead/stack and caller loans are excluded. Numerical
temporary scratch has a separate finite ceiling and retires before publication.
JSON output count stays zero until an explicit successful export; graph-only
admission reserves no export capacity. No JSON phase is forced into rendering.
No HTTP metric, PP/TG result or measured gain is added. Original grammar snapshot
semantics stay through shared parser extraction; all new checks remain postponed.
[Source contract](PROMPT-MESSAGES-SOURCE.md).

Native decoder/stream/stop `owned_host_bytes` reports requested retained payload
including descriptors, generated-ID capacity and copied strings/skip IDs; it
excludes allocator overhead, stack and caller-owned input/work/output loans.
Decoder transient JSON scratch retires before the retained view. Workspace
plans expose conservative raw/UTF8/filtered-ID extents for caller admission.
No HTTP counter, PP/TG sample, thread or measured gain is added. The text source
is uncompiled/unselected and all checks remain postponed. [Scope](TOKENIZER-STREAM-SOURCE.md).

Current MoE specialization adds no metric, timing field or HOST thread. Top-k
launch geometry stays; standalone combination uses512 values/128 GPU threads
instead of256/256. Model pair-output calls still defer blending to HC. No
acceleration or reactive gain is measured. [Source scope](CUDA-MOE.md).

Separate HC vector geometry adds no metric, timing field or HOST thread.
GPU threads per normalization/mix block change to128/64; launch counts change
only for separate normalization. These are source properties, not throughput
measurements or reactive gains. [Deferred numerical scope](CUDA-HC.md).

The complete QMM helper/decode source alignment adds no metric, resource charge,
timing or thread. Original common LaneTile constants preserve selected SM121
launch storage; source comparison proves no measured gain. Deferred build/model
acceptance remains required. [Source scope](CUDA-QMM-DECODE-V061.md).

Shared kernel setup snapshots now report capacity, occupied/configured entries,
failed/busy state, last callback result, admitted requests/hits/attempts and
owned/reserved HOST metadata bytes. CUDA memory admission includes its fixed
128-entry registry; partial allocation reports only actual retained metadata.
Failed attempts are retained; rejected admission does not increment counters.
A hit skips the SDK setup callback but is not a GPU completion or throughput
sample. No new HTTP metric or PP/TG timing field is exported. Current source is
uncompiled/untested; acceptance remains postponed. [Contract](KERNEL-SETUP.md).

QMM source now admits original explicit prefill variants0..11, with no new
counter, allocation accounting or default model launch change. The added
variants are uncompiled/unrun; existing recorded five-variant results retain
their original scope. [Source completion](CUDA-QMM-PREFILL-V061.md).

The engine's known graph HOST metadata now uses actual `max(8,depth+1)` row
geometry, rather than the smaller explicit startup warm count. This corrects
reserved table bytes at depth below seven; no new metric, measured result or
physical-fit claim follows. [Source-only correction](ORIGINAL-SERIAL-SOURCE-AUDIT.md).

## Original artifact storage — unqualified source

`owned_host_bytes` counts retained artifact owner, marker arrays, TokenizerInfo
and image payload allocations, including terminators. The client reports it as
`artifact_owned_host_bytes` beside the original capacity estimate and checks the
combined declared ceiling. Reserved transient parser storage is not retained
payload; CUDA Driver modules and original XGrammar internals remain separately
scoped. These input/accounting values prove no fit, GPU completion or performance.
[Source-only scope](ORIGINAL-ARTIFACTS.md).

## Graph runtime ownership — unqualified source

Graph context state reports successful device-barrier/capture/replay returns,
its retained references, open/failed state and HOST bytes. Serial graph snapshots
append that state. Its allocator view is parent-wide: admitted handles, graph
references, active private scopes and actual retained private segment bytes.
Default/private segments share total requested/allocated/reserved accounting;
private bytes are a subset, never an added duplicate charge. Recording can
retain deferred frees in allocated counters until insertion becomes legal;
queue retirement counts include that concrete retained ownership.

Three original outer/context device barriers occur per successful new capture,
plus the original final graph-warm barrier. Replays add none. Counters are
ownership/submission diagnostics, not GPU/model completion, physical-fit or
performance evidence. Opaque SDK stream/graph/exec overhead remains excluded.
No HTTP fields or new inference worker are introduced. Source is uncompiled/
untested and acceptance is deferred. [Runtime field meanings](CUDA-GRAPH-CONTEXT.md).

## Native weight array ownership — unqualified source

The additive weight array snapshot reports the native profile, admitted registry
capacity, retained acquisition slots, live GPU array count/bytes, actual
store/registry HOST metadata and bindings to the live global frequency array.
Failed acquisition leaves an empty retained slot; failed close may retain only
some live arrays. Frequency aliases add no allocation or requested-byte charge.
Weight-store device counters include successful independent allocations and
adopted raw cuts/frequencies once. They exclude allocator rounding and process
memory and establish neither residency, completion nor fit/performance.

Preparation's frequency counters clear after successful transfer to the weight
store; this is ownership movement, not free or completion of downstream users.
Loading plans expose registry HOST metadata separately from cold context storage
and retain a conservative packed-layout resident bound plus one128-byte global
frequency array. Original capacity receipts remain separate. No new HTTP metric,
synthetic benchmark field or inference thread is added. Source is uncompiled/
untested and qualification is deferred. [Contract](CUDA-RESIDENT-ARRAYS.md).

## Original capacity receipts — unqualified source

Native serial JSONL adds `capacity` with `scope=original-indexed-world1` and
`memory_observed=false` for metadata planning, then `true` for actual admission
source before loading. Estimates distinguish resident weights, three-times-
largest-group loading, cache/workspace, startup/serving peaks, their maximum
and reclaimable mapped payload. `mapped_tables_resident` is nullable; its value
is a planning decision, not observed locked/RAM bytes. Logical `context_window`
and physical `cache_slots` differ by the original speculative reserve.

For this source path, `accounted_scope=original-model-capacity-estimate` gives
`accounted_bytes` the original total-estimate meaning. The finite sum of owner
lifetimes remains `conservative_resource_bound_bytes`; per-owner limits are
diagnostic rather than that capacity estimator. Legacy paths retain their old
accounting. These are neither RSS/allocator measurements nor successful fit or
performance evidence. No HTTP fields or inference thread counts change. The
source remains uncompiled/untested. [Field meanings](CUDA-CAPACITY.md).

Native automatic rows now emit `idle_workspace_decision_pending=true` in the
initial metadata plan. That plan performs no capability observation. The later
observed receipt reports actual selected `prefill_rows`, automatic
`prompt_workspace_bytes_estimate` and `idle_workspace_expanded`. Zero automatic
workspace means no expansion; ordinary prompt storage still exists. Concrete
owner diagnostics are replanned for the selected rows, while original window/
restart/page decisions remain those of baseline admission. These source fields
are not allocation/completion or prefill-speedup evidence.

## Native table mapping accounting — unqualified source

Native PLE mapping snapshots sum actual retained mmap lengths for both component
and whole-file gather views, including component page prefixes and partial
creation/close. Aliases of the same file bytes are separate virtual extents;
their sum is not physical residency or duplicated page-cache storage. Metadata
plans include every mapping owner. Table payload/lock eligibility still counts
component payload bytes once, without whole-file aliases or page prefixes.
`retained_locks` sums the exact still-held intervals after forward rollback;
it counts component lock calls, not physical pages. No HTTP metric changes or
new inference thread. Current source remains uncompiled/untested.

## Weight preparation counters — unqualified source

`lie_cuda_qwen_weight_prepare_snapshot` reports source tensor loans, temporary
allocation loans, uncertain HOST-copy retention, failed state and bounded
context bytes. Counts describe ownership, not GPU completion or timing.
It separately reports persistent frequency loans/bytes and original completed
RoPE upload state; these do not publish complete resident weights. The shared
two-layer window reports queued layers, retained event handles, open-layer/
failed state, successful layer submissions and concrete oldest-event waits.
Partial-close counters remain ownership diagnostics, not load-time evidence.
Resident outputs remain charged to their owner. No HTTP field or inference
thread count changes; these source counters are uncompiled/unqualified.

`lie_cache_pool_snapshot_queues` adds registered queue/worker-borrow counts,
pending concrete event slots and unfinished retirement loans. CUDA snapshots
borrow this metadata; no counter represents event completion by itself.
`lie_cuda_weight_source_snapshot` reports public/retained tensor slots,
metadata bytes, successful named/direct acquisitions and source-byte totals.
Its source bytes publish only after the immutable source recheck succeeds;
repeated direct rereads count again. Shared physical segment reservation is
charged once to the parent memory pool; ReadAhead plans admit rounded live
requests and packet metadata rather than double counting those segments.

`lie_weight_ahead_snapshot` reports started/exited preparatory workers,
queued/running/READY HOST futures, queued keys, live GPU consumer loans,
stopping/failure state and complete admitted bytes. READY and notification
counts do not prove upload or inference completion. Eight workers are cold
preparatory I/O/upload workers, not additional model forward threads or a
reactive throughput claim.

Submitted keys exclude keys already queued; submitted runs use original
physical grouping. Taken keys count named removals, including failed futures;
dropped keys count explicit or shutdown removals, excluding absent keys and
consumer-loan release. Admitted bytes include fixed metadata/eight stack
envelopes and retained run host/packet/allocator plans until checked cleanup.
Borrowed model/index/Reader/notice/backend and SDK/OS overhead are separate;
this is not measured RSS, total GPU reservation or a fit/performance proof.
No HTTP wire fields change. These APIs are uncompiled/unrun/unselected;
[functional and deferred acceptance scope](CUDA-WEIGHT-READ-AHEAD.md).

## Original checkpoint-reader accounting

Serial `weight_reader_plan` reports a metadata/admission bound: 64 MiB logical
pieces, two pinned slots, reader metadata and the largest complete embedding-
plane pageable fallback. The client includes the complete bound in accounted
bytes before payload reads. The legacy peak-staging field continues to describe
its existing CPU preparation buffer, not these separately reported pinned slots.
Plan bytes are not actual RSS, CUDA context/event overhead or throughput.

The generic reader snapshot separates direct/failed mode, turn, uncertain
pending slots, creator borrows, active host calls and allocation loans. Read
counters count successful logical returns and source bytes; direct/buffered
piece counts include completed pieces in a later failed attempt. EINVAL
refusals count observed transitions/refusals, not ordinary I/O errors. Reader
source bytes and the resident owner's complete catalogue-load source bytes
have different scopes and must not be added as unique physical traffic.
Submission/event recording does not establish GPU completion or performance.

## Selected complete-table startup accounting

The cold plan separately counts range metadata, temporary reader metadata,
scratch buffers, requested reader stacks, source bytes and table/reader bounds.
All simultaneously live temporary readers are admitted before loading. Temporary
stack bytes exclude guards/TLS; planned source bytes are neither physical SSD
traffic nor resident RAM. Sparse gather metrics remain separate from cold reads.

Serial client records `table_startup_plan` and `table_startup_retired`. The latter
reports completed operations, pending operations and live scratch after actual
retirement; these are lifecycle counts, not throughput or GPU evidence. Typed
startup snapshots also expose attempted locks, completely locked tables and
retained logical component locks. Historical pin eligibility used an admitted
C envelope. Current native source selects the original capacity receipt;
its installed-model equivalence still requires deferred acceptance. Cold `load_ns`
includes early shared setup and table retirement; `shared_setup_ns` names that
setup subset and must not be added to cold load again for serial mode.

## Whole text-loading accounting

Complete text loading admits total packed resident bytes plus the maximum
temporary device group, and peak host staging, before reading weights. Existing
group/source metrics remain unchanged: `source_bytes` counts fully published
groups, so the held embedding does not count until mixer/head publish group0.
Failed attempts retain allocation counters for checked retirement. Loaded MTP
counts and State plans use effective presence, separately from checkpoint
capability. These are requested allocation/loading values, not SDK overhead,
physical fit, throughput or full original-algorithm parity. No new performance
measurement follows from HOST loading-order/byte/lifetime controls.

## Original table-page planning

Table-page plans expose exact source bytes, logical 16 MiB jobs, admitted readers
and requested scratch bytes. Scratch includes descriptors and up to eight
16 MiB buffers for the original policy. These are loading-plan values, not RSS,
pinned CUDA bytes or physical fit. Lock refusal/retained rollback state differs
from prefetch success. Synthetic-file/fake-lock controls establish no model
PP/TG throughput or reactive speedup; full cold-loader integration is pending.

## Serial benchmark timing and wire validation

Actual serial records retain unrounded original prefill/decode windows, cached
rows, client callback timestamps and separate retirement duration. Rates use
fresh prefill rows and returned decode tokens; MTP full committed/internal counts
stay explicit. Grouped callbacks can share a timestamp. First-only output has no
decode rate. Strict wire/CSV controls use fabricated data only; local controller
build/lifetime checks and sanitizers pass. No model throughput, reactive gain or
physical memory-fit result is implied. [Exact boundaries](CUDA-SERIAL-BENCH.md).

## Original serial request/startup projections — source WIP

Results expose unrounded prefill seconds, original cached rows/drafts flag and
has_decode; first-token early returns supply no invented decode throughput.
Prefix lookup precedes the timer; branch invalidation/markers/prefill/first
consumers and original end synchronization are timed. Lazy twin creation is
outside the fallback prefill timer. Engine/request/warm/fallback status exposes
actual phases, copied rows/limited count, HOST loan, stage/I/O/completion waits,
lazy twin and pending model tail. Facade metadata plus model-family reserved
metadata forms the total; runtime SDK opaque storage and physical fit remain
separate. No new performance/reactive gain measurement. Uncompiled/unrun.
[Boundaries](CUDA-SERIAL-REQUEST.md).

## Original serial/MTP decode projections — source WIP

Source exposes original returned/internal/committed token counts, rounds, trimmed
drafted and accepted counts, keeps/widths and `(returned-1)/seconds`. Start/end
clocks bracket the original device synchronization boundaries; final unused MTP
absorb is outside decode seconds. Status distinguishes stage polling, PLE IO,
completion waiting, callback activity, pending source, HOST result loan and exact
metadata reservation. Pending source can outlive scratch eligibility; logical
DONE/counters are not GPU/whole-model acceptance. Original boundaries block and
LIE guard/bridge overhead still requires measurement. Uncompiled/unrun; no new
prefill/decode/reactive speedup result. [Scope](CUDA-SERIAL-DECODE.md).

## Original serial draft projections — source WIP

Status reports logical proposals/limit/kept source rows/mapped/pending source,
HOST result loan, stage polling, chain/pick/once-map counts and exact reservations.
Private constructor failure retains the charged ceiling. Count0 can be logically
DONE while source is pending; this is not GPU-completed State or a decode timing
point. No new throughput, fit or reactive gain result. Uncompiled/unrun.
[Boundaries](CUDA-SERIAL-DRAFT.md).

## Original serial first/main consumer projections — source WIP

Status reports phase/rows/keep/emitted/first, HOST result loan, stage polling,
round/first-token counts and owned family reservation bytes. Serial status adds
consumer presence/activity. Failed SDK construction retains its full reserved
ceiling; this is not actual allocation, residency or fit. Main result point
precedes queued commit; round counts imply no generation-end completion/timing.
No new prefill/decode/reactive speedup result. Uncompiled/unrun/unqualified.
[Metric/lifetime boundaries](CUDA-SERIAL-SAMPLE.md).

## Current grammar collective/controller projections — source WIP

Resource API reports owned/borrowed reply/compiler/tokenizer C bytes, private mask
reservations and actual successful allocation handles, plus mask reservation peaks
and cumulative counters that survive reset. Original compiler cache/compiled estimates
remain estimates; external exact bytes unknown. Bench JSONL reports calls/skips,
enqueues, checked HOST frontiers and mask takes after parent retirement separately
from emitted neural tokens. Uncompiled/unrun/unqualified; no fit/performance inferred.
[Scope](GRAMMAR-CONTROLLER.md).

## Original CUDA grammar mask projections — source WIP

Mask plans report admitted DEVICE/pinned/C metadata bytes, distinct from actual
allocation handles/pin shown in status for partial creation. Allocator physical
segment overhead remains separately authoritative. Counters distinguish calls,
no-mask skips, successful kernel/device-copy submissions, checked original
transfer HOST frontiers and masks completed after parent retirement. The mask
adds no queue/event/inference worker. These library fields are not HTTP metrics,
confirmed neural tokens, GPU numerical acceptance, native fit or reactive gains.
Core/client aggregate admission/export and grouped qualification remain.
[Scope](CUDA-GRAMMAR-MASK.md).

## Shared grammar resource/control projections — source WIP

The new library exposes exact first-party compiler and reply scratch metadata
bytes, serialized tokenizer input bytes, bounded row/vocabulary geometry,
constraint/hold counts, original active/finished/failed state and successful
window input/kept/constrained rows. `advanced_tokens` counts successful ignored
inactive tokens and matcher accepts before a terminal/failure; ignored tokens
after termination do not increment it. A failed DFS can mutate its matcher
without publishing a completed window or incrementing window success counters.

Original compiler cache/compiled grammar bytes are estimates. External live
tokenizer/matcher/allocator bytes remain unknown, with explicit zero known
flags; never add them as exact aggregate fit. Compiler max_threads8 is original
compilation policy, not inference parallelism. These library fields are not
HTTP metrics, successful GPU masks/tokens, throughput or reactive gain. Native
controller/client exports and grouped checks remain. [Scope](GRAMMAR-CONSTRAINT.md).

Selected-row gather plans now report original iterator dimensions/strides,
actual vectorized16/generic128x8 launch and admitted hardware grid cap. Capture
metadata includes the actual bounded SDK profile count through maximum_batch,
with no fixed16-entry limitation. These are admitted resource/launch metadata,
not completion, native-fit, numerical or throughput evidence.
[Unqualified source scope](CUDA-LOGPROB-ROW-GATHER.md).

Concrete capture status distinguishes accepted/completed/current chunk rows,
owner/collector holds and successful capture/chunk/checked HOST frontier counts.
Core logprob_resources sums currently retained profiles, admitted DEVICE/pinned/
metadata bytes and separately borrowed unique-collector metadata. Incomplete
profile counts expose failed admission; their partial buffers remain visible in
the shared allocator, not a fabricated complete profile total. Replacing an
unbound profile may remove its counters: these are not monotonic whole-engine
lifetime counters. Bench JSONL records raw-target rows and profile counters,
independently of sampling policy. No measured PP/TG/reactive gain or native fit
is established by this uncompiled/untested source.
[Current owner/observation contract](CUDA-LOGPROB-CAPTURE.md).

Raw-LSE source status reports owner metadata, immutable binary file extents,
successful driver submissions and poison state. Artifact bytes are not GPU
allocation bytes; module/context loading must be included in eventual native
fit. Submissions are not completions or measured latency/throughput. Key role
extents/lifetimes are not allocator totals. No inference logprob/PP/TG metric or
reactive gain is established by the new uncompiled/untested numerical components.
[Source-only observation boundary](CUDA-LOGPROB-NUMERICAL.md).

Shared Stream counters now record verified rounds/full drafted-window rows,
accepted outputs beyond each round's own token, minimum rows and replay carry.
Request snapshots expose physical done/error masks and actual draft cohort
counts. Capture precedes commit; counters follow checked State publication;
draft proposals remain unverified and emission follows completed chaining.
Raw explicit nanosecond timings have no original rounded-clock acceptance yet.
HOST controls establish no new acceptance-rate/PP/TG/reactive speedup.
[Current request/metric boundary](CUDA-REQUEST-ROUND.md).

Selected drafts add actual MTP MoE submissions, without increasing main rounds
or accepted/generated-token metrics. Plans include controller/kept scratch.
Sixteen HOST traces establish no GPU arithmetic, acceptance rate, PP/TG or
reactive speedup. Candidate extraction/readback timing remains unqualified.
[Draft binding scope](CUDA-MTP-DRAFT.md).

Draft metadata plans account for all controller/sampler allocations. Packet
confidence is a raw-logit temperature-1 probability, not acceptance rate,
quality or throughput. Proposals are unverified and add no generated-token
metrics. Original HOST traces/packet comparisons establish no new PP/TG,
CUDA arithmetic or reactive speedup. [Scope](DRAFT-POLICY.md).

Selected absorption adds one actual MTP MoE submission, without draft token/
throughput publication. Plans include maximum residual clones and immutable
prompt/next metadata. Stage polling adds no full drain/completion event. HOST
order/sanitizer controls are not numerical or PP/TG evidence. [Scope](CUDA-MTP-ABSORB.md).

Private MTP computation increments actual MoE submission count but publishes
no accepted draft tokens, latency or throughput. Collective resource plans now
include dedicated draft flags/pinned tables and metadata. Twelve HOST wiring
cases and sanitizers add no PP/TG measurement; previous GPU rates stay bound
to their actual source checkpoints. [Compute scope](CUDA-MTP-FORWARD.md).

CUDA bench plan `draft_head_rows` is the clipped original default ID count;
`draft_metadata_bytes` is new owned catalogue allocation. Aggregate loading/
staging/accounted budgets include reduced head, I64 map, gather scratch and
that metadata. `source_bytes` includes selected successful checkpoint payload,
excluding generated ID-map bytes. These fields establish neither draft
execution/acceptance nor new PP/TG rates. [Scope](CUDA-DRAFT-HEAD.md).

MTP input-stage U32 statuses are device producer/consumer fault frontiers, not
token, latency or acceptance metrics. HOST wiring checks and original compiled
artifact collection add no native PP/TG measurement. Whole MTP and matched
performance acceptance remain open. [Input-stage scope](CUDA-MTP-INPUT.md).

CUDA bench plans add `weight_groups` and `mtp_weight_groups` (zero or one).
These count loading groups; resident/loading peaks/staging/accounted budgets
include configured MTP. They count neither draft execution nor acceptance.
Loader `source_bytes` remains cumulative successful payload, including reloads;
READY includes configured MTP. HOST results add no PP/TG measurement and leave
previous GPU evidence bound to its original sources.
[Loading receipt](benchmarks/2026-10-06/mtp-weights/verification.json).

Source `3f242791` completes native and fresh unchanged-original C2 controls
at 8K input/256 output per request, matching 512/512 greedy IDs. Common-interval
aggregate decode is 50.19448/49.29479 token/s (**+1.83% observed**). Define
start=max(first token timestamps), end=min(last token timestamps); count
`start < token_ns <= end` over both requests and divide by end-start. This
excludes prefill and the final solo tail. Actual counts are 502/503; native
cohort timestamps and original sequential callbacks retain their boundaries.
This is distinct from whole-generation512/wall-time throughput 29.62003/30.98034
token/s (-4.39%), which includes both prefills and the solo tail, excluding
loading/startup. Cumulative prefill16384/max(first timestamps) is 2290.45/2643.87
token/s (-13.37%). Per-request wall times include peer prefill and are not
steady decode rates. Arrival/first-output roles differ between arms.
Both native C1/C2 record16 gather workers, one direct and one future worker;
the raw plan's `io_workers=1` refers to direct I/O, while CLI `--io-workers16`
selects the separate gather pool. No inference worker is added. Single trials
and differing constructor warm/cache histories do not qualify full performance
parity or reactive causation. [Raw-bound values and definitions](benchmarks/2026-10-06/collective-c2-gpu/comparison.json).

The real `305bdfa1` C2 attempt exits3 at second-request sampler alignment.
Failed/partial trials are excluded from throughput acceptance. It emits4/0
tokens, despite run submission counters being zero: those legacy failure
counters are populated only after successful loop completion and cannot prove
absence of GPU work. Raw failure evidence remains intact. Shared workspace
planning now includes required tail padding consistently in allocation/budget/
retirement; corrected `3f242791` C2 succeeds as reported above. The failure
retains its original source and excluded throughput.

Current collective plan/run records add
`prefetch_schedule=original-selected-prompt`; reports reject plan/run and
resident-trial drift. Forecasting is selected-only and uses full configured
width. This identity and HOST fixtures do not qualify I/O overlap or speedup.
Actual preceding `a0dd250a` C1 observation is 2,315.07/31.05 token/s at 8K/256,
with all IDs matching. Observational exports preserve single-trial/source
limits; stochastic sampling and full performance parity remain open.
[GPU observations](benchmarks/2026-10-06/collective-sampling-gpu/comparison.json).

Collective bench records identify `gdn_flow=collective` and, for resident runs,
`state_policy=shared-original-slots`. Group DEVICE/pinned/metadata budgets are
charged once; per-request sampler/client storage is additional. Planned bytes
remain conservative admission bounds, not physical peak measurements.
`collective_rounds`, `mixed_layers` and `moe_launches` describe submissions.
Per-request prefill/decode window times have `timing_scope=shared-round-wall`:
they include scheduling/I/O and overlap between requests, so they cannot be
summed into GPU time. Token timestamps/TTFT retain their existing wall-clock
meaning. Reports reject algorithm drift and allocator failure observations.
Fixture reports establish format compatibility only. The first actual C1
8K/256 native record also exports successfully; its raw timings and the
unchanged-original control are now retained. One pair with different startup
policies does not qualify performance parity or a reactive speedup.
[Scope and complete timings](CUDA-QWEN-COLLECTIVE.md#first-gpu-integration-result).

Current collective run records add a nested `admission` object without
changing event ordering. It retains original gate room/reserve/held bytes,
per-trial waits/ends, free slots and capacity/held maxima observed between
rounds. Held bytes are logical cache-growth accounting, not pool-reserved
bytes or physical GPU peak. These maxima do not measure transient relocation
peaks. JSON reports preserve the object; timing CSV/graphs retain their
existing scopes. A pressure termination makes the trial unsuccessful rather
than entering a throughput aggregate.

The actual ABI2 8K/256 record now exports that object: room 41,227,132,928,
reserve 2,147,483,648, peak held 295,206,912 bytes, waits/ends zero, free slots
five and peak capacity 16,384. Before/after first-trial observations improve
prompt-to-first-sample throughput by 0.69% and decode by 6.44%; full parity and
a reactive benefit remain unqualified. Automatic cross-build ranking refuses
raw CUDA records lacking embedded build/qualification identity (retained
exit 1); standalone native exports succeed. Explicit comparison plots remain
observational and bind retained source-qualified records externally.
[Timings, exports and limits](CUDA-QWEN-COLLECTIVE.md#admission-gpu-result-and-observed-improvements).

Current collective plan/run records identify `prefill_schedule=original-priority`
and explicit `decode_share`; reports reject plan/run or resident-trial drift.
The additive core prompt snapshot exposes original EWMA round/row seconds,
their initialized flags, per-slot background/skipped-pass counters, current
row bound and last timed round. These are scheduling observations, not device
time, utilization, model correctness or reactive speedup. The current policy
is selected by the C1/C2 model runs above; full State/logit/pressure qualification
remains open. Preceding GPU timing claims retain their source.

Collective plan/run records now add
`sampling_position=absolute-state-position`. Both DEVICE and HOST sampling
use the READY core position, rather than the generated-output ordinal.
Reports preserve this identity and refuse plan/run or resident-trial drift;
older records without the field retain `unspecified`. The field identifies
sampling semantics, not logit/state/performance qualification. Temperature-zero
historical timings and token matches remain valid.

Historical component contracts follow.

Original shared startup now separately plans exact initial requested payload,
conservative admitted cache relocation/transient payload, pinned backing and
bounded auxiliary metadata for all States and common buffers/GDN. Fixed BF16
dummy scales count in actual payload but not original context cache accounting.
The same native pool reports requested/allocated/reserved bytes. Constructor
test counts and 1M-window metadata establish no GPU fit, PP/TG throughput or
reactive gain. [Physical owner and qualification](CUDA-QWEN-SLOTS.md).

Shared GDN fixed DEVICE bytes now charge only five original Scratch tensors.
Exact round DEVICE tables have no startup allocation; maximum table extents
remain in `fields.bytes` and are admitted alongside maximum transient Y.
Pinned admission includes private controls and all retained physical cache
backing through a conservative two-block-per-power-of-two-bin bound. Cached
backing and live logical loans are distinct; `owned_allocations` reports the
five fixed tensors, not every transient allocation. HOST request/reuse controls
are not throughput, physical-fit or general PyTorch allocator acceptance.
[Current resource contract](CUDA-QWEN-GDN.md).

Historical component qualifications follow. Their test counts and open-gate
statements apply to their recorded source checkpoints; the current GDN table
factory boundary is described above and in [the current owner contract](CUDA-QWEN-GDN.md).

Shared Qwen-GDN planning separately reports fixed owned DEVICE bytes, maximum
transient Y, pinned staging and owned metadata. Borrowed P/OUT/XS stay charged
to the original buffer group. Native pool requested/allocated/reserved and
idle-reuse accounting retain their meanings when Y is returned on the same
queue. Holds/poison/closing/remaining allocations describe ownership. The 48
HOST tests/480 tensor comparisons measure no GPU fit, batching, PP/TG or reactive
speedup; collective model selection remains open. [Scope](CUDA-QWEN-GDN.md).

The separate-field GDN planner sums logical borrowed DEVICE extents without
arena padding; complete backing allocations remain charged by their actual
resource owner. Core/binding/cycle metadata and pinned staging retain separate
budgets. Existing layers-attempted, accepted-round/parity and completion-event
semantics remain unchanged. Thirty focused HOST CTests measure no physical
memory fit, GPU batching, PP/TG throughput or reactive gain. The shared model
caller and original Y factory remain open. [Scope](GDN-FIELDS.md).

Original-buffer plans report exact logical DEVICE tensor bytes, separate
allocation bytes including the explicit counts fault suffix, pinned HOST and
owned metadata bytes. Shared native-pool requested/allocated/reserved counters
retain their existing distinct meanings. Per-window holds/failed/closing and
remaining allocation counts observe ownership, not physical completion. The
78 HOST CTests/105,132 tensor comparisons establish no model memory-fit, PP/TG,
batching or reactive speedup; the group is not bench-selected. [Scope](ORIGINAL-BUFFERS.md).

The new joined expert stage has only HOST-qualified row/order/loan observability.
Its 72 focused test executions and 60 unchanged-original stage records do not
measure model batching, throughput, PP/TG or reactive speedup. Existing bench
metrics still describe independently advanced executors; full-layer reuse of
the pre-MoE code is not joined model scheduling. [Scope](MIXED-MOE.md).

Original bench `native_memory_live` records selected `available_bytes`,
`live_bytes`, device/selected reserve bytes and `uses_host_memavailable` after
all current slot constructors/rebinds. `scope=current-owned-arenas` identifies
its existing arena ownership; it is not original five-slot/buffer room
construction or active cache-policy accounting. Available excludes the
capacity reserve, while live additionally includes reserved idle pool bytes.
The separate original MemoryGate reserve is not silently merged. This probe
belongs to setup time and adds no inference worker/drain. 57 HOST CTests/1,920
preserved reference records qualify metadata only; no fresh GPU residency,
prefill/decode or reactive speedup measurement follows. [Scope](MEMORY-LIVE.md).

Original CUDA bench plans emit `memory_policy=shared-native-pool`,
`compute_queue=shared-ordered` and exact shared-owner `memory_metadata_bytes`.
Eager plans emit `private-arenas`/`private-per-session`. Final `native_memory`
reports global pool allocated/reserved/peak-reserved bytes, remaining queue
pins and failure state before checked close. These values cover allocations
made through that owner, excluding foreign process/runtime/pinned-host memory.
Allocated bytes include native rounding and consumed split remainders;
reserved bytes count raw retained segments, not measured system availability.
State `accounted_bytes`/`payload_bytes` remain slot-cache values, while a shared
constructor's `allocated_bytes`/`reserved_bytes` refer to its global owner,
including weight/graph/scratch/sampling loans. Legacy private snapshots retain
their earlier scope. 48 HOST executions qualify these lifetime counters;
no fresh GPU residency, PP/TG or reactive speedup measurement follows.
[Ownership and measurement boundary](CUDA-MEMORY.md).

Shared cache-policy snapshots expose room/reserve/held bytes, wait/end counters,
slot/free/kept counts and exact owned metadata bytes. Initial cache allocations
are not gate-held. Ends count actual newest-stream pressure terminations;
waits counts final waiting cohorts, including after re-evaluation. Completed
events remain observable after callback failure. These are HOST policy values,
separate from CUDA residency, HTTP metrics and PP/TG.447 original resource
records and6144 gate operations are verification counts across three modes.
[Policy metrics and qualification boundary](CACHE-POLICY.md).

Resident CUDA bench plans now emit `state_policy=reusable-slot-per-user` for
the original dynamic flow; eager resident trials retain `fresh-session-per-trial`.
Successful generators leave their executor idle, so the bench's retirement
phase explicitly resets/shrinks a reusable slot before the next trial. Request
position/output metrics keep their generator's accepted frontier; the retained
slot subsequently reports position0 and initial cache capacity. Cache versions
and ticket generations describe actual lifetime operations and never reset
between requests. These HOST-qualified counters do not establish a new GPU
prefill/decode measurement. [Lifecycle and scope](REUSABLE-SLOTS.md).

The shared C17 memory gate exposes creator-owned room/reserve/held byte values
and wait/end counters. Fit calls do not increment wait/end; the scheduling
owner records those decisions explicitly. Query errors preserve outputs and
status, and overflowing updates preserve both counters. These HOST-qualified
values are admission metadata, not physical resident memory, served HTTP
metrics or a speedup measurement. Global CUDA/slot integration remains open.
[Contract and qualification scope](MEMORY-GATE.md).

Current dynamic state cache accounting includes its physically owned auxiliary
head, selected by model head presence even in AR-only execution. It preserves
head frontier0 independently of main text frontiers; BF16 dummy scales remain
physical payload only. Metadata planning includes two U32 arrays per cache
layer for copied frontiers/initialization partitions. First-decode room-check
placement is corrected.45 HOST CTests,72 byte/operation and three round/_fill
comparisons are qualification counts. No new GPU memory/residency/PP/TG/reactive
measurement is claimed; the65996ae7 real model125 remains its retained source
evidence. [Current HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).

Dynamic CUDA cache snapshots separate published capacity/version, original
State accounting, live/partial payload, allocated pool blocks and reserved
physical segments. BF16 physical dummy scales contribute4 bytes per attention
layer to payload but are excluded from original source accounting. Requested
plan budgets are conservative upper bounds and are not resident measurements.
Legacy private snapshots exclude fixed state/graph/weights/runtime; failed unpublished cache
reports capacity0. No HTTP metric ABI changes or speedup claim follow.36 local
HOST executions,36 graph extents/58 injection cases and33 state injection cases
per configuration are qualification counts. Two decode uploads include an
additional4-byte LIE capacity guard. New GPU residency/PP/TG/reactive evidence
is pending. [Scope](CACHE-STORAGE.md#dynamic-cuda-state-and-graph-host-checkpoint).

Whole-request admission runs at the first credited generator dispatch after
the bench generation clock starts, before any prompt piece. Initial growth
therefore contributes to generation/prefill timing rather than session setup.
No-credit waiting and cancel-before-dispatch perform no admission. The bench
plan adds cache_policy, cache_initial_positions, cache_growth_positions and
cache_admission_extra_positions; cache_physical_positions remains the fixed
physical limit, not actual allocated capacity. Session/execution snapshots
are available but no measured GPU-residency series is claimed.45 focused HOST
executions, three original control comparisons and41 cycle creation failures
per configuration are qualification counts. New uninstrumented GPU PP/TG and
reactive speedup remain unmeasured.
[Admission contract](CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).

The new source-bound SDK's58 ARM64 HOST controls,13 compiled C17 units and90
bound artifacts are qualification counts. Its arms expose no GPU or model.
The completed128K actual-model diagnostic records actual cache capacity/accounting
separately from pool allocated/reserved bytes and checks DEVICE capacity copies.
It records native2353004544/original2549088256 accounted bytes at139264 rows:
original owns13 groups including its dormant MTP head, C owns12. Native256/
original255 admission calls differ; the algorithm gate retains125. Installed
original allocator settings confirm the observed default native profile.
Selected2090 fields/256 outputs match with4436 binary files independently
verified; this does not validate the omitted physical cache group.
No process-wide residency or throughput equality follows from those records;
diagnostic readbacks/waits/CUPTI remain excluded from PP/TG/reactive timing.
[SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json).
[Diagnostic matches and failed resource gate](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).

Ordered cache snapshots count payload ownership at submission. Retired buffers
may still be physically held by the backend queue/pool; live/observed-peak
payload counts are not device-resident bytes or memory-fit evidence. READY is
submission readiness, not device completion. Fourteen unchanged-original CUDA
storage cases and72 C17 HOST fault boundaries per configuration are separate
qualification counts, not PP/TG or reactive speedup. Torch allocator trace
`free_completed` does not establish completion of preceding GPU copy kernels.
Native model memory/growth/performance remains unqualified. [Contract](CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage).

The selected original-profile prefill graph's27 focused HOST executions,
78 graph cases and28 failure boundaries per configuration are qualification
counts. Arena maximum/slack and synthetic cache loans are not resident-memory
measurements. No metric ABI, actual-model PP/TG or reactive speedup changes.
The fresh C1/128K/KV8 model case passes2090 fields/2.83GB and256 outputs;
4436 actual binary files and process retirement are independently verified.
These are qualification counts. Diagnostic readbacks/trace timings cannot
establish model PP/TG or reactive gains.
[Scope](CACHE-STORAGE.md#original-profile-model-graph-selection).

Prefill's 244 block/layer geometries, 9,912/22,576 injected errors per
configuration, 33 focused HOST executions and 2,076 original structural
comparisons are qualification counts. Fixed score stride, actual cache extent
and compact partial prefixes describe loans, not resident GPU memory or
accepted tokens. No metric ABI, PP/TG measurement or reactive speedup is
established by these controls. New CUDA dispatch compiles and the selected
C1/128K/KV8 model case passes; broader faults/shapes and whole performance remain.
[Scope](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

The enclosing storage-bound block/deferred-layer campaign passes24 focused
HOST executions and612 original comparisons.240 composed geometries and8347
injected submissions per configuration are fixture qualification counts.
No metric ABI, actual-model PP/TG, resident GPU memory or reactive speedup
measurement changes. [Exact scope](CACHE-STORAGE.md).

Per-stream actual capacities, fixed score stride and compact partial geometry
are allocation metadata, not accepted tokens or measured resident memory.
15 focused HOST executions and522 original comparisons qualify the new multi
binding. No metric ABI, PP/TG or reactive speedup claim follows; the DEVICE
capacity copy and model selection still need GPU qualification.
[Contract and receipt](CACHE-STORAGE.md).

QSA's additive storage capacity is physical allocation metadata; its fixed
score-column extent remains workspace geometry. Neither is an accepted-token
counter or memory measurement.12 focused HOST executions and432 unchanged-
original shape/launch comparisons are qualification counts. No existing metric
layout or PP/TG/reactive measurement changes; the selected C1/KV8 prefill case
passes and broader GPU qualification remains. [Storage/stride contract](CACHE-STORAGE.md).

The new [cache-storage snapshot](CACHE-STORAGE.md) exposes initialization/
READY/resize/failure phase, published/target positions, retained rows, layer/
group progress, holds, version and payload live/observed-peak/admitted-peak
bytes. These are owner/allocator counters, not accepted tokens, resident RAM
or GPU memory measurements. Six HOST CTest executions,108 complete byte/order/
peak comparisons and96 injected faults per configuration are qualification
counts. No existing metric layout or model throughput changes; GPU model
selection and the cost of reactive completion boundaries remain unmeasured.

The current SDK's40 ARM64 HOST controls and23 current C17 compilations are
qualification counts. Its88 candidate hashes bind artifacts, without a model
forward or timing admission. The fresh selected-model readback/trace campaign
is also excluded from PP/TG and reactive-gain measurements. It now passes2090
whole fields/2.83GB and original numerical dispatch. Actual PLE counters are319
submissions/63 hits/256 misses, no duplicates/evictions,210123200 copied/staged
bytes and36601221826 mapped virtual bytes. Sixteen gather workers start, with
one future and one direct I/O worker. Hits and worker counts prove the path was
used; they are not a measured throughput gain or total runtime thread count.
[Scope and retained receipts](CUDA-QWEN-PATH.md).

Bench plan JSON now adds `cache_reserve_positions`,
`cache_physical_positions` and `qsa_block_stride`. `context` remains the logical
prompt/reply token bound. The original profile uses reserve7; eager uses0.
Physical cache positions and QSA blocks are allocation/stride metadata, not
accepted tokens, resident-memory measurements or context-quality evidence.
The bench uses the same C17 extent planner as the owned state/graph path.
60 HOST executions/486 original comparisons qualify geometry/bytes/ownership;
no new GPU throughput or reactive gain is reported. [Contract](CACHE-EXTENT.md).

The [shared read-ahead snapshot](READ-AHEAD.md) reports planned storage/key
bounds, cached/pending/ready/consumer/retiring counts and submission/hit/miss/
duplicate/eviction totals. Six HOST CTests and nine original comparisons are
qualification counts. No served-token rate, reactive gain or existing metric
layout is changed.

Original-cycle bench planning now reports `ple_flow`, `future_io_queues`,
`future_io_workers`, `future_io_worker_stack_bytes`, `future_host_bytes` and
`future_queue_bytes`. One future worker per table is separate from lazy shared
gather helpers and the direct `io_workers`/`direct_io_workers` queue.
`gather_pool_workers` is the per-pool participant ceiling, including the future
caller; `gather_pool_helper_threads` and `gather_pool_worker_stack_bytes` report
the aggregate helper count and stack budget. For the single-table SSD profile,
64 participants mean one future caller plus at most 63 helpers. The inference
owner remains separate.
`ple_gather_workers` reports actually started lazy workers versus the maximum.
Pipeline buffers/queues/stacks are charged once per model, with existing
per-session pinned current staging and IDs still charged per session.

The additive `ple_read_ahead` event records model-wide submission/reuse/eviction
and physical reader source/staged bytes. A reused future increments a session's
consumed-byte total without another physical read. Physical totals include
successful detached/unused forecasts and may therefore differ from useful
session work; the event is a snapshot before pipeline shutdown, not an audit
of all later retirement work.24 focused HOST executions and30 original
comparisons qualify pool/flow/lifetimes and staging bytes only. The original
also copies gathered raw rows into pinned buffers. Original row-copy jobs,
transfer placement, full memory parity and GPU throughput were unqualified at
that preceding checkpoint. The selected gather now restores the original
per-file mapped-byte jobs. `ple_mapped_gather` labels its algorithm and reports
`mapped_virtual_bytes` independently of resident RAM/owned heap. Its
`source_byte_scope` is copied rows including duplicates, not disk traffic.
Mapped `unique_rows=0` means unknown; mapped `read_calls` counts component-copy
jobs rather than pread syscalls. Legacy pread statistics retain their existing
semantics.33 current HOST executions and54 original comparisons qualify bytes,
jobs and lifetimes; full transfer/memory/batch and actual GPU timing remain
open. [Detailed accounting](ROW-GATHER.md).

Original-cycle [multi graph selection](CUDA-QWEN-MULTI-GRAPH.md) charges pinned
table staging and DEVICE slices in existing session admission totals. Decode
does not increment prompt HC upmix/write-normalization selection counters.
The16 graph cases/32 failure controls and21 focused HOST test executions are
qualification counts, not PP/TG or reactive gains. No metric layout, worker,
compute stream or measured-throughput value changes in this increment.
The subsequent18 ARM64 Release/sanitizer CTest executions qualify the SDK build
and ownership only. CUPTI launch traces, per-layer DEVICE table checks and full
intermediate readbacks are diagnostic evidence. The C1/128K witness matches2090
complete fields,19200 prefill records and24 launch traces; native R5 evidence
is reused explicitly by R6. Their times cannot be PP/TG
or reactive-speedup metrics. Actual original/numerical launches remain distinct
from explicit LIE plan/status bookkeeping.

## Original model cycle observations

Bench plan/run JSONL identifies `gdn_flow` as `eager` or `original-pending`.
The latter charges the separate retained cycle arena, metadata and pinned tables.
During COMMITTING, accepted position/history/token counters stay at their old
frontier; completion publishes actual input acceptance, including when delivery
was cancelled. CPU fixture counters and diagnostic readbacks are not throughput.
No new worker, inference stream or reactive performance gain is claimed.
The earlier qualified PP/TG values do not describe this new model source.

The cycle's admitted convolution commit adds no worker, compute stream, event
or throughput metric. Planning includes its bounded DEVICE accepted-count
slice and alignment. Private GPU event-delay fixtures, chunk sizes and byte
comparison counts are qualification observations, not model latency/context
or reactive performance evidence.

The [window-commit helper](CUDA-WINDOW-SHIFT.md) adds no production metric,
worker or compute stream. Its geometry/control counts describe private GPU
operator comparisons; projection rows are chunks rather than qualified model
contexts. Equality, guard suppression and graph replay do not establish PP/TG,
reactive acceleration or selected-model performance.

The [CUDA cycle](CUDA-GDN-CYCLE.md) adds no production metric, worker, compute
stream or throughput claim. Its core snapshot now shows the accepted parity
and prefix after ordered acceptance enqueue; the additive
`queued_generation` query identifies the one GPU result still awaiting checked
settlement. CPU numerical enqueue callbacks and simulated event counts are
lifecycle controls, not GPU timings or served tokens. Earlier SDK/sanitizer
receipts do not qualify this changed source or extend model/performance
measurements.

The [shared pending-row owner](PENDING-ROWS.md) exposes bounded owner snapshots:
phase, generation, accepted rounds, registered/pending streams, current cohort
rows, attempted layers, scratch parity, cancellation, holds and metadata bytes.
These are lifetime/admission counts; all-zero acceptance still counts one round.
No production metric layout or PP/TG measurement changes. Its786-round/
11,865,546-field/48,071,528-byte controls compare HOST metadata, not served tokens
or complete-model contexts. Larger metadata capacities do not establish GPU
fit/context quality. No additional inference thread or reactive speedup is claimed.

The [original multi implementation](DGX-GDN-MULTI.md) adds no production metric,
thread, host wait or HTTP dependency.32 round geometries/48 refusals,46 table
refusals and506 unchanged-original host cases are CPU contract/source evidence.
The 128 threads describe GPU blocks, not host threads. No new PP/TG, model
numerical equality, concurrency or reactive speedup is established by those
checks; the preceding qualified128K measurements retain their own scope. Fresh
private GPU qualification completes34 cases/442 executions/8364 exact fields/
22,347,925,584 compared bytes per each of six controls. The counter includes
complete retained fields, defined I64 pointer tables and immutable guard bytes;
it is not a count of output tokens or served model contexts. Diagnostic waits,
resets/readbacks and the original Y observer invalidate throughput comparison.
Original2048-row cases are chunks, not a2048-token full-model benchmark. This
operator proof establishes no PP/TG, model-end-to-end or reactive speedup.
Local complete packet reconstruction/native-original comparison verifies
7,193,348,632 raw bytes including three sources and32 preserved earlier witness
pairs. The320 archive member records include repeated metadata across three
collections. These are evidence integrity counts, not workload throughput.

The [selected prefill restoration](DGX-GDN-PREFILL.md) adds no production metric,
worker or host wait. Its fresh operator diagnostics compare bytes and guard/
capture behavior. Each of six completed native controls records240 executions,
4152 exact fields and4543835040 compared bytes. Independent local raw comparison
verifies24 original/native pairs over559851648 bytes, including both sides.
These counts do not measure served throughput. Fresh full-model logit/state
capture completes with diagnostic timing unusable. Separate uninstrumented
128K/C1/256-output native/current-original controls measure prefill
1871.266/2346.475 and inter-output decode 25.910/30.957 tok/s. Actual request
intervals independently recompute both rates; one pair does not establish a
stable gain. Restoring prefetch changes no reactive scheduling policy or thread.
The earlier128K timings remain tied to their preceding source and binary.

The [original GDN tree/replay qualification](DGX-GDN-TREE.md) adds no production
metrics or timing fields. Its154 private GPU cases and1540 executions per
comparison control include diagnostic waits, full byte transfers and guards/
graph replay. Those counts establish operator correctness, not served tokens,
prefill/decode throughput or reactive benefit. Model selection and full-model
performance requalification remain open.

The [deferred-flow candidate](DGX-DEFERRED-FLOW.md) changes numerical stage
placement, not public metrics or flow-counter semantics. HC write/norm and
upmix observations still count successful enqueue selections, not completed
kernels, reactive benefit or speedup. HEAD_NONE now performs final readout but
exposes no logits or confirmed output. No new candidate timing is qualified;
128K figures from2203a51 remain tied to its frozen source and binary.
The prepared raw collector independently recomputes reported PP/TG using prompt-
to-first-sample and255 inter-output intervals from uninstrumented request logs.
It excludes diagnostic observer waits and treats the expected deferred/no-logits
counts as workload selection evidence, not completed-kernel or reactive benefits.

The opt-in complete TensorFold adapter records the shared C17 window snapshot
per completed request: `dispatched_steps`, `empty_steps`, `confirmed_tokens`,
`published_tokens`, `staged_tokens`, `in_flight`, `finishing`, `storage_bytes`,
plus test quantum/initial credits/hold/pregrant counts. Dispatches count original
admission and numerical round gates; they are not CUDA kernel counts or the
upstream decode `rounds` counter. Publication is a flow commit, distinct from
consumer observation and HTTP delivery. The flow additionally reports
`device_in_flight`, independent of a committed/released output loan. No new
production Prometheus field or serving-speed claim follows from these records.
See [shared window contract](ROUND.md).

The [CUDA benchmark client](CUDA-BENCH.md) records monotonic wall timestamps
outside HTTP: loading, setup, generation, prompt acceptance with first sampling,
first/last/per-token observation and request completion. Successful output
serialization and retirement are outside generation timing. A zero first-token
time means no emitted token; stop can advance input without output. Prefill-to-
sample includes host sampling/readback and scheduler contention; it is not a GPU
kernel timer. Fixture timings are retained as contract checks, without a model
performance claim. No production metric schema changes. Memory plans state
accounted allocations/allowances and excluded runtime/catalogue overhead.

The [shared generator](GENERATION.md) exposes owner-side snapshots for prompt
length, absorbed input, prefilled rows, prefill/decode windows, sampled candidates,
published tokens, pending token and finish/outcome. Sample counts include stop
candidates and candidates suppressed after state acceptance. Output counts advance
only after successful flow publication. These are not yet wired to production
worker/HTTP metrics. No PP/TG timer or throughput result is added. Controller
budgets cover its metadata, copied prompt and sampler; flow, execution, shared
weights/I/O and CUDA wrapper metadata are accounted separately.

The [sampler](SAMPLING.md) exposes requested workspace bytes, not a generated
token metric. A selected candidate may still be cancelled or rejected before
publication. Reference-vector counts and CTest durations describe correctness
fixtures, not model prefill/decode speed, MTP acceptance or reactive gains.
No metric schema or served-token count changes in this increment.

The [shared CUDA session](CUDA-QWEN-SESSION.md) reports phase/outcome, generation,
absorbed-input position, candidate rows, cancellation and pending/borrowed I/O.
Its saturating source/staging byte counters accumulate successful uncancelled
read results across windows, including subsequently discarded windows. They
exclude failed partial reads and do not measure physical SSD traffic. Session
plans total owned graph/state/host/pinned storage; shared weights, queue/worker,
external consumers and runtime overhead are excluded. Two interleaved sessions
and synthetic correctness windows are not native batch counts or performance.
Sampling/output counters belong to the generator above; the session itself
adds no prefill/decode timing or overlap metric.

The [completion bridge](CUDA-COMPLETION.md) reports phase, generation, completed
events, owner queries, drained notices and watchdog ticks. Notices can coalesce
or arrive after numerical retirement; they do not count tokens or GPU jobs.
Ticks request error/completion observation and are not timeouts. Metadata bytes
exclude CUDA/OS resources. No throughput, latency or overlap benefit is inferred
from notification use or the absence of a LIE completion thread.

The [CUDA graph planner](CUDA-QWEN-GRAPH.md) reports aligned total device bytes,
working bytes, residual/control-region bytes and logits bytes. Alignment between
regions means their lengths need not sum to the total. Weights, session state,
host staging and runtime overhead are excluded. Stage progress and PLE demand
are scheduling facts. Synthetic fixture rows, fault/cancel flags and candidate
fingerprints are correctness evidence, not generated tokens or performance.
No graph latency, overlap or throughput metric is emitted as a fake zero.
The attention tile fixture compares full-window and bounded-workspace outputs,
KV/index cache bytes and sticky-fault recovery. Its row counts and exactness
flags are synthetic correctness evidence. Original-model before/after JSONL
records separately retain prefill-to-sample and inter-output timing, with
loading/setup excluded from those rates. A lower workspace plan is an allocation
reduction, not a measured reduction in total process memory.

The [CUDA state planner](CUDA-QWEN-STATE.md) reports requested device, pinned and
metadata bytes, with device categories for control, recurrent, cache and PLE
storage. Snapshot reports accepted position, candidate rows, bank, generation,
phase, holds, cancellation and completed numerical status. These are ownership/
accounting fields, not generated tokens or model-performance evidence. Plans
through 1M context exclude weights/scratch/runtime and are not memory-fit tests.

The [I/O snapshot](IO.md) reports queued/running/ready/borrowed slots, requested
queue heap bytes, descriptor-byte capacity, submitted jobs, invoked callbacks, completed jobs and first
cancellation latches. Completed includes skipped queued jobs; cancellation does
not mask the callback status. These are I/O work counters, not tokens, model
latency or GPU occupancy. Heap bytes exclude the worker stack, kernel resources
and caller-owned buffers. PLE source bytes remain logical successful gather
bytes; failed partial reads and physical SSD traffic are not inferred.

The [cross-layer guard fixture](CUDA-LAYER-GUARDS.md) reports geometry, graph
replays, candidate preservation and immutable upstream status. Original layer
fixtures separately report zero-guard equivalence and graph failure/recovery.
These are correctness observations, not generated token counts, accepted
frontiers or performance metrics. No inference thread is added; CUDA sanitizer
analysis workers are outside the inference scheduler.

The [shared loading owner](CUDA-MODEL-WEIGHTS.md) reports requested arena and
temporary device bytes, peak requested device/host staging, resident group/pin
counts and poisoned/ready state. Successful-load source bytes are cumulative
(reloads count again), excluding failed partial reads, metadata and verification.
They are not CUDA context/process residency, page-cache usage, served tokens or
performance. The model catalogue reports declared table bytes separately from
packed resident weights; table extent is not table I/O.

The [PLE gather](CUDA-PLE.md) returns per-call selected rows, unique rows,
coalesced plane-read calls, source bytes and staged bytes only on success.
Read calls count logical range reads, excluding stat checks and retry syscalls;
source bytes exclude duplicate scatter. They are not device residency, cache
hit rates or asynchronous overlap counters. The GPU fixture separately records
projection error/bound ratios, captured-reference equality, accepted prefixes,
faults and replay invariants. It introduces no served-token or throughput metric,
new inference threads or demonstrated reactive gain.

The [embedding/head fixture](CUDA-MODEL-IO.md) reports exact lookup/composition,
full-vocabulary GPU FP64 projection error/bound ratios, faults and replay/row
invariants. Residuals are synthetic even with original weights. Its cumulative
device-allocation bytes include freed fixture scratch and are not peak residency
or total process usage. No component timing is reported as PP/TG throughput;
no new host inference threads or reactive speedup are inferred.

The [complete attention-layer fixture](CUDA-ATTN-LAYER.md) distinguishes
original-weight layer correctness from full-model quality or tokens/s. It
records complete output/intermediate equality, router FP64 bounds, candidate
fault bits, device rejection, partition/replay and unchanged-prefix checks.
Guard fixtures with uninitialized operands establish suppressed data access,
not a measured reactive speedup. No extra host inference threads are created.

The [attention-block qualification](CUDA-ATTN-BLOCK.md) reports projection
FP64 bound ratios, nonzero amplitudes, reference equality and fault/replay
invariants. These are original-weight branch checks with synthetic activations
and history, not tokens/s, full-model quality, context support or reactive gains.
Its enqueue calls create no additional inference threads; CUDA CTA counts are
not host-thread concurrency metrics.

The [DGX Spark/TensorFold audit](TENSORFOLD-EXTRACTION.md) and
[C17 weight-input library](WEIGHTS.md) do not change this
implemented schema. Future PLE read/staging/overlap and MTP draft/accept counters
must remain distinct from prefix-cache restore and committed output. Published
TensorFold rates are external reference values, not LIE metrics or evidence.
The [GB10 operator qualification](CUDA-QMM.md) reports numerical cases and
sanitizer findings, not PP/TG throughput, model tokens or a reactive speedup.
Checkpoint `index_bytes`/`header_bytes` describe metadata I/O; `payload_bytes`
is the declared tensor extent, not bytes loaded or resident model memory.
Qwen configuration fields do not become advertised inference capabilities.
The [MoE qualification](CUDA-EXPERTS.md) records original-weight operator
comparisons separately from synthetic cases. Pair count means selected
token/expert pairs; it is not a generated-token counter. The reported maximum
absolute errors and FP64 roundoff-bound ratio are test diagnostics, not model
quality scores. Source payload bytes, GPU residency and checkpoint size remain
distinct. No operator enqueue latency is published as completed PP/TG time.
The [complete MoE branch test](CUDA-MOE.md) additionally reports router
error/bound ratios and exact selection/combination/graph invariants. Its 17
rows are synthetic layer inputs, not 17 served requests or generated tokens.
Operator correctness, full-model quality and target throughput remain separate.

The [DeltaNet test](CUDA-GDN.md) reports synthetic projection rows, exact state/
chunk/graph invariants and error/tolerance ratios against an independent GPU
reference. Its tolerances are empirical test thresholds, not mathematical error
bounds. Saved or replayed draft rows are not committed output tokens. No PP/TG
rate, reactive speedup or original-weight model-quality score is inferred.

The [original-weight DeltaNet branch](CUDA-GDN-BLOCK.md) adds per-projection
FP64 error/bound ratios and nonzero amplitude diagnostics. GDN state/output
ratios retain their distinct empirical tolerances. Payload bytes count original
reads (36280768 per arm), not total GPU residency or context tokens. Avoiding a
redundant sum kernel does not itself establish a serving throughput gain.

The [HC operator test](CUDA-HC.md) reports synthetic geometry, explicit down
slice count, maximum FP64 error/bound ratio, BF16-step difference and exact
chunk/graph/alias invariants. Its conditional nonlinear comparisons are local
operator checks, not accumulated full-layer error or original-weight quality.
The observed maximum amplitude mixes sum/projection diagnostics and is not a
model logit. Five readout submissions and CUDA Graph replay imply no measured
PP/TG or reactive speedup.
Original HC tests separately report checkpoint HC payload, calibration payload,
the detected norm convention/median interval and nonzero mixed-output amplitude.
The aggregate bound ratio includes projection and synthetic writeback/reduction
checks; it is not a per-projection statistic. Repeated calibration reads count
as I/O even when cached by the OS, not as additional unique weights or residency.

The [linear-layer fixture](CUDA-LINEAR-LAYER.md) reports original weight reads,
normalization calibration reads, explicit CUDA allocation bytes, output
amplitude, conditional router error/bound ratio and candidate/chunk/graph/fault
invariants. Allocation bytes exclude driver, graph and sanitizer overhead;
they are not total process residency. Rows are synthetic activations, not
context tokens or independent serving requests. Removing two intermediate
kernels is a structural change; no reactive or PP/TG speedup is inferred.

The [QSA selector](CUDA-QSA.md) reports synthetic score rows, capacity and launch
bounds in token positions, ratio/budget, selected algorithm and exact ID/status
invariants. Its 256K/1M-position tests are not fresh-prefill, attention-output or
language-quality measurements. Register/stack usage describes compiled kernels,
not measured latency, occupancy, throughput or model memory fit.
Pool/score cases additionally report rotary mode, synthetic seed, maximum absolute
FP64 pool/score error, exact compiled-reference comparison and chunk/graph/fault
invariants. FP64 score comparisons use identical pooled input; their error does
not include pooling quantization. A null compiled-pool comparison for image axes
means that specialization was not captured, not that full vision was qualified.
No PP/TG, fresh-prefill, cache-hit, SSD or reactive timing is inferred.

The [attention preparation fixture](CUDA-ATTENTION-PREP.md) records synthetic
projected rows, cache capacity/position, rotary mode, cache bit width and exact
compiled-reference or FP64-bound comparison. Its BF16 error statistic covers
normalized/rotary outputs, not int8 quality loss or model logits. Cache extent
and immutable prefix/suffix checks do not prove full-model memory fit. Device
status propagation and graph capture imply no measured reactive speedup.

The [attention/gate fixture](CUDA-ATTENTION.md) reports synthetic cache capacity,
position, row count, bit width, exact compiled-reference comparisons and a
separate BF16 FP64 maximum error. Its empirical tolerance does not bound model
logit drift. A 1M capacity case consumes at most 2051 selected keys per row; it
is not a 1M prompt prefill measurement. CUDA register/shared-memory counts and
zero spills are resource diagnostics, not completed PP/TG rates or concurrency
gains. Same-stream status propagation and graph capture add no performance
claim. Original attention projections and the complete model remain required.

This is a C registry and an Actuator v3 JSON shape, not a JVM or a full Spring
implementation. The official Actuator reference and Micrometer timer source
were retrieved; URLs, hashes and timestamps are in local evidence. Default
management listener: `127.0.0.1:19880`.

## Registry

Types: Counter (nonnegative increments), Gauge (explicit sampled value), Timer
(nonnegative finite seconds). Logical names use lower-case letters/digits,
underscores/dots; labels use lower-case letters/digits/underscores. `le` and
`__*` are reserved. Descriptions, units and tags are copied and owned. Values
are controlled at instrumentation sites, never prompt/request/conversation IDs.
Capacity is 32 metric families / 128 series / 4 tags / 12 finite histogram
bounds, explicit compile-time safety limits, not inference concurrency limits.

A metric name fixes its type, description, unit, tag-key set and histogram
configuration. Registration with reordered tag pairs returns the same series
handle; conflicting metadata/key sets or Prometheus name/suffix collisions are
refused. Families/series have registry lifetime; no stale handles from eviction.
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

- Gauge: `VALUE`, sum of selected series.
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
| llm.requests.active / Gauge (future) | llm_requests_active |
| llm.request.duration / Timer (future) | llm_request_duration_seconds_count, _sum, _max, _bucket |

Counter/Gauge have HELP/TYPE plus samples. Timer with bounds has TYPE histogram,
cumulative `_bucket{le="..."}` including `+Inf == _count`, `_count`, `_sum` and
separate TYPE gauge `_max`. Without bounds it uses TYPE summary for count/sum
(no quantiles) and a separate max gauge. Labels escape `\\`, quote and newline;
HELP text escapes backslash/newline. No exemplar/timestamp/OpenMetrics claim.
Content-Type is exactly `text/plain; version=0.0.4; charset=utf-8`.

## Instrumentation actually wired now

| Name | Type/unit | Tags | Update point |
|---|---|---|---|
| runtime.uptime | Gauge/seconds | none | 250ms CPU loop tick, monotonic since start |
| runtime.ready | Gauge/dimensionless | none | model/executor open and non-poisoned; zero without model; worker notification / loop tick |
| http.connections.active | Gauge/connections | none | accepted TCP connection / completed close callback |
| http.server.requests | Timer/seconds | method=GET,POST,OTHER; status=2xx,4xx,5xx | from TCP accept until response enqueue (NOT network write completion); bounds .001,.01,.1,1,5,+Inf |
| llm.requests.rejected | Counter/requests | reason=backend_unavailable,queue_full,invalid_request | framed request refused at HTTP admission |
| llm.tokens.generated | Counter/tokens | none | worker's successful bounded decode/text results, sampled into registry on the 250ms loop tick; zero without model |
| llm.responses.tool_errors | Counter/responses | none | completed generation rejected by C17 tool-output validation; no request/tool-name labels |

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

Synthetic test executables have explicitly synthetic provider identity and may
exercise these counters. Their values never constitute inference throughput.
Original-weight observations are retained in [T0-LIFECYCLE.md](T0-LIFECYCLE.md),
the later tool/Responses checks in [OPENAI-GPU.md](OPENAI-GPU.md), and the shared
batch dispatcher measurements in [REACTIVE-INFERENCE-RESULT.md](REACTIVE-INFERENCE-RESULT.md).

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
entry count. `/actuator/llm` projects this object and reports `ssd_enabled:false`.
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
deduplication, eviction, allocation and completed capture. These are whole cache
path durations, not isolated DMA bandwidth. Client total wall/TTFT includes them.
Counters reflect actual core events, independent of HTTP. Capture/restore do not
increment prefill/decode call counters; faults/cancellation can leave lookups
without a successful hit or miss. No SSD timer or kernel-overlap gain is claimed.
