<!-- SPDX-License-Identifier: MIT -->
# Shared collective Qwen executor

The additive `lie_cuda_qwen_collective_stage_ready` observes the prior
staging event of each role selected by the next cohort. A new `begin` refuses
without mutation while a selected copy may still read pinned IDs, PLE planes
or ending rows. An unselected role does not delay the cohort. Clients
retain their selected windows and retry via the existing reactive wake/poll;
warmup likewise keeps its fill/decode phase. This matches the pinned staging
buffer lifetime boundary without a blocking wait inside C17 inference.
[Source correspondence and open read-ahead ordering](STAGING-LIFETIME-SOURCE.md).
This source is unbuilt and untested under the conversion freeze.
For selected prompt-only AR passes, the client now calls the additive
`lie_cuda_qwen_collective_prompt_read_ahead` before the staging frontier.
The core derives keys without touching pinned staging, retains an error for
the matching begin, and skips duplicate prefetch after a successful early
submission. Synthetic warmup now stores its selected window and forecast in
the C17 warm owner and submits read-ahead before the same staging frontier.
Admitted immutable-text mixed rounds now defer prompt IDs and PLE gathering
until decode staging and read-ahead have run. The generic non-text path keeps
its eager order because it has no owned prompt source across reactive steps.
The remaining prompt-preparation operation ledger is open.

The selected no-MTP HOST PLE failure path now has two C17 reactive phases:
`PROMPT_CANCEL` retires the current PLE loan and `PROMPT_DRAIN` waits for
already submitted copies on the existing queue. The additive
`lie_cuda_qwen_collective_prompt_failure_snapshot` reports the selected
failed-slot mask and captured error until those slots are reset. The existing
collective status structure and options ABI2 layout are unchanged. A mixed
round continues its decode batch; a prompt-only failure returns to idle.
CUDA submission and numerical failures remain terminal. This source is
unbuilt and untested under the owner's conversion freeze; the complete
failure-path correspondence is still open.

Current unbuilt source reserves two GDN cycle records and routes successive
cohorts alternately through them. GDN acceptance uses a distinct CUDA
completion bridge; the borrowed reactive FD aggregates both bridges' notice
and watchdog FDs through Linux `epoll`. Once the ordered acceptance is queued,
the collective can start another cohort on the other cycle before the first
GPU result retires. This does not establish measured overlap, numerical
equality for the new source, or a performance gain. The active
[1:1 roadmap](ALGORITHM-PARITY.md) records the remaining source gates.

An additive request completion entry now owns original capture-before-commit,
checked State bookkeeping, grammar advance, all-stream chaining and emission
order in C17. Original sampled physical tokens feed MTP; the previous row-index
binding was wrong and is corrected. Shared Stream controls preserve replay/
fresh-only output. Full-round/Stream HOST AST controls and sanitizers pass;
bench adoption, serial prompt initial drafting/providers and integrated GPU/
performance acceptance remain open. [Current scope](CUDA-REQUEST-ROUND.md).

The core now owns original main GPU/HOST sampling resources and control.
Decode sampling uses READY→SAMPLING→SAMPLED with actual BF16 head loans and
absolute positions; completed producer rows feed partial verification. Prompt
sample_rows follows checked commit and serial original `_joined` order. The
collective bench uses this path by default in source and reports its admitted
resource bytes. Requests remain AR. Ten focused Debug/sanitizer controls and24
original HOST cohorts/102 tokens/182 operations pass over synthetic packets;
current CUDA/model/performance acceptance remains open.
[Main sampling ownership, phases and limits](CUDA-MAIN-SAMPLER.md).

An additive core entry selects original staged prompt MTP absorption before
existing completion/commit, preserving residuals/PLE history and separate MTP
positions. Debug3/sanitizer3 and four unchanged-original HOST order controls
pass. Bench remains AR; warm/cut/chains and CUDA acceptance remain open.
[Current staging/absorption scope](CUDA-MTP-ABSORB.md).

The core now privately composes full original MTP compute over staged inputs,
with independent head cache/table loans and F32 draft-MoE slots. AR/MTP HOST
owner/wiring controls pass Debug and sanitizers. Production request selection
is still AR; original warm/cut/chains and CUDA qualification remain open.
[Current MTP composition](CUDA-MTP-FORWARD.md).

The `lie/cuda_qwen_collective.h` options ABI2 connects the original shared
buffer/GDN/State ownership to a C17 forward path. `synapse-lie-bench` selects
it with `--gdn-flow collective`. Model execution and mutable State ownership
live in the core; the client handles request selection and reports. Default
sampling now also lives in the core; explicit HOST sampling is a comparison.
The HTTP layer is not involved.

## Verified progress toward one-to-one conversion

The conversion now has a complete shared resource owner and an actual C17
collective forward connected to the benchmark. CUDA source `872ef87f` also
connects the original cache policy to actual State/allocator owners: admission
grows for the entire prompt, round decisions follow original ordering, and
finish returns cache bytes to the gate. All three measured C1 8K/256 native
checkpoints match **256/256 output tokens** against unchanged TensorFold.

The one-to-one conversion shows positive observations at the same input:

| First-trial observation, 8,192 input / 256 output | Previous LIE | Admission LIE | Latest C1 (`a0dd250a`) | Latest change from previous | Original retained control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt tokens / time to first sample | 2,296.66 token/s | 2,312.43 token/s | **2,315.07 token/s** | **+0.80%** | 2,722.83 token/s |
| Inter-output decode throughput | 21.18 token/s | 22.54 token/s | **31.05 token/s** | **+46.60%** | 33.10 token/s |
| Time to first sample | 3.5669 s | 3.5426 s | 3.5385 s | -0.79% | 3.0086 s |

These are measured improvements while moving toward original algorithms;
single first trials do not attribute the difference to admission or establish
performance parity. The original control was retained, not rerun. Original
constructor warmup and loading/filesystem history still differ. Input is 8K;
the logical window is 256K. Prefill here includes time through first sampling.
[Latest C1 values and source scope](benchmarks/2026-10-06/collective-sampling-gpu/comparison.json).

Corrected `3f242791` also completes real C2 8K/256, comparing against a fresh
unchanged TensorFold v0.6.1 C2 control. **512/512 output IDs match**, with 192
mixed decode/prefill layers,263 collective rounds and12624 MoE launches.

| C2 metric, one trial per arm | Native C17 | Original TensorFold | Native change |
| --- | ---: | ---: | ---: |
| Aggregate decode in common active interval | **50.19 token/s** | 49.29 token/s | **+1.83%** |
| Cumulative prefill through both first outputs | 2,290.45 token/s | 2,643.87 token/s | -13.37% |
| Whole-generation output throughput, including prefill | 29.62 token/s | 30.98 token/s | -4.39% |

Common decode excludes prefill and the final solo tail: start at the later
first output, end at the earlier last output, count `start < token_ns <= end`.
Native/original counts are 502/503; sequential original callbacks and native
cohort timestamps retain their actual boundaries. Request arrival roles differ.
Original synthetic MTP warm/cut is preserved and lacks a native equivalent;
the measured requests themselves are AR. These single observations leave full
algorithm/performance parity and reactive causation open. Native C1/C2 retain
the same 16 gather workers plus one direct and one future worker, with one
inference owner and one ordered compute queue.
[C2 formulas and values](benchmarks/2026-10-06/collective-c2-gpu/comparison.json),
[source/command/closure receipt](benchmarks/2026-10-06/collective-c2-gpu/verification.json),
[CSV](benchmarks/2026-10-06/collective-c2-gpu/observations.csv),
[graph](benchmarks/2026-10-06/collective-c2-gpu/observations.svg).

At 8K, original admission requests `8192+6+2` rows and grows once from 256
to 16,384. The preceding window-by-window path grew first to 8,192 and later
to 16,384 during prefill. Current `begin` performs no cache resize. This removes
that extra relocation from the prompt passes. The observations above do not
isolate its performance effect. The client also now preserves the
original logical+7 physical limit rather than rejecting valid near-limit
requests. Numerical operators and the reactive layer quantum are unchanged.

Keep performance comparisons at the same context and timing scope. Historical
128K native/original prefill is 1,600.90/2,341.08 token/s; the preceding 8K
first-trial prompt-to-sample rate is 2,296.66/2,722.83 token/s. Different prompt
lengths/startup profiles do not demonstrate a before/after speedup.

## Request admission and cache policy

ABI2 requires `admit` before windows and `make_room` between retired rounds.
Existing structure layouts are unchanged; ABI1 options refuse explicitly
rather than silently receiving the new admission precondition. Default
construction enables the policy. `create_with_memory` accepts explicit
memory-live options; the bench passes the original reserve environment value,
while core code reads no environment variables.

After shared startup and before private numerical preparation, the core
captures available+reserved-allocated room from the shared CUDA allocator.
The AR profile has original workspace_bytes=0 and gate reserve 2 GiB. Admission
uses original LIFO slots, output clipping and full-prompt growth with the
depth+2 margin; an alone request retains the original failed-fit bypass.
`State.cache_bytes` includes the dormant head and excludes BF16 dummy scales.
Growth/shrink callbacks use actual queue-ordered cache owners; accounting and
empty ordering come from the already-qualified `lie_cache_policy`.

Current source also restores the original ordered reset after successful
growth and before request publication. A partial reset poisons the cohort and
leaves caller admission outputs unchanged, retaining checked-close ownership.
This later correction passes the focused owner in Debug and ASan/UBSan/
LeakSanitizer, including an injected reset failure. The `a0dd250a` C1 and
`3f242791` C2 model runs include it and match original greedy IDs. GPU fault/
pressure and complete State qualification remain open; the historical admission
result below predates this correction.

`make_room` applies oldest-first growth/newest-first termination through actual
State reset and pending-row retirement callbacks. Status identifies physical
slots, request IDs, capacities, limits, waiting/ended requests and gate counters.
The client maps users to physical slots, waits on declined admissions, retires
completed requests and reports pressure terminations as failures. Successful
finish returns cache bytes and the slot; it adds no inference worker or queue.
Logical 262,144 uses physical 262,151 and QSA stride 65,538.

The focused owner passes Debug and ASan/UBSan/LeakSanitizer, covering admission
before forward, boundary count clipping/alone bypass, no-room refusal with
unchanged outputs, gate take/give and actual newest termination followed by a
survivor's next round. The actual client compiles against HOST CUDA interfaces;
existing report tests retain nested admission observations. These are control/
ownership checks, not new model output/timing evidence. Logs/exits are retained
under `evidence/collective-admission-{dev,san}-r1`, including preparation failures.
The fixture emulates legacy cudaFree synchronization described in
[NVIDIA's allocator documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html);
production gains no extra explicit drain.
[Source, artifact and command/exit receipt](benchmarks/2026-10-06/collective-admission/verification.json)
binds this HOST increment. It supplies no additional GPU timing.

The CUDA build and C1 output comparison of admission are now complete at
`872ef87f`. The later ordered-reset path now passes the successful C1/C2 model
controls above. Remaining gates include original synthetic warmup/cut,
remembered-prefix integration, full State/logits and pressure
behavior on GPU. Suspending a waiting stream that still owns pending
shared scratch is not qualified: `begin` retains its full-cohort refusal and
never erases accepted rows to admit peers. Conservative worst-window planning
also remains distinct from original dynamic physical memory fit. MTP/vision
algorithms remain with their separate forks.

## Execution and ownership

The shared pure C17 forecast policy now translates original `_read_ahead`:
only selected unfinished prompts, each at full configured width. The client
attaches IDs and `begin_prefetched` submits forecast I/O before current prompt
gather, after decode gather in mixed passes. Refusal before submission preserves
IDLE; failure after submission requires checked close. No numerical kernel,
thread, queue or HTTP dependency changes. Sixteen unchanged-original forecasts,
focused owner/order/fault/sanitizer controls and 25 report cases pass. This
increment is included in the successful `3f242791` SDK/C2 model result above.
Preceding `a0dd250a` SDK/model C1 now passes at
2,315.07/31.05 token/s and 256/256 matching greedy outputs, with raw single-trial
scope; stochastic/full-state/performance acceptance remains open.
[Current receipts and observed progress](PROGRESS.md).

READY logit rows now expose original absolute sampling positions through
`lie_cuda_qwen_collective_logit_position`: completed prompt length for role1,
State start+1+row for role0. Both benchmark samplers consume this value before
acceptance, replacing the incorrect generated-output ordinal. Focused Debug/
ASan/UBSan/LeakSanitizer mixed and multi-row controls and client HOST compilation
pass; 24 fabricated report cases reject sampling-identity drift. This binding
has HOST/sanitizer checks and is selected by the C1/C2 greedy controls above;
actual stochastic binding still needs its own GPU comparison. The
preceding scheduling source `56904418` separately passes the real seven-C17
SDK build with zero numerical recompilations and complete process/container/
lease closure; it predates this sampling fix. [Current receipts](PROGRESS.md).

Original round selection is now owned by the core. The model/platform-neutral
`lie_prompt_policy` reproduces `pass_limit`, `_order`, `_pieces` and `_timed`:
overdue prompts first after eight skipped passes, then foreground, fewer rows
remaining and stable arrival; a pass ends at its next stop and at most 16 prompt
endings. Actual collective request positions and priorities feed this policy.
Read-only selection advances no counters. An actually submitted nonempty pass
resets selected counters and increments excluded filling requests, as original
`_note_passed`; completed prompt pieces join decode in their actual completion
order rather than request-index order.

Idle passes use the configured prompt workspace; live replies retain the
original 2,048-row ceiling. `--decode-share` defaults to 0, matching upstream. A
positive share uses measured decode/mixed rounds and the original .7/.3 EWMA,
64-row rounding and 128-row minimum. Standalone prompt passes do not update the
EWMA. Core APIs select prompt pieces/LIVE slots, set foreground/background or
share, accept actual round durations and snapshot policy observations. The
benchmark attaches input IDs and reports timings; it implements no selection
formula. No HTTP dependency, model arithmetic, worker, wait or queue is added
by scheduling policy. `prefill_schedule`/`decode_share` identity is retained in
plan/run records and report drift is refused.

Focused Debug and ASan/UBSan/LeakSanitizer owner/policy tests pass. Sixteen
selections and six EWMA observations match unchanged frozen original function
bodies using integer/time metadata only. The actual owner tests background
priority, eight real submitted starvation passes, repeated read-only selection,
non-arrival decode join order and duplicate timing refusal. The client compiles
against HOST CUDA interfaces and 23 fabricated report cases pass. Scheduling
checkpoint `56904418` passes its subsequent seven-C17 CUDA SDK build, with
zero numerical recompilations. It has no GPU/model/throughput result yet; the admission
timings above remain bound to preceding source. MTP-dependent cut/prefix
snapshots and waiting pending-stream suspension still require integration.

One existing CUDA queue executes a layer's decode pre-MoE work, prompt
pre-MoE work, then one joined MoE. Decode uses the complete active cohort;
prefill preserves per-State segments and 256-row attention tiles. GDN prompt
temporaries use exact rows, with Y acquired after front and retired after
back. HC branches remain deferred until their consumer. Sparse PLE uses the
shared pipeline, pinned original buffers and optional keyed read-ahead.

`begin` copies caller window/token metadata and starts bounded PLE futures.
`step` stages ready I/O, embeds, submits one complete layer, finishes, or
queries actual completion. Waiting for I/O/device work does not block the
owner thread; callers use the shared pipeline notification, completion fd
and watchdog. This adds no inference worker or compute stream. One layer is
the submission quantum; callback/thread count establishes no speedup.

`READY` exposes completed DEVICE logits. `accept` commits every input row
and starts a second completion frontier, which may also cover prior sampling
DMA on the same queue. Only completed commit publishes accepted positions and
ngram history. All pending decode contexts must participate in the next
decode cohort. GDN pointer/window/acceptance HOST descriptors stay owned until
the device consumer completes.

An IDLE reset clears CONV/REC/PLE state and EOS history, retires pending rows
and shrinks caches to initial capacity. Cancellation or partial submission
poisons the whole mutable cohort. Checked close drains before retirement and
retains its handle if I/O/device retirement fails. External weights, memory
and pipeline must remain alive until close succeeds.

Current scope is text, affine4 weights, BF16 or KV8, world size one and up to
16 physical States. The benchmark retains at least five original States,
depth six and the configured prompt window. It suppresses EOS before output
publication and accepts complete AR windows. Speculative prefix acceptance,
MTP and vision algorithms are outside this entry point.

## Benchmark and reports

Use the existing model/token inputs and admitted memory budget with
`--gdn-flow collective`. Explicitly preserve the comparison's `--chunk`,
`--context`, `--output-tokens`, `--concurrency`, KV format, I/O workers,
sampling parameters and EOS policy. `--chunk` is the shared prompt row budget;
decode rows are additional. Context must cover input, requested output and
the seven-row replay margin. `--prefill-heads` is rejected: this path projects
the selected prompt endings, as in the original flow.

The v1/v2 JSON records remain consumable by `tools/bench-report.py` for CSV,
JSON and plots. `gdn_flow` prevents combining collective and older algorithms
in one resident aggregate. `collective_*_bytes` describes one shared resource
group; `session_*_bytes` is its compatibility alias, not a per-user charge.
Sampler/client storage is additional. Native memory observations are retained
and a failed allocator observation rejects the report.

`prefill_window_ns` and `decode_window_ns` are shared-round wall times,
including I/O/submission. Requests in one round overlap; these times cannot
be added into GPU utilization. Existing token timestamps support TTFT and
decode throughput. Submission counters do not establish numerical success
or a reactive performance benefit.

## Qualification and remaining work

The focused `qwen-collective-owner-cpu` CTest passes in GCC Debug and with
ASan/UBSan/LeakSanitizer. It runs actual C17 owners and primitive validators
against inert DEVICE endpoints: 257/3-row segmented prefill, cache growth,
mixed decode/prefill, pending replay, read-ahead, reset/shrink and four
failure/cancellation boundaries. The actual client compiles against the HOST
CUDA interface. All 22 report tests pass using fabricated data. No numerical
CPU model forward is used.

Commands, actual exits and failed preparation attempts are retained under
`evidence/collective-integration-dev-r1` and
`evidence/collective-integration-san-r1`. The first sanitizer test could not
run LeakSanitizer under sandbox ptrace; the same instrumented binary passes
outside ptrace. These checks are HOST ownership/format evidence only.

The first CUDA build and C1 model result are recorded below; the latest C1/C2
results appear at the top, each retaining its source. Full logit/state
comparison and matched performance acceptance remain open.
Full algorithm acceptance also requires original synthetic warmup/cut,
GPU pressure qualification and complete prefix policy. The
bench's repeated request warmups currently differ from original startup.
LIE fault/status observations add work that must be included when comparing
uninstrumented PP/TG against the frozen original. MTP/vision remain in their
separate forks. Do not repeat historical exhaustive constructor campaigns
unless a relevant regression or change justifies them.

## Admission GPU result and observed improvements

Source `872ef87f` plus the incremental SDK builder forms the 319-file capsule
`445e05af964d3a50`. The ARM64/SM121 binary SHA-256 is
`d88cb51ea9abe06ab0b444b4f4848f0c698e48ae9e08c689fd53ac3c39a62eb7`.
Both SDK and model controller/arm exits are 0. The builder compiles six C17
units, retains 102 archive files after verifying 255 project dependencies,
and recompiles no numerical CUDA unit. All 106 resulting artifacts are bound
before the model run. The already-downloaded model is mounted read-only.

Same-input controls retain 8,192 prompt token IDs and 256 greedy outputs;
all output IDs match both previous native and unchanged original. Parameters
remain C1, logical context 262,144, chunk 2,048, KV8, five States, depth six,
16 gather workers, one direct and one future worker, temperature zero,
top-k 20, top-p .95, seed 1234, EOS ignored, zero request warmups and one trial.
Physical capacity now follows original 262,151, rather than previous 262,144.

Native prompt-to-sample time is 3.542599066 s and 255 inter-output intervals
total 11.310816665 s. Shared prefill/decode windows are 3.528840206/11.271700492 s;
their timing scope differs from the original's internal prefill statistic.
The gate records room 41,227,132,928, reserve 2,147,483,648 and peak held
295,206,912 bytes, zero waits/ends, five free slots and capacity 16,384 at
finish. This C1 case exercises no pressure termination. The native pool reports
zero remaining allocations/pins/failures and peak reserved 82,084,626,432 bytes.
These observations establish no long-context or concurrency capacity.

Actual JSON/CSV/plots export under
`evidence/collective-admission-model-r1/report-native/`. Automatic cross-build
ranking was refused at exit 1 because raw CUDA records lack embedded build/
qualification identity; that failure is retained. No raw identity was invented
and no report gate was weakened. A separately labeled observational plot
binds the three source-qualified records through `comparison.json`:
[PNG](benchmarks/2026-10-06/collective-admission-gpu/observations.png),
[SVG](benchmarks/2026-10-06/collective-admission-gpu/observations.svg),
[complete observation CSV](benchmarks/2026-10-06/collective-admission-gpu/observations.csv).
[Tracked receipt](benchmarks/2026-10-06/collective-admission-gpu/verification.json)
binds source, commands/exits, artifacts and results, and separately identifies
the later HOST-only ordered-reset correction. Full logits/state, original
warmup/cut, prefixes, GPU pressure and matched performance remain open.

## First GPU integration result

This preceding ABI1 checkpoint predates the admission increment above.
Source `7cb4366df3ea63f628078d47d58ecc47393d4822`, 317-file capsule
`5436d1f0c3008357`, builds and links the actual ARM64/SM121 benchmark. Its
SHA-256 is `9def631a32609990fd64d37046dadaca25271b2c493cab102ec7b46ceed2632b`.
The new C17 executor and CUDA control translation unit compile against the
real SDK. The unchanged qualified HC write/norm CUDA object is reused after
matching six project dependencies, CUDA options and the pinned image. An
initial full build was intentionally stopped to avoid that redundant compile.
Earlier missing report-script and root-owned-file preparation failures are
retained. Build exit is 0; its controller retained exit 125 because Docker
permuted an unchanged mount list. Canonical mount equality, all 104 artifacts
and actual process retirement were verified before the model run.

Both native and unchanged TensorFold GPU arms exit 0. All **256/256 greedy
output IDs match** on the same 8,192 input tokens. Parameters: logical context
262,144, chunk 2,048, KV8, five physical States, depth six, C1, temperature zero,
top-k 20, top-p .95, seed 1234 and EOS ignored. The original control uses its
public `stop_eos=False` argument without modifying numerical/scheduler source.
The model was already present on .158 and was mounted read-only. No model
download/conversion or reference-service restart occurred.

| First-trial observation | LIE collective | TensorFold original |
| --- | ---: | ---: |
| Input / output tokens | 8,192 / 256 | 8,192 / 256 |
| Time to first sample | 3.5669 s | 3.0086 s |
| Prompt tokens / time to first sample | 2,296.66 token/s | 2,722.83 token/s |
| 255 inter-output intervals | 12.0396 s | 7.7038 s |
| Inter-output throughput | 21.18 token/s | 33.10 token/s |

These are one first trial per path, native then original, with zero additional
request warmups. Original constructor warmup remains intact; native lacks its
synthetic request/cut. Loading/filesystem history differs. Native physical
capacity is 262,144 versus original 262,151. The native plan admits worst-case
shared resources, while original request growth/MemoryGate policy still needs
integration. The throughput gap is real in these observations, but this pair
does not isolate its cause or establish a fair performance ranking.

The native run reports 259 collective rounds and 12,432 MoE launches, zero
mixed layers at C1, three PLE read-ahead hits, no allocator failure and no
remaining allocations/pins at close. It reserves at most 82,088,820,736 bytes
in its pool in this run; this does not establish capacity for longer inputs
or more concurrent requests. Full vocabulary logits, internal states,
concurrent GPU execution and a reactive speedup were not compared here.

[Tracked receipt](benchmarks/2026-10-06/collective-gpu/verification.json)
binds commands/exits, source, binary and retained evidence. Actual raw records
are in `evidence/collective-model-r1/collected/raw/native.jsonl` and
`evidence/collective-original-r1/collected/raw/original.jsonl`. The native
report exports JSON/CSV under `evidence/collective-model-r1/report`.
