<!-- SPDX-License-Identifier: MIT -->
# Shared collective Qwen executor

The `lie/cuda_qwen_collective.h` options ABI2 connects the original shared
buffer/GDN/State ownership to a C17 forward path. `synapse-lie-bench` selects
it with `--gdn-flow collective`. Model execution and mutable State ownership
live in the core; the client handles request selection, sampling and reports.
The HTTP layer is not involved.

## Verified progress toward one-to-one conversion

The conversion now has a complete shared resource owner and an actual C17
collective forward connected to the benchmark. The preceding CUDA checkpoint
matches **256/256 output tokens** against unchanged TensorFold at 8K. Current
source additionally connects the existing shared original cache policy to
those actual State/allocator owners: admission grows for the entire prompt,
round decisions follow original ordering, and finish returns cache bytes to
the gate. These are concrete algorithm/integration improvements.

At 8K, original admission requests `8192+6+2` rows and grows once from 256
to 16,384. The preceding window-by-window path grew first to 8,192 and later
to 16,384 during prefill. Current `begin` performs no cache resize. This removes
that extra relocation from the prompt passes; its performance effect still
requires a fresh matched GPU measurement. The client also now preserves the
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

Remaining gates include a fresh CUDA build/model comparison of this admission
increment, original synthetic warmup/cut, remembered-prefix integration and
pressure behavior on GPU. Suspending a waiting stream that still owns pending
shared scratch is not qualified: `begin` retains its full-cohort refusal and
never erases accepted rows to admit peers. Conservative worst-window planning
also remains distinct from original dynamic physical memory fit. MTP/vision
algorithms remain with their separate forks.

## Execution and ownership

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

The first CUDA build and C1 model result are recorded below. Full logit/state
comparison and matched performance acceptance remain open.
Full algorithm acceptance also requires original synthetic warmup/cut,
fresh GPU admission/pressure qualification and complete prefix policy. The
bench's repeated request warmups currently differ from original startup.
LIE fault/status observations add work that must be included when comparing
uninstrumented PP/TG against the frozen original. MTP/vision remain in their
separate forks. Do not repeat historical exhaustive constructor campaigns
unless a relevant regression or change justifies them.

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
