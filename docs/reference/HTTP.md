<!-- SPDX-License-Identifier: MIT -->
# HTTP / SSE and monitor contract — native function tools

OpenAI live and retained Chat/Responses output use the same C17 wire projection
in `src/http/openai_wire.c`; `server.c` retains connection writes, output
credits, cancellation and replay timing. Streamed function arguments are
fragments identified by call index. A validation error may follow partial
fragments, but cannot publish a successful terminal tool call.

The optional real provider is linked. A separately leased original-weight C1
JSON/SSE smoke passed (`t0-model-smoke-r4`), but full numerical/hardware qualification
remains open. The native tool extension has [original-weight function-call and
Responses evidence](../archive/OPENAI-GPU.md), plus a [real Pi read/edit/read run](../archive/HTTP-256K-PI.md). CPU transport tests use a
separate, clearly labelled synthetic executable. No model is configured by default and no synthetic provider can be
selected in `synapse-lie-server`.

## Experimental MTP and vision

[MTP](../development/MTP.md) and [vision](../development/VISION.md) use the same
shared-core admission and ownership as direct clients. Both can be enabled
[together](../guides/USAGE.md#mtp-with-images). Chat Completions and Responses
accept the standard vision request with no MTP-specific request fields.
Native JSON/SSE fixtures validate combined transport, output budgets and cache
reuse; original-weight correctness remains open. Backend metadata reports both
capabilities and advertises prefix state only when all admitted features support it.

## Request headers and resident sessions

llhttp owns HTTP syntax and framing. The C17 transport retains the existing
16 KiB aggregate field/value bound and ignores unknown application headers.
`X-DS4-Message-Origin`, `X-DS4-Session-ID` and `X-Session-Affinity` have no LIE
session, scheduling or KV effect. Their owner-fork implementation and optional
priority policy were withdrawn on October15 at the owner's request. The prior
[qualification receipt](../development/validation/refactor-http-headers-2026-10-15.json)
is historical evidence, not the current product contract.

No custom header is needed to reuse a compatible resident context. Both HTTP
and direct clients submit to the same C17 core, which selects an idle slot by
compatible history. The client still sends the complete conversation. A single
slot supports sequential continuation; different conversations use cold
prefill or an admitted RAM/SSD checkpoint after reassignment. An active slot
cannot be reassigned. This is not authentication or distributed load balancing.
See the [resident-session contract](STATE.md#resident-gpu-sessions).

## Management listener

| Route | Behavior |
|---|---|
| GET /actuator | Relative `_links` discovery and templated flag |
| GET /actuator/health | 200 `UP` after model/executor open, otherwise 503 `OUT_OF_SERVICE` |
| GET /actuator/health/liveness | 200 `UP` while event loop is serving |
| GET /actuator/health/readiness | Same model lifecycle readiness, independent of GPU busyness |
| GET /actuator/info | Application/version/instance/build label; selected backend metadata or null; inference_verified false |
| GET /actuator/metrics | Metric names |
| GET /actuator/metrics/{name} | Detail with repeatable `tag` AND filters |
| GET /actuator/prometheus | Prometheus text 0.0.4 |
| GET /actuator/llm | Ready/backend/scheduler/cache and shared-core throughput snapshots; unsupported measurements remain null |
| GET /actuator/llm/kernel-plan | Admitted static kernel selection from the shared core; 503 without a core, 200 with an explicit unsupported view when the provider has none |
| GET /monitor | Embedded en_US development page, no CDN |

Backend metadata identifies engine, source pin, build label and ownership
(`delegated`, `none`, or test-only `synthetic-test-fixture`). Unsupported native
batching, MTP and snapshot restore are explicit. `tools:true` denotes protocol
support. Only the client executes tools. The legacy `tool_streaming`
label still reads `buffered-complete-turn`. See [output and cancellation](#output-and-cancellation)
for provisional SSE fragments and final validation. Metadata also reports
context, output, request and message limits. A successful response alone leaves
`hardware_qualified:false` and `inference_verified:false` unchanged.
Readiness is operational model/executor open, not a quality certificate. No probe
inference, device synchronization or filesystem scan occurs in a health/scrape.
The model loads on the worker; loading/failed/unconfigured instances stay unready.

The kernel-plan view and the direct core bench `core_ready.kernel_plan` field use
one JSON projection. `fingerprint` is a 16-character hexadecimal string so
JavaScript clients retain all 64 bits; it is null when unsupported. Entries
include provider-scoped role/variant/reason IDs and actual admitted GGUF storage
types. A composite route has a null role and storage type. The ABI 2 fields
`dispatch_count` and `observed_route_mask` report successful host launcher
returns published when a job retires. `host_dispatch_observed` and `scope`
distinguish admission-only selection from a completed host dispatch witness.
`launch_verified` remains false: a device trace is required to prove GPU
execution. Neither client requests a provider snapshot per HTTP call or token;
both read the core's copy. The direct core bench emits `kernel_dispatch` after
its samples using the same projection. `core_ready.kernel_plan` still records
the admission selection before inference.
The native core bench reporter compares the complete admitted plan when both
runs provide it and rejects a comparison if only one does. Pairs of older
receipts without this field retain their historical comparison behavior.

`scheduler.policy` records the effective server scheduling policy. The default
`cold-exclusive` keeps decode paused and admits one cold prompt at a time
through its last prefill chunk. Validated live/RAM/SSD reuse, including a
partial hit, does not acquire cold ownership. Misses and replays from zero
are cold. Any existing cold owner still pauses decode. At release, ready
sequences receive a decode-batch opportunity within existing credit and
capacity limits. Previously buffered SSE remains deliverable throughout.

`scheduler.executor` has scope `owner_dispatch_intervals`: `phase` is `none`,
`prefill` or `decode`, with cumulative `prefill_started/returned` and
`decode_started/returned` counters. Each pair differs by zero or one; only one
pair may be outstanding because there is one device owner. These counters count
ABI dispatch/returns, including cancelled/failed returns, not useful tokens.
`none` does not exclude preparation, token rendering or retirement work.
`cancel_during_prefill/decode` counts a job's first cancellation observed while
that job is still in the respective dispatch interval; repeat cancellation is not
counted again. An interval includes small boundary bookkeeping and is not proof
of actual HIP kernel execution or preemption; racing cancellations can fall
outside this observation. These are diagnostic counters, not a GPU event trace.

`scheduler.output_blocked` counts active jobs the worker last observed unable to
reserve output credit/capacity. It is cleared when the worker resumes or retires
the job. It is bounded by `active`, and is not a queue, remote consumption or
instantaneous TCP-window measurement. Counter/phase/occupancy fields come from a
single worker snapshot; overall readiness/backend objects remain separate reads.

Actuator responses use v3 vendor Content-Type. Errors use `application/json`,
`error.code` and `error.message`. No content negotiation/OpenMetrics claim.
Ordinary responses include Content-Length, Connection: close, no-store, nosniff
and CSP. Unknown routes: 404; unsupported management method: 405. No host-derived
absolute URLs or `.txt` Content-Disposition workaround.

Prompt context-budget rejection before model execution is HTTP400 with
`error.type=invalid_request_error` and `error.code=context_length_exceeded`.
The human message includes `context_budget_exceeded`, preserving the core's
internal diagnostic while allowing compatible clients to recognize context
exhaustion. This mapping applies only to that exact invalid-request reason;
backend, vision-close and unrelated validation errors retain their own status
and identity. It does not truncate history, increase budgets or perform client
summarization. In a stream request rejected before headers, this is a JSON error
response rather than a successful SSE stream.

## Transport and resource bounds

IPv4 HTTP/1, one request per connection. No keepalive, pipelining, upgrade, TLS,
compression or authentication. llhttp validates framing, including ambiguous
lengths. Trailing input in the completing buffer is refused before admission;
later input cancels the existing request, never admits a second one. A peer EOF is
cancellation, so write-half-close request semantics are not supported.

- 64 connections; 16 KiB header field/value bytes, 8 MiB body, 2047-byte target;
  additional total-wire bound, including chunking overhead.
- At most 32 MiB per response/write buffer (bounded UTF-8/JSON/SSE
  projection), not a preallocated resident allowance. Eight admitted jobs (queued
  plus executing); overflow 429. One active sequence by default, optionally up to eight (`--max-active 1..8`).
  Ready sequences with output credit use the shared native-batch dispatcher;
  a lone ready sequence uses scalar decode.
- Eight output slots per flow: 256 bytes in AR, or admitted burst × 256 bytes
  in MTP (core maximum 32 tokens per slot). The pinned vocabulary's documented maximum
  rendered entry is 128 bytes; the larger slot is checked before publication.
  UTF-8 expansion and JSON/SSE writes are independently bounded.
- One outstanding uv_write per connection. Request 16 KiB socket send buffer
  (kernel actual size/overhead is platform-defined); local write completion is
  not remote consumption. Nonstream/tool-enabled aggregate bound is 3,145,736
  bytes, independent of socket capacity. Retired jobs/output remain bounded by live connections.
- Five-second accept-to-close deadline for control/incomplete requests. Admitted
  inference uses accept-to-close `--request-timeout-ms`, default 600000,
  configurable 100–1800000 ms, checked on a 250 ms loop tick. It includes queue,
  preparation and output time. Deadline closes the connection and cancels work;
  it does not preempt a kernel or promise a final error response.

These are application bounds, not measured RSS/GPU budgets. Model state and
workspace remain delegated and need target measurements. No fixed 32 GiB reserve.

## API listener

`GET /v1/models` returns an empty list until ready, then the configured model ID.
Management routes do not exist here; model routes do not exist on management.
Without a ready backend, framed chat requests return 503 `backend_unavailable`,
not a fabricated completion or an SSE header.

For `POST /v1/chat/completions`, use the model ID returned by `GET /v1/models`.
This example requests a short streaming reply.

```json
{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Reply briefly."}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}
```

- Send 1–1024 messages with at least one user message. Leading `system` or
  `developer` instructions, `assistant` history and correlated `tool` results
  are supported. Text must be valid UTF-8 without NUL. Assistant content may
  be null when carrying tool calls. Image parts require an admitted vision
  profile and matching [projector](../development/VISION.md#use).
- Choose at most one positive integer limit, `max_tokens` or
  `max_completion_tokens`. An explicit budget and the rendered prompt must
  fit the configured context. Omission uses remaining space up to the engine
  ceiling (default 16,384 tokens). Reasoning and answer share that budget.
  Template, tokenization and context checks precede forward.
- Model serving defaults to thinking on with effort `xhigh`. The booleans
  `chat_template_kwargs.enable_thinking` and `preserve_thinking` control
  generation and history. See [thinking and output limits](../guides/USAGE.md#thinking-and-output-limits)
  for `reasoning_effort`, `reasoning_budget` and their interaction.
- Default sampling uses `temperature:0` and `top_p:1`. Temperature accepts
  0–2, top-p accepts 0–1 and frequency and presence penalties accept −2–2.
  See [generation controls](../guides/USAGE.md#generation-controls-and-stored-responses)
  for seed, top-k, min-p, bias, logprobs and JSON/schema output. Up to four
  stop sequences of 256 UTF-8 bytes each are supported.
- `stream` defaults to false. With streaming enabled, `stream_options` accepts
  only the boolean `include_usage`. Chat defaults to `store:false` and accepts
  `store:true` for [bounded retention](#retained-responses-and-prefix-state).
- Supply up to 128 function tools. `strict:true` constrains arguments to the
  supported schema subset. Unsupported schema features are refused.
  `tool_choice` supports `auto`, `none`, `required`, named functions and
  [allowed tools](OPENAI-REACTIVE.md#responses-stream-ownership).
  Required and named choices must produce a valid call.
  `parallel_tool_calls:false` rejects multiple generated calls.
- Assistant `tool_calls` carry nonempty unique IDs, `type:function`, function
  name and JSON-object arguments encoded as a string. Tool messages must match
  unresolved IDs (and name if supplied); all calls require results before the
  next non-tool message. Orphan, duplicate, missing and mismatched results are
  refused before forward. Up to 16 calls per turn, 128 IDs in history and 128
  parameters per call. Names match `[A-Za-z_][A-Za-z0-9_.-]{0,127}`; IDs are at
  most 128 UTF-8 bytes. Reserved Qwen argument delimiters are refused.
- Unsupported controls, unknown fields and custom or hosted tools are refused.

Malformed/unsupported requests are 400; bounded overload is 429. Preparation
failures are 400 `invalid_request`; backend failures before headers are 503
`inference_failed` with a diagnostic message. This is an OpenAI-shaped subset,
not blanket compatibility. Each request creates a fresh session. Supplying prior
messages may reuse a compatible prefix checkpoint; the destination sampler
is fresh. Structured tool continuation does not resume the previous session.

### Output and cancellation

Nonstream returns `chat.completion`, one assistant message, `stop`/`length` or
`tool_calls` and usage. SSE uses close-delimited `text/event-stream`, an initial role delta,
ordered content deltas, a finish delta, optional usage-only chunk (`choices:[]`),
then exactly one `data: [DONE]`. No enqueue-only/speculative output is exposed.
`system_fingerprint` names the provider, including `NOT-INFERENCE` in fixtures.

HTTP projects [semantic core events](EVENTS.md). Tool calls have stable IDs
and zero-based indices. A stream may emit **provisional** call starts and
argument fragments while the C17 core buffers and validates the turn.
Accumulate fragments by index. Only execute calls after successful completion
with `finish_reason: "tool_calls"` and client-side schema and permission checks.
Discard provisional calls on failure, cancellation or an interrupted stream.

Partial, malformed, unlisted, disabled or budget-truncated calls fail with
HTTP 502 `invalid_tool_output` before headers or an SSE error and termination
after headers. A failed choice cancels the remaining Chat choices. Ordinary
text without a recognized call can finish with `length`. Validation errors
increment the core `output_validation_errors` counter and HTTP
`llm.responses.tool_errors`. Generation can finish before validation fails.
No tool is executed by the server.

Token byte boundaries need not be UTF-8 boundaries. The shared core decoder retains
up to three pending bytes and applies replacement decoding to invalid/incomplete
sequences, including at length/EOS. Nonstream uses the same decoder. Output byte
normalization is not a numerical oracle; model tokens/frontiers require separate
qualification. Usage counts physical prompt tokens and executor-confirmed emitted
tokens; the provider's un-emitted stop token is not an emitted output token.

Before token lookup/publication, the C worker validates emitted/stop ranges,
progress, vocabulary and exact completed position (`previous + emitted`, also
for un-emitted EOS). A reported text length must fit the reserved slot. Invalid
successful returns and unexpected executor/text failures mark the worker FAILED,
fail admitted peers and refuse subsequent requests. No retry or fallback; failed
frontiers cannot create usage/timing success or advance generated-token counters.
Cancellation remains nonpoisoning. See [T0-LIFECYCLE.md](../archive/T0-LIFECYCLE.md) for the
synthetic fault coverage and the separate original-weight target lifecycle run.

After headers, backend errors are an SSE JSON error followed by `[DONE]`, **not**
a successful finish reason or fabricated usage. Already submitted bytes cannot
be revoked. Disconnect/deadline closes output, latches flow and executor
cancellation, and retires existing work and writes. No completion is sent to the
disconnected client. Cancellation is a latch, not HIP preemption.

The worker owns blocking model calls. Cancellation's atomic backend latch is
protected against concurrent sequence destruction by a short job gate. Worker
and transport references are independent; poll close and write callbacks retire
before the consumer reference is released. A cancelled output flow can become
terminal before a prefill call returns; that terminal is not a sequence-retirement
ACK. The worker reference still pins the job/session and its storage, and the
worker drains/closes sequences before dropping its reference. SIGINT/SIGTERM waits for owned work retirement.
An undrainable loaded-runtime GPU failure terminates the process with exit 70;
no retry/fallback/core dump. That hardware error path remains unqualified.

### Per-request executor timings

Successful JSON completions include a top-level `lie_timings` object. SSE includes
it **once on the successful finish delta**, independent of `include_usage`; the
optional usage-only chunk remains unchanged. Content/role chunks, error terminals,
cancelled requests and pre-admission failures do not carry successful timings.
The extension does not change `usage`, content, finish reasons or the single DONE.

Schema `synapse-lie.request-timings.v1`, scope `synchronous_executor_calls`:

| Field | Meaning |
|---|---|
| `valid` | False if a monotonic-clock read fails, is malformed/regresses within a call, or accumulated nanoseconds overflow |
| `queue_timing_valid`, `queue_admission_ms` | Independent clock validity and elapsed time from successful core admission to the first worker scheduling step; duration is null if invalid |
| `prefill_tokens` | Successfully completed physical input deltas, not repeatedly counted cumulative prefixes |
| `decode_tokens` | Confirmed emitted tokens, equal to completion usage on success |
| `prefill_calls`, `decode_calls` | Returned synchronous executor calls; decode includes un-emitted EOS detection |
| `prefill_ms`, `decode_ms` | Sum of `CLOCK_MONOTONIC` wall intervals around the respective executor calls |
| `prefill_tokens_per_second`, `decode_tokens_per_second` | Corresponding tokens divided by measured time; null when duration is zero or invalid |

On invalid timing, **both** durations and rates are null, not fabricated zero or
client-time substitutes; counts remain known. This telemetry failure alone does
not poison inference or trigger a retry. Zero emitted tokens with positive valid
decode duration has rate zero, and the EOS detection call remains in the time.
Queue timing has its own validity bit; a queue-clock failure does not invalidate
executor PP/TG. The first worker step can precede model-capacity admission, so
`queue_admission_ms` is scheduling pickup latency, not the entire wait for
capacity, first token or HTTP delivery.

Calls include required provider synchronization, sampling and transfers. No new
GPU barrier is added. The sums exclude rendering/tokenization, session creation/
retirement, token-text decoding, metadata/flow handling, queueing, other jobs,
credit/backpressure waits and HTTP writes. Tiny clock/call-boundary overhead is
unavoidable. These are **not GPU kernel time, whole-request latency, TTFT, cohort
throughput or a remote-delivery measurement**. A slow client can extend request
latency without directly adding its waiting time to these rates; external CPU/GPU
contention during a call still affects its wall time.

The worker publishes timings and output accounting before the flow can publish
a successful terminal. Partial worker snapshots can contain completed work only;
in-flight work is not counted until the call returns. On failure/cancellation,
internal call counts may include the failed/cancelled return, but no successful
HTTP timing/usage record is produced. With RAM reuse, completed successful
executed prefill tokens plus cached tokens equal the full physical prompt count.

This increment is tested with CPU executor/clock fixtures (including chunk sums,
EOS, queue/credit exclusion, in-flight cancellation, faults, zero resolution and
clock errors/overflow). `t0-model-lifecycle-r1` additionally validates counts,
finite durations/rates and JSON/SSE placement on the original-weight GPU path.
That short lifecycle run is not a throughput benchmark. The separate new
`throughput` object in `/actuator/llm` and `llm.prefill/decode.throughput` gauges
project the [shared core ledger](METRICS.md#shared-core-throughput); latency
remains null. Per-request values are not a percentile histogram. The active
Core-19 frozen binary predates the aggregate throughput projection.
See [the benchmark direction](../archive/BENCHMARKING.md).

## Standalone monitor

C libcurl/json-c monitor; default `http://127.0.0.1:19880`. It validates discovery,
info/readiness, metric details and Prometheus, with response/depth/time bounds.

- `check`: exit 0 means contract valid, not hardware qualified. `--require-ready`
  exits 3 when readiness is unavailable.
- `watch`: bounded duration/interval, 32-sample history, deterministic English.
- `record`: exclusive new JSONL file, schema/source/instance/UTC/monotonic times
  and delta status; no prompts. fflush is not power-loss durability.
- `check --file snapshot.json`: one recorded object, not a complete JSONL stream.

Exit 1 is transport/contract failure; 2 usage; 3 required readiness unavailable.
Partial logs are retained. A scrape may take multiple bounded HTTP timeouts;
duration does not interrupt an in-progress scrape. Endpoint reads are not atomic;
a lifecycle transition can require a retry, not reinterpretation as zero.

Rate is cumulative-confirmed-token delta / monotonic interval. First sample,
instance/uptime/counter regression or layout change produces null / `n/d`. An
unchanged counter after valid samples is zero. Percentiles are not implemented.
The C and independent Python Prometheus subset parsers are checked; promtool
was absent, so official validation is not claimed. No service is installed.
The diagnostics page is not a finished 64-locale release GUI.

## Retained responses and prefix state

`POST /v1/responses` defaults to `store:true`. Chat defaults to `store:false`.
Stored records share a bounded in-memory store (defaults of 128 records,
256 MiB and one hour). A restart clears the store. Exhaustion returns 429.
Background requests with `store:false` still use temporary records. With
`previous_response_id`, resubmit top-level instructions for the new turn.
See [Responses and replay](OPENAI-REACTIVE.md#api-surface-and-current-limits)
for retrieval, input items, cancellation, deletion and SSE cursors.
Encoded network writes are bounded to 32 MiB.

Inference state has separate controls. Idle live sessions default on within
`max_active`. Serialized prefix retention defaults to an
[automatic RAM budget](STATE.md#automatic-ram-budget-october21).
`--kv-cache-ram-mb 0` disables that tier. `--kv-live-session-cache off`
disables idle device reuse. SSD persistence requires a directory, space
quota and staging budget. Inspect the `cache` object of `GET /actuator/llm`
for `budget_mode` (`auto`, `explicit` or `off`), `budget_status`, effective
counters and `ssd_enabled`. Enabling retention alone establishes no hit.
See [state](STATE.md) and [metrics](METRICS.md) for admission, restoration
and accounting.
