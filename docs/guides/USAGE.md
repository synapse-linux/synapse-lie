<!-- SPDX-License-Identifier: MIT -->
# Using LIE

[Documentation](../README.md) · [Build](BUILD.md) · [Benchmarks](BENCHMARKS.md)

## Model files

The tested model is `unsloth/Qwen3.8-Flash-Next-GGUF`, revision
`38bb39ee97821de2c9009abb7e93950eec396e66`, quantization **UD-Q4_K_XL**.
Download the four GGUF shards from the
[model directory](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL)
and keep them together. Pass `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`
to LIE; the loader discovers the other shards. Model weights have their own
publisher terms. Experimental [MTP](../development/MTP.md) and
[vision](../development/VISION.md) require compatible explicit predictor and
projector files. Their original-weight and combined GPU qualification is pending.

## Start the server

After `make strix-halo`, set the path to your first shard. Examples below use
`build/strix-halo/`; substitute `build/strix-point/` after `make strix-point`,
or `build/release/` after the advanced CMake recipe.

```sh
LIE_MODEL=/path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
build/strix-halo/synapse-lie-server \
  --model "$LIE_MODEL" --model-id qwen3.8-flash-next \
  --host 127.0.0.1 --port 8000 --context 262144 --max-active 1
```

Use `--host 0.0.0.0` for access from another machine. Clients then connect to
`http://SERVER-IP:8000/v1`; no tunnel is required. The server has no built-in
authentication or TLS, so expose it only on a trusted network or through an
appropriately configured proxy.

Check readiness and list models:

```sh
curl --fail http://127.0.0.1:19880/actuator/health/readiness
curl --fail http://127.0.0.1:8000/v1/models
```

The management endpoint listens on loopback, port 19880, separately from the
inference API. Its development dashboard is at `http://127.0.0.1:19880/monitor`.
Stop the foreground server with Ctrl+C.

For context above the model's native limit, select an explicit
[YaRN profile](CONTEXT.md). The configured ceiling is 1,048,576 tokens;
actual original-weight capacity depends on memory and GPU qualification.

## Prefill and decode rates

Add `--debug-timings` to the server command to print readable timing lines to
stdout. It is off by default. Each phase reports `chunk` speed, `avg` speed,
confirmed token count, executor call count and accumulated executor time.
Prefill also shows reused `cached` tokens separately. Values are in tokens per
second; `n/a` means no valid measurement, rather than a speed of zero.

`chunk` uses the current interval of completed executor calls. Once it reaches
at least one second of that phase's service time, the next completed call starts
a new interval. `avg` is total confirmed tokens divided by total executor time
since core creation, including all requests. It is a weighted mean. Output is
throttled to about once per wall second, with a final update at retirement.
Printing is diagnostic work; disable it for matched performance comparisons.

Read the same measurements through the loopback management API:

```sh
curl --fail http://127.0.0.1:19880/actuator/llm
curl --fail http://127.0.0.1:19880/actuator/metrics/llm.prefill.throughput
curl --fail http://127.0.0.1:19880/actuator/metrics/llm.decode.throughput
curl --fail http://127.0.0.1:19880/actuator/prometheus
```

The `.throughput` gauges expose `avg`; append `.instant` for `chunk`. API and
stdout use the same C17 core snapshot and rate function. Cached tokens do not
inflate prefill speed; shared decode batch time contributes once. These are
completed host executor-call rates, excluding queue, client, output-credit and
cache-transfer waits. They describe executed work, including output that may
later be discarded, rather than end-to-end delivered throughput. Empty,
invalid or zero-duration intervals have JSON `null` rates. Complete definitions
are in the [metrics contract](../reference/METRICS.md#shared-core-throughput).
Earlier Core-19 windows used their separately frozen binaries and are closed.
Prometheus names are `llm_prefill_throughput` and `llm_decode_throughput` for
the means, with `_instant` appended for the current intervals. The native
`synapse-lie-monitor check --url http://127.0.0.1:19880` also verifies unavailable
gauges before any generation. Run loopback commands on the server machine.

For a slowdown investigation, add `--debug-pipeline`. It enables readable
timing output plus shared-core diagnostics. Use `--diagnostics` instead for
counters without extra stdout output. Both default off. The same ledger is
available as `diagnostics` in `/actuator/llm` and through Prometheus.

The diagnostics show prefill call sizes (1–32, 33–128, 129–512 and 513+ new
tokens), the last call's preceding context and selected chunk, cache restore
and checkpoint time, owner work outside executor/cache calls, and gaps between
decode calls. Output-credit waits and per-job gaps overlap; they cannot be
added as exclusive parts of elapsed time. These observations locate waiting
and work boundaries; they do not identify individual GPU kernel costs. See
the [diagnostic contract](../reference/METRICS.md#optional-pipeline-diagnostics).

For empty replies, add `--debug-completions` (also enabled by
`--debug-pipeline`). Its readable latest-completion line shows the job ID,
physical finish, output/reasoning counts, open/closed reasoning marker, answer
presence and actual terminal token when available. The same snapshot is
`completions.last` in `/actuator/llm`; aggregate counters include every job,
even when multiple retirements happen between log updates. Token IDs are
model-specific; `unavailable` is not an inferred EOS. Prompt/output text is not
logged. This observation does not repair an empty answer or alter generation.

The prefill diagnostics also separate `full_chunk` from `remainder` calls.
Compare their weighted rates before comparing an agent workload with a walk
that always appends 2048 tokens. Restore/checkpoint durations remain separate.

## Request replay diagnostics

Create a private directory (`mkdir -m 700 /absolute/path/request-debug`) and
start the server with `--debug-request-dir /absolute/path/request-debug` to
retain accepted request bodies and physical token IDs. This is off by default.
For each foreground request, `.request.json` preserves the HTTP body. The
`.0.prompt.json` and `.0.output.json` arrays contain IDs copied from the retained
core job; `.0.witness.json` records its terminal observation, resolved limits
and phase timings. Additional choices use their own numeric suffix.

Files use mode 0600. They contain conversation content; headers are omitted.
Writes run on the HTTP thread and add diagnostic I/O outside PP/TG timing.
Use a fresh directory per run and account for its disk usage. A disconnect or
background request that outlives its connection records unavailable physical
IDs rather than presenting a partial capture as complete. The files are replay
evidence, not an exact-session checkpoint. The shared core still owns all token
and timing observations.

To capture how an unseeded request started, add
`--debug-sampling-dir /absolute/path/request-debug --debug-sampling-initial-only`.
The server writes one first-target record per observed job into
`sampling-initial-targets.jsonl`. With one active job, only its first decode
batch runs under the sampling observer. Join its job ID to the request witness to
locate the physical input. Check the server's exit code and final capture status
before using the file. The initial draw alone cannot reproduce later draws
without matching the model, sampler settings and generation path.
[Capture fields and bounds](../development/SAMPLING-TRACE.md#optional-first-target-anchors).

## Token-loop diagnostics

The shared core checks consecutive **generated token IDs** for exact periodic
repetition. Detection defaults to `report`: it observes output without changing
sampling, emitting extra tokens or stopping a request. Add these server options:

```sh
--debug-loops --loop-detection report \
  --loop-max-period 256 --loop-min-repeats 4 --loop-min-tokens 128
```

These are the default thresholds: a period of 1–256 tokens, at least four
copies and at least 128 consecutive tokens in the repeated span. The maximum
configurable period is 2,048. Each detector allocates eight bytes of history
per configured period at admission. A log line shows job ID, reasoning/answer phase,
period, repetitions, span, output offsets and action. `--debug-pipeline` also
prints these observations. `/actuator/llm.token_loops` and Prometheus use the
same core data. Output offsets are zero-based; end/detection positions are
exclusive. A continuing run produces one episode, not an alert for every token
or multiple alerts for harmonic periods. The latest span can grow after detection.

`--loop-detection off` disables the scan. Explicit `stop` cancels only the
affected job after its completed decode burst; all accepted MTP tokens remain
counted. It uses the existing cancellation protocol with the cause
`generation_loop_detected` (nonstreaming Chat reports HTTP 503; streaming Chat
reports a cancellation error). It does not synthesize a final answer or EOS.
A natural finish reached in the same burst takes precedence over cancellation.
Repetitive code/data can be legitimate, so automatic stop is opt-in. This
detector does not recognize paraphrases, changing loops or periods above its
configured bound. GPU observation cost and behavior remain unqualified.

For a thinking request,
`--loop-detection close-reasoning` lets the model continue into its answer
when an exact token loop is still active at the end of a committed reasoning
burst. The core accepts the model's complete closing sequence one token at a
time if the output budget also leaves room for at least one answer token.
Visible-answer repetitions are reported. An explicit reasoning budget can
close reasoning earlier. Server and core bench share this policy.

Direct core clients use `lie_core_set_loop_policy`, `lie_core_loop_snapshot`
and `lie_job_loop_snapshot`; admitted jobs retain their copied policy. No HTTP
dependency, background thread or per-token allocation is required.
The native `--suite core` benchmark accepts the same four `--loop-*` options
as the server and records their values in its JSONL identity. It also records
the model-wide reasoning policy. Its report tool rejects comparisons with
different loop or reasoning policies.

## Chat template

Chat requests use the model's native prompt format. The current Qwen3.8 provider
requires a recognized `tokenizer.chat_template` in the GGUF; missing or unknown
templates refuse model readiness. Its native renderer formats messages and tools,
with thinking enabled by default for model serving. This is not a general Jinja
interpreter, and there is currently no arbitrary-template override.

Reasoning framing is declared by each model module using the shared C17
[`lie_reasoning_format` contract](../reference/ABI.md#model-declared-reasoning-format).
It separates opening text, the marker that ends the reasoning channel and the
complete forced suffix, including answer separators. The core's physical-token
accounting and semantic events use an admission-time copy of that description.
A new model can use different markers without adding model-name conditions to
the scheduler. The current Qwen declaration preserves its existing prompt bytes.

The shared C17 core normalizes message/tool history and correlates tool results
before rendering. HTTP and direct clients use that same contract. The native
text renderer is now an owned C17 model component (`lie/qwen_chat.h`), selected
by default with `LIE_C17_CHAT_TEMPLATE=ON`; OFF retains the previous renderer
as a comparison control. The renderer and sampler share tool-format selection:
supported strict schemas use native function tags, while other strict schemas
retain JSON constraints and matching guidance. Required/named non-strict calls
constrain their envelope and selected function; arguments are validated before
a complete tool event is published. No extra runtime flag is required.
Qwen moves late system/developer messages into the leading instruction block,
preserving their relative order. Tool results remain paired with their calls;
intervening instructions do not discard pending calls, reasoning or image
attachments. Other model modules select their own rendering order.
With the default C17 text renderer, a token spelling such as `<|im_end|>` inside
a message, reasoning history, tool result or argument remains literal text.
Only the template's framing becomes control tokens. Ordinary content retains
its existing tokenization even when a later message contains such a spelling.
Textual KV reuse preserves that distinction; byte-identical text with different
control framing is not substituted for the prepared prompt.
The tokenizer, GGUF template recognition, image-prompt renderer and model
execution remain in the transitional provider. The JSON compatibility path passes exact
byte/refusal comparison against the pinned renderer with matching guidance on CPU; original-weight
token, cache, continuation and performance gates remain pending. Existing
recorded GPU results use their separately frozen binaries. The current renderer
passes 11,796 pristine CPU byte/refusal cases, including normalized late-message
histories. Native/JSON generation also passes CPU sampler and streamed-output
round trips. Broader native schema shapes and original-model quality/cost
qualification remain pending.

## Directional steering

Experimental steering uses DS4-compatible layer-major `.f32` directions:

To prepare a direction from your own paired prompts, use the native
`lie-steering-build` target from the [GPU build](BUILD.md#gpu-inference-build):

```sh
build/strix-halo/lie-steering-build --model "$LIE_MODEL" \
  --target-prompts target.txt --contrast-prompts contrast.txt \
  --output-dir learned-direction --components ffn
```

Each input file contains one nonempty UTF-8 prompt per line; corresponding lines
form a pair. The output directory must be new. The default uses the model's
chat template with thinking disabled; `--prompt-format raw` uses plain tokens.
Only use `learned-direction/direction.ffn.f32` after process exit 0 and a
`complete` event in `build.jsonl`. Prompt copies, physical token IDs and raw
activation rows remain beside the bank. `--help` lists component, context,
prefill, RoPE and memory/output bounds. Capture is diagnostic work and its
duration is not a throughput benchmark. The native format/input/failure checks
pass on HOST; original-weight capture and learned quality remain unqualified.
See [capture and learning details](../development/STEERING.md#native-bank-builder).

Load a prepared bank with the server:

```sh
build/strix-halo/synapse-lie-server --model "$LIE_MODEL" --port 8000 \
  --dir-steering-file /path/to/directions.f32 \
  --dir-steering-ffn 1 --dir-steering-attn 0
```

Both scales are finite in [-100,100]. The flags set initial session defaults;
they do not change completed prompt/state. File defaults
are FFN 1 and attention 0; vector data has a 16 MiB admission budget. Use the same
file and initial scales after restart to reuse steered RAM/SSD prefixes. Omit the
file for ordinary inference. These controls also work in `--suite core` bench;
direct executor suites do not accept them. Initial and dynamic controls have host
tests; numerical GPU quality/performance qualification remains pending.

For an active request created with `store:true`, use its returned ID to submit a
live change. These `/steering` routes are LIE extensions to the two APIs:

```sh
LIE_REQUEST_ID=resp_ID_FROM_THE_RUNNING_REQUEST
curl --fail http://127.0.0.1:8000/v1/responses/$LIE_REQUEST_ID/steering \
  -H 'Content-Type: application/json' -d '{"ffn":-1,"attention":0.25}'
curl --fail http://127.0.0.1:8000/v1/responses/$LIE_REQUEST_ID/steering
```

For Chat Completions, use `/v1/chat/completions/CHAT_ID/steering`. With `n > 1`,
append the zero-based choice index, for example `/steering/1`; both GET and POST
then target that choice only. Omitting the index on a multi-choice request
returns **409**. Each choice has independent tickets, history and cache scope.
POST returns **202** with an admission `ticket`; GET reports `pending`,
`completed`, `last_result` and the last confirmed `policy`. Wait for
`completed == ticket` and status `0` before treating the change as applied.
`applied_position` is the retained physical boundary actually used. An already
selected call can finish first; this API does not promise the next output-token
index. A pending change or finished job returns **409**; an absent bank returns
**501** on POST. Both scales are required. Past state and sampled
corrections remain intact. Use a sufficiently long running request to exercise
the control before retirement.

To declare exact boundaries at creation, both APIs accept the LIE extension
`dir_steering_plan` with the same array as the native benchmark:

```json
{
  "dir_steering_plan": [
    {"position":0,"ffn":1,"attention":0},
    {"position":1024,"ffn":-1,"attention":0.25}
  ]
}
```

Positions count retained physical prompt/generated tokens. Supply 1–64 strictly
increasing integer positions and both finite scales in [-100,100]. The server
must have a direction bank. Each choice copies the plan and applies it through
the shared inference owner. The last position must precede the prepared prompt
length plus resolved output budget. GET `/steering` (or `/steering/{choice}`) returns the
declared plan, attempted/applied steps, actual positions and terminal status.
Early EOS can leave unapplied steps; inspect these results before treating the
plan as complete. A planned job refuses additional live changes. Plans also work
with `store:false`, but those requests have no retained control endpoint.

The native core bench also accepts `--dir-steering-plan FILE.json` for changes
at exact declared physical positions; see
[scheduled benchmarks](BENCHMARKS.md#scheduled-steering).
See [format and implementation](../development/STEERING.md).

## Chat, streaming and Responses

A non-streaming Chat Completions request:

```sh
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Explain what a KV cache does."}],"max_tokens":256,"temperature":0}'
```

For streaming, set `stream` to `true` and disable curl's output buffering:

```sh
curl --fail --no-buffer http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Write a short greeting."}],"max_tokens":128,"temperature":0,"stream":true}'
```

A Responses request (`store=false` keeps this example stateless):

```sh
curl --fail http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","input":"Write a short greeting.","store":false,"max_output_tokens":128,"temperature":0}'
```

Clients execute function tools and submit correlated tool results in the next
request. Tool-enabled SSE publishes provisional starts and argument fragments;
clients execute only after successful final validation. See the
[agent and tool guide](AGENT-CLIENTS.md). See thinking controls below. Inline PNG/JPEG image
parts are available with explicit vision admission; see the
[vision guide](../development/VISION.md#use). The
[API reference](../reference/OPENAI-REACTIVE.md) lists supported fields and error behavior.

## Thinking and output limits

Model serving defaults to thinking ON, effort xhigh and preserved assistant
history. `--thinking off` selects OFF. `--max-output-tokens 16384` sets the shared
engine ceiling. Per-request limits may be smaller; an omitted limit uses
remaining prepared context up to the ceiling, including reasoning and answer.
Small limits can finish before any answer is produced.

For an explicit reasoning cap, add `--reasoning-budget 4096` to the server or
top-level `"reasoning_budget":4096` to a Chat/Responses request. The default is
zero (disabled); explicit request zero overrides a server cap. The cap includes
the model's closing tokens and must leave at least one token under the resolved
total-output limit. Explicit incompatible caps and thinking-OFF combinations
are refused. An inherited server cap is reduced to fit a smaller request's
resolved output limit. If the inherited cap cannot accommodate the complete
closing sequence, forced closing is disabled for that request. Explicit zero
still disables the cap. Resolved limits and forced-token counts remain observable.
The shared core evaluates the complete closing sequence through inference,
including the model's answer separator after `</think>`. Qwen uses the same
`\n</think>\n\n` text as its chat renderer. Post-close separator tokens count
as output, not reasoning, so reasoning usage can finish below the cap.
This does not guarantee a complete/valid answer or prevent an
earlier natural EOS. Four original Mini tasks have matched Q2 runs with this cap
set to 8,192 and with the cap disabled. Both settings passed all four tasks.
Elapsed time and the number of rejected replies varied by task.
[Measured outcomes](../Q2-TERMINAL-BENCH-ANOMALIES.md#medium-reasoning-on-the-four-original-tasks-with-long-replies).

Chat accepts `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`,
`xhigh`) and boolean `chat_template_kwargs.enable_thinking` and
`.preserve_thinking`. `none` selects OFF. Include returned assistant
`reasoning_content` beside content/tool calls in subsequent history. Streaming
publishes `delta.reasoning_content`. Both the server and core bench inherit
`generation.preserve_thinking` from the model profile when the request omits
this option. An explicit Chat `chat_template_kwargs.preserve_thinking` or
Responses `reasoning.preserve_thinking` overrides the profile even when the
request inherits its thinking mode.

Qwen3.8-Flash-Next has three distinct thinking prompts. LIE maps `minimal`
and `low` to the low prompt, `medium` to the medium prompt, and `high` and
`xhigh` to the xhigh prompt. Use low, medium and xhigh when comparing all
three. The reasoning token budget is a separate setting.

```sh
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Explain a KV cache."}],"reasoning_effort":"xhigh","max_completion_tokens":16384,"temperature":0}'
```

Responses accepts `reasoning:{"effort":"xhigh"}`. Output begins with a reasoning
item containing `reasoning_text`, followed by answer/function items. SSE uses
`response.reasoning_text.delta` and `.done`. Stored GET, replay and
`previous_response_id` retain the same thought bytes. Manually replayed reasoning
items must immediately precede their associated assistant/function item.
`reasoning.summary` is an accepted hint; returned content is actual model thought,
not a separately generated summary. Encrypted reasoning items are unsupported.

The Responses store defaults to 256 MiB; `--response-store-ram-mb` changes its
memory budget. Outputs remain subject to context and resource admission.
Native benchmark profiles retain explicit greedy/thinking OFF controls.
Basic reasoning/EOS passes the selected original-Q2 first task. Forced reasoning
closure remains CPU-qualified only; the other 18 Core-19 tasks are pending.

## Repetition and DRY penalties

The server and `synapse-lie-bench --suite core` accept the following llama.cpp
flag spellings. The default corpus-walk workload is unchanged. Server flags set
shared-core defaults for newly admitted requests; existing jobs retain their
captured values. Direct clients use `lie_generation_policy` and
`lie_generation_options.penalties` without an HTTP server.

| CLI flag | Chat/Responses field | Default |
|---|---|---:|
| `--repeat-penalty` | `repeat_penalty` | 1, disabled |
| `--repeat-last-n` | `repeat_last_n` | 64 |
| `--frequency-penalty` | `frequency_penalty` | 0 |
| `--presence-penalty` | `presence_penalty` | 0 |
| `--dry-multiplier` | `dry_multiplier` | 0, disabled |
| `--dry-base` | `dry_base` | 1.75 |
| `--dry-allowed-length` | `dry_allowed_length` | 2 |
| `--dry-penalty-last-n` | `dry_penalty_last_n` | 64 |
| `--dry-sequence-breaker` | `dry_sequence_breakers` | newline, `:`, `"`, `*` |

Repeat penalizes individual tokens in the most recent prompt/output window.
DRY penalizes candidate tokens that would extend a repeated sequence beyond
the allowed length. It searches the selected history window, including matches
that are not consecutive. Both affect greedy decoding too. DRY is a soft penalty,
not a guarantee that a sequence cannot recur or that a response will end.
It does not repair malformed JSON, an early EOS or an unclosed reasoning frame.

For example, these request fields select a 4096-token DRY window, allow the
first 128 tokens of a matching sequence and disable breaker strings:

```json
{"dry_multiplier":0.8,"dry_base":1.75,"dry_allowed_length":128,
 "dry_penalty_last_n":4096,"dry_sequence_breakers":[]}
```

Equivalent server flags are `--dry-multiplier 0.8 --dry-base 1.75
--dry-allowed-length 128 --dry-penalty-last-n 4096 --dry-sequence-breaker none`.
These are example settings, not a qualified quality preset. The default window
of 64 cannot cover the observed 69- or 174-token loops. Breakers reset matching
across their tokenized boundaries, so default newline breakers also matter for
multiline output. The first explicit CLI breaker replaces the default list;
additional occurrences append, and `none` clears it. In JSON, use an array;
`"none"` inside that array is a literal breaker. Explicit request values,
including zero, override server defaults.

Windows and allowed length accept 0..1048576; a zero window disables its
penalty. Negative windows are rejected, matching the pinned llama.cpp version.
The repeat multiplier must be positive and finite with a finite reciprocal;
DRY multiplier must be nonnegative, and base must be at least 1.
Breakers are limited to 16 strings of 1..40 UTF-8 bytes, without embedded NUL.
Frequency/presence retain LIE's existing -2..2 range and count all generated
tokens, excluding the prompt; they do not adopt llama.cpp's windowed history.
The full sampling chains are therefore not interchangeable numerical controls.

DRY requires `LIE_C17_SAMPLING=ON` (the default build option); the OFF provider
rejects enabled DRY explicitly. State is separate per sequence, rebuilt from
physical prompt IDs on cache reuse and cloned for speculative proposals. It
is not KV state and does not change the SSD format. CPU tests cover these
contracts; enabled-penalty GPU quality, cost and cache/MTP acceptance remain
pending. See the [sampler contract](../reference/ABI.md#repetition-and-dry-controls).

## MTP with images

Configure the predictor path in the model profile when it is a separate file.
`--mtp` enables verification for both embedded and separate predictors:

```sh
build/strix-halo/synapse-lie-server \
  --config-dir . --profile separate-mtp --mtp \
  --model-vision /models/projector.gguf \
  --model-id local-model --host 127.0.0.1 --port 8000 \
  --context 4096 --max-active 2
```

The HTTP image request is the same as in the [vision guide](../development/VISION.md#use).
Live device-session retention remains enabled and bounded by `--max-active`.
RAM retention follows the automatic state budget unless overridden. Enabling
SSD requires a directory, quota and staging budget. Reuse after restart
requires the matching images again.
Changed images, placement, predictor, projector or draft policy cannot reuse
that state. Prefix restore starts with the new request's sampler.

The direct shared-core client accepts the same combination:

```sh
build/strix-halo/synapse-lie-bench --suite core \
  --config-dir . --profile separate-mtp --mtp \
  --model-vision /models/projector.gguf --image-file image.png \
  --prompt-file prompt.txt --context 4096 --chunk 2048 \
  --users 2 --tg 128 --repetitions 3 \
  --output mtp-vision.jsonl --graphs mtp-vision-graphs
```

These commands describe the integrated development path. Compatible complete
weights and coordinated GPU ownership are required for GPU qualification.
The current integration is covered by native fixtures and HIP build/link tests.

## Context and concurrency

| Option | Meaning |
| --- | --- |
| `--context 262144` | Maximum tokens per sequence, including prompt and reserved output; application range: 128–1,048,576; the model/profile sets the actual limit. |
| `--rope-scaling native` | Explicit rotary profile: `native`, `yarn2` or `yarn4`; see [context configuration](CONTEXT.md). |
| `--max-active 1` | Active sequences; set 2–8 to allow GPU decode batches when multiple requests are ready. |
| `--scheduler cold-exclusive` | Server default. Run one prefill at a time across all chunks. A cold prompt pauses decode until release. A validated partial KV hit takes a turn for its suffix without pausing decode. Full hits skip prefill. Use `fair` or `sweep` for diagnostic comparisons. |
| `--prefill-chunk 2048` | Maximum new prompt tokens per completed prefill call; range 1–32,768. |
| `--prefill-capacity N` | Scratch capacity reserved at model load; range 1–32,768, at least the initial chunk. Defaults to the initial chunk. |
| `--request-timeout-ms 600000` | Request deadline, in milliseconds; allow enough time for long prompts. |

The shared engine exposes `lie_core_set_prefill_chunk()` to change the chunk
while READY, within the reserved capacity. For HTTP, reserve room at startup,
for example `--prefill-chunk 2048 --prefill-capacity 32768`, then use the
management listener (default loopback port 19880):

```sh
curl http://127.0.0.1:19880/actuator/llm/prefill
curl http://127.0.0.1:19880/actuator/llm/prefill \
  -H 'Content-Type: application/json' -d '{"prefill_chunk":16384}'
```

The response reports `prefill_chunk`, `prefill_capacity`, `revision` and
`applies_to: "new_requests"`. A change affects subsequent admissions; active and
queued requests keep their original chunk. An unchanged value keeps its revision.
Exceeding the reserved capacity returns 409 without changing configuration.
This control is available only on the management port. Capacity cannot grow
without recreating the engine. Larger reservations increase provider scratch;
larger chunks can delay cancellation and other ready requests. The provider and
context bound actual calls; a larger chunk alone establishes no speedup.

Omitting `max_tokens`/`max_completion_tokens` in Chat or `max_output_tokens` in
Responses, or passing null, selects an automatic budget: remaining physical
context after the complete prompt/template, up to the advertised 4,096-token
engine output ceiling. Explicit positive limits are preserved; a prompt plus
explicit output that exceeds context is rejected instead of silently capped.
An explicit zero is invalid HTTP input. Natural EOS and stop strings still end
generation early. The resolved limit is available in Chat's
`lie_timings.output_token_limit` and the completed Responses object's
`max_output_tokens`, including stored replay. `/v1/models` and individual model
details advertise the configured `context_length` and `max_output_tokens`.

The maximum requested output is 4,096 tokens. The model's chat template also
consumes context, so a 262,144-token capacity does not admit a user message of
that length plus output. Each active sequence needs its own runtime state;
higher concurrency and larger contexts increase memory requirements.
`--max-active` controls sequences, not the number of inference worker threads.

## KV cache in RAM and on disk

These checkpoint options require a model provider that exposes complete prefix
state (`prefix_state=true` in `/actuator/llm`). The DGX Spark `qwen4exp-cuda`
provider now saves and restores completed text-prefill frontiers, including
KV8, recurrent and convolution banks, PLE tails, token history and final
logits. Its state format is `qwen4exp-cuda-aligned-v2`; only the accepted
recurrent, convolution and PLE bank is stored. A frontier after decode
is skipped because the pending recurrent cycle is not yet checkpointed. This
does not interrupt inference. MTP and vision remain separate capabilities.
Changing a CUDA prefill numerical policy, including shared-expert fusion or
the FP8 budget, changes the SSD state identity so an earlier prefix is
recomputed before reuse under the new policy.

Live device-session retention defaults on and is bounded by `--max-active`.
The server defaults to `--kv-cache-ram-mb auto`. The
[automatic budget](../reference/STATE.md#automatic-ram-budget-october21)
uses observed complete state sizes, admitted sessions and host headroom.
It can decline retention under pressure. A positive integer fixes the MiB
budget. For a cold server with no retained prefix reuse, pass
`--kv-cache-ram-mb 0 --kv-live-session-cache off` and omit disk options.
Even after a partial hit the new suffix still needs prefill.

Active KV/session storage is sized from the admitted model/context, separately
from this optional serialized RAM tier. The original-style core corpus walk
also has its own temporary prompt snapshot (1 GiB payload limit, then prefix
replay), independent of serving RAM/SSD quotas. See
[benchmark cache lifetimes](../development/DS4-BENCH-CACHE-PARITY-2026-10-20.md).

To persist KV checkpoints on disk, add these options to the server command:

```sh
--kv-disk-dir /absolute/path/to/lie-cache \
--kv-disk-space-mb 81920 --kv-disk-staging-mb 8192
```

LIE creates the final private directory; its parent must already exist.
The example sets an 80 GiB SSD quota (81,920 MiB), not a preallocation.
The directory holds LIE-owned checkpoints. Its quota limits retained disk usage;
the staging budget bounds in-flight state transfers. Keep enough staging space
for one checkpoint. RAM and SSD can be enabled independently. SSD persistence
is **off unless explicitly configured**. Experimental MTP follows the same
cache defaults when its provider admits complete predictor state; see the
[MTP guide](../development/MTP.md#cache-and-remaining-gates) for configuration
and qualification limits.

For a 256K-token Spark server, use `--context 262144 --prefill-chunk 2048`
with the SSD options above. The original Q2 model has a verified 2,048-token
SSD reuse at this configured context; a complete 256K-token prefill and
cross-process restart have not been qualified by that check. Cold prompts
still require prefill. Idle live sessions stay in their admitted device slots.
For isolated probes and cold corpus-walk restore, the core bench suppresses
implicit automatic RAM retention. Explicit CLI or model profile settings
remain subject to validation. Record the effective policy with each result.

All `--kv-*` options configure inference state, never model weights. Budget
options ending in `-mb` use binary MiB (1,048,576 bytes). These names also apply
to `synapse-lie-bench --suite core`; the state suite accepts the disk options
and `--kv-disk-mode write|read`.

| Option | Purpose | Default |
| --- | --- | --- |
| `--kv-live-session-cache on\|off` | Retain idle device sessions within `max_active`. | `on` |
| `--kv-cache-ram-mb auto\|N` | Host checkpoint budget in MiB. Zero disables this tier. | `auto` |
| `--kv-disk-dir PATH` | Private directory for persistent KV checkpoints. | Disabled |
| `--kv-disk-space-mb N` | Maximum retained KV disk space. | Required with directory |
| `--kv-disk-staging-mb N` | RAM budget for KV disk transfers. | Required with directory |
| `--kv-cache-min-tokens N` | Minimum reusable prefix length. | `512` |
| `--kv-cache-cold-max-tokens N` | Cold checkpoint capture threshold. | `30000` |
| `--kv-cache-continued-interval-tokens N` | Interval between continued checkpoints. | `10000` |
| `--kv-cache-boundary-trim-tokens N` | Tail tokens excluded from stable boundaries. | `32` |
| `--kv-cache-boundary-align-tokens N` | Alignment of stable boundaries. | `2048` |

The disk and boundary names follow [DS4's server options](https://github.com/antirez/ds4/blob/main/docs/SERVER.md#disk-kv-cache).
The RAM and staging budgets are LIE controls. Retention budgets do not limit the
live state required by active requests. The old `--prefix-cache-mib`,
`--prefix-ssd-*` and `--cache-*` spellings remain compatibility aliases.

Future persistence or streaming of **model weights** will use the separate
`--model-*` namespace. It is not implemented or enabled by any KV option.

The default `--kv-cache-policy ds4` captures reusable prompt checkpoints and applies
utility-based retention. `--kv-cache-policy legacy` selects the earlier capture
schedule. The DS4 runtime payload is retained in RAM and written to SSD with a
LIE identity/integrity extension. This is not an extra high-ratio compression
codec, and importing arbitrary DS4 checkpoints is not yet qualified.

## Connect Pi

LIE accepts Pi's normal OpenAI provider over HTTP. Create a separate profile;
choose a new directory name if this one already exists:

```sh
mkdir -p run
mkdir -m 700 run/pi-profile
cp config/pi-unsloth.models.json run/pi-profile/models.json
cp config/pi-unsloth.settings.json run/pi-profile/settings.json
```

Edit `baseUrl` in `run/pi-profile/models.json` to
`http://SERVER-IP:8000/v1`. Set `contextWindow` to the server's configured
context. The included `apiKey` is a client placeholder, not server-side
access control. Start Pi with its installed executable:

```sh
env PI_CODING_AGENT_DIR="$PWD/run/pi-profile" PI_OFFLINE=1 PI_TELEMETRY=0 \
  pi --provider synapse-lie --model qwen3.8-flash-next --thinking off \
  --no-extensions --no-skills --no-prompt-templates --no-themes
```

Pi 0.87.1 completed a real read/edit/read tool round trip against the GPU server
on `192.168.5.157:8000`. This profile requires no Pi-specific server interface.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Readiness 503 or empty model list. | The model is still loading, no model was configured, or the build has no HIP provider. Read the server log. |
| Context-limit error. | Reduce the prompt or requested output, or raise `--context` within the supported limit. |
| No RAM cache hit. | The input must match a retained prefix; inspect the cache budget and eviction metrics. |
| No SSD checkpoint. | Check the absolute directory, quota and staging budget. Oversized states can be skipped. |
| No graph files. | Read the native report error and select a new output directory. Failed evidence is rejected; raw JSONL remains available. |

Run `synapse-lie-server --help` or `synapse-lie-bench --help` for the complete
option list. See [metrics](../reference/METRICS.md) for runtime diagnostics.

## Generation controls and stored responses

Chat accepts `n`, `stop`, `logit_bias`, `logprobs`, `top_logprobs`, and
`response_format`. Responses uses `text.format` for JSON/schema constraints and
`top_logprobs` for optional probability reporting. Strict functions use
`strict:true` in their definition. Unsupported schema features are errors.

Both APIs accept `temperature` in 0..2 and `top_p` in 0..1. With positive
temperature, `top_p:0` retains the highest-probability candidate in ordinary
generation; `top_p:1` leaves nucleus filtering disabled. Invalid numerical
controls name the offending field in `error.param`.

Both APIs accept the LIE sampling extensions `top_k` (integer 0..2147483647)
and `min_p` (number 0..1). Zero disables that filter. Null, strings, booleans and
out-of-range values are errors. Defaults remain `temperature:0`, `top_p:1`,
`top_k:0`, `min_p:0`; requesting the DS4 sampling profile is explicit:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello!"}],"temperature":1,"top_p":1,"top_k":0,"min_p":0.05,"seed":123,"max_tokens":128}'
```

Both APIs also accept `seed` (integer 0..9223372036854775807) and
`frequency_penalty`/`presence_penalty` (finite numbers in -2..2). An omitted or
null standard control uses the engine policy/default; null penalties do not
override server policy. This also applies to `temperature` and `top_p`, following
the [OpenAI nullable request contract](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
Strings, booleans and out-of-range numbers are errors. The wire seed range above
still excludes negative seeds. Responses retains supplied filters, seed and
penalties in completed and stored objects. The seed makes sampling repeatable
within the qualified runtime and model; it does not promise equality across
different models or decoding implementations.

Top-k limits candidate count; min-p drops candidates below
its fraction of the highest retained probability. These controls use the shared
core; original-weight qualification of this new client exposure is pending.

```sh
curl http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","input":"Hello!","background":true}'

# Replace RESPONSE_ID with the id returned by the request.
curl http://127.0.0.1:8000/v1/responses/RESPONSE_ID
curl -X POST http://127.0.0.1:8000/v1/responses/RESPONSE_ID/cancel
curl -X DELETE http://127.0.0.1:8000/v1/responses/RESPONSE_ID
```

Continue a stored response by setting `previous_response_id` and supplying the
next input; supply current instructions explicitly. Retrieve normalized inputs
through `/v1/responses/RESPONSE_ID/input_items?limit=20&order=asc`. Pagination uses
`after` with the previous page's `last_id`. Stored Chat completions also support
GET/list, DELETE, metadata update and `/messages`. Filter completion lists with
`?model=MODEL&metadata%5Btask%5D=VALUE&limit=20`.

To reconnect to a response stream, supply the last received event number:

```sh
curl --no-buffer 'http://127.0.0.1:8000/v1/responses/RESPONSE_ID?stream=true&starting_after=12'
```

With `"truncation":"auto"`, LIE removes oldest complete conversation turns
until the prompt and requested output fit. System instructions and the latest
user turn remain. The default `"disabled"` policy returns a context error.

Records use RAM and expire after one hour by default. Configure their independent
bounds with `--response-store-ram-mb`, `--response-store-records` and
`--response-store-ttl-seconds`; these options do not control the KV cache. Use
`store:false` for repeated benchmarks. See the [API coverage and limits](../reference/OPENAI-REACTIVE.md).
