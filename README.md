<!-- SPDX-License-Identifier: MIT -->
# Synapse LIE

The optional [GLM53 integration](docs/GLM53-CORE-INTEGRATION.md) builds both
`synapse-lie-bench` and `synapse-lie-server` against the current C17 core.
Its numerical profile remains opt-in. A bounded original-weight C1 and Chat
HTTP witness passed; broader model quality and performance qualification
remain open.
The [refactoring roadmap](docs/development/REFACTORING-ROADMAP-2026-10-14.md)
tracks the remaining common engine, HTTP, state and numerical-selection work.
The GLM index selector has a C17 strategy resolver consumed by its HIP
launcher. Ordinary GLM matrix routes are also resolved once from admitted
GGUF tensor types at session open; broader kernel selection and model-path
qualification remain in that roadmap. The same planner selects the existing
specialized mHC and KDA low-rank decode projections. One C17 catalog builder
now supplies the session's immutable role/phase selections.
The GLM provider also publishes that admitted matrix plan through a tagged
snapshot copied by the shared core; bench and server can inspect the same
selection without calling the provider from client threads. The snapshot is
static selection evidence, not a GPU launch trace. The direct core bench
includes it in `core_ready`; the management listener exposes it at
`/actuator/llm/kernel-plan` through one shared JSON projection.
The server and canonical core bench now share an explicit
[model-profile loader](docs/guides/MODEL-CONFIG.md); no profile is loaded by
default.
Both clients also treat a provider model-close error reported by the stopped
core as a failed process exit; the native core bench records a failed terminal.
The direct core bench accepts `--chat-file` for text-only OpenAI Chat requests.
It uses the server's C parser, Chat-to-core conversion and multi-choice
admission for `n=2..8`, with a reproducible seed required for sampling.
Reports identify this single-request cohort
separately from independent `--users` and from raw text or physical tokens.
Chat `max_tokens` must fit the configured generation ceiling, as on the server.
OpenAI model list and detail responses share one protocol projection.
Stored-response objects, tool-call JSON, request options and live JSON/SSE
decoration now share a dedicated OpenAI wire module; libuv transport stays in
the server.
The optional OpenAI steering extension has a separate request and record
module, including plan validation and the retained-choice control endpoint.
The [HTTP event ownership contract](docs/development/HTTP-REQUEST-LIFECYCLE.md)
keeps one event-loan and cancellation transition for Chat and Responses while
the core retains output-credit policy.
The retained steering route lends a typed, stack-only request view to its
handler; libuv connection and record ownership remain with the HTTP transport.
Actuator telemetry registration and projection are isolated from the HTTP
transport in a C17 module. That module also owns HTTP metric handles and
worker observation counters; the transport reports request and lifecycle
events through a narrow borrowed view that does not expose libuv connections.
Bench and server share the core's
[queue pickup and executor timing](docs/reference/HTTP.md#per-request-executor-timings)
snapshot; queue pickup is separate from prefill and decode work.

Synapse LIE is a local GPU inference engine with an OpenAI-compatible HTTP API
and a command-line benchmark tool. Its shared C17 core manages reactive
scheduling, concurrent requests, cancellation, metrics and prompt caching.
The core now reconsiders ready decode between prefill chunks; the
[scheduler contract](docs/reference/ABI.md#scheduling-and-trace-abi-1) also exposes
the previous sweep policy and bounded diagnostic traces to direct clients.
The current numerical backend is an embedded Gufo adapter using C++ and HIP,
with owned [C17 sampling, grammar and schema components](docs/development/C17-SAMPLING.md)
and a [native C17 Qwen text renderer](docs/guides/USAGE.md#chat-template).
Gufo still owns model execution and controller state. The current
[backend roadmap](docs/BACKEND.md#current-roadmap--2026-10-08-utc) covers the
sampler integration and qualification; full executor ownership is the
architectural destination.

**Development status:** text inference is tested with Qwen3.8 Flash Next
(Unsloth UD-Q4_K_XL) on AMD Strix Halo (`gfx1151`) and Strix Point (`gfx1150`).
Original Q2/IQ2 weights also pass the current Strix Halo
[functional checks](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#current-q2-and-native-walk-qualification--october-8),
including incremental prefill, state restoration and two-user batch output parity.
The complete retained Q2 optimizations are now enabled by default; their
[integration and measured comparison](docs/Q2-MAIN-HANDOFF.md) distinguish the
new runtime from the earlier format-only qualification.
The HTTP server supports native contexts up to 262,144 tokens and up to eight
active sequences.
Explicit [YaRN profiles](docs/guides/CONTEXT.md) extend the configured limit to
1,048,576 tokens. Strix Point completes **1,048,448 physical prefill tokens and
128 output tokens** with the native core bench's explicit fixed-token EOS policy.
The [1M results and reproduction command](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#physical-1m-context-and-fixed-generation)
include prefill, decode, durations and memory. The
[long-context recall protocol](docs/development/protocols/LONG-CONTEXT-RECALL-GPU-PROTOCOL.md)
defines quality checks through 1M. The
[native 8K, 128K and near-256K recall checks](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-recall-8k-128k-and-near-256k)
pass both cold turns at each size on the `90a88455`/r68 runtime. The newer r70
runtime also passes both cold turns with YaRN4 through near-1M physical inputs,
seed 77; [all current-runtime rows](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#yarn4-short-recall-control-current-r70-runtime)
include prefill, decode and TTFT. Other seeds/profiles,
MTP and matched performance comparisons remain under qualification.
The experimental [long-context sparse WMMA option](docs/guides/BUILD.md)
extends the prefill workspace through 1M; its original-weight correctness and performance
qualification remain pending.
Experimental [MTP](docs/development/MTP.md) and
[vision](docs/development/VISION.md) share model-neutral C core contracts and
can be configured together. Recorded original-weight functional checkpoints
cover HTTP, RAM/SSD checkpoints and reactive cancellation. The integrated
sampler/vision runtime passes the recorded GPU functional checks; quality and
performance gates remain open.

The [original-weight OpenAI control gates](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-http-ar-and-mtp-gates)
pass 37 checks in both AR and MTP on Strix Point, including tools, automatic
output budgets and retained Responses lifecycle. The corrected integer validator
also passes [66 additional JSON/SSE checks in each mode](docs/development/validation/output-schema-integer-point-gpu-2026-10-06.json).
The receipts identify the tested runtime and limits. The current runtime also
passes 71 original-weight transition checks in
[AR](docs/development/validation/tool-transitions-ar-point-r5-2026-10-07.json) and
[MTP](docs/development/validation/tool-transitions-mtp-point-r2-2026-10-07.json):
Chat and Responses JSON/streaming, greedy/DS4/filtered sampling, multiple calls,
reversed-result correlation, stored stream replay and invalid-history refusal.
Each run also passes five baseline controls. Wider quality and performance
qualification remain pending.

The unchanged [Terminal Bench Core-19 smoke](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#terminal-bench-core-19)
passes 1/1 task on Strix Point. The stopped UD-Q4 run has seven passes and two
agent timeouts among nine completed tasks; the Q2 first-task diagnostic finishes
but fails its verifier. See the [failure analysis](docs/development/CORE19-FAILURES.md).
Chat/Responses support reasoning history and configurable output, default
16,384 tokens. The latest original Mini Core-19 Q2 run passes its first two
tasks; the owner stops it during the third, leaving the suite incomplete.
Repeated reasoning and empty answers remain under
[investigation](docs/development/CORE19-FAILURES.md). Shared-core
[diagnostics](docs/guides/USAGE.md#token-loop-diagnostics) report exact repeated
token periods, completion state and prefill call shapes.
An optional shared-core [reasoning budget](docs/guides/USAGE.md#thinking-and-output-limits)
now bounds the thought phase; its original-weight quality test is pending.

[Build](docs/guides/BUILD.md) · [Usage](docs/guides/USAGE.md) ·
[Benchmarks and graphs](docs/benchmarks/README.md) · [Changelog](CHANGELOG.md)

[Benchmark usage](docs/guides/BENCHMARKS.md) explains each workload, timing scope
and the core report's prefill-dispatch fields.

## Features

- Chat Completions and Responses, with JSON/SSE, multiple choices, token
  probabilities, constrained JSON output and configurable temperature/top-k/top-p/min-p.
  Greedy decoding (`temperature: 0`) is the default.
  Unsupported top-level request fields are named in `error.param`.
- Stored Responses, conversation continuation and cancellable background jobs;
  history and resource limits live in the shared C core.
- Function calls, incremental arguments and tool results through the standard
  OpenAI protocol; [agent clients](docs/guides/AGENT-CLIENTS.md) can connect
  directly over HTTP. The C17 tool-history path preserves decoded argument
  lengths and raw non-string JSON spelling across parser, core and replay.
- Shared C17 [output events](docs/reference/EVENTS.md) for HTTP and direct clients:
  text, incremental function arguments, validated tool calls and typed turn
  completion, with output credits and cancellation.
- Native GPU decode batching, driven by sequence readiness and output credits.
- Experimental [MTP verified bursts](docs/development/MTP.md),
  with explicit model configuration and complete predictor checkpoints.
  Original-weight checkpoint and cancellation checks pass; paired MTP/AR
  measurements are available in the [Strix Point benchmarks](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md).
  Broader quality and replicated performance gates remain open.
- Experimental [vision image inputs](docs/development/VISION.md),
  with explicit model configuration and semantic RAM/SSD cache binding.
  F16/Q8_0 projector weights are decoded once in C for the BF16 GPU encoder.
  MTP and vision can run together through the same core and cache.
  Native core bench accepts Chat image data URLs through the shared HTTP Chat
  parser and records decoded image identity and placement.
  Original-weight image/cache and combined checkpoint checks pass; quality and
  performance qualification remain open. Strix Point direct-core AR and MTP
  vision gates also pass with the copied Q8 projector and exact output IDs.
- Shared RAM KV cache, enabled by default with a 4 GiB retention budget.
  Optional KV checkpoint persistence uses `--kv-disk-dir` and explicit budgets.
  Text-prefix reuse preserves saved token boundaries in both RAM and SSD.
  [SSD text-restart checks](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#ssd-text-reconstruction-across-processes)
  cover original-weight AR/MTP histories longer than fresh tokenization.
- `synapse-lie-bench` defaults to an [advancing raw-corpus walk](docs/guides/BENCHMARKS.md#corpus-walk-prefill-and-decode-through-context):
  DS4-style context flags, serial prefill and native reactive decode at
  `--concurrency 1..8`. It records separate prefill/decode durations and
  writes validated CSV with `--csv` and exports JSON, CSV, SVG and PNG with
  `--graphs`. The
  legacy `ds4-walk` alias retains its historical C1/natural-EOS contract;
  synthetic C1/C2 fixture results are not GPU performance evidence. Separate
  shared-core sampling controls and optional live prefill progress remain
  available. Its native
  [long-context recall preset](docs/guides/BENCHMARKS.md#long-context-recall-and-continuation)
  records exact retrieval and continuation results.

See the [usage guide](docs/guides/USAGE.md) for API limits and configuration.
It also explains [native steering-bank preparation](docs/guides/USAGE.md#directional-steering)
from paired prompts; original-weight learned quality remains under qualification.

An omitted or null output limit uses the available context up to the engine's
advertised 4,096-token output ceiling. `/v1/models` reports both limits;
explicit positive output budgets remain exact.

## Requirements

| Component | Requirement |
| --- | --- |
| System | Linux, a C17 compiler, Make, Ninja, CMake 3.21 or newer, and pkg-config. |
| C libraries | OpenSSL Crypto, json-c, llhttp, libcurl and libpng development files; Zstandard for the default checkpoint build. |
| Event loop | **libuv 1.52.1 is included** and linked statically. A system-library option is available. |
| GPU backend | AMD Strix Halo or Strix Point, C++20, ROCm/HIP, hipBLAS, hipBLASLt, rocBLAS, hipCUB/rocPRIM, ICU, PNG and JPEG. |

Build, server, benchmarks, graphs and the default tests run without Python.
`libsynapse-core` is not currently linked. Detailed dependencies and build options are in the
[build guide](docs/guides/BUILD.md).

## Build

From a fresh checkout, with the dependencies above installed:

```sh
make strix-halo
```

The programs are in `build/strix-halo/`. Use `make strix-point` for Strix Point;
its programs are in `build/strix-point/`. The command fetches the pinned provider
source, builds the HIP backend and LIE, and reuses a verified provider on repeat
builds. It does not download model weights. See [build instructions](docs/guides/BUILD.md)
for dependencies, advanced options, the Gufo comparison control and CPU tests.

## Run

Download all four **UD-Q4_K_XL** GGUF shards from the
[pinned model revision](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL)
into one directory, then pass the first shard:

```sh
build/strix-halo/synapse-lie-server \
  --model /path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --model-id qwen3.8-flash-next \
  --host 127.0.0.1 --port 8000 --context 262144 --max-active 1
```

In another terminal:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"temperature":0}'
```

Use the [usage guide](docs/guides/USAGE.md) for streaming, Responses, Pi,
concurrency, RAM/SSD cache settings and troubleshooting.

Add [`--debug-timings`](docs/guides/USAGE.md#prefill-and-decode-rates) to print
readable prefill/decode speeds and weighted lifetime means on stdout. The
management API exposes those same shared-core measurements.
Use [`--debug-loops`](docs/guides/USAGE.md#token-loop-diagnostics) to show the
period and extent of exact token repetitions. Detection reports by default;
automatic cancellation requires explicit `--loop-detection stop`.

Use `--debug-pipeline` for prefill call sizes, cache work and waits, or
`--diagnostics` for API counters without additional stdout logging.

`--prefill-chunk N` selects up to 32,768 prompt tokens per call. Reserve a larger
`--prefill-capacity N` at startup to change the chunk live through the shared
engine or the [management endpoint](docs/guides/USAGE.md#context-and-concurrency).
Requests already admitted retain their chunk. The default remains 2,048 tokens;
larger reservations require more scratch. See the [qualification status](docs/BACKEND.md)
for tested configurations and remaining acceptance gates.

## Benchmarks

| Model | Platform | Results and graphs |
| --- | --- | --- |
| Qwen3.8 Flash Next, UD-Q4_K_XL | AMD Strix Halo (`gfx1151`) | [Complete tables and graphs](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/README.md). |
| Qwen3.8 Flash Next, UD-Q4_K_XL | AMD Strix Point (`gfx1150`) | [Complete tables, graphs and physical 1M](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md). |

The results page brings together context-depth, multi-user and full-prefill
measurements. Each section states what was measured and how it relates to
Gufo's protocol. Use the [benchmark guide](docs/guides/BENCHMARKS.md) to reproduce
workloads or generate graphs from existing results.
The native `http-curve` client reproduces Gufo's calibrated cached-conversation
curve through 128K; `http-multi` measures prepared concurrent sessions. Both
save complete request evidence and generate CSV, JSON, SVG and PNG in C.
See [commands and measurement scopes](docs/guides/BENCHMARKS.md).

## Documentation and support

[Documentation](docs/README.md) includes user guides, API/core references and the
development roadmap. Report problems or request features in
[GitHub issues](https://github.com/synapse-linux/synapse-lie/issues), including
the build, platform, model format and command used.

Maintained by [Synapse Linux](https://github.com/synapse-linux).
First-party code is [MIT licensed](LICENSE); bundled and linked components retain
[their own licenses and attribution](third_party/README.md).
