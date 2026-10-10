# CUDA physical-token benchmark client

The CUDA build now produces `synapse-lie-bench` from `tools/cuda-bench.c`.
It uses the [shared asynchronous generator](GENERATION.md), weight owner and
Qwen session. It accepts a regular file containing ASCII whitespace-separated
physical token IDs. It does not tokenize text, apply a chat template or call
HTTP. The existing AMD/Gufo build retains its existing CLI and report schema.

The current CUDA benchmark selects the patched MLX collective `MultiDecoder`
route by default. The eager-flow description below records the earlier client;
select it explicitly with `--gdn-flow eager` when reproducing that scope.
The actual five-slot C1 route now has one matched 8K/256 original/native
diagnostic: 692 raw State/logit/pending fields and 256 IDs are byte-exact.
The same engine binary also matches all 692 fields and 256 IDs at physical
64K/256. [64K receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-64k-r1.json).
The observer copies GPU values, so these timings are excluded from performance
comparisons. [Exact receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-r1.json).

This is an experimental AR driver. Synthetic C1/C2 GPU execution and native
CPU ownership/parser tests are qualified. The [first original-model AR smoke](benchmarks/2026-10-03/dgx-original-ar/verification.json)
passes with all 32 reference IDs. Original before/after runs now also complete
at 8K/128K, and an exploratory 8K TensorFold comparison agrees on raw IDs while
showing a performance gap; the 128K reference is thermally interrupted. See
[complete measurements](DGX-ATTENTION-TILES.md). Repeated matched performance
remains pending. MTP, vision and native GPU batching are not
enabled. Concurrent requests have independent streams/workspaces and share one
bounded I/O queue with a fixed read pool. `--io-workers 1..64` selects the
gather-worker limit (default16 for mapped RAM, native 64 for SSD); explicit SSD
16 selects the fallback profile. The CLI creates no inference thread. Pool
creation is included in setup time; worker stack bytes are reported and
accounted separately from queue heap.

`--gdn-flow original` now additionally selects model-wide
[PLE next-piece read-ahead](READ-AHEAD.md). The default eager flow retains
current-window reads. Original-flow planning reports future queue/worker,
stack, HOST buffer and queue bytes separately from direct `io_workers`.
With T PLE tables and W configured gather workers there are T single-worker
future queues, one shared pool for all SSD tables, and per-table pools for
mapped tables, plus the direct dispatcher. Pure SSD therefore admits at most
T+W+1 explicit I/O workers; mapped RAM admits T×(W+1)+1. `--io-workers` configures
W, while `io_workers`/`direct_io_workers` report the actual direct worker count.
`ple_gather_workers` reports unique gather workers actually started. Original per-file
row copying/partition, transfer placement and physical memory still require
algorithm alignment. The original also copies raw rows into pinned staging.
The model-wide PLE owner and
common completion wake are shared across sessions/resident trials, while
accepted KV/recurrent/history state remains fresh per trial. A `ple_read_ahead`
snapshot reports physical reads/reuse; consumed session bytes have a different
scope.24 focused HOST test executions and30 unchanged-original comparisons
qualify flow/lifetimes, with fake CUDA. A fresh actual-model GPU witness and
matched timing remain required for this new source.

`--warmups N --repetitions N` selects resident trials (total at most128).
Weights and the fixed I/O pool are loaded once. Every trial creates fresh
sessions, KV/recurrent/ngram state, flows and generators, then drains and closes
them before the next trial. The sampling seed resets; no prefix state is reused.
The default without either flag retains the single-run v1 contract.

The [attention memory-layout comparison](DGX-ATTENTION-LAYOUT.md) adds a fresh
8K whole-model before/after pair, exact output IDs, complete loading/prefill/
decode values and separate CUDA phase profiles. Its observed improvement is
modest; neither repeated performance nor a scheduler speedup is established.

## Build and invocation

Use the persistent `.158` source capsule and the normal own lease/preflight
runner, as recorded in [coordination](COORDINATION.md):

```sh
cmake --preset dgx-spark-cuda
cmake --build --preset dgx-spark-cuda --target synapse-lie-bench
build/dgx-spark-cuda/synapse-lie-bench --help
```

The original qualification preset compiles C17 with Debug settings. The separate
`dgx-spark-cuda-release` configure/build preset now builds the optimized client
with `-O3 -DNDEBUG`; tests retain `-UNDEBUG` so assertions and calls inside them
execute. Five focused Release CTests, synthetic client/generation GPU fixtures,
CUDA memcheck and the changed benchmark-owner ASan/UBSan fixture pass. The first
Release attempt exposed a fixture name-buffer warning, fixed and retained in
the [receipt](benchmarks/2026-10-03/dgx-release-reference/verification.json).
Numerical kernel flags are unchanged. An optimized build alone does not qualify
original-model quality or performance.

Planning reads only checkpoint metadata; it does not initialize CUDA or read
tensor payloads:

```sh
build/dgx-spark-cuda/synapse-lie-bench \
  --model /path/to/model --tokens prompt.tokens \
  --context 262144 --chunk 2048 --output-tokens 256 \
  --concurrency 1 --kv-bits 8 --plan-only --output plan.jsonl
```

Execution uses the same arguments without `--plan-only`, plus an explicit
`--memory-budget-mib`. The output file is created exclusively; an existing file
is never overwritten. `--output -` selects stdout. This command shape does not
authorize stopping the currently loaded reference service. The complete original
weights cannot coexist with that service on this host.

Defaults are context8192, chunk256, output32, concurrency1, int8 KV, seed1234,
temperature1, top-p0.95 and top-k20. Seed accepts the full uint64 range. Supported
limits are eight concurrent requests and 4096 output tokens. Context is bounded
by both 1048576 and the model's declared context; the original model currently
declares 262144. A 1M CLI integer limit is not a qualified 1M model extension.
All requests use the same copied physical input and sampling settings. EOS IDs
come from model configuration; `--ignore-eos` explicitly requests fixed-length
benchmark output. Greedy uses `--temperature 0`.

Intermediate prompt chunks update state without vocabulary projection/readback
by default. `--prefill-heads` retains a head on every chunk for a controlled
comparison. Final prompt and decode windows always produce logits. Run records
include `prefill_logits: "last"` or `"each"`; the reporter preserves it in
`runs.csv` and labels older records `unspecified`. Both policies now reserve
one vocabulary row and its head scratch per AR session: `--prefill-heads`
controls which chunks execute a head, not simultaneous output-row capacity. The
[state-only receipt](benchmarks/2026-10-03/dgx-prefill-state/verification.json)
qualifies both policies with identical synthetic C1/C2 output IDs; it establishes
no original-model speedup.

Input is bounded to 16 MiB and `context - output_limit` IDs. Empty input,
negative/out-of-vocabulary IDs, non-ASCII separators, overflow and excess tokens
fail before GPU work. There is no hidden padding or repeat-to-length behavior.

## Memory and lifecycle

The [bounded-logits qualification](benchmarks/2026-10-03/dgx-logits-memory/verification.json)
compares the same metadata inputs before/after selecting one vocabulary row for
AR. Both builds use temperature0 and int8 KV; no original weights are loaded.

| Physical prompt / capacity / chunk | Concurrency | Previous accounted bytes | Current accounted bytes | Saved bytes |
| --- | ---: | ---: | ---: | ---: |
| 34 / 512 / 34 | 1 | 79794587900 | 79778198780 | 16389120 |
| 131072 / 262144 / 2048 | 1 | 86956000472 | 85939378392 | 1016622080 |
| 131072 / 262144 / 2048 | 5 | 116712641976 | 111629531576 | 5083110400 |
| 258000 / 262144 / 2048 | 1 | 86956508184 | 85939886104 | 1016622080 |

Short output_limit is 32; the longer cases use eight. These matched allocation
plans have the exclusions below and establish neither runtime fit nor speedup.

Planning sums aligned resident weight groups, the maximum sequential loading
device requirement, peak raw/packed host staging, each session's device/pinned/
host storage, the shared I/O queue and requested worker stacks (512 KiB each),
flow storage, copied prompts and output
ID/timestamp buffers. An explicit 64 KiB per-request allowance covers controller
and client metadata in addition to the sampler. Loading staging and session
storage are conservatively counted together even though their peaks need not
coincide. Catalogue/index allocations, weight-owner metadata, other thread stacks, worker TLS/guard pages,
allocator, CUDA/OS overhead and filesystem page cache are outside this total.
It is neither process RSS nor a reservation or complete host memory-fit proof.

Before loading, execution rejects a plan above the declared budget and checks
current CUDA free memory. It then verifies normalization/PLE constants, loads
all text groups, constructs sessions and starts generation. PLE embedding tables
stay on disk and supply sparse rows through the shared queue. Their 32 GB disk
size is not resident weight storage or an SSD KV cache.

The creator polls generation dependencies and consumes copied token frames;
records are buffered in bounded arrays during generation and written afterward.
Signals and the timeout cancel requests and retire owned work. `--timeout`
applies separately to loading and generation; a blocking initialization upload
can only observe cancellation at the next group boundary. Cleanup has a separate
30-second observation limit. Failed retirement returns exit4 and retains borrowed
resources until process exit; it never closes their metadata prematurely.

## JSONL and timing meanings

The versioned schema is `synapse-lie.cuda-bench.v1`. Planning emits one `plan`
record. Execution adds exact `input` IDs, one `run`, one `request` per session
and a final `complete` record. Nonzero exits and incomplete files must not be
averaged as successful measurements. These records need the enclosing campaign's
checkpoint/source/build identity and telemetry for a reproducible comparison.
The shared report tool now consumes this CUDA schema separately from its
existing Gufo/core/state formats; their timing definitions are not combined.

Resident mode uses `synapse-lie.cuda-bench.v2`: `plan` declares `warmups`,
`repetitions` and `state_policy: "fresh-session-per-trial"`; one `input` and
`loaded` precede ordered `trial`, `run`, `request` records and `trial_complete`
for each trial. Trial IDs start at0, with an explicit boolean `warmup`. The final
`complete` declares the actual trial count, exit code and `campaign_ns`.
`loaded.load_ns` is the single weight load; `loaded.shared_setup_ns` covers the
one I/O pool creation. Each `run.setup_ns` covers fresh session construction,
`generation_ns` covers generation and `retirement_ns` covers draining/closing
that trial. There is no per-trial `load_ns`. Failure stops subsequent trials;
an incomplete or failed campaign is rejected as a whole by the reporter.
Campaign wall includes loading, all warmups/trials, cleanup and serialization;
it cannot be treated as decode time. Fresh allocations may reuse CUDA allocator
or filesystem cache; this is not a cold-start or SSD-bandwidth experiment.

| Field | Meaning |
| --- | --- |
| `load_ns` | Verification, weight packing and loading; filesystem cache state is uncontrolled. |
| `setup_ns` | I/O queue, output buffers, sessions and generators after weight loading. |
| `generation_ns` | Shared wall interval, excluding successful setup/retirement and JSON serialization. |
| `prefill_to_sample_ns` | Wall time until all prompt input is accepted, including completed logits, first sampling and scheduler contention. |
| `ttft_ns` | First token observed by this direct client; zero means no output. This is not HTTP TTFT. |
| `token_ns`, `last_output_ns` | Each token's observation offset and the last output offset. |
| `end_ns` | Request completion offset, including a non-emitting stop step. |
| `position`, `decode_windows` | Absorbed input and completed decode windows, distinct from published outputs. |

For at least two outputs, direct inter-output throughput is
`(outputs - 1) * 1e9 / (last_output_ns - ttft_ns)`. The first output belongs to
the prefill interval. Prefill-to-sample rate is
`prompt_tokens * 1e9 / prefill_to_sample_ns`, explicitly including the selected host/device sampling path
and scheduling; it is not isolated kernel throughput. In a concurrent run each
request's wall time includes competition. Keep all values and aggregation choices
explicit instead of labelling their sum a GPU batching speedup.

## Offline reports and figures

The report script is now copied into core-only/CUDA build directories as well
as protocol builds. Export complete tables without plotting dependencies:

```sh
python3 -B build/dgx-spark-cuda-release/synapse-lie-bench-report.py run.jsonl \
  --output reports/run --label 'LIE CUDA run' --no-plots
```

Resident summary JSON retains the shared physical input once.
Resident reports retain every trial/warmup in `runs.csv` and every peer in
`summary.csv`, with loading labelled `shared-campaign` instead of a zero-time
per-trial load. `campaign.csv` reports the one load and total wall;
`distributions.csv` reports median/min/max and all measured values per peer,
excluding only explicitly declared warmups. Peers are never pooled to inflate
sample count, and aggregate output/generation-wall rate remains separate from
decode. Automatic checkpoint/build performance ranking remains unavailable.

Omit `--no-plots` on a reporting client with Matplotlib already available to
also generate `benchmark.svg` and `benchmark.png`. This can happen offline
after collecting the GPU host's JSONL; no GPU, model or HTTP connection is
needed. The `.158` environment currently lacks Matplotlib, so native report
qualification covers tables and validation; the example figures were rendered
and inspected locally. No dependency was installed on the GPU host.

`summary.json` retains all input IDs, settings, plans, request outputs/timestamps
and the source file SHA-256. `summary.csv` has one row per request, including
prefill, TTFT, accepted input position, completion, exact output IDs, token times
and inter-token intervals. `runs.csv` has one row per execution with loading,
setup, generation wall time, memory plan, sampling settings and all-output rate.
Zero or one emitted token has no inter-output throughput; the CSV field stays
empty and the JSON value is null. EOS completion does not imply a full budget.

One file may contain up to 128 complete runs in sequence, bounded to 128 MiB.
All observations remain separate: the reader does not infer warmups, repeats,
medians or shared measurement conditions. Missing/reordered/duplicate records,
failed/incomplete runs, metadata-only plans, inconsistent counts/frontiers,
invalid settings/timestamps or budget violations refuse export. A preexisting
output directory is preserved and refused.

CUDA v1 does not record checkpoint/build identity or distinguish a synthetic
checkpoint from an original model. Every report therefore labels its input
unclassified, and `--compare` refuses automatic performance ranking. A caller's
label is presentation, not qualification. Source/model receipts remain necessary.
The [fixture example](benchmarks/2026-10-03/dgx-cuda-report/fixture-example/benchmark.png)
is explicitly synthetic, not a model speed result. The
[receipt](benchmarks/2026-10-03/dgx-cuda-report/verification.json) binds native
reader/CSV checks, CPU-stub ASan output and local figure rendering to their scopes.

## Original metadata plans and qualification

With original int8 KV, capacity262144 and max_rows2048, the metadata plans are:

| Physical prompt | Requests | Accounted bytes | Session device bytes per request |
| --- | ---: | ---: | ---: |
| 15, capacity512/chunk7 | 1 | 79765046020 | 247579948 |
| 131072 | 1 | 86956000952 | 7432645368 |
| 131072 | 5 | 116712644376 | 7432645368 |
| 258000 | 1 | 86956508664 | 7432645368 |

All use output_limit8. Aligned resident text weights are 78721167360 bytes and
peak host loading staging is 794624000 bytes. These four commands read metadata
only, with the reference service unchanged. They do not prove runtime fit,
original-model output quality, context coverage or speed.

The [receipt](benchmarks/2026-10-03/dgx-cuda-bench/verification.json) binds native
Debug/ASan parser/lifetime tests, synthetic C1/C2 GPU runs, memory checks and
these four plans to source and actual command exits. A separate original AR
reference now records 34 physical prompt IDs and 32 output IDs, greedy sampling,
MTP disabled and zero cached prefix tokens. The matching LIE plan at capacity512
accounts for 79794587900 bytes. These initial plans preceded the original LIE
executions documented above. The
reference output IDs are reconstructed from text and match its reported count
and 48-bit token fingerprint; this is not a full-logit oracle.

Next steps are original AR numerical/text qualification, repeated matched
workloads and campaign/model identities for qualified comparisons;
tokenizer/HTTP, MTP, vision, native batching and CUDA
RAM/optional SSD state remain engine integration work.

### I/O pool accounting

New CUDA v1 plans include `io_workers` and `io_worker_stack_bytes`; these fields
are also exported in `runs.csv`. Historical records remain readable with these
columns labelled `unspecified`, without guessing the old stack allocation.
`--io-workers 1` is the serial control; `16` and `64` distribute independent PLE
reads over a fixed pool, with one inference owner in every case. File identity,
byte order, session state and completion loans are unchanged. The pool is shared
core policy and can be reused by future clients. It is distinct from GPU batching
and from optional SSD KV-cache persistence.

The native benchmark defaults to [device sampling](CUDA-SAMPLING.md) for greedy
or effective top-k at most64; `--sampling host` is an explicit comparison
control. Every run records `sampling_backend`; other valid settings preserve
the full-vocabulary host rule. Resident reports refuse backend drift.
