<!-- SPDX-License-Identifier: MIT -->
# Running benchmarks


Latest Strix Halo measurements:
[original Qwen Q2 and Q4 in AR and MTP](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-11-29/README.md).
The release data cover every PP2048/TG128 C1 frontier through 256K and two
samples per C1/C2/C4/C6/C8 cohort at 8K. The CSVs retain the two measurement
contracts and the concurrent output-drift counts.

[Results and graphs by model/platform](../benchmarks/README.md) · [Build](BUILD.md)

`synapse-lie-bench` uses one primary measurement: an advancing raw-text corpus.
It reports prefill and decode at each exact physical context frontier. The model
runs directly in the C17 inference path; the benchmark does not make HTTP
requests. `--graphs` is an export option on the same run. The build and report
path require no Python. Commands below use `build/strix-halo/` from
`make strix-halo`; use `build/strix-point/` for that target.

## Corpus walk: prefill and decode through context

The repository includes the pinned public-domain
[`I promessi sposi`](../../data/bench/promessi_sposi.txt) text. Run a short
additive check first:

```sh
mkdir -p results
build/strix-halo/synapse-lie-bench \
  -m /path/to/first-model-shard.gguf \
  --prompt-file data/bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 8192 --step-incr 2048 \
  --gen-tokens 128 --concurrency 1 \
  --csv results/corpus-c1.csv --graphs results/corpus-c1
```

The default suite is `corpus-walk`: `--suite` is unnecessary. Defaults are
`--ctx-start 2048`, `--ctx-max 131072`, `--step-incr 2048`,
`--gen-tokens 128`, `--concurrency 1`, one measured repetition and no warmup.
`--step-mul F` uses multiplicative spacing instead of additive spacing: the
next frontier is `ceil(current × F)`, clamped to `ctx-max`. Every emitted
frontier is exact. The first point measures `ctx-start` new tokens; later points
measure only `current − previous` new tokens. A shortened final interval is
reported with its actual token count. The raw UTF-8 corpus is tokenized once,
without a chat template, and must cover the final frontier.

The public flags parallel [DS4's benchmark syntax](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md):
`-m`/`--model`, `--prompt-file`, `--ctx-start`, `--ctx-max`, `--step-incr`,
`--step-mul` and `--gen-tokens`. `--concurrency` is LIE's extension. The actual
sequence capacity defaults to `max(128, ctx-max + gen-tokens + 1)`; set `--ctx-alloc`
(`--context` alias) to keep a particular allocation fixed across comparisons.
`--prefill-chunk` selects the provider dispatch size; `--rope-scaling`
selects `native`, `yarn2` or `yarn4`. Use matching model, allocation, scaling,
chunk, physical IDs and decode policy before comparing rates.

`--csv FILE` writes a validated CSV table and, when `--output` is omitted,
preserves raw evidence as `FILE.jsonl`. `--output FILE` alone writes raw JSONL;
supplying both selects their exact paths. Neither overwrites an existing file.

Each repetition starts with independent empty sequences. At every frontier,
prefill runs serially for each user. The benchmark records one common prefill
interval and reports `(users × new tokens) / interval`; this is **aggregate
serial-prefill throughput**, not a claim that prefill runs in parallel. Before
decode it captures the pre-decode prefix where the bounded state API permits.
The same immutable snapshot can restore each independent sequence; otherwise
all prefixes are replayed. Capture and restore/replay are excluded from the
prefill and decode intervals and recorded separately. The restored prefix
logits are checked. The shared C17 reactive inference path dispatches the
ready decode rows together; `decode_batches` and `decode_batch_rows` witness
actual batch calls. Decode throughput is confirmed output from all users over
one common decode interval. All users receive the same corpus prefix for a
controlled C1/C2/C4 comparison; they still have independent states.

The new `corpus-walk-v2` probe is greedy and ignores EOS so that every user
emits the fixed `--gen-tokens` budget, matching DS4's non-EOS performance
probe. It records EOS as a token; it does not mask that token from sampling.
An early stop fails the benchmark itself and report validation. Model loading, corpus tokenization,
checkpoint and replay are outside PP/TG. These host timestamps measure
completed executor calls, not device kernel time. JSONL is written exclusively
and never overwrites earlier evidence. The optional graph export derives
`summary.csv`, `summary.json`, `benchmark.svg` and `benchmark.png` from the
validated JSONL after the run.

`--suite ds4-walk` remains a deprecated C1 alias for historical
`ds4-walk-v1` receipts. It retains its old `--corpus`, `--pp`, `--sizes`,
`--tg` and natural-EOS contract, so old and new rows are not silently combined.
`fresh`, `http-curve` and `http-multi` remain legacy diagnostics in the binary;
they are not the primary context benchmark. Other `core`, `state`, HTTP and
cache suites answer functional or serving questions and have separate help.
The direct upstream Gufo reference binary defaults to its supported C1,
natural-EOS `ds4-walk-v1` contract. Its help and build identity declare that
contract, and it refuses v2 before opening output or a model. It has not yet
adopted v2's ignore-EOS contract; v1 output is not a matched v2 comparison.

### Shared-core corpus walk

The [Strix Halo Antirez Q2/Q4 release run](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md)
records all 128 frontiers per model and mode through 256K.

`synapse-lie-bench --suite corpus-walk-core` runs an advancing physical-ID
corpus through the same C17 core used by the server and `--suite core`. It is
explicit because the default `corpus-walk-v2` remains the saved historical
performance reference. The core suite accepts C1, a JSON integer array with
`--tokens-file` and additive frontiers. Its default `core-corpus-walk-v2` uses
one repetition, no warmup, 128 greedy tokens ignoring EOS, and a temporary
core-owned checkpoint independent of serving RAM/SSD quotas. It follows the
[original DS4 checkpoint/replay cycle](../development/DS4-BENCH-CACHE-PARITY-2026-10-20.md).
`--mtp` selects the admitted predictor on the same route. For example:

```sh
synapse-lie-bench --suite corpus-walk-core --model MODEL.gguf \
  --tokens-file physical-ids.json --output results/core-corpus.jsonl \
  --ctx-start 2048 --ctx-max 8192 --step-incr 2048 \
  --ctx-alloc 133760 --prefill-chunk 2048 --gen-tokens 128 \
  --warmups 0 --repetitions 1
```

Each `walk_point` records the exact cached prefix, new physical tokens,
PP/TG duration and rate, `restore_method`, snapshot payload bytes and separate
capture, restore and replay durations. The temporary payload limit defaults to
1 GiB; unsupported or larger states replay outside PP/TG, without a manually
sized RAM cache. `--restore replay` forces this path. The final point captures
no new checkpoint. PP/TG use whole owner-phase elapsed time, including readiness
and orchestration; PP counts only new physical tokens. Per-call timers remain
separate in job records.

For a thermally paced diagnostic, set `LIE_BENCH_WALK_PAUSE_MS` to the
desired pause between completed frontiers, up to 300,000 milliseconds.
The core benchmark retains the checkpoint and records each actual wait
as a `walk_pause` event. PP/TG exclude the pause. The full invocation
includes it. Keep paced diagnostics distinct from continuous-run results.

`--restore cache` with positive `--kv-cache-ram-mb` retains the previous
`core-corpus-walk-v1` diagnostic. With row preparation, that route uses
`prepared_phase_elapsed`: it includes the asynchronous row preparation from
submission through the completed forward. Otherwise it uses
`completed_executor_calls`. Capture/restore and queue time are outside those
rates. Historical core v1 and direct `corpus-walk-v2` receipts retain their
recorded contracts; compare rates only with the stated timing scope.

CPU synthetic fixtures validate parsing, physical prefix hashes, restoration,
phase bounds and reactive batch dispatch. They are **not** model inference or
GPU performance evidence. An original-weight run requires the coordinated GPU
lease in [COORDINATION.md](../COORDINATION.md). The existing original Q2/UD-Q4
C1 walk receipts belong to v1 and remain unchanged.

## Reading prefill dispatch

Direct `corpus-walk`, `single`, `multi`, `fresh` and `ds4-walk` suites accept `--prefill-chunk N` (1–32,768;
default 2,048). `--suite core` also accepts `--prefill-capacity N` to reserve a
larger provider capacity than its selected chunk. `--chunk` remains a CLI alias.
JSONL identities and summaries report both values; comparative reports require
matching chunk and capacity. Historical reports without capacity use their
recorded chunk as the reservation. These are configuration controls, not
measurements or proof that a larger chunk improves PP. HTTP suites use the
server's [shared-engine configuration](USAGE.md#context-and-concurrency).

Core sample JSONL includes `prefill_attention_dispatch`: confirmed and
unconfirmed attention selections over the cohort, split by matrix/scalar and
dense/sparse paths. `mask_pitch_refusals` helps investigate the fallback at high
configured context. `attention_rows` sums layer rows; it is not prompt usage.
Progress snapshots report cumulative counts. Maximum rows/mask words remain
lifetime maxima. Availability is explicit: null totals mean unsupported or
non-exact observation, while supported fully cached samples can have zero new
calls. This field does not alter PP/TG timing or prove a reactive improvement.
[The contract](../reference/METRICS.md#prefill-attention-dispatch) specifies
cancellation, epoch and overflow semantics. The matching r70 HIP build is
qualified. The [sparse-attention component gate](../development/validation/attention-fixture-point-2026-10-07.json)
checks generated inputs through 1M; actual original-weight dispatch and matched
observer cost remain open.

## Shared-core literal prompt catalog and cache OFF

`--suite core --prompt-type KEY` selects a complete literal from
[`data/bench/prompts.yaml`](../../data/bench/prompts.yaml), imported from the
committed `feature/develop-features` catalog at `c3628496`. Its thirteen keys
include `mixed`, `repetitive`, code, proof, procedural, chat and prose requests.
`--prompt-catalog FILE` selects another bounded flat YAML mapping. Sources are
mutually exclusive. The bundled default is located beside the executable under
`bench-data/`, independent of the working directory. Exact catalog/text hashes,
byte counts and selected key are recorded. Preserve the per-entry licenses;
the complete catalog is not MIT-only.

```sh
build/strix-halo/synapse-lie-bench --suite core --model /path/to/model.gguf \
  --prompt-type repetitive --context 8192 --prefill-chunk 2048 --tg 128 \
  --kv-cache-ram-mb 0 --kv-live-session-cache off \
  --warmups 1 --repetitions 1 --mtp \
  --output results/repetitive-mtp.jsonl
```

For regular `--suite core` requests, `--kv-cache-ram-mb 0` disables retained host snapshots. The separate
`--kv-live-session-cache off` switch closes idle device sessions. With both
settings and no SSD tier, every request starts without reused KV.
Verify actual `cached_tokens`, `live_cached_tokens` and `ssd_cached_tokens` in
the saved jobs. Active attention KV remains necessary for generation.

For a throughput diagnostic with physical IDs, `--suite core --users N`
accepts `--report-output-drift` at C2–C8. It retains the first differing
position and both token streams in the existing `output_drift` events, then
records the timed cohort and all completed jobs. The default still rejects
a differing output witness. The diagnostic is limited to raw JSONL and is
unavailable in corpus walks and functional probes. Keep its output drift
counts alongside PP, TG and cohort-wall rates.

For **different physical prompts** in a single core cohort, supply
`--suite core --tokens-file tokens.json --users 8 --cohort-length 8192
--cohort-stride 8192`. Both cohort flags are required together. For C2–C8,
user `i` (zero based) consumes exactly `length` IDs starting at
`i * stride`. The last slice must fit the file. Each prompt plus its
output budget must fit one context. Without these flags the same prompt
is submitted to all users. Corpus walks and probes have separate protocols.

For a physical cohort, compare repetitions within each user. In both
reports `cohort_input_sha256` and `cohort_output_ids` preserve user order.
The single input digest and output stream describe user zero. Check all
rows when comparing runs, including the stride and output budget.

The physical-ID `corpus-walk-core` default uses a separate temporary checkpoint,
even with a zero serving RAM budget. To measure genuinely cold full prefixes,
select `--restore cold` with RAM and idle-live reuse disabled. That diagnostic
records `core-cold-corpus-walk-v1`: each point evaluates its entire physical prefix
from a fresh sequence. A cold8K point therefore prefills8K, not2048 new tokens.
Do not compare it as equivalent incremental PP2048 work. The literal catalog
also has no padding, Chat template or token-count calibration: its Gufo-derived
`mixed`/`repetitive` fixtures contain a2048-**word** budget. Recorded actual
prompt tokens govern rates. Use `--chat-file` to test the server parser/template
through the same core; use the HTTP conversation suite below for the complete
calibrated Gufo recipe. This branch adds catalog selection to `core` only;
it does not replace the physical-ID corpus-walk input contract.

## Legacy diagnostic: Gufo conversation curve

Use an already running, authorized HTTP server. For the README server example:

```sh
mkdir -p results
build/strix-halo/synapse-lie-bench --suite http-curve \
  --url http://127.0.0.1:8000/v1 --model qwen3.8-flash-next \
  --depths 0,4096,8192,12288,16384,32768,65536,131072 \
  --pp 2048 --tg 128 --context-capacity 262144 \
  --warmups 1 --repetitions 3 --server-label LIE \
  --output results/lie-curve.jsonl --graphs results/lie-curve
```

The suite follows official Gufo `f783fedb`: calibrate template overhead with
`Hi` and tokens per word with the seeded 3,000-word probe, warm up, then prepare
each depth with an **8-token output budget**. Its actual assistant reply enters
the next request. The measured turn adds about 2,048 new tokens and requests
128 output tokens. Cached depth and new prefill must each lie within
`max(32, floor(target × 0.005))` tokens; a miss recalibrates and retries, at most
four times. The corrected ratio carries forward to deeper points. Early EOS in
the measured turn fails the curve instead of shortening the output workload.
All probes, warmups, preparations, retries and measured requests remain in JSONL.

The default task is `prose`; `--task repetition|copy|story|thinking` selects the
other pinned recipes. Thinking changes template options for both prefix and
measured turns. Greedy sampling and neutral penalties are explicit. Use a
separately configured MTP server with `--mode mtp`; this client does not enable
MTP or load a predictor itself. `X-Client-ID: model-bench` is shared across the
sequential requests, so run one curve at a time against an otherwise idle server.
RAM prefix caching must retain the tested state; a miss is visible in actual
cached/new-token counts and cannot be presented as a successful depth sample.

For a Gufo control, use the same model alias, context, workload and budgets,
a separate output filename, and `--endpoint-profile gufo --server-label Gufo`.
That profile adds Gufo's neutral top-k/min-p/repetition controls. Compare native
curve files offline:

```sh
build/strix-halo/synapse-lie-bench --suite report results/lie-curve.jsonl \
  --compare results/gufo-curve.jsonl --output results/curve-comparison \
  --label LIE --reference-label Gufo
```

The report regenerates the complete expected request sequence from retained
replies and token counts before calculating statistics. `summary.csv` and JSON
include arithmetic mean, sample standard deviation, median and min/max. Four
separate graph panels show PP, TG, HTTP wall time and TTFT with their own scales.
The comparison exposes differences in request hashes, completions and physical
counts. Different calibrated histories across quantizations remain visible;
matching the recipe alone does not establish numerical parity.

Depths up to 1,048,576 can be declared when the remote server supports enough
capacity for **depth + new prefill + output**. This is a client protocol limit:
LIE now accepts explicit [YaRN context profiles](CONTEXT.md) through a total
capacity of 1,048,576. A depth of exactly 1,048,576 leaves no room for new prefill
or output and therefore cannot run at that capacity. Reserve those tokens when
choosing the largest depth. Selecting a larger client argument alone does not
change the server profile or establish GPU memory fit. Exact text/protocol equivalence has
CPU fixture coverage through 128K and a 1M client protocol boundary; new GPU
performance results require a separate coordinated run.

## Simplified executor depth and concurrent users

Use a GPU build and the first model shard. Pick unused output filenames; the
benchmark refuses to overwrite results. On the shared `.157` host, runs must
first follow the [coordination protocol](../COORDINATION.md).

```sh
LIE_BENCH=build/strix-halo/synapse-lie-bench
LIE_MODEL=/path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
mkdir -p results

"$LIE_BENCH" --model "$LIE_MODEL" --suite single \
  --depths 0,4096,8192,12288,16384,32768,65536,131072 \
  --pp 2048 --tg 128 --warmups 1 --repetitions 3 \
  --execution reactive --output results/single.jsonl

"$LIE_BENCH" --model "$LIE_MODEL" --suite multi \
  --users 1,2,4,6,8 --pp 2048 --tg 128 \
  --warmups 1 --repetitions 3 --execution reactive \
  --output results/multi.jsonl
```

`single` measures approximately 2,048 **new** tokens after the selected depth.
Inspect the recorded physical token counts, since tokenization can differ by
one token. `multi` uses 4,096 tokens of capacity per user. These are direct
executor measurements; the HTTP layer is not involved.

For a paired direct provider control, run the same suite and workload options
with `build/release/synapse-lie-bench-gufo-reference`, using a different output
file. This executable binds the Gufo API to the verified sampling-OFF provider
build. It shares the upstream numerical engine and applicable provider ports;
it compares call paths and batching, not independent numerical engines or an
independently served official Gufo server. Use the HTTP commands above for that
server comparison and retain each server's source/build identity.

For a LIE serial control, use `--execution serial`. Keep model files, hardware,
context, output budget and repetitions identical. The report checks physical
inputs, outputs and completion before presenting an eligible comparison.

## Full prompt prefill

```sh
"$LIE_BENCH" --model "$LIE_MODEL" --suite fresh \
  --sizes 1500,8000,8192,32768,131072,258794 \
  --tg 128 --warmups 0 --repetitions 3 \
  --output results/fresh.jsonl
```

This measures the full prompt, including the time needed to fill a new state.
It must not be compared directly with the suffix PP in `single` or a cached
conversation follow-up. This simplified suite uses the native profile through
262,144 tokens. Explicit extended profiles are available in the shared-core
suite below; their physical GPU and quality gates remain separate.

## Shared engine and cache

Prepare a UTF-8 text file and select enough context for its tokens plus output:

```sh
"$LIE_BENCH" --model "$LIE_MODEL" --suite core \
  --prompt-file prompt.txt --context 32768 --chunk 2048 \
  --users 1 --tg 128 --warmups 0 --repetitions 3 \
  --kv-cache-ram-mb 0 --output results/core-fresh.jsonl
```

Use `--kv-cache-ram-mb 4096 --warmups 1` with a separate output file to measure
repeated prompt reuse. The file is raw text, without a chat template. The core
exports executed prefill and cache counters so hits remain distinguishable from
recomputation. KV disk options match those in the [server guide](USAGE.md#kv-cache-in-ram-and-on-disk).

The core suite checks identical physical inputs and outputs across users and
repetitions. On a mismatch it writes `output_drift` with both output sequences,
the first differing index, reference/current user and repetition, and executed
batch counters, then exits with failure. A missing token is `null`. This is
a reproducibility check; task correctness requires a separate evaluator.

Regular core samples include `decode_service` when the shared executor
ledger covers every emitted token. Its denominator is the sum of completed
decode calls, with a concurrent batch counted once. The existing per-job
decode durations can overlap. `output_per_total_wall_tps` still uses the
entire cohort from admission through completion. Summary JSON and CSV
export the measured decode-service rate separately and leave it unavailable
for older receipts or paths without a complete synchronous ledger.

Add `--diagnostics` to this `core` suite for the same optional pipeline ledger
used by the server. Each sample records cumulative counters, including warmups,
with executor/cache time, owner work, decode gaps, output blocking and prefill
call-size buckets. Gaps and blocking overlap. The default is off; matched
reports reject comparisons that change this observation setting. This is a
diagnostic option for the shared core, separate from the primary corpus walk.

The `core` suite accepts the same [initial steering controls](USAGE.md#directional-steering)
as the server. JSONL records requested scales and actual READY bank hashes and
host/device vector bytes. Matched reports require the same bank identity and
scales; they refuse inconsistent admission or a different steering configuration.
Older records without steering metadata mean unsteered inference. Vector-data
metadata and host fixtures are separate from numerical GPU qualification.

For a fixed-token decode measurement, add `--ignore-eos` to this **core** command.
Official Gufo's pinned native TG method continues past EOS to its stated output
budget. This flag gives LIE the same completion policy: an EOS token is sampled
and counted normally, even if its text is empty, and decoding continues until
`--tg` tokens. It does not mask EOS or draw a replacement. Both AR and MTP use
the shared core policy; vision and reactive probes refuse this flag.

Without the flag, EOS ends generation normally. The server keeps that behavior.
Raw JSONL and the summary record `eos_policy: stop|ignore`; paired reports require
the same policy and interpret older records without it as `stop`. A fixed-budget
run with short output or a stop finish fails, even if its numerical calls return
success. The historical [physical 1M run](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md#physical-1m-context-and-fixed-generation)
completes 1,048,448 input tokens and all 128 output tokens with its frozen
runtime. It establishes that capacity/function result, not current-runtime
recall or matched performance. The previous EOS43 failure remains unchanged.

For a long regular core run, add `--progress-ms 1000` and redirect stderr to
`results/core-progress.jsonl`. The native client reports completed prefill tokens,
cache reuse, confirmed output and consumer-observed output for every job.
No Python or additional process is needed. Intervals range from 100 to 60,000 ms;
the default `0` keeps progress disabled. The final observation is retained on
success, failure or deadline; `final_snapshot:true` does not imply successful
inference or device retirement. Inspect the result file's terminal and job data.

Progress observations are separate from benchmark samples. The interval is
recorded in result identity and must match in a paired report, since logging
can affect client wall time. Older records without the field mean disabled.
The collected physical 1M run used its frozen r10 binary without this option.
Live counters apply to newly built clients; that result cannot be retrofitted.

The optional `.161` qualification supervisor accepts `progress_interval_ms`
for regular `modern-core` campaigns, including RAM/SSD variants. Missing or
zero means disabled. It verifies the declared interval against result identity,
requires live and final observations for each warmup/measured sample, and checks
every final job's retirement, consumed output, prefill/decode counters and times
against the completed benchmark record. Metadata alone cannot pass the run.
Malformed, oversized, synthetic or regressing observations refuse qualification.
Raw stderr is retained and hash-bound; partial/in-flight prefill observations
are reported separately. This optional private supervisor uses Python; the
benchmark and its progress output remain native C and need no supervisor.

To check credit handling directly in the core, prepare a JSON array of physical
token IDs and run the optional functional probe:

```sh
"$LIE_BENCH" --suite core --model "$LIE_MODEL" \
  --tokens-file tokens.json --context 4096 --chunk 2048 \
  --users 2 --tg 128 --warmups 0 --repetitions 1 \
  --kv-cache-ram-mb 0 --reactive-probe \
  --output results/core-reactive.jsonl
```

The probe holds a borrowed output block without returning its credits, requires
the peer to finish, then cancels the held job and checks loan stability and
retirement. It needs two users, at least 16 output tokens, one repetition, no
warmup, and cache and vision disabled. MTP may be enabled with its predictor.
This produces functional evidence about backpressure and cancellation; use the
regular suites above for throughput measurements. A synthetic build checks the
consumer contract; original-weight inference requires a qualified GPU build.

To qualify live prefill configuration, use `--prefill-probe live` with a physical
prompt longer than the initial chunk and a larger explicit reservation:

```sh
"$LIE_BENCH" --suite core --model "$LIE_MODEL" \
  --tokens-file tokens-8192.json --context 16384 \
  --prefill-chunk 2048 --prefill-capacity 8192 \
  --users 2 --tg 32 --warmups 0 --repetitions 1 \
  --temperature 0 --ignore-eos --kv-cache-ram-mb 0 \
  --prefill-probe live --output results/prefill-live.jsonl
```

This saves a complete greedy baseline, observes an actual in-flight prefill
call, changes the selection for a queued peer and restores the engine selection.
It verifies both jobs' immutable choices, peer output equality, borrowed-output
stability and peer progress under withheld credit. It also cancels during a
separate prefill call and checks a fresh complete output after retirement.
Failure to observe the same numerical call across the change fails the probe;
the client introduces no provider barrier or additional inference thread.

`--prefill-probe ram` instead uses `--users 1 --kv-cache-ram-mb 4096`.
`--prefill-probe ssd` uses `--users 1 --kv-cache-ram-mb 0` and an explicit new
`--kv-disk-dir`, quota and staging budget. Each cache mode runs five complete
outputs: initial cold/hot, changed cold/hot, then the initial chunk hot again.
Full-prefix reuse and identical output IDs are required, including actual SSD
reuse without RAM fallback. Choose cache policy and budgets that can retain the
whole physical prompt; the probe fails instead of accepting a partial hit.
For either cache probe, also set `--kv-cache-min-tokens 1`,
`--kv-cache-cold-max-tokens 0`, `--kv-cache-boundary-trim-tokens 0`,
`--kv-cache-boundary-align-tokens 0`, `--kv-cache-continued-interval-tokens 0`
and `--kv-cache-capture-finish off`. These existing controls isolate one full
prompt checkpoint: intermediate boundaries otherwise split a large selected
chunk, and final snapshots can evict the saved input. DS4 framing, compression
and retention utility remain enabled. Normal engine/server defaults are unchanged.
MTP can be selected with an explicit predictor and is qualified separately.

All three modes require greedy fixed output, at least 32 output tokens, one
repetition and no warmup, progress, graphs, vision or steering plan. They emit
`prefill_probe` identity and complete functional witnesses. Native reports and
the optional historical report reader refuse these files as performance input.
The optional Point supervisor uses profile `modern-core-prefill-probe` and a
separate manifest `prefill_probe: live|ram|ssd`. The supervisor forwards and
verifies the six controlled cache settings above. Local synthetic and mocked
receipts qualify client contracts only; original-weight gates remain open.

To measure the dense sampler on original weights, use a fixed seed and keep
sampling parameters identical in both builds:

```sh
"$LIE_BENCH" --model "$LIE_MODEL" --suite core \
  --prompt-file prompt.txt --context 32768 --chunk 2048 \
  --users 1 --tg 128 --warmups 1 --repetitions 3 \
  --temperature 0.8 --top-p 0.9 --top-k 0 --min-p 0.05 --seed 123 \
  --frequency-penalty 0.2 --presence-penalty 0.1 \
  --kv-cache-ram-mb 0 --output results/core-sampled.jsonl
```

The default remains greedy. Nonzero temperature requires `--seed`; each request
uses that seed independently, including warmups and concurrent users. The raw
identity and report record all seven controls, and a matched comparison refuses
different sampling settings. `--top-k` accepts 0..2147483647 and `--min-p` accepts
0..1; zero disables the corresponding filter. Missing top-k/min-p fields in
historical results mean zero; results without generation settings retain their
historical greedy defaults. These controls use the shared-core sampling API.
To request the DS4 server sampling profile explicitly, select
`--temperature 1 --top-p 1 --top-k 0 --min-p 0.05 --seed 123`.
Original-weight AR/exact-MTP qualification of the newly exposed filters is pending.

MTP is integrated in the shared-core suite. Put a separate compatible predictor
in the model profile as `mtp.path`, then enable it with `--mtp` (one cohort size
per invocation):

```sh
for LIE_USERS in 1 2 4 6 8; do
  "$LIE_BENCH" --config-dir . --profile separate-mtp --suite core --mtp \
    --prompt-file prompt.txt \
    --context 32768 --chunk 2048 --users "$LIE_USERS" \
    --tg 128 --warmups 1 --repetitions 3 --kv-cache-ram-mb 0 \
    --output "results/core-mtp-c$LIE_USERS.jsonl" || break
done
```

The core suite records cohort wall time, individual job timings and actual
proposed/accepted tokens. It does not use Gufo's all-prefilled HTTP decode barrier
or its sum of individual request rates. The direct `single`/`multi`/`fresh`
suites currently support AR only; using `core` does not complete those MTP
comparison workloads.

## Scheduled steering

Use `--suite core --dir-steering-plan FILE.json` to compare repeatable changes
during prompt processing or generation. The model must also have an admitted
`--dir-steering-file`. For a physical input file containing exactly 1,500 token
IDs, this plan changes scales before evaluation, at position 1,024 and at the
completed prompt boundary:

```sh
cat > results/steering-plan.json <<'JSON'
[
  {"position":0,"ffn":1,"attention":0},
  {"position":1024,"ffn":-1,"attention":0},
  {"position":1500,"ffn":0,"attention":0.25}
]
JSON
build/strix-halo/synapse-lie-bench --suite core \
  --model "$LIE_MODEL" --tokens-file prompt-1500.json \
  --context 4096 --tg 128 --ignore-eos --users 2 --repetitions 3 \
  --dir-steering-file /path/to/directions.f32 \
  --dir-steering-plan results/steering-plan.json \
  --output results/lie-steering.jsonl --graphs results/lie-steering
```

The JSON array contains 1–64 steps with strictly increasing integer `position`
and both finite scales in [-100,100]. Positions count retained physical prompt
and generated positions. The inference owner splits prefill and caps each row's
AR/MTP burst to reach those boundaries exactly. Past tensors, logits and sampled
corrections remain intact; scales affect future forward work. A step outside the
prepared prompt/output budget is refused. An unreached step on early EOS fails
the sample and retains its final status.

Identity records the complete canonical binary32 scale plan. Each job records
actual application positions, status and final history/scope. Reports reject
crossed/unapplied changes and require matching plans, bank identities, sampling
and the other existing comparison settings. Ordinary runs have an empty plan;
historical reports without a plan retain that meaning. Cache reuse is limited
to a compatible token prefix before the first unapplied step; mixed histories
cannot replace uniform ones. The fixed plan disallows additional live changes
and `--reactive-probe`. Host fixtures verify scheduling and accounting; numerical
GPU quality, continuation and cost still need their own qualification.

## HTTP workloads

Start the server first. This suite uses the native C HTTP client:

```sh
"$LIE_BENCH" --suite http \
  --url http://127.0.0.1:8000/v1 --model qwen3.8-flash-next \
  --preset prefill --sizes 1500,8000,32768,131072 \
  --tg 128 --warmups 0 --repetitions 3 --server-kv-cache off \
  --server-label lie --output results/http-prefill.jsonl \
  --export-requests results/http-requests.json
```

Here `--server-kv-cache off` **records the server's declared configuration**; it
does not change the server. Start the server with `--kv-cache-ram-mb 0` and
without SSD options for that measurement. Other presets are `decode`,
`conversation`, `long-context` and `long-context-recall`; use `--requests FILE` to replay a saved
corpus. The long-context generator can prepare larger inputs, but does not
extend the model's context limit. `--timeout` is the deadline in seconds for a
complete HTTP request, including response streaming; its maximum is 86,400
seconds (24 hours) in all three HTTP clients. The `http` suite defaults to 630
seconds, or 14,400 seconds (4 hours) for either long-context preset. The `http-curve`
and `http-multi` defaults remain 3,600 and 630 seconds respectively.
The frozen physical 1M run took 7,478.56 seconds, longer than the former
7,200-second client limit. Set the server's own `--request-timeout-ms` and the
campaign supervisor deadline to cover the work too; client options do not
reconfigure either deadline. See the [extended-context guide](CONTEXT.md).

For the [Point cold-context comparison](../benchmarks/2026-10-04/strix-point/http-depth/README.md),
run one target per **fresh** 262,144-context server and use
`--preset long-context --sizes TARGET --tg 128 --warmups 0 --repetitions 2
--context-capacity 262144 --rope-scaling native --corpus-seed 20261004
--server-kv-cache off --timeout 1800`. LIE needs `--kv-cache-ram-mb 0`
and no SSD options; official Gufo needs a JSON request-options file containing
`{"cache_prompt":false}`. The campaign runner pins the servers and model,
acquires the GPU lease and archives both original requests and results. The
offline verifier removes only that Gufo-specific cache-control field when
checking matched request bodies. Client declarations alone do not disable a
server cache or raise its context capacity.

## Long-context recall and continuation

Use a separately qualified server with the declared capacity and RoPE profile.
For a 1M-capacity server with RAM prefix caching disabled:

```sh
"$LIE_BENCH" --suite http \
  --url http://127.0.0.1:8000/v1 --model qwen3.8-flash-next \
  --preset long-context-recall --sizes 8192,131072,1048064 \
  --context-capacity 1048576 --rope-scaling yarn4 \
  --tg 128 --turns 2 --warmups 0 --repetitions 1 --corpus-seed 77 \
  --server-kv-cache off --server-label lie \
  --output results/recall.jsonl --export-requests results/recall-requests.jsonl
```

Three independently seeded bindings replace distractor rows at the beginning,
middle and end. Two-turn mode first asks for the middle binding, then asks for
the other two from the original ledger. Their answers are absent from the first
assistant reply. `--turns 1` asks for all three together. This measures synthetic
associative recall, not natural-language quality or a vendor's quality corpus.
Positions are recorded as row indices and UTF-8 byte offsets, not token offsets.

Three small 8/16/32-record requests calibrate physical input counts. They have
one-token output budgets and are not scored. Nonlinear calibration refuses the
run; use an explicitly prepared `--requests` corpus for that tokenizer.
Every first-turn sample must match its predicted physical input count. Targets
round down to complete records; actual usage is retained for every turn.
Two-turn admission reserves both output budgets and 256 tokens for continuation;
the example's largest target leaves 512 tokens within the declared 1M capacity.
The server's request deadline must cover the actual work.

Exported cases retain the exact request, positions, follow-up and one
`expected[]` oracle per turn. Replay the same file on another endpoint with
`--requests results/recall-requests.jsonl --timeout 14400`. The evaluator requires
exact string values in a flat JSON object; member order and JSON escapes may
differ. Missing, extra or duplicate keys, prose, tool calls and wrong values fail.
Oracles remain client metadata and are not sent as request fields.
For a prepared single-turn case, the metadata has this form:

```json
{"expected":[{"kind":"json-object-exact","value":{"requested-key":"known-value"}}]}
```

Each sample records `quality`; the final `quality_summary` separates measured
and warmup counts. A wrong answer preserves all remaining samples and ends with
`quality_failed`, exit 1. HTTP or workload failure ends with `failed`, exit 1.
Timing reports refuse failed quality runs. Source/client fixtures are separate
from the [original-weight recall results](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md#yarn4-short-recall-control-current-r70-runtime).
The current r70 YaRN4/seed77 ladder passes both cold turns through 786K;
near-1M, other seeds and remaining profiles are still open.

The [Strix Point recall protocol](../development/protocols/LONG-CONTEXT-RECALL-GPU-PROTOCOL.md)
defines the native/YaRN ladder through 1M, three corpus seeds, memory admission
and an optional one-case GPU coordinator. It preserves failed answers and
actual exits; it adds no Python dependency to this benchmark or its graphs.

## Legacy diagnostic: prepared HTTP multi-user cohorts

Use a running server with prefix caching enabled and at least eight active
slots. On LIE, select `--max-active 8` and a sufficient `--kv-cache-ram-mb`
budget when starting it; do not use RAM zero or eviction that prevents reuse.
Use the same model alias and physical weights for the LIE and Gufo servers.
The client does not start, reconfigure or restart either server.

The repository includes the pinned Gufo prompt data. `prose.jsonl` is the
mixed-text AR/MTP workload; `repetition.jsonl` is the predictable MTP workload.
Both target approximately 2,048 input tokens at depth zero. Their UTF-8 prompt
hashes match the published artifacts; actual new-run token counts must still
be verified. License, source pin and hashes are in the
[corpus provenance](../../config/bench/gufo-qwen38/PROVENANCE.json).

```sh
"$LIE_BENCH" --suite http-multi \
  --url http://127.0.0.1:8000/v1 --model qwen3.8-flash-next \
  --requests config/bench/gufo-qwen38/prose.jsonl \
  --users 1,2,4,6,8 --tg 128 --context-capacity 4096 \
  --warmups 1 --repetitions 3 --server-label LIE \
  --output results/http-multi-prose.jsonl

# After collecting the same workload from the authorized Gufo server:
"$LIE_BENCH" --suite report results/http-multi-prose.jsonl \
  --output results/http-multi-prose-charts --label LIE \
  --compare results/gufo-http-multi-prose.jsonl --reference-label Gufo
```

For the Gufo run, use the first command with its URL, `--server-label Gufo`
and a new output filename. For MTP, explicitly start a compatible MTP-enabled
server, then collect separate files with both supplied corpora. The client
keeps greedy sampling and thinking disabled; it does not enable MTP itself.
`--context-capacity` records the declared server setting and checks that the
observed prompt plus output fits it; it does not expand the provider ceiling.

Each participant has a distinct `X-Client-ID`, preserved across preparation
and measurement. Every preparation must finish one output token before any
measured request begins. The measured request must reuse the prompt, replay
at most four tail tokens and complete all 128 output tokens. One native C
event loop drives the cohort. Missing phase timings, early EOS, incomplete
streams, changed payloads or failed participants fail the run; partial JSONL
remains available and is excluded from reports.

`sum_request_decode_tps` is the sum of each participant's output divided by
its server decode time, matching Gufo's rate definition. It is distinct from
`aggregate_output_tps`, which divides all output by the common complete HTTP
interval and includes client/server overhead. Preparation wall time and the
mean executed per-request PP rate are recorded separately. A preparation
cohort made entirely of cache hits has no executed PP rate. Graphs put PP,
the two decode metrics and TTFT in four panels with separate scales.
Single-case graphs label concurrency as C1–C8. Multi-case graphs use the
one-based case index followed by concurrency; CSV/JSON retain the full case IDs.

The default has one excluded warmup cohort and three measured cohorts for
statistics. `--warmups 0 --repetitions 1` selects a single prepared cohort,
closer to Gufo's published point count. Preparation still occurs. The native
fixture tests qualify client behavior; paired original-weight GPU campaign
results for this new suite remain pending.

For KV disk restart checks, use `--suite http-kv-disk --help`. Run the `write`
phase, restart the server against the same KV directory, then run `read` with
`--reference` pointing to the write phase's `.summary.json`. This suite requires
RAM retention off and disk retention on; it never starts or restarts the server.
The old `http-ssd` suite name remains an alias. These checks concern KV state,
not model-weight storage.

## Generate graphs

Add `--graphs results/charts` to a run, or export afterwards without loading
the model:

```sh
"$LIE_BENCH" --suite report results/single.jsonl \
  --output results/single-charts --label 'LIE'

"$LIE_BENCH" --suite report results/multi.jsonl \
  --output results/multi-charts --label 'LIE reactive' \
  --compare results/gufo-multi.jsonl --reference-label 'Gufo local control'
```

Each export contains `benchmark.svg`, `benchmark.png`, `summary.csv` and
`summary.json`. Throughput axes start at zero; prefill and generation have
separate scales. Error bars show the observed minimum and maximum, with the
median as the plotted value for direct/core/ordinary HTTP and prepared cohorts.
Canonical `http-curve` plots arithmetic means, as Gufo does, and also exports
sample standard deviation. Preserve raw JSONL and the build/model identities.
Direct-suite CSV/JSON also include prefill/decode seconds with median, minimum
and maximum. These durations are summarized independently of throughput.
New raw direct samples carry monotonic phase bounds and a wall-clock sample
start for correlation with thermal/device telemetry. Prefix construction ends
before the prefill bound; frontier inspection and flow setup precede decode.
Elapsed time always uses the monotonic clock. The exporter rejects incomplete,
reversed or duration-inconsistent phase bounds and still reads older evidence
without those fields. Graphs alone do not supply clock/power telemetry.
A graph-export failure returns a nonzero exit code while retaining the measurement file.

KV disk reports instead plot nearest-rank p50/p95/p99 latency distributions.
Their CSV includes sample counts, executed prefill and generation rates. Missing
measurements are omitted and labeled when an entire plotted series is unavailable.

SVG and PNG are generated directly in C; Python and Matplotlib are not needed.
Use a new output directory for each report: existing artifacts are not replaced.

## Coverage of Gufo's published campaign

| Published workload | LIE coverage |
| --- | --- |
| AR single user at eight prefix depths. | Canonical `http-curve` is implemented and CPU-qualified; its new GPU campaign remains separate. Direct LIE/Gufo GPU comparisons and fresh, cache-disabled [served HTTP AR](../benchmarks/2026-10-04/strix-point/http-depth/README.md) reach near 256K on Strix Point with two measured repetitions per engine. Separate physical 1M PP/TG128 and current YaRN4/seed77 recall through near 1M are qualified in the [model/platform results](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md); other recall seeds/profiles and matched long-context performance remain open. |
| AR multiple users. | Native batching and the [served 4K HTTP campaign](../benchmarks/2026-10-04/strix-point/http-multi/README.md) both compare LIE and official Gufo through C8. The HTTP campaign includes fresh sessions=C and fixed eight-session capacity. Long-context multi-client HTTP is still open. |
| MTP single and multiple users. | Direct core and the [served 4K HTTP campaign](../benchmarks/2026-10-04/strix-point/http-multi/README.md) compare AR/MTP and LIE/Gufo through C8 on prose and repetition. The cold served [long-context campaign](../benchmarks/2026-10-04/strix-point/http-depth/README.md) matches MTP and AR through near 256K at C1, with prefill, draft acceptance, decode and wall time. Long-context multi-client HTTP is still open. |
| Cold-file loading to HTTP readiness. | Still missing; `loading` measures model construction with uncontrolled OS file-cache state. |
| Peak HIP memory. | Still missing; `memory` exports provider estimates, not allocation-exact peak usage. |

The reference is Gufo's [benchmark page](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/docs/models/qwen3.8-flash-next/BENCHMARKS.md)
and [measurement method](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/docs/models/qwen3.8-flash-next/QUALITY.md#benchmark-method).
Internal correctness tests and historical implementation checks are maintained
separately in the [development documentation](../development/README.md).
