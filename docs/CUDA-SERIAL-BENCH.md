<!-- SPDX-License-Identifier: MIT -->
# Original serial benchmark integration

The latest source adds `--kv-bits 4` through the actual session, dedicated
serial and collective resource options, with format-aware State sizing and
KV4 CUDA producers/consumers. Offline reports accept and retain `kv_bits=4`.
The existing default remains 8; CLI value 16 maps to core value 0/BF16
consistently. The integrated benchmark compiles and links on `.158`; KV4
execution and report fixtures remain deferred. The completed runs below use
int8 and do not qualify KV4.
[Implementation mapping](ALGORITHM-PARITY.md#four-bit-kv-source-conversion).

## Current integration and acceptance — 2026-10-08

The complete native AR engine and benchmark build and run the installed model
on `.158`. Shared C17 loading, State/KV ownership, prefill, sampling, lazy AR twin,
decode and reactive completion are integrated. The benchmark drives that shared
engine with prepared IDs; Python is not invoked for the native request.

Matched comparisons now use 8192 or 65536 physical input tokens and 2048 generated
tokens, C1, chunk 2048, int8 KV, fresh prefix and MTP depth 0. All 2048 output IDs
match the original. The HC down register-transport observation also matches
all 248320 BF16 logits at each of the first three 8k output positions; full
logits were not captured at 64k. This does not establish equality
for every context, configuration or optional branch.

Decode and 64k prefill performance, longer physical contexts, repeated measurements and broader
failure/optional-path coverage remain open. A logical `--context 262144` window
is not a physically occupied 256k prompt. The 1M CLI ceiling likewise does not
qualify model capacity, numerical behavior or performance at 1M.
[Current evidence and measurements](PROGRESS.md) and the
[current acceptance checklist](ALGORITHM-PARITY.md#current-acceptance-checklist)
supersede the build deferrals and source-stage remaining-work notes below.
MTP and vision integration remain separately owned work.

## Earlier implementation checkpoints

The SDK serial client source now selects native GPU cold loading and deferred
checked PLE mapping. Its C17 coordinator owns complete Reader/ReadAhead,
two-layer event policy, GPU calibration/preparation and shard/cache retirement.
The source has not been configured, compiled or tested; the owner postponed
those checks until remaining conversion is complete.
[Current loading contract](CUDA-NATIVE-WEIGHT-LOADING.md). Earlier qualification
descriptions below retain their recorded source scopes only.

Native SDK serial source selects the original capacity formulas and emits a
separate `capacity` receipt before loading. `accounted_bytes` has explicit
`original-model-capacity-estimate` scope there; conservative owner bounds remain
diagnostics. The observed receipt supplies engine table-lock budget/estimate.
Automatic GB10 idle workspace selection is now connected in shared source and
native resource/prefill wiring. Final installed-model acceptance remains.
[Capacity and field meanings](CUDA-CAPACITY.md).

Native loading now selects independent persistent GPU arrays, transfers raw
source cuts without an extra copy and shares one global RoPE through actual
serial/graph/collective consumers. The shared owner exposes concrete array
snapshots; source wiring is uncompiled/untested and adds no performance result.
[Array ownership and remaining gates](CUDA-RESIDENT-ARRAYS.md).

The serial client now selects shared complete-table cold loading: early notified
pipeline, page reads at the PLE weight-loading point, full retirement before
State and conditional locks in engine phase PAGES before graphs. The client
only drives shared lifecycle/wake APIs. Temporary cold reader memory/stacks are
included in admission and reported separately from sparse gather. Original
Current native weight-reader/GPU overlap qualification, capacity acceptance and full SDK/model/performance
acceptance remain. [Cold loading contract](CUDA-SERIAL-LOADING.md).

`synapse-lie-bench --gdn-flow serial` now selects the actual shared C17 serial
engine. Its thin client uses startup/warm, primary cached prefill, first output,
AR/MTP selection and the lazy independent no-draft twin. Controller, State,
cache, sampling, drafting and decode policy reside in the shared engine. HTTP
and future chat/eval clients can use the same public API. This opt-in path has
local HOST build and lifetime controls; whole-engine SDK/GPU numerical and
performance parity is still unproven.

The independently retained TensorFold source is
17c73e189f5e6a5304cda7ea37f086f9c49b4788, with recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. Vendor/numerical bodies and original
licenses are unchanged. The C17 client/controllers are MIT. No peer or sibling
project code/artifact is imported.

## Selection and inputs

The serial client requires C1, device sampling and final-only prefill heads.
`--mode mtp` selects the primary original path; `--mode ar` selects the lazy
full-State twin. Primary depth is reserved on both paths. `--graphs 0|1`
defaults to 1. `--prefix-cache fresh|reuse` defaults to fresh for comparable
prefill trials; the engine's normal four-prefix reuse stays available. Fresh
policy drops kept prefixes and does not disable attention KV State. SSD KV
storage remains a separate policy and is not selected by these flags.

For the selected `--mode ar` comparison, the original `draft=False` request
creates `Engine.twin()` with `graphs=None`; LIE's no-draft fallback likewise
creates a twin whose graph cache is absent. Both prefill and decode on that
twin run eagerly. The existing plan/run JSON `graphs` field records whether
the **primary** has startup/warm graphs enabled; it must not be read as AR
decode-graph use. [Pinned source dispatch receipt](benchmarks/2026-10-09/ar-twin-graph-source.json).

Native SDK serial `--chunk` fixes prefill rows explicitly. When omitted,
`TENSORFOLD_PREFILL_ROWS` supplies the original explicit 256..16384 override;
otherwise the shared original automatic plan starts at 2048 and can select 4096
for the eligible GB10 shape and spare budget. Its observed capacity receipt
reports the selected rows; metadata-only plans mark that choice pending. Actual
prompt/control/forecast envelopes are replanned before resource creation while
the admitted context/page choices stay fixed. This source is uncompiled/untested.

Physical prompt and marker files are bounded ASCII integer sequences. The
client does not invoke Python or a tokenizer during requests. The build-only
`tools/tensorfold-v061/build-original-serial-markers.py` uses the frozen original
TemplateTokens/ChatTemplate/message_markers and can emit exclusive
`--openers-output` and `--assistant-output` files for `--marker-openers` and
`--marker-assistant`. Its JSON records exact source/metadata/SDK identities and
ASCII artifact hashes. Empty original sequences produce no ASCII file; omit
the corresponding client option. This extractor has not yet been run against
the installed original SDK/model in the current campaign.

Grammar and raw probabilities are mutually exclusive, as in original world1.
Grammar uses the original TokenizerInfo artifact and installed XGrammar bridge,
shared compiler and a fresh grammar per reply. Raw probabilities require the
original generated LSE build bundle. Absent build backends/artifacts refuse
execution before the client starts GPU work. Sampled returned rows and physical
positions are preserved in the report. Successful HOST fixtures do not establish
these real numerical/SDK paths.

The CLI ceiling is 1M logical positions, subject to the selected model's actual
context and whole-family budgets. Native SDK serial `--context N` is the logical
prompt-plus-reply window; State capacity is `N+depth+1`, including depth0's one
extra slot. Original room requires `prompt_rows+output_limit<=N`. Earlier HOST
fixture clients retain their physical-context convention. Metadata planning includes complete
primary and optional twin State, four prefixes plus an in-flight snapshot,
cache/request/graph/fallback metadata and actual client output/probability
storage. QSA stride follows full State capacity. Opaque SDK/allocator storage
and transient warm/prefill reservations remain separately admitted at runtime.
The plan is not physical memory-fit evidence.

## Reactor and timing

One existing ordered compute queue and completion bridge are used. The client
parks on actual PLE dependency, an original stage polling deadline or pending
consumer completion. Speculative read-ahead alone does not park runnable
inference. Original global device synchronization boundaries remain blocking;
callbacks or extra threads do not establish a throughput improvement.

Reports retain original unrounded PP/TG seconds, rounded original stats,
cached/fresh rows, actual State position, returned/committed/internal token
counts, widths/keeps and drafted/accepted totals. MTP may commit an unreturned
suffix and emit several outputs at one callback timestamp. First-output returns
have no invented decode timer. Fully submitted unused final absorb remains
outside original TG timing; reply retirement has its own duration.

`tools/bench-report.py` validates those relationships before JSON/CSV export.
Original prefill rate is `(prompt_rows-cached_rows)/prefill_s_raw`; original
decode rate is `(returned_rows-1)/decode_s_raw`. Client TTFT and generation-wall
rate remain distinct. Serial plots use original raw windows and exclude reused
prefill rows from the fresh-prefill plot. Mixed legacy/serial CSV exports mark
unavailable fields explicitly. Plotting requires installed matplotlib;
automatic model/build performance ranking remains refused without qualified
comparison identity.

## Actual local evidence and remaining acceptance

Strict Clang C17 compilation covers all actual serial controller bodies and the
client. 18 focused CTests pass in the ordinary HOST build and ASan/UBSan build
with leak detection and halt-on-error unchanged. Actual owner controls exercise
six startup abort boundaries, independent primary/twin storage, creator-thread
ownership, request input copying/exclusivity, prefix clear refusal, 24 injected
constructor failures and checked
abort/close. Numerical DEVICE endpoints are inert or explicitly refusing;
no CPU neural forward, installed SDK or real model runs occur. Report controls
use clearly fabricated timing data. These scopes cannot qualify complete hot
decode/fault ordering or GPU performance.

Initial GCC indentation diagnostics, Clang fixture/link diagnostics, a failed
CTest and its UBSan null-view diagnosis are retained with actual command exit
codes under `evidence/serial-bench-integration-r1`. The fixture was corrected to
inspect owned State before compute-view borrowing. Current passing tests do
not erase those failures. Compiler substitution does not establish a GCC build.

The serial client now selects shared MTP loading without changing checkpoint
metadata and the original outer embedding/decoder-with-PLE/mixer/head/MTP order.
Seven affected HOST controls pass, also with ASan/UBSan. This does not select
the original weight-reader/GPU overlap or complete table startup.

Remaining work includes the exact original cold weight/table loading and
whole-table prefetch/pinning path, installed original tokenizer/LSE/XGrammar
artifacts, broader actual hot-controller fault/order/cancellation controls,
original-weight full State/logit/token/grammar/failure parity and matched repeated
original/native performance. Startup MTP presence, depth0 and dtype must follow
the original loaded model rather than infer success from config metadata. Fresh
global coordination and original host leases precede SDK/artifact/remote/GPU
activity. Terminal Bench remains last. No whole-engine parity, memory fit or new
PP/TG result is claimed by this checkpoint.

The following shared [table-page helper checkpoint](CUDA-SERIAL-LOADING.md)
compiles and passes four focused HOST and ASan/UBSan controls. It implements
original buffered spans and lock rollback independently of HTTP/model policy;
complete overlapping loader selection remains pending.
