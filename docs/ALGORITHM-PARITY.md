<!-- SPDX-License-Identifier: MIT -->
# Algorithm parity before performance comparison

## Active 1:1 conversion roadmap — 2026-10-10

**Source-conversion freeze:** the owner forbids all builds and tests until the
patched selected-path algorithmic import is complete. The ordered list below
is the single active roadmap; `SOURCE-CONVERSION-GATE.md` and the linked
ledgers are supporting source evidence, not additional roadmaps.
The 40/21 count below tracks mixed source/runtime acceptance, not import
completion or a percentage. No box is closed by the aborted 2026-10-10 build.
The final-projection **source caller** box is now checked in the separate
source-only checklist, with its [operation ledger](FINAL-PROJECTION-SOURCE.md).
The selected no-MTP HOST PLE prompt-failure **source substep** is also checked
in that checklist, with its [failure ledger](PROMPT-FAILURE-SOURCE-DELTA.md).
The prompt-preparation pinned-staging lifetime **source substep** is checked
with its [frontier ledger](STAGING-LIFETIME-SOURCE.md). The remaining
prompt-preparation mapping stays open.
The selected AR prompt-only, synthetic-warm and immutable-text mixed-round
read-ahead ordering **source substeps** are checked there. No runtime or
top-level 40/21 item is closed by this source change.
The selected segment/SSD PLE plane/ending-row **source substep** is recorded
in the [prompt staging ledger](PROMPT-STAGE-SOURCE.md). The selected no-draft
caller has no kept-point cut or snapshot; draft-specific snapshots remain in
the separate MTP worktree. No runtime or top-level 40/21 item closes.
The selected no-draft GDN source gate is now closed in the
[source-conversion checklist](SOURCE-CONVERSION-GATE.md): front/tree/back
precision and order, accepted-prefix K/V/G/beta replay, scratch parity versus
the selected recurrent-State bank, convolution acceptance and queued successor
publication map to the native owners. `_point/_cuts` and kept-point snapshots
are unreachable with drafting disabled. This does not close queued-GDN fault
qualification or any runtime item; the mixed 40/21 count is unchanged.
The selected text Attention/QSA source gate is now closed in that same
checklist: KV8 preparation, four-key QSA pooling/scoring, stable top-block
selection, sparse-tail handling, 512-key chunked online softmax and ordered
partial merge/H32 output map to the native CUDA path. This is source-operation
correspondence only; compiled layout, numerical/fault qualification and
performance remain open. The mixed 40/21 count is unchanged.
The selected text RoPE source gate is also closed there: absolute positions,
half-rotation partners, independent partner normalization, trig inputs and
BF16/KV8/QSA storage boundaries map to the native helper. Image rotary modes
are outside this baseline; CUDA trig lowering, FTZ and output values remain
deferred. The mixed 40/21 count is unchanged.
The selected HC prefill source gate is closed at dispatch and operation level:
the prompt write/norm and eligible tiled up/mix checks, released fallback,
group32 projection order and BF16/F32 boundaries match the pinned caller.
Generated arithmetic and current-build values remain deferred. The mixed
40/21 count is unchanged.
The selected HC decode source gate is now closed for algorithmic operations:
the D2560/S4/LOW320/SK32/GPI2 down/up order, normalized inputs, tiled group32
operands, affine FMAs, BF16 activation and stream mix map to the native path.
The source ledger keeps compiler-specific register payload and scheduled
prefetch correspondence as later acceptance. The mixed 40/21 count is
unchanged.
The selected `tensorfold/cuda/moe.py` source gate is now closed against the
native router, stable top-k, grouped expert and deferred HC writeback owners.
The existing QMM/expert source audit covers group32 packing, selected
decode/prefill arithmetic and ordered reduction/rounding boundaries. This is
source correspondence only; numerical and runtime acceptance remain deferred,
and the mixed 40/21 count is unchanged.
The selected world-one TensorFold sampling **source gate** is now closed in
the [conversion checklist](SOURCE-CONVERSION-GATE.md): candidate grouping,
pinned `top_k+8`, host selection order, and prompt/decode publication map to
the C callers. Grammar and raw logprob are LIE-only extensions and remain in
the separate failure/integration scope. No runtime or top-level 40/21 item
closes.
The selected source-conversion gate is now complete at 16/16, including the
failure-path source mapping. Current-source build, numerical and injected-fault
acceptance remain open. The older 40/21 mixed source/runtime count is retained
as historical ledger status and is not a conversion percentage.

The selected TensorFold constructor-startup source gate is now closed in the
[conversion checklist](SOURCE-CONVERSION-GATE.md). The five-stream SSD route
skips whole-table prefetch/locking and graph capture, then completes synthetic
warm and State retirement before request admission; the serial facade orders
page readiness, optional graph warm, synthetic warm/reset and request creation
before `READY`. This is source correspondence only: code remains unbuilt and
untested under the owner's freeze, and no mixed 40/21 acceptance item changes.
The selected multi-stream admission source gate is also closed there: C17
retains the patched output/slot/growth/prefix and memory-pressure decisions,
and the native caller now marks a memory-terminated `Stream` failed before
State reset. Other request and shared-GPU failure branches remain open.
The selected no-draft `state.py` lifecycle is now checked file by file:
construction, position, cache growth/shrink and reset match the C17 owners;
draft-only snapshots and prefix forks remain outside this worktree. The
selected text path in `forward.py` is also closed at the source level; C now
rejects partial prompt-chunk commits and shifts PLE history/tail by the
accepted prefix. The selected no-MTP/no-vision `multi.py` path now maps
admission, prompt scheduling/staging, prompt-only failure retirement, mixed
round ordering and decode acceptance to the C17 owners. The historical source-
file correspondence ledger reached **48/48** after its earlier 44/48
checkpoint. The later reviews of `kvcache.py`, `state.py`, `forward.py`,
`multi.py`, `kvquant.py`, `attention.py`, `attn_multi.py`, `gdn_multi.py`,
`decode.py`, `gdn_io.py`, `gdn.py` and `glue.py` rechecked already-mapped
selected paths; they are not a second conversion count. The selected KV8
`kvquant.py` path
closes at the source-operation level: H32, scale reduction/reciprocal,
midpoint-grid codes, FP16 scales and BF16 midpoint dequantization map to the
native CUDA owners. `attention.py` maps 512-key chunks, 64-key online-softmax
tiles, ordered merge/H32 output, QSA scoring and stable top-block selection.
`attn_multi.py` maps the six-per-stream/layer cache-pointer table, row-local
absolute positions and stream IDs, per-stream sparse selection threshold,
cohort chunk bound, and ordered row-local merge to the native C/CUDA path.
`gdn_multi.py` maps the two parity scratch banks, stream-local convolution
windows and State pointers, linear tree plan, pending accepted-row fold and
accepted-prefix packing to the native GDN cycle and table owners. Its
`keep` operation now has an explicit selected-path parity closure: Python's
first-`kept` row IDs, parity flip and next-round pending fold match the C
pending-row publication, convolution shift and alternating GDN cycle. Terminal
stream removal remains open in the broader State-reuse task.
`decode.py` maps serial prompt chunk planning/final-logit selection, one-row
decode positions and commit order, and synthetic warm length/kept point to the
serial C17 owners. Grammar, MTP and vision branches remain separately scoped.
`gdn_io.py` maps the front/back wrapper tensor roles to the original 128-thread
indexed-window kernels, including FP32 Q/K/G/beta, BF16 V/output and FP32
32-channel group sums.
`gdn.py` maps the serial chain's normalized Q/K/V/G/beta scratch, numerical
chain and front/back order to the native GDN owners; the accepted-prefix
convolution-window shift remains ordered by the caller's commit.
`glue.py` maps selected token embedding, HC writeback/norm/activation/mix,
MODE0/KV8 attention preparation/output gate and affine4 PLE embedding/gate/
convolution to their existing CUDA owners.
The selected `decode.py::round` acceptance subtask is now closed by source
comparison: first-child draft acceptance, EOS/room clipping, committed input
prefix, full executed-row accounting, accepted position frontier, grammar
advance, stop detection and output emission order match the C owners. This
does not close the broader KV/PLE State transaction or remaining failure and
end-to-end gates; no runtime qualification was run.
The selected LIE grammar error boundaries are now compared as well: pre-forward
window errors retire one Stream, mask errors abort the round before accepted
publication, and post-commit advance errors preserve the accepted prefix while
suppressing that Stream's output. Shared-GPU fault cleanup, cross-file
rollback/order and the KV/PLE State gate remain open.

The selected no-MTP/no-vision KV/PLE per-slot publication substep is now
source-mapped for prompt-only, decode-only and mixed rounds. Upstream
`MultiDecoder._absorb` commits each complete prompt piece through
`forward.commit`; `MultiDecoder.round` keeps the accepted GDN rows, then commits
only `tokens[:len(path)]`. Native `lie_qcol_commit_prompt` and
`lie_qcol_accept_prefix` queue the corresponding full-prompt or accepted-decode
PLE-tail shift and device position write. `publish_role` advances the matching
host position and derives the last `history_rows` IDs from that same prefix;
prompt IDs come from the staged host batch (or the separate absorb token copy
when that excluded MTP path is selected). In mixed rounds, both implementations
commit prompt state before the decode sample/acceptance commit. C publishes
host metadata at enqueue, as upstream `State.set_pos` does, while the reactive
owner retains the queued GDN ticket until its completion boundary. No source
mismatch was found and no code change or runtime claim is made. Terminal State
reuse is now source-mapped. Together these mappings close the selected KV/PLE
State transaction and failure-path source gates; the end-to-end source gate
remains open.

The selected no-MTP/no-vision terminal State-reuse substep is source-mapped.
Upstream `Stream.take` marks the final output, `MultiDecoder.round` removes its
held GDN rows, and `MultiDecoder.finish` removes the Stream then calls
`_shrink`/`State.reset` before returning an unkept State to `free`;
`decode.prefill_begin` resets it again before a new prompt. The native request
controller reports completion only after output emission, and the selected
clients then call `lie_cuda_qwen_collective_reset`. Its cache-policy finish
resets the recurrent, convolution, PLE and positional State before shrinking
and freeing the slot; admission resets again before marking it FILLING. KV
allocations remain resident in both implementations, while position zero keeps
old rows outside the readable prefix until overwritten. For queued GDN
acceptance, `lie_qcol_owner` retains the cycle ticket and table loans until
`accept_poll`; the queued acceptance generation is separately tracked, and
reset/new work follows the accepted commit on the same stream. No selected
unkept State can be reused with stale KV, GDN or PLE state. Draft-specific
kept-prefix restore is outside this baseline. This is source correspondence;
no build or test was run.

The shared CUDA/device-failure source substep is now mapped. Collective input,
capacity and staging-readiness validation precede mutation; ordinary refusal
leaves the selected cohort unsubmitted. Once GDN tables or device work are
partly submitted, the C owner retains its loans and becomes fatal on enqueue,
completion-observation or acceptance-commit failure. The pinned prompt-only
`_pass` catches its whole selected pass, while `MultiDecoder.round` catches
request-local prompt preparation and grammar-window/advance errors but lets
shared forward, sampling and device failures escape at round scope. C preserves
the recoverable HOST prompt and grammar boundaries already mapped above; it
poisons the shared owner when queued device State can no longer be rolled back.
Close drains the owned stream and retires or retains the associated tickets and
loans before release. This closes failure classification only; cancellation
and partial-work close ordering are mapped in the following source substep. No
runtime claim is made.

Cancellation and partial-work close are C17 lifecycle additions around the
selected inference path. `prompt_cancel_step` cancels an outstanding PLE loan,
waits for its result before release, then drains prior pinned-to-device copies
before exposing failed prompt slots. Collective close first drains its owned
CUDA stream and queued GDN acceptance, then releases PLE loans, retires
completion tickets, aborts/closes sampling and grammar-mask owners, and only
then releases slots and shared pins. Grammar-mask and sampler aborts synchronize
their own queues and retire tickets; a not-yet-ready PLE loan or failed drain
returns with the owner intact for retry. Active pending-row cycles are aborted
or discarded only after the queue drain. No foreign stream or external I/O
owner is closed. The cancellation/close source substep is complete; it adds no
TensorFold numerical operation and has no upstream cancellation equivalent.

The prompt-only end-to-end flow is now recorded for the selected no-MTP,
no-vision path. `MultiDecoder._fill/_pass` selects pieces, runs `_read_ahead`,
stages rows, calls `compute`, copies ending logits, then `_absorb` commits each
full prompt piece before `_joined` samples the first token. Native prompt
selection/forecast maps to `lie_cuda_qwen_collective_prompt_read_ahead` and
`begin_prefetched`; `stage` consumes the PLE loan, copies host planes/IDs to the
DEVICE role and signals the staging event. The `IO`/`RUNNABLE` steps embed,
execute layers, run final projection and `commit_prompt`; `publish_role` advances
host State at enqueue, then the completion event gates sampling. The request
controller selects the exact ending-logit row, samples at prompt length, and
emits the first token through `lie_stream_take`. Per-operation BF16/F32 and
rounding boundaries are the existing HC, Attention/RoPE, QMM and
[final-projection](FINAL-PROJECTION-SOURCE.md) mappings; no additional
conversion boundary appeared. Reactive waits split PLE and DEVICE readiness
without reordering data dependencies. This closes prompt-only flow source
mapping, not runtime qualification.

The decode-only end-to-end flow is now mapped for the same no-MTP/no-vision
baseline. `MultiDecoder.round` selects the live cohort, prepares each grammar
window before staging, builds one current-token row per stream, constructs
`gdn_multi.Tables` and `attn_multi.Step`, runs `compute`, applies grammar masks,
samples at `st.pos + 1`, accepts the EOS/output-room-limited path, keeps its
GDN rows, commits only the accepted input prefix, advances grammar, then calls
`Stream.take` with newly accepted output tokens. Native decode selection and
grammar preparation feed `begin`/`stage`; the same collective layer/final-head
path runs before sampling. `verify_sampled` applies the same parent/path, EOS
and remaining-output rules; `accept_prefix` queues recurrent/convolution,
accepted PLE-tail and position commits, after which the request controller
commits/counts inputs, advances grammar and emits. The no-MTP window has one
input row, so its accepted prefix is one row. Existing GDN, Attention/QSA,
HC/MoE, QMM, RoPE and sampling ledgers define intermediate precision and
rounding points. Reactive completion preserves the source dependency order;
there is no CPU model forward. This closes source mapping only.

The mixed end-to-end flow is now source-mapped. Upstream `MultiDecoder.round`
stages decode IDs first, then reads ahead and stages selected prompt pieces;
`compute_mixed` builds shared layer inputs after both roles are ready.
`_absorb` commits full prompt pieces before grammar masking and decode
sampling; the decode accepted-prefix GDN keep/commit follows sampling, and
`_joined` samples ending prompts afterward. Native `begin` first stages decode,
then starts mixed prompt read-ahead, waits for prompt HOST-buffer reuse, copies
prompt IDs, gathers PLE and stages its DEVICE planes. `lie_qcol_tables` and the
shared layer path begin only when both staging events are ready. Native prompt
commit/history/position publication is queued before decode sampling; sampled
decode acceptance commits afterward, then the prompt join sampler runs. The
reactive waits preserve these source dependencies and final-projection and
precision boundaries already recorded in the component ledgers. This closes
mixed flow source mapping only.

Current checklist: **40 checked, 21 open**. Two checks expose previously
committed benchmark-client control-flow fixes (`4e886be9`, `f686b78e`);
the decode/timing/prompt-join, final-row, sampler, HC prompt-dispatch, router/MoE and text
attention-preparation checks below are source reviews. The attention
chunk/merge check uses an earlier direct original/native CUDA operator
comparison as well as source correspondence; it does not qualify the full
model's mixed-request KV transitions.
These do not change whole-engine parity acceptance.

Latest checkbox change: **C1 / all live grammar windows fail**, checked in
`f8a138e1` after the shared-core change in `3d3b071a`. The pinned
`MultiDecoder.round` and the original-request client now return before prompt
selection at that boundary. **No top-level box closed:** C1 multi-request
admission, State transitions and original-weight evidence remain open. The
next checkbox is reported here and in the owner update in the same work turn
that it is checked; source audits without a completed criterion change no
count.

Last **top-level** checkbox update: **2026-10-10, `f9dbaa9b`** — C1 decode
publication, timing update and prompt join source order. The top-level count is
a count of scoped items, not a claim that the engine is 40/61 algorithmically
complete. The HC and C1 substeps below have their own checkboxes and do not
alter that count. The rejected HC packed-FMA trial `556172f0` checked nothing.
Latest HC decode substep updates: `150429bf`, `1d0e058c` and `5ee169a8`. Pinned
Python/Triton selected **different original
cubins for rows 1 and 5**. The previously retained NX37 cubin was the wrong
`M` specialization for those direct launches and produced intermittent zero
partials. With the two actual pinned Python-selected cubins, the native tiled
HC-down N=320/no-inject path matches every NORMED BF16 and F32 partial bit in
three synthetic arms at both row counts, with three stable original repeats
per arm. The pinned row-specific up/mix cubins also match every MIXED BF16
and group-sum F32 bit for synthetic rows 1 and 5, with three stable repeats.
The injected N=324 HC-down path also matches all NORMED BF16 and F32 partial
bits in the same six synthetic arms and stable repeats. The top-level 40/21
count is unchanged because model intermediates, other shapes, generated
payload and performance remain open.
[Down receipt](../benchmarks/2026-10-10/hc-direct-down-exact.json),
[up/mix receipt](../benchmarks/2026-10-10/hc-direct-upmix-exact.json),
[inject receipt](../benchmarks/2026-10-10/hc-direct-inject-exact.json).

Current substeps of the two active open items (these do **not** add to the
40 checked top-level items):

| Parent | Substep | State | Next acceptance action |
| --- | --- | --- | --- |
| 3 — C1 prompt scheduling | Shared C17 `_fill` continuation decision | [x] | `95d10b48`: seven pinned Python boundaries match; both clients use the shared decision. |
| 3 — C1 prompt scheduling | Pass length, stable order, 16-ending cap and selected-piece forecast on multiple synthetic requests | [x] | `56904418`, `305bdfa1`, `95d10b48`: 16 cases match unchanged pinned Python bodies; normal and ASan/UBSan focused CTests pass. |
| 3 — C1 prompt scheduling | All live grammar windows fail before a mixed prompt pass | [x] | `3d3b071a`, `f8a138e1`: [source receipt](../benchmarks/2026-10-10/c1-grammar-empty-source.json); shared C17 policy returns to admission/`_make_room` without selecting a pass, matching pinned `MultiDecoder.round`. Runtime mixed-request evidence remains open. |
| 3 — C1 prompt scheduling | Admission and State decisions under competing original-weight requests | [ ] | Compare actual admission, pass choices, position/cache transitions and retirement. |
| 8 — HC decode | Shared B publication/`ldmatrix` and coordinate mapping | [x] | Source and static checks complete; keep selected path. |
| 8 — HC decode | Exact N=320 original/native test specialization | [x] | Cubin/PTX constants and selected native dispatch aligned. |
| 8 — HC decode | All N=320/no-inject synthetic F32 partials at rows 1 and 5 | [x] | `150429bf`: six arms and three original repeats per arm match bit for bit. |
| 8 — HC decode | N=10240/K=320 synthetic up/mix outputs at rows 1 and 5 | [x] | `1d0e058c`: MIXED BF16 and group sums F32 match bit for bit. |
| 8 — HC decode | N=324/with-inject synthetic F32 partials at rows 1 and 5 | [x] | `5ee169a8`: six arms and three original repeats per arm match bit for bit. |
| 8 — HC decode | Model State/logits, other row counts and generated payload | [ ] | Compare matched intermediate values and generated path at remaining shapes. |

The detailed checked/open criteria are in the active checklist below. This
compact view names every open item so the remaining work is visible without
searching the historical record:

| # | Open item | Evidence needed to close it |
| --- | --- | --- |
| 1 | Installed affine4 weights | Compare packed bytes and parameter offsets with pinned cold load. |
| 2 | Cold load and read-ahead | Source mapping is closed; confirm installed HC bytes and peak memory in later acceptance. |
| 3 | C1 prompt scheduling | Compare admission, fill, pass/order/end cap and forecast with multiple requests. |
| 4 | Queued GDN failure | Qualify dependent successor, cancel, checked close and resource retirement. |
| 5 | GDN prompt cuts | Compare interior cuts, snapshots, banks and convolution windows on GPU. |
| 6 | GDN wait/rejoin | Compare replay, kept rows, prefix acceptance and retirement in mixed rounds. |
| 7 | HC prefill | Verify generated arithmetic and values for ordinary, fused and tiled rows. |
| 8 | HC decode | Match generated shared/register payload and selected specialization. |
| 9 | QMM | Verify group sums, slice reductions and projection values on more inputs. |
| 10 | QSA | Verify generated reductions, selected blocks and sparse values at high context. |
| 11 | KV cache | Compare position/commit transitions in mixed and long-context runs. |
| 12 | SSD PLE reads | Qualify overlap, short reads, cancellation and pinned-buffer lifetime. |
| 13 | PLE rollback | Compare tail/history, kept-point reuse and asynchronous mixed-stream ownership. |
| 14 | Final projection | Compare mixer/head boundaries and greedy/stochastic outcomes beyond C1. |
| 15 | Grammar/logprobs | Verify masked IDs, accepted probabilities, emission and failure retirement. |
| 16 | GPU memory pressure | Qualify waiting/resume, newest-request error and complete retirement. |
| 17 | Prefix reuse | Compare restored State/cache/logits/IDs and failed fork/copy cleanup. |
| 18 | Additional inputs | Compare intermediate State/logits/IDs on prepared and concurrent mixed inputs. |
| 19 | Near 256K | Compare intermediate State/logits/IDs near 262144 tokens. |
| 20 | GPU faults | Qualify numerical faults, cancellation and lease/resource retirement. |
| 21 | Repeated performance | Compare storage-matched prefill/decode through 256K after correctness gates. |

The next source-first work is the cold-load and multi-request C1 admission/State
review, followed by HC decode generated-path matching. GPU fault, value and
performance gates remain separate. Whenever a box below is checked, update
this compact view, count, commit reference and `docs/PROGRESS.md` in the same
commit, then report the change to the owner.

The two C1 benchmark clients and the pinned Python-engine wrapper now accept
`--stagger-after-first-output`: only the first request is initially available
to admission, and requests 2..N enter after its first emitted token. Before
that boundary, the unarrived requests are excluded from `_fill`'s
foreground-wait test. The native plan JSON and Python trial record the arrival
schedule. This makes a later mixed
decode/prefill comparison possible; **no C1 checkbox or 40/21 count changes**
until original-weight State/cache/pass decisions have been compared.

The current selected inference source now builds as native CUDA
`synapse-lie-bench` on `.158` at SM 12.1 after the serial field fixes in
`2698a2dd`. The supervised incremental build exited 0, and five focused HOST
ownership/request CTests pass in ordinary and ASan/UBSan builds. This checks
build coherence and the changed lifetime boundaries only; it does not test
original-weight arithmetic, GPU faults, HTTP parser/metrics or performance.
[Build/control receipt](../benchmarks/2026-10-10/mlx-selected-current-build.json).
One bounded current-build 8K/256 C1 collective run then exited 0 and matched
all 256 physical IDs against the pinned-original 8K output prefix. It does not
close an additional box: State/logits, mixed requests, long context, faults and
repeated performance remain open.
[Raw-output comparison receipt](../benchmarks/2026-10-10/mlx-selected-8k256-smoke.json).

The queued GDN fault/cancel **source-ownership review** is checked after
`bfc4c540`, `6385f13f` and `621288b6`. A failed prior result poisons the
collective, a settled GDN cycle cannot be aborted again if only its completion
bridge remains, and checked close makes the handle terminal before draining.
The separate GPU fault and cancellation qualification remains `[ ]`; this
source review does not prove runtime behavior or performance. The next
source-conversion items that can advance before the deferred build/GPU tests
are the cold-load order, C1 multi-request prompt decisions and HC decode
specialization. The remaining
open items also include installed-byte, numerical, lifecycle, 256K and
performance acceptance. Do not count a partial fix as a completed item.

The selected HC decode B operand now follows the pinned shared-memory
publication and `ldmatrix.x4` path at source level instead of feeding B
registers directly. The updated symbolic coordinate verifier covers all
selected B values. A new SM121 build exits 0 and static disassembly contains
the added B matrix loads; a single original-weight C1 8K/256 run retains all
256 reference IDs. The HC decode checkbox stays open for dynamic register
values, intermediate State/logits, other shapes and matched performance; no
completion count is added by this partial source correction.
[Source/build/smoke receipt](../benchmarks/2026-10-10/hc-bshared-source-smoke.json).

The comparison client's mixed C1 round now reads and publishes completed
decode samples, calls the prompt timing update, then joins and publishes
finished prompt samples. Terminal decode slots retire after that join so the
sampler can still read the round. This matches the pinned `MultiDecoder.round`
control order at source level; the focused C17 client-object compile and two
HOST sampler/client tests pass in ordinary and ASan/UBSan builds. The fixture
now accepts the core's queued-acceptance `IDLE` phase and reads decode samples
before prompt join. Mixed-request execution and timing parity are still open.
[Source-order receipt](../benchmarks/2026-10-10/c1-sample-timing-source.json).

The previous queued-successor update (`95592392`): the collective publishes its
accepted round after the ordered GDN commit/event is queued, retains that
cycle's ticket, table loans and fault result, and permits the next cohort to
use the other cycle on the same CUDA stream. GDN acceptance and the new
numerical round have separate completion bridges, with one aggregate `epoll`
FD. Only one prior acceptance may remain unsettled. This is unbuilt source
control flow; current-build values, fault qualification and any speedup remain
open. The preceding ownership steps (`98597923`, `993bde5a`, `bb902005`)
provided the two records, selected routing and wake owners.
The preceding queued-acceptance change (`d96f15aa`) publishes replay metadata
before its earlier GPU result is settled.
This status counts verified checklist items, not a percentage of whole-engine
algorithmic parity.

Recent checkbox changes (newest first; all source-level, with the stated
runtime qualifications still open):

| Commit | Checked item | Remaining gate |
| --- | --- | --- |
| `f9dbaa9b` | C1 decode publication, timing update and prompt join order in the comparison client | Multi-request GPU witness, matched scheduling choices and timing |
| `2698a2dd` | Native selected CUDA benchmark build and focused HOST CTest/ASan/UBSan | Original-weight values, GPU faults, HTTP protocol and matched performance |
| Source review after `621288b6` | Interior kept-point snapshot, prefix fork/copy and MTP resume source order | Current-build successful reuse, mixed resume, cancellation and numerical values |
| `621288b6` | Source ownership for old GDN failure, dependent successor, cancel and retryable checked close | Current-build GPU fault injection, loan/FD retirement and numerical outcomes |
| `95592392` | Queue a successor using the other GDN cycle while one old acceptance remains unsettled | Current-build fault/cancellation, values and timing |
| `95592392` | Keep old acceptance and new numerical completions independent behind one reactive FD | Current-build wake/fault lifecycle and measured benefit |
| `98597923` | Reserve independent GDN successor-cycle controls and resource ceilings | Select it in the collective; independent FD/completion, fault handling and current-build values |
| `d96f15aa` | Publish queued GDN replay prefix/parity while retaining one checked GPU result | Independent successor cycle/FD ownership, fault propagation and current-build values |
| `c15ebf05` | Publish decode HOST State at accepted commit enqueue, once per round | Current-build values/faults; per-round GDN ownership to overlap the next round |
| `f0f5b91d` | Publish checked prompt HOST State before first-token sampling, once per piece | Current-build State/first-token values and cancellation behavior |
| `f6f2aa37` | Queue prompt State commit before sampling; retire checked prompt-only round without a second event | Current-build State/first-token values and latency |
| `6204e1a1` | Direct guarded single-State GDN/PLE window shift | Current-build cut/resume values and measured launches/latency |
| `6d09ea88` | Collective State/KV commit order | Mixed-request and long-context values |
| `727c5518` | Capacity receipt and idle prompt workspace | Installed allocation and peak memory |
| `df8e688a` | MoE source-tensor retirement between table concatenations | Actual allocation peak and timing |
| `ee392ed5` | Canonical selected-layer names in the native cold reader | Installed packed bytes and read-ahead timing |

When another box changes, add its commit and remaining gate here in the same
work turn and report the change to the owner. A documentation-only status edit
does not count as a completed conversion step.

Source audit after `6204e1a1` (no checkbox at that checkpoint): patched `weights.load` and
native `lie_cuda_qwen_weights_load_native` both calibrate the HC norm before
the embedding/layer loop, wait for the oldest event when two layer submissions
are outstanding, queue the current and following layer separately, prepare
the current layer, record its event, drop its read-ahead names, release shard
pages and empty the allocator cache every eighth layer. The installed packed
bytes, actual overlap and memory peak remain unqualified. Patched
`MultiDecoder._pass_rows/_order/_pieces/_note_passed/_read_ahead` and C17
`prompt_policy` plus the collective caller use the same 2048-row live cap,
128-row minimum, overdue/background/remaining-row order, 16-ending cap,
passed counter and next-piece forecast. Multi-request execution remains open.
The C collective benchmark now starts its timing sample after grammar filtering
and before decode-window construction, prompt selection and forecast, matching
the patched round's sample start for the selected no-grammar path. The C client
also preserves `_fill` continuation for a newly joined stream, a queued
foreground request and a held NoRoom request. This closes selected-path source
correspondence; runtime multi-request acceptance remains open. Background
scheduling is outside the all-foreground profile. Those reviews did not change
the then 29/21 count.

The selected no-draft prompt-staging path is also source-mapped through
read-ahead, IDs/PLE staging and ending-row projection. Python `_point/_cuts`
return no kept-point cuts when drafting is disabled, matching the native path's
omitted MTP absorb/snapshot work. MTP cut/snapshot behavior remains assigned to
its separate worktree; the corresponding selected-path GDN/State source mapping
is recorded in the following gate updates.

This short list is the working gate for the pinned patched MLX model on one
Spark GPU, physical text IDs, five-stream collective AR, affine4/group32,
SSD PLE, KV8 and no drafting. The detailed historical receipts below do not
turn a source implementation into whole-engine acceptance. Mark each item only
when its stated evidence exists; update this file and notify the owner in the
same work turn whenever an item changes to `[x]`. Keep ModelOpt, MTP, vision
and the text frontend on their separate tracks.

### Ordered closure sequence for algorithmic parity

This is the conversion roadmap, not the later correctness/performance plan.
The reference is the pinned recipe-patched MLX checkpoint and TensorFold path
recorded below: one GPU, five-stream collective text AR, physical token IDs,
affine4/group32, SSD PLE, KV8, with MTP and vision excluded. The 48/48
source-file ledger is file coverage; the 16/16 source-group gate is component
coverage. Neither count means the selected implementation has full 1:1
algorithmic parity. Do not build, run tests, use the GPU, or benchmark while
any conversion item below is open.

Completed groundwork (retained as fixed checkpoints):

- [x] Pin the patched source, recipe, checkpoint identity, selected options and
  supported inference path. Keep ModelOpt/TP2, MTP, vision, HTTP and tokenizer
  work outside this conversion scope.
- [x] Map the selected 48 source files and the 16 source-operation groups to
  native owners. This is a locator/crosswalk baseline only; it does not close
  the detailed items below.
- [x] Record the selected PLE/SSD worker contract: 64 participants include the
  caller (at most 63 helpers), and the native pool drains all assigned runs.
  Worker-count/performance testing remains deferred.
- [x] Map the selected HC prefill, GDN, QMM/MoE, PLE/KV-State transaction,
  final projection, sampling and source-level failure boundaries. These source
  maps do not claim generated-value, GPU-fault or performance qualification.

Remaining source-conversion tasks, in order. A task closes from source
correspondence and any required code correction; it does not wait for a build,
test, model run or benchmark:

1. [x] **HC decode logical operand map closed.** Current selected down/up
   path, compare normalized inputs, group32 weights, scales and biases, matrix
   operands, reduction order, activation/injection and stream mix now map to
   the pinned operation order. The hash-bound coordinate report covers the
   current source's A/B producers, MMA consumers, C outputs and four-slot
   GPI2 dependency schedule; each slot is refilled only after the prior raw
   readers have copied their operands into registers. The native loop retains
   the source's ten increasing groups, five ordered pairs, post-dot affine
   operations and BF16 boundaries. No logical operand/reduction mismatch
   remains in this selected shape. Generated instruction identity is not a
   parity requirement. Static evidence:
   [current coordinate report](../evidence/hc-bshared-20261010-r1/coordinate-report.json),
   [paired HC source ledger](CUDA-HC-DECODE-PAIRED-SOURCE.md).
2. [x] **Attention/QSA/KV8 logical layout map closed.** Read the current pinned
   `attention.py`/`attn_multi.py`/`kvquant.py` against `attention.cu`,
   `qsa_score.cu`, `qsa_select.cu` and `kv_math.cuh`. Q/K/V use the selected
   row/head/dimension coordinates; KV8 raw codes and F16 scales map through
   their K/V transposes into the same K16 MMA steps, and P maps back to the
   selected V rows. The four-row pool follows block and dimension order; score
   reduction follows index-head order; radix/tie selection retains ascending
   block IDs and the incomplete suffix; sparse IDs feed the same 64-key tiles
   inside 512-key chunks. Partial `(o,m,l)` values merge in chunk order and
   publish the same heads and BF16 boundary. No remaining source-level layout,
   selected-ID, accumulation-order or output-coordinate discrepancy was found.
   This closes only logical source correspondence: RoPE/normalization equations
   stay in item 3, and current generated values, numerical execution, fault
   qualification and performance remain unclaimed. Source snapshot SHA-256
   prefixes reviewed: reference `attention.py` `ab4174471572`, `attn_multi.py`
   `c075cf5e9c3d`, `kvquant.py` `b893b9841117`; native `attention.cu`
   `4bfdd8a216a2`, `kv_math.cuh` `78d97a5cf236`, `qsa_score.cu`
   `5978d5c52073`, `qsa_select.cu` `503732eb3791`. Historical layout/PTX
   receipts with earlier source hashes were not used as proof of current
   generated-code identity.
3. [x] **RoPE and normalization equation map closed.** Current `_prep_row` and
   `_pool_block` follow the selected MODE0 text positions, `HALF=32` partner
   channels, matching inverse-frequency indices, and lower/upper rotate-half
   equations. Q/K/index-query RMS uses the selected head width and separate
   divide/epsilon/root/reciprocal sequence; QSA pool RMS uses its 128-channel
   mean and epsilon placement. Primary and independently loaded partner values
   each retain the two ordered F32 multiplies and BF16 boundary before
   rotation; RoPE keeps its position-frequency product, libdevice-family
   sine/cosine calls, signed partner term, FMA and terminal BF16 rounding.
   KV8 Q H32 and its BF16 conversion remain after RoPE; K/V H32 quantization
   retains its source boundary. No selected text-source equation or operation
   boundary remains unmapped. This closes source algorithm correspondence,
   not native generated-code, FTZ/range or numerical acceptance. Current
   source reviewed: `glue.py` `6934d5de5919`, `image_rows.py`
   `43122f4b5b9a`, `attn_prep.cu` `545bbb5da514`, `qsa_score.cu`
   `5978d5c52073`, `rope_math.cuh` `3394a5dcfb47`, `triton_f32.cuh`
   `b210f1c32dba`, `bf16_vector.cuh` `f2f0c42907e0`. Image MODE1/MODE2 is
   outside this text profile.
4. [x] **Selected caller-to-owner handoff map closed.** The pinned caller's
   startup/warm, admission and prompt scheduling predicates; read-ahead and
   HOST/DEVICE staging; prompt-only, decode-only and mixed layer dispatch;
   accepted GDN/PLE/KV State frontiers; final-row/logit projection; sampling
   and output order map to the current C17 owners. The current mixed-round
   state machine yields at staging/readiness/completion boundaries while
   retaining the corresponding tables, tickets and loans; those waits do not
   reorder the selected compute or commit dependencies. The current
   prompt-failure and full-prompt/accepted-prefix commit changes preserve the
   pinned per-request versus owner-fatal boundaries and reject invalid partial
   prompt commits before mutation. No selected caller/owner handoff discrepancy
   remains. The source-by-source flow evidence is in the existing
   [conversion gate](SOURCE-CONVERSION-GATE.md), [caller ledger](MLX-AR-CALLER-LEDGER.md),
   [staging lifetime ledger](STAGING-LIFETIME-SOURCE.md) and
   [final projection ledger](FINAL-PROJECTION-SOURCE.md). Current caller hashes
   reviewed: `forward.py` `f0c89a55f101`, `multi.py` `843ef7122094`, `decode.py`
   `9415e0a5a463`, `graphs.py` `dc8b583b55e8`; C collective/forward/requests
   `18613ede56c0` / `0e2dc693ff03` / `f90a12cfa834`. This closes source order
   only, not numerical or runtime qualification.
5. [x] **Current-source operation ledger closed; source conversion complete.**
   Reconciled the selected reachable operations against the pinned caller and
   current C/CUDA owners: cold load/startup and option dispatch; admission and
   prompt policy; read-ahead/staging; embedding; HC; GDN; attention/QSA/RoPE/
   KV8; MoE/QMM; final projection and sampling; prompt/decode/mixed State
   publication; and request-local failure/cancel/close. Their branch
   predicates, selected shapes/layouts, arithmetic/reduction order,
   BF16/F32/quantization boundaries, State mutations and caller positions are
   indexed in the existing component and flow ledgers. LIE's reactive/resource
   ownership, stronger input/finiteness guards and asynchronous drain policy
   are labeled as additions, not attributed to TensorFold. No selected source
   operation remains unmapped and no source-level algorithm/order discrepancy
   remains in this profile. The fixed source-conversion roadmap is complete
   (5/5). This is 1:1 source-algorithm correspondence; generated-code, numerical
   State/logit/token, fault and performance acceptance remain separate. No
   build or test was run.

Only after items 1–5 are checked may the deferred build and correctness gates
below begin. First use current-source focused CTest and ASan/UBSan where
lifetimes changed, then matched original/native intermediate-State, logits and
ID comparisons. Fault, long-context and performance campaigns remain later
gates; throughput is never used to decide whether the algorithms match.

For every later comparison, retain the exact source/build identity, checkpoint
and option set, physical input hash, complete raw observations, output IDs and
exit codes. Preserve failures and fix the responsible C/CUDA path before
rerunning that gate. Do not loosen a comparison after seeing a mismatch.

- [x] Pin the exact patched source, recipe and MLX checkpoint, and select the
  original five-stream collective executor in the production C benchmark.
  Source selection and model identity are recorded below.
- [x] Match one physical 8K/256 and one physical 64K/256 C1 case against that
  executor: all 692 captured State/pending/logit fields and 256 IDs match in
  each case. These are numerical witnesses, not a whole-source certificate.
- [ ] Compare installed affine4 packed weight bytes and parameter offsets with
  the pinned cold loader; the current ledger covers source coordinates only.
- [x] Select the pinned cold reader's canonical chosen layer names in the
  actual native benchmark. `synapse-lie-bench` enables the native loading
  target and calls `lie_cuda_qwen_weights_load_native_tables`; that loader
  queues each current and following layer separately using
  `lie_qwen_weight_ahead_layer`, which walks original checkpoint order and
  excludes mapped n-gram table tensors. The fallback reservation is bounded
  to those same canonical `layers.{i}.` names, plus selected global/MTP
  sources. This is a source-level name/route gate, not an installed-reader
  timing or byte-equivalence result.
- [x] Release selected MoE routed/shared source tensors after each GPU table
  concatenation. Pinned `weights.moe` evaluates `table(...)` separately for
  gate, up and down; each call produces concatenated planes before the next
  projection's inputs are built. Native `moe_prepare` now retires the six
  source loans after each `stack_raw` enqueue. ReadAhead's recorded compute
  consumer and ordered retirement preserve the queued copies. The three
  concatenated tables remain live through pack/stack as in `experts.make`.
  This checks source lifetimes, not measured allocation peak or timing.
- [x] Match the selected capacity receipt and idle prompt-workspace choice
  at source level. Pinned `capacity.Plan.receipt` uses
  `resident + max(staging, geometry.needed(window))`; C17 `lie_capacity_get_receipt`
  uses that same maximum. Pinned `prompt_plan.choose` adds the 2048-row
  indexed workspace to serving, rechecks the maximum against budget and
  selects 4096 rows only when it fits; `lie_qwen_capacity_prompt_choose`
  follows those operations. This does not qualify actual CUDA allocations,
  mapped-page residency or startup/serving timing.
- [ ] Match cold-load calibration, two-layer read-ahead and layer preparation
  order, including resident HC parameters and startup memory peak. Installed
  packed bytes, scheduling and peak allocation still require qualification.
- [ ] Match C1 prompt ordering, admission, fill guard, pass length, end-row
  limit and read-ahead decisions across more than the observed request.
  The `_fill` continuation after a pass now lives in shared C17
  `prompt_policy.c` and is called by both benchmark clients. Seven boundary
  observations match the pinned unchanged Python `_fill` body, including a
  held NoRoom request versus a new queued foreground request. The original-
  request client now calls shared C17 policy to return after all live grammar windows fail, before
  selecting any mixed prompt pass; pinned `MultiDecoder.round` returns at that
  same boundary and runs `_make_room` on its next call. This does not
  cover multi-request GPU admission/order, so the parent item stays open.
  [Focused receipt](../benchmarks/2026-10-10/c1-fill-core-source.json).
- [x] Queue every selected prompt GPU commit before first-token sampling.
  Pinned `MultiDecoder._pass` and mixed `round` call `_absorb`, which commits
  each prompt piece before `_joined` samples its ending row. The collective
  previously did this only when MTP absorption had rows, delaying no-drafting
  text commits until acceptance. It now commits all selected prompt pieces
  after their forward/optional absorption and before the first checked DEVICE
  frontier. For a prompt-only round, HOST publication follows commit enqueue
  and that frontier covers GPU completion before sampling; acceptance needs
  no second status copy/event. Mixed
  decode still uses its checked GDN acceptance retirement. This is source
  queueing parity, not current-build numerical or latency acceptance.
- [x] Publish prompt HOST State at commit enqueue before first-token sampling.
  Pinned `forward.commit` advances prompt position, PLE history
  and absorbed MTP length inside `_absorb`, before `_joined` samples. Native
  `publish_role` now advances those fields immediately after queuing the GPU
  prompt commit in prompt-only and mixed rounds. The first checked DEVICE
  frontier still guards sampling; `finish_commit` avoids advancing
  them twice. Prompt logit positions use the newly published position; decode
  positions publish separately at their accepted commit enqueue. The HOST
  fixture records the DEVICE/READY-stage values and cancellation state.
  Current-build numerical, fault and first-token sampling acceptance remain
  open. Commit `b661fb47` tightened this previously checked source order.
- [x] Publish accepted decode HOST State at commit enqueue. Pinned
  `MultiDecoder.round` calls `forward.commit` after `gdn_multi.keep`; that
  function queues DEVICE State work and advances HOST position and PLE
  history before drafting. Native `lie_qcol_accept_prefix` now advances
  position, history and pending-kept rows immediately after a successful
  ordered GPU commit submission. `finish_commit` does not advance them twice.
  The second checked GDN acceptance completion still owns the tables, counts
  and fault result while the next round may begin on the ordered queue.
  The historical HOST fixture records COMMIT-stage State; current-build values, cancellation and
  overlap/throughput remain unqualified.
- [x] Publish frozen GDN replay prefix/parity for the ordered successor while
  retaining the prior commit's GPU fault and table loans. Pinned
  `gdn_multi.keep` flips scratch parity and returns kept global rows before
  the next round builds its Tables. Native `accept_seal` now publishes the
  prepared metadata after queuing the acceptance commit and event; a separate
  generation ticket remains unsettled until `accept_poll` checks the GPU
  status and retires the loans. The core admits a successor with that
  tentative prefix, refuses a second acceptance until the first settles,
  and poisons all dependent work on failure. The collective now routes the
  successor through a separate cycle (`95592392`); fault-path execution and
  numerical values remain open. Commit `d96f15aa` checked only the earlier
  source-level metadata boundary.
- [x] Reserve a second GDN cycle with an independent ticket, HOST control,
  CUDA event, binding and round-table loans. Both cycles share the fixed
  numerical Scratch and the same ordered CUDA stream. The shared admission
  counts two simultaneous DEVICE table sets, two pinned controls and up to
  three cached HOST table blocks per size class; close inspects both cycles.
  This is an unbuilt source-level ownership step. The collective now routes
  completed rounds alternately through the two records (`993bde5a`) and can
  enqueue a successor while the previous result is unsettled (`95592392`).
  Commit `98597923` established the two records and their resource budget.
- [x] Select the free GDN cycle for the next cohort after queued acceptance,
  retain the earlier ticket and table loans until checked retirement, and
  prevent a second unsettled acceptance. Preserve original same-stream
  ordering while the two rounds share fixed numerical Scratch. Native
  `lie_qcol_accept_prefix` now advances to IDLE after queuing the commit,
  stores the prior cycle/ticket separately, and selects the alternate cycle
  for the next cohort. The pending core rejects another queued acceptance
  until the prior result settles; the collective also refuses it. Source
  checkpoint `95592392`, unbuilt and without a numerical overlap witness.
- [x] Give each in-flight GDN round its own reactive completion ownership and
  wake path; route forward, commit and polling through that round's selected
  cycle instead of the primary-cycle field. Keep the old FD valid until its
  ticket is retired. The prior acceptance retains `gdn_completion_ticket`
  and its GDN cycle; the next forward uses the ordinary completion bridge
  and the other cycle. Both notice/watchdog pairs feed one borrowed Linux
  `epoll` FD. Every nonfailed owner entry and idle `step` poll the prior
  result without a stream-wide wait. Source checkpoints `bb902005` and
  `95592392`; wake/fault behavior remains untested in the current build.
- [x] Retain and poison the dependent successor at source level when an
  earlier GDN result fails, and keep the old cycle, new cycle and completion
  bridges independently owned through cancel and checked close. The old
  result is polled before each nonfailed progress operation; a failed result
  makes the collective terminal. `cancel` also makes it terminal, and `close`
  drains the ordered stream before retiring either cycle, State or Scratch.
  A table-retirement failure aborts the still-unsettled old generation;
  a settled GDN result cannot be aborted again when only bridge retirement
  remains. The later cycle is aborted after drain; shared GDN close handles
  the newer generation before the older one. Source checkpoints `bfc4c540`,
  `6385f13f`, `621288b6`; [ownership audit](INFERENCE-REACTIVE.md#queued-gdn-fault-and-cancel-source-ownership).
  This source mark is unbuilt and does not establish actual GPU fault behavior.
- [ ] Qualify an earlier GDN GPU failure with a dependent queued successor,
  plus cancel and checked-close retries, on the current GPU build. Verify
  fault propagation, State/Scratch/table/FD loan retirement and numerical
  publication at each frontier. No current-build fault injection or sanitizer
  result covers the two-round overlap.
- [x] Preserve one C1 admission/`make_room` decision across consecutive
  standalone fill passes and the first joined decode in the comparison
  benchmark, matching patched `MultiDecoder.round` (`4e886be9`). This closes
  the source control-flow substep; a current multi-request execution witness
  is still required for the prompt-ordering item above.
- [x] Publish C1 decode samples, update the mixed-round timing estimate, then
  join and publish finished prompt samples in the comparison client. Pinned
  `MultiDecoder.round` calls `s.take` for decode before `_timed` and `_joined`.
  Native device sampling reads the checked decode prefix before prompt join;
  both sampling modes call `prompt_timed` after decode publication and before
  prompt sampling. Terminal decode slots retire only after join, preserving
  sampler ownership. The focused C17 client-object compile and two HOST
  sampler/client tests pass in ordinary and ASan/UBSan builds. This is a
  source-control mark, not a multi-request GPU or timing witness.
- [x] Match the selected mixed-layer source order for two or more active
  streams. `compute_mixed` embeds decode then prompt rows, runs decode and
  prompt pre-MoE separately per layer, appends decode `mixed` after the
  prompt prefix, launches one grouped expert pass, slices the pending result
  back to both roles and finishes decode before prompt. The C17 collective
  stages both roles before GDN/attention tables, then `lie_qcol_embed`,
  `lie_qcol_layer` and `lie_qcol_finish` follow that order; the prompt buffer
  supplies the combined MoE rows and both pending slices. This is source
  selection only: the current 8K/64K intermediate witnesses were C1, so
  current-build mixed numerical and timing acceptance remain open.
- [x] Match GDN prompt front/chain/back operands, interior cut and State-bank
  flips at source level. The pinned `Buffers.windows` is `row + tap`; the
  native front receives that same table and a per-segment convolution pointer.
  Both paths project all prompt rows once, run front once, then chain/back
  either all rows or prefix then suffix. At an interior cut they copy the
  prefix recurrent bank and convolution window after prefix back, shift the
  copied window by the kept rows, write the suffix to the original bank, flip
  the selected bank accordingly and shift the full window. A single-State
  direct guarded shift now receives the window, source rows and keep count as
  the pinned `forward.shift_windows` call does, without three DEVICE control
  fills before each shift. The pinned GDN IO and prefill-body source verifiers
  exited 0 at their recorded source checkpoint; each explicitly excludes
  GPU/model acceptance and must be refreshed for this edit. The 8K/64K C1
  State/logit witnesses above cover ordinary selected prefill, not every cut
  or mixed-request branch.
- [x] Replace one-State GDN/PLE window-shift indirection with direct pinned
  operands. The previous collective launch filled a DEVICE pointer, count and
  start for each window, then ran the general table kernel with one stream and
  start zero. The direct guarded kernel already implements the same
  `[old; new[:keep]]` load/barrier/store sequence; its one-State source offset
  is zero by construction. The collective now selects it for ordinary State
  windows, interior GDN cuts and PLE kept snapshots. HOST fixture ownership
  follows the selected endpoint. This closes the source launch route only;
  current-build numerical/lifetime qualification and latency remain open.
- [ ] Qualify GDN prompt interior cuts, boundary snapshots and resumed
  multi-request execution on the current original-weight GPU build, including
  State banks and convolution windows at each accepted frontier.
- [x] Match the ordinary selected GDN collective table/tree/kept-row source
  path. The C table pack uses the pinned `gdn_multi.Tables` segment windows,
  linear-chain plan entries, layer-major convolution/recurrent pointers and
  previous-parity K/V/gate/beta rows. Its accepted counts retain contiguous
  kept indices and flip scratch parity as `gdn_multi.keep` does; the shared
  convolution-window commit uses those counts, starts and full projected rows.
  The pinned tree/replay numerical-body source verifier exits 0. The paired
  8K/64K C1 witnesses include the final pending row, but do not exercise all
  multi-stream, wait and prefix branches.
- [ ] Qualify GDN collective replay when streams wait/rejoin, kept-row folds,
  prefix acceptance and request retirement in mixed concurrent rounds. The
  native same-queue operand detachment/restoration is an additional ownership
  path; the ordinary source mapping and C1 witnesses do not qualify it.
- [x] Match selected HC prefill arithmetic and BF16 boundaries at source level.
  Pinned `forward.hc_block/_readout_plain` selects a write/norm fuser only for
  prompt rows >16 after its byte-exact device check, then fragment down QMM,
  rounded BF16 activation/inject, and either tiled up/mix for eligible rows
  >=512 after its own check or fragment up QMM plus mix. Native
  `cuda_qwen_collective_forward.c`, `cuda_hc_prompt.c` and the two HC self-check
  owners keep these gates and their fallback. Pinned `hc_fused.py`, `glue.py`
  and `hc_upmix.py` have the same ordered partial/stream/group reductions,
  BF16 writeback, activation, projection and mix boundaries as native
  `hc_write_norm.cu`, `hc.cu` and `hc_prefill_upmix.cu`; the selected fragment
  group32 prefill QMM numerical body retains the pinned source. This is a
  source/operand review, not current-build machine-code or numerical evidence.
- [ ] Qualify HC prefill generated arithmetic and output values at the selected
  row shapes, including ordinary, write/norm and >=512 tiled up/mix branches.
  The source mapping above does not establish emitted register bits, async
  staging, current-build equality or throughput.
- [x] Match the selected HC prompt branch and packed-weight choice at source
  level. Pinned `weights.hc` prepares both tiled decode and fragment prefill
  faces. Pinned `forward._readout_plain` takes the fragment down projection,
  BF16 activation, then either the tiled up/mix fuser for eligible R>=512 or
  fragment up plus mix; `hc_block` optionally fuses writeback with norm for
  R>16. Native `hc_args` selects the same faces, `readout` selects the prepared
  write/norm branch, and `cuda_hc_prompt.c` selects fragment prefill QMM,
  activation and the eligible tiled up/mix branch. The fragment prefill down
  returns rounded BF16, with no decode split-K partials on this path. This
  checks source selection and the boundary between kernels; generated MMA
  transport, every row shape and current-build numerical equality stay open.
- [ ] Match HC decode async shared/register payload, generated layout and
  actual selected specialization against the pinned original.
- [x] Match selected affine4/group32 QMM packing coordinates and projection
  dispatch at source level. Pinned `make_q4` selects fragment packing for
  ordinary projections, tiled packing for eligible HC decode/upmix, and the
  shared prefill tile0 for fragment prompt rows. Native weight preparation
  retains those two faces; `hc_args`, `cuda_hc_contract.c` and
  `cuda_qmm_contract.c` choose the same selected down/up, PLE key/value,
  GDN/attention output and head slice counts. HC down uses its explicit
  32-slice consumer; PLE key/value use 1/4 and `(2560,6144)` uses 8. The
  selected decode/prefill kernel numerical bodies and fragment helpers match
  the pinned source apart from the LIE guard. This marks source routing and
  packing coordinates, not installed packed bytes or current-build values.
- [x] Restore the pinned ordinary group32 QMM 16/32-slice fallback at source
  level for future shapes. Family `qmm.py::split_k` selects up to 32 with
  target160. For split counts above8, original `qmm.cu` writes each F32 slice
  to `[split_k,m,n]` and its 256-thread reduction adds slices in index order
  before one BF16 conversion (or stores F32). Native C17 planning now loans
  that partial extent; decode enqueues the retained non-cluster numerical
  body and ordered reduction, including immutable upstream guard handling.
  HC's explicit 32-slice consumer and selected <=8-slice dispatch retain
  their prior routes. This is unbuilt/unrun source parity, not a numerical
  acceptance claim.
- [ ] Qualify QMM input group sums, K-slice reductions and projection values
  over additional selected prompt/decode rows on the current model build.
  Native warp group sums replace a Triton producer; the C1 witnesses do not
  prove every input. The newly restored ordinary 16/32-slice branch also needs
  its current-build numerical and buffer-lifetime qualification.
- [x] Match selected router, top-k, grouped expert dispatch and MoE pending
  handoff at source level, including one mixed prompt/decode expert launch.
  Pinned `moe.router` uses BF16 rows and ordered K tiles to produce FP32
  logits; `_topk_rows` chooses highest logits with lower expert IDs winning
  ties, normalizes routed exponentials in selection order, then appends the
  sigmoid-gated shared expert. Native `moe.cu` retains those operands,
  TOPK10/NE512 selection and BF16 weight boundaries. The selected group32
  `experts.cuh`, decode and prefill numerical bodies match the retained
  original apart from explicit LIE fault guards; both use the original
  64-pair prefill route tile. `compute_mixed` appends decode `mixed` after
  prompt rows; `lie_qcol_layer` runs one grouped BF16 expert pass and slices
  its Y/weight pairs back to the two pending HC writebacks without an early
  combine. This is implementation correspondence, not a current-build mixed
  numerical witness or generated router-pipeline/performance qualification.
- [x] Match selected text attention preparation, RoPE and KV8 quantization
  boundaries at source level. Pinned `glue._prep_row` separately normalizes
  each projected Q/K/indexer head and its rotary partner, rounds both to BF16,
  applies text-position rotate-half RoPE, then rounds the rotated output to
  BF16. Native `attn_prep.cu::prep_row<8,0>` keeps the same Q/K/indexer offsets,
  partner reads and boundary; `rope_math.cuh` takes the independently rounded
  operands. Pinned `kvquant.py` applies H32 to the rounded Q and K, and to raw
  projected V, before midpoint-grid int8 quantization with FP16 scales;
  `kv_math.cuh` and the selected native stores retain those stages and the raw
  indexer-key copy. This checks selected MODE0/BITS8 source operands and
  rounding points, not generated instruction identity, all inputs or vision's
  separately owned MODE2. The current C1 8K/64K witnesses above are narrower
  than full mixed-request and high-context acceptance.
- [x] Match selected QSA pool, score/select and window-end context choice at
  source level. The pinned `_pool_block` completes ratio-four blocks before
  scoring; `_scores` orders four indexer heads, and `_select`/`_select_tiles`
  choose the largest 512 blocks with lower block IDs winning ties. Native
  `qsa_score.cu` and `qsa_select.cu` retain those operands and the original
  32768-block switch, four radix passes, 4096/8 versus 8192/16 long tiles,
  sparse tail and 2051-key maximum. Prompt callers score each 256-row window
  at its own end after pooling the complete piece; concurrent decode uses
  each stream's own end. Existing source/PTX receipts below and this direct
  caller review support this narrow mark, not current-build numerical or
  timing acceptance.
- [ ] Qualify QSA generated register/reduction behavior, selected IDs and
  sparse attention values across additional inputs and high-context mixed
  streams on the current original-weight GPU build.
- [x] Match selected attention chunk inputs and merge at the operator boundary.
  Pinned `attention._chunk/_merge_row` are shared by standalone and
  `attn_multi` wrappers; the native `attention.cu` uses the common BF16/KV8
  chunk and merge bodies with the same dense/sparse row lengths, five-chunk
  scratch stride and per-stream cache table selection. The existing direct
  equal-input CUDA qualification compares 248 complete fields over 13 cases,
  including 1–3 streams, BF16/KV8, dense/sparse rows and capacities through
  1048576; all fields match byte for byte. The current 8K/64K original-weight
  C1 State/logit witnesses cover a narrower model route. This mark concerns
  the implemented operator, not whole-model concurrent/high-context acceptance.
  [Direct operator qualification](CUDA-ATTN-MULTI.md#current-qualification),
  [matrix source mapping](CUDA-ATTENTION-MATRIX-SOURCE.md).
- [x] Match selected collective AR cache/State commit ordering at source level.
  Pinned `gdn_multi.keep` accepts the decode GDN rows before `forward.commit`
  advances positions; prompt GDN windows are shifted during prefill, then
  `forward.commit` shifts the PLE tail by the accepted `keep` rows. Native
  `commit_role` now uses each segment's accepted prefix for both the staged
  `NROW` span and window shift; it previously shifted the entire candidate
  window on early decode acceptance. Native `lie_qcol_accept_prefix`
  submits the GDN cycle's accepted convolution shift, `commit_role` shifts
  each staged PLE tail and enqueues the new position. Prompt HOST State
  publishes at commit enqueue; decode HOST State publishes at
  accepted commit enqueue, while GDN loans retire after completion. KV8 K/V/indexer
  writes retain the same accepted prefix frontier. This is caller/source
  order, not a current mixed-request or long-context numerical witness.
- [ ] Match KV-cache position/commit transitions across mixed concurrent
  requests and the selected long contexts in the current original-weight
  build. The direct attention operator comparison supplies cache inputs and
  does not prove that the complete engine produces/commits those inputs.
- [x] Match selected SSD PLE lookup and forecast order at source level.
  `SSDTable.gather/_reads` and `row_read.c` use sorted unique physical rows,
  component-major adjacent runs capped at 1 MiB, up to 16 striped readers and
  inverse copies after the reads finish. In a mixed round both paths stage the
  decode window before forecasting the next prompt piece, then stage current
  prompt segments; a prompt-only pass forecasts before its current stage.
  The MTP-absorbing entry now rejects a missing forecast for an unfinished
  PLE prompt piece, keeping that source ordering mandatory for text requests.
  The native stage uploads IDs first, fills all three HOST planes per segment,
  then enqueues their DEVICE copies. The existing G1–G3 source/caller ledger
  and 16 original-body forecast cases below cover these selected decisions;
  this mark makes no new runtime or throughput claim.
- [ ] Qualify SSD PLE physical read overlap, short-read/failure retirement,
  cancellation and per-segment pinned-buffer lifetime on the current build.
  Source order and HOST byte fixtures do not prove asynchronous GPU/I/O timing
  or complete error-path ownership.
- [x] Match selected affine4 PLE embedding, gate and convolution arithmetic at
  source level. The pinned `_ple_embed`, `_ple_gate` and `_ple_conv` use the
  same gathered group32 words/scales/biases, separate rounded BF16 output and
  group sums, packed BF16 gate products, ordered FP32 dot/tap reductions,
  signed-sqrt/sigmoid gate, BF16 SiLU/residuals and normalized `NROW` as the
  native `ple.cu` kernels. `lie_qcol_layer` queues PLE after pending HC
  writeback and before the following layer. The detailed source/PTX receipts
  below cover these selected operands and reduction boundaries; C1 8K/64K
  State/logit witnesses cover two ordinary executions. This source mark does
  not certify every generated specialization or request lifecycle.
- [x] Match selected PLE n-gram history and tail transitions at source level.
  The pinned `State` initializes/resets `ple_history` to EOS for this model;
  `forward.commit` retains the last `n-1` accepted tokens and shifts
  `[old tail; NROW[:keep]]` by `keep`. `forward.cut_snapshot` performs the same
  operation on a cloned tail and history at an interior point. The C17
  `finish_commit` and `checkpoints_prepare` use those accepted-row indices;
  `window_shift.cu` copies the same source rows before its in-place stores.
  The collective now calls its direct single-State body for ordinary tails
  and interior snapshots, removing the indirect table/count/start fills.
  The per-segment buffers keep mixed streams separate. This is source mapping,
  supported by the existing HOST n-gram/forecast receipts; the C1 witnesses
  cover only ordinary accepted execution.
- [ ] Qualify PLE tail/history rollback, interior kept-point reuse and
  asynchronous ownership across mixed streams on the current GPU build.
  Source correspondence does not establish all keep/drop/resume branches,
  cancellation or buffer lifetime.
- [x] Match selected final-row staging and mixer/head dispatch at source level.
  Pinned `finish` copies H to STREAMS, writes the pending branch there, gathers
  prompt end rows and their PSS values (or the last row when there is no end),
  then runs the final mixer and projects its mixed BF16 rows through the head.
  Native `finish_batch` performs the same copy, writeback, end-row/PSS gather,
  mixer readout and guarded QMM projection; its `project` flag also retains
  the original no-logits readout. This maps selected caller order and rows,
  not every HC generated instruction or sampler outcome.
- [ ] Match final mixer/head numerical boundaries and greedy/stochastic
  sampling outcomes beyond the C1 numerical witnesses.
- [x] Match selected decode/prompt sampler dispatch at source level. The
  collective takes BF16 head logits, groups decode windows by the original
  `sample_streams` candidate count and absolute State positions, runs nucleus
  streams before grouped launches, and passes prompt endings serially through
  the original `sample_rows` readback order. `cuda_qwen_collective_sample.c`
  binds the shared `cuda_sampling_streams.c` producer to the request controller;
  `cuda-bench-original.h` selects that path by default. Exact current-build
  CUDA token values and whole-request outcomes remain in the open item above.
- [x] Match selected text grammar, logprob and token-publication order at source
  level. Pinned `multi._joined` masks the first head row, samples, captures its
  raw target probability, advances the constraint, then calls `Stream.take`
  before drafting. Pinned `multi.round` builds per-stream grammar windows,
  masks the decode logits before `sample_streams`, captures only accepted
  path rows before State commit, advances after commit, drafts all eligible
  streams and then emits. Native `cuda_qwen_grammar.c`,
  `cuda_qwen_collective_sample.c`, `cuda_qwen_requests.c` and `stream.c` retain
  that order; `cuda-bench-original.h` calls the concrete controller. The C17
  logprob owner copies token/position/row metadata synchronously at capture
  admission and retains logits through its completion frontier. Both core
  binding orders and the benchmark preflight reject simultaneous grammar and
  logprobs, matching pinned `FlashNextEngine.generate`. This mark is
  caller/owner source correspondence, not a current-build GPU value or
  concurrent-lifetime qualification.
- [ ] Qualify current-build grammar-masked tokens, accepted raw logprobs and
  final emitted rows/termination across prompt join, mixed decode and
  concurrent failure/retirement. The source-order review above cannot prove
  numerical values or all asynchronous owner lifetimes.
- [x] Retain a sampled terminal EOS in the simplified collective comparison
  client's output before retiring its stream, as patched `Stream.take` does
  (`f686b78e`). Current-build grammar, logprob and production-request
  qualification remains in the open item above.
- [x] Match the five-stream C1 graph/eager dispatch at source level. The
  patched `MultiDecoder._slot` sets `graphs=None`; its `round` calls eager
  `compute`/`compute_mixed`. The native collective selects those forwards
  without the separate serial graph owner. This checks dispatch, not warmup,
  values or launch performance.
- [x] Match constructor synthetic warm/reset at source level for five-stream
  C1. Pinned `MultiDecoder.warm` creates `Stream(zeros, 2)` with
  `min(prefill_rows+18+1, capacity-depth-2)` IDs, calls `admit`, one `round`,
  then drops the kept point, resets/shrinks and returns the State to `free`.
  A source review corrected `cuda_qwen_warm.c`'s prompt length from +18 to +19;
  it selects the same prompt/count/draft/greedy profile, uses
  the shared prompt passes and first-token join, submits at most one live
  decode round, then `collective_forget` drops the point and shrinks the slot.
  `cuda_qwen_collective_prefix.c` selects `entry_end=len(prompt)-1`, giving
  the interior cut in the partial second piece at the normal 2048-row size.
  This checks implementation order only; a fresh source-bound GPU warm run,
  failure/lifetime qualification and MTP/vision remain separate.
- [x] Match the selected five-slot cache-pressure decisions at source level:
  `MultiDecoder._grow/_evict_kept/_make_room` and `MemoryGate` use the same
  8192-row growth, one-layer resize allowance, oldest idle kept eviction,
  alone bypass, oldest-first waits and newest-stream termination as
  `cache_policy.c`/`memory_gate.c`. The pinned-original HOST comparison covers
  447 policy records and 6144 gate operations; those core source files still
  match its receipt. The current collective binds live memory, cache resize,
  prefix eviction and ended-mask callbacks, and the original-profile bench
  observes that mask and retires ended slots. This is source/metadata parity,
  not a current GPU pressure or full request-lifetime qualification.
  [HOST receipt](benchmarks/2026-10-06/read-ahead/cache-policy-host-qualified.json),
  [core contract](CACHE-POLICY.md).
- [ ] Qualify actual GPU pressure, waiting-stream resume, newest-request error
  publication and complete sampler/grammar/Stream retirement in the current
  model/client path; the HOST metadata comparison cannot establish these.
- [x] Match interior kept-point snapshot, prefix reuse and resume order at
  source level. The pinned `cut_snapshot` captures the cut recurrent bank,
  convolution window, PLE tail/history and MTP length before prompt commit;
  native `checkpoints_prepare/boundary` retains those operands and the
  `point-1` MTP tail. Pinned `prefixes.slot_for` chooses the longest matching
  entry, forks a busy/longer chain into a spare when it fits, otherwise
  consumes an idle match or evicts the oldest idle kept slot. Native
  `slot_for` follows those choices, protects the source snapshot across
  grow/copy, and returns plus force-shrinks a failed fork's spare. The shared
  C17 cache-prefix enqueue checks all six source/destination planes before
  copying valid rows and only `pos//ratio` complete pooled rows. Native
  `restore/resume_step` restores recurrent/conv/PLE State, resets the rotary
  delta and optionally absorbs the saved MTP tail before the next prompt
  piece, matching pinned `prefill_begin`. This is source correspondence;
  the current CUDA build and one C1 short-output witness do not exercise
  interior kept-point reuse.
- [ ] Qualify successful interior kept-point reuse, mixed-request resume and
  fork/copy failure retirement on the current original-weight GPU build.
  Compare restored State, cache rows, first-token logits and accepted IDs;
  source correspondence alone does not establish those values or lifetimes.
- [x] Build the current selected inference source coherently as native CUDA
  `synapse-lie-bench`, then run focused CTest and ASan/UBSan for the changed
  lifetime boundaries. The corrected source in `2698a2dd` links on `.158`
  under the supervised lease (build r5 exit 0); five relevant HOST cases pass
  in each ordinary and sanitizer configuration. HTTP/parser/metrics were not
  changed or built in this core-only campaign, and GPU numerical/fault/model
  acceptance remains separate.
- [ ] Compare matched State/logits/IDs on additional prepared inputs and
  concurrently active requests, including mixed layers.
- [ ] Compare matched State/logits/IDs near the 262144-token capacity.
- [ ] Qualify numerical fault propagation, cancellation and resource/lease
  retirement on actual GPU runs before declaring selected-path acceptance.
- [ ] Compare repeated, storage-matched original/native prefill and decode
  through 256K only after the source and correctness gates; isolate the C1
  decode gap. A performance ratio is not source parity. Source inspection
  identifies one remaining control-flow difference to isolate: pinned
  `MultiDecoder.round` can enter its next round after queuing
  `forward.commit` and advancing HOST State on the ordered CUDA queue. LIE
  now advances HOST State at that enqueue point and can queue the next round
  while the earlier GDN/FD result remains owned. The removed pre-round wait
  is a latency hypothesis, not an attributed measurement. The pending GDN
  table/count loans and fault result remain owned until GPU completion, and
  State submissions stay on the same ordered queue. Source parity alone
  cannot justify retiring those resources early. GDN-active
  rounds now avoid the duplicate sticky-status D2H copy at each completion,
  using the GDN owner's checked pinned result while retaining the bridge's
  event/FD wake and the retained post-commit result. Current-build and timing effects
  remain unmeasured.

For that decode frontier, the current source retains the submitted round's
GDN ticket, pending table/count loans and fault result independently of the
next round's buffers, and allows the next round onto the same CUDA queue.
The remaining gate is to prove cancellation and fault
propagation. HOST publication at commit enqueue is complete. Removing the
event alone would leave borrowed State and pending rows without a checked
lifetime. The source change is not a measured explanation of the C1 decode
gap. The GDN ticket, event, status,
tables and transient loans now live in one `lie_cuda_gdn_round`; the core
publishes the accepted replay metadata at ordered acceptance enqueue and
settles its one outstanding GPU result later. Two cycle records exist and
successive GDN cohorts use them alternately. GDN acceptance uses a separate
completion bridge and both bridges feed one aggregate FD. The collective now
admits a successor before the old acceptance retires; ordered fault
propagation, current-build values and measured overlap remain open.
[Ownership detail](INFERENCE-REACTIVE.md).


## Confirmed patched MLX baseline and completion checklist — 2026-10-09

The comparison target is the complete TensorFold v0.6.1 source at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, with the default patch from
recipe `4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`, loading its default
`MODEL_ID=Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` (revision
`dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`). The owner confirmed this
model ID after correcting the earlier ModelOpt assumption. For the first
same-algorithm comparison, scope is prepared physical IDs, one Spark GPU,
affine4/group32 text AR without drafting or vision. The recipe's SSD PLE,
2048-row prompt pieces, int8 KV and 262144-token window must be verified
in matched runs. MTP and vision integration belong to other forks.

The marks below distinguish implemented source from an accepted 1:1 result:

- [x] Preserve the patched `MultiDecoder.round` empty-window outcome in both
  native collective benchmark clients. A round with an admitted but
  memory-waiting stream and no runnable window now retries after a bounded
  reactor wait. A lone unadmitted `NoRoom` remains an admission error. The
  current/next admission decision is retried;
  no additional thread or model forward is introduced. Both clients compile
  in regular and ASan/UBSan HOST builds. This closes a source-level scheduler
  branch, not model or throughput acceptance.
- [x] Match the patched `MultiDecoder.round` staging/table order for the
  collective decode path: stage decode and prompt windows first, then create
  GDN pending-row and attention pointer tables before the shared forward.
  The native owner previously created these tables in `begin`, before PLE
  staging had completed. The HOST fixture now checks the delayed cycle start
  and borrows next-round pending rows only after staging. All nine collective
  HOST CTests pass in regular and ASan/UBSan builds (`detect_leaks=0` under
  ptrace). This is a source-order check; CUDA/model State and speed remain open.
- [x] Select the patched MLX recipe's collective executor by default in the
  production CUDA benchmark, including C1 AR. Explicit `--gdn-flow eager` and
  `--gdn-flow serial` remain comparison controls; the separate ModelOpt client
  retains its own dispatch. The focused option test passes in regular and
  ASan/UBSan HOST builds (leak detection disabled under ptrace). This closes
  the default source route, not a model or performance gate.
- [x] Qualify the **actual patched recipe's C1 AR executor at physical
  8K/256**. Its `PathEngine` constructs `FlashNextEngine(..., streams=5)`;
  upstream selects
  `MultiDecoder`/`Scheduler` whenever `streams>1`, including one active request
  with `draft=False`. The matched-output native controls used
  `--gdn-flow serial`, which explicitly skips the collective scheduler and
  pending-tree Scratch. Upstream `multi.round` instead builds GDN tables,
  retains accepted rows between rounds and commits decode with
  `states=False`. The older serial-control output equality did not close this
  source gate. The collective
  bench source now selects native GPU cold loading,
  deferred PLE startup and five-slot capacity admission. Its current client
  also retains one `make_room` decision across prompt-only fill passes and the
  first joined decode. It now distinguishes a request queued at the configured
  slot limit (five for C1) from the single request held after a below-limit
  `NoRoom`: only the
  queued foreground request makes `_fill` yield after the current pass.
  The new current-source original/native run uses that five-slot executor on
  both sides, SSD PLE, KV8, chunk2048 and the same prepared IDs/sampling.
  All 256 generated IDs and 692 raw State/logit/pending fields match byte for
  byte. This closes the C1 executor choice and the observed numerical case,
  not all contexts, source branches or performance.
  [Prior routing diagnostic](benchmarks/2026-10-09/mlx-c1-actual-executor-routing-r1.json),
  [current paired receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-r1.json).
- [x] Add a source-level C1 collective comparison observer for both sides of
  that gate. The new original capture explicitly constructs five slots and
  rejects a serial fallback; the native capture observes the collective
  owner and resolves its actually admitted slot (the initial free-list pop is
  the last slot), including that slot's pending-row identity. Both capture
  the prompt and decode visible State, all 256 selected
  BF16 logit rows, and the final kept GDN K/V/gate/beta row for each of 36
  linear layers. That pending row is separate from recurrent State until the
  next round. The planned paired field set has 692 files. Python parsing and
  CLI help, plus strict C17 syntax against the HOST CUDA declarations pass;
  the paired GPU execution is recorded in the next item.
  [Original capture](../tools/tensorfold-v061/capture-original-collective-state-logits.py),
  [native capture](../tests/cuda_collective_state_logits_capture.c).
- [x] Link the current native collective observer and run the original and
  native C1 arms on the same physical IDs, model revision, SSD PLE, KV8,
  chunk2048, 262144-token capacity and sampling options under a fresh `.158`
  lease. The isolated current build/configure, C observer compile/link and
  both model arms exit 0. The collector records all 692 paired field hashes;
  none has a differing byte. The output IDs agree, no numerical fault or
  thermal violation was observed, and an independent postflight confirms
  no live process among 362 recorded own identities, three containers
  removed, lease/GPU free, reference stopped and model/source/binary
  identities unchanged.
  Instrumentation makes the reported times unusable for performance.
  [Evidence receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-r1.json).
- [x] Extend the actual five-stream C1 intermediate comparison to a physical
  **64K/256** request. The source manifest and native model binary are exactly
  the qualified 8K ones; only the observer was recompiled for the new frontier.
  Both arms exit 0 on the same pinned 65536 IDs, SSD PLE, KV8, chunk2048,
  context262144 and sampling options. All 692 paired raw State, pending GDN and
  BF16-logit fields, plus all 256 output IDs, agree byte for byte. Twenty-six
  receipt files pass transport hashes; independent postflight finds no owned
  live identity/group/container, the original lease and GPU free, reference
  stopped, and model/source/binary identities unchanged. This closes one 64K
  numerical case; other inputs, near-capacity context, faults and uninstrumented
  throughput remain open.
  [64K receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-64k-r1.json).
- [x] Original source, default recipe patch, model identity and provenance are
  pinned. [Reference and actual original runs](TENSORFOLD-V061.md).
- [x] The native C17 core owns weight/State/resource lifetimes, reactive
  scheduling and the prepared-ID serial benchmark independently of HTTP.
  The selected affine4 GPU path integrates embedding, HC, GDN, attention/QSA,
  MoE, PLE, final head, prefill/commit and AR decode. It has executed the
  installed model; this is implementation coverage, not a blanket source or
  numerical-parity certificate. [Serial integration](CUDA-SERIAL-BENCH.md).
- [x] SSD PLE row reads, RAM/SSD forecast selection and per-segment staging
  (G1–G3) are wired in current source. The additional BF16/FP8/NVFP4/EXL3
  table and ModelOpt linear branches are outside this affine4 baseline.
- [x] The selected one-PLE SSD next-piece handoff has a direct caller review:
  `prefill_chunk` extends the committed n-gram history through the current
  piece, then `forward.read_ahead` submits the following piece before `stage`;
  native `chunk_begin`/`forecast` performs the same key/history and submission
  order. The original SSD wrapper and native pipeline both retain depth two.
  This is source selection, not observed I/O overlap or throughput.
  [Caller ledger](MLX-AR-CALLER-LEDGER.md).
- [x] Selected MLX cold-load source order and affine4/group32 packing
  coordinates have a hash-pinned original/native review: norm calibration,
  embedding, two-layer read-ahead, ordered HC/branch/MoE and attached PLE,
  mixer/head/RoPE, plus fragment/tiled word and scale/bias mapping. C17 owns
  resource admission and retirement. Actual generated weight bytes, scheduling
  timing and whole-model numerical acceptance remain open.
  [Source ledger](benchmarks/2026-10-09/mlx-cold-weight-source-ledger-r1.json).
- [x] Selected PLE gate/convolution normalization is mapped through both
  source/PTX and the retained original cubin: PTXAS folds mean division plus
  epsilon into `FFMA` at all four relevant sites. Native source retains its
  FMA; current native machine code and GPU values remain unverified.
- [x] Selected PLE gate dot products now normalize adjacent key/query channels
  with packed FP32x2 operations and one BF16 round, then multiply the packed
  BF16 pairs before the FP32 reduction, as the retained original PTX does.
  The former native body multiplied scalar FP32 values and rounded each result
  afterwards. The warp reduction order is unchanged; a later correction below
  restores the original four-value local sum order.
  This is source correspondence only; current CUDA code generation, values and
  speed remain unverified.
  [Source receipt](benchmarks/2026-10-09/ple-gate-bf16-pair-source-r1.json).
- [x] The selected PLE gate now loads complete four-channel key, hidden and
  projected-value BF16 groups through the original two-word vector shape;
  four FP32 norm entries use a conditional four-word vector load. It publishes
  the four gated BF16 values as two words. The gated product uses the original
  BF16-by-BF16 operation on each channel, implemented with two packed pairs.
  Public norm spans retain their four-byte-aligned scalar fallback. Current
  compilation, values and timing remain open.
  [Source receipt](benchmarks/2026-10-09/ple-gate-vector-source-r1.json).
- [x] Selected PLE gate dot products now sum their four rounded BF16 products
  in the retained original PTX order: `(v2+v3)+v0+v1`, before the unchanged
  warp/block reductions. The previous native order was `(v0+v1)+v2+v3`;
  BF16-representable products can yield distinct FP32 sums under cancellation.
  The corrected source compiles and its selected PTX emits the three ordered
  FP32 additions; the `.158` lease and processes are independently closed.
  Current model values, faults and throughput remain unverified.
  [Source/PTX/build receipt](benchmarks/2026-10-09/mlx-ple-gate-dot-order-r1.json).
- [x] Selected affine4 PLE embedding now restores the retained original PTX's
  128-byte raw-word transpose, independent output/sum dequantization and
  five-step 32-lane group sum. The prior four-lane/local-register reduction
  used a different FP32 addition tree. Corrected CUDA source compiles and links;
  its values remain unverified.
  [Source mapping](benchmarks/2026-10-09/ple-embed-transpose-source.json).
- [x] The affine4 PLE embedding now retains its eight output BF16 words and
  publishes them with the retained original PTX's 16-byte vector store per
  lane, after the same FMA/BF16 and optional scale/BF16 boundaries. The
  independent dequantization and group-sum face is unchanged. The retained
  PTX covers the historical unit-scale specialization; current nonunit-scale
  generated code and model values remain unverified.
  [Source receipt](benchmarks/2026-10-09/ple-embed-vector-publication-r1.json).
- [x] Selected PLE convolution tap accumulation now uses an explicit FP32
  FMA in ascending tap order, matching the retained original cubin instead
  of the previous native separate multiply/add. Current CUDA execution and
  exact outputs remain unverified.
- [x] Selected PLE convolution now loads four BF16 tail/current/gated/hidden
  channels as two raw words and four norm coefficients through the aligned
  vector path. Current-row normalization uses the original FP32x2 multiply
  sequence and BF16 boundary. After the unchanged ordered tap FMAs, both
  residual additions use BF16 pair arithmetic and OUT/NROW publish two-word
  vectors, as in the retained original PTX. The public four-byte norm fallback
  remains. Current CUDA compilation, values, faults and speed remain open.
  [Source receipt](benchmarks/2026-10-09/ple-conv-vector-bf16-source-r1.json).
- [x] A read-only current/native versus retained-original SASS check finds two
  packed BF16 residual additions in both selected convolution kernels. The
  native convolution function is unchanged by the later gate-only edit.
  Static FFMA/load/branch counts differ, including native guard and alignment
  paths; this does not close dynamic instruction or numerical acceptance.
  [Generated-code receipt](benchmarks/2026-10-09/mlx-ple-conv-generated-r1.json).
- [x] Selected attention preparation's four-square local reduction now matches
  the original cached SM121 cubin's x1 FMUL followed by x0/x2/x3 FFMAs;
  native previously split the final x3 multiply/add. The same specialization's
  original PTX and cubin dataflow confirm the mean, epsilon, root and reciprocal
  chain, matching the existing native helper at source level. Current native
  machine code and values remain open.
- [x] Selected attention preparation now carries adjacent RoPE channels through
  the observed original SM121 `mul.f32x2`, `fma.rn.f32x2` and
  `cvt.rn.bf16x2.f32` sequence, after separate channel angles and libdevice
  sine/cosine. QSA pooling uses the same paired source path; the later
  read-only MODE0 PTX comparison below confirms its packed rotary instruction
  family, while exact SASS dataflow remains open.
  Older CUDA targets retain scalar FP32 arithmetic. The later `f61688ac` build
  compiles and links this source; actual PTX, outputs and performance remain
  unverified.
- [x] Preparation and QSA pooling now use the same paired CUDA source for both
  independently loaded primary and partner normalization: inverse RMS multiply,
  channel-weight multiply, then BF16 round. The selected original Python source
  has these same operations and boundaries. Its generated pair layout, current
  native PTX and numerical results remain unverified.
- [x] Selected attention preparation now copies raw BF16 index keys as raw
  pairs, as the original `_prep_row` does, while checking the same nonfinite
  bits for LIE's guard. Index-query rotation keeps its first packed BF16
  conversion through the final store instead of re-rounding four FP32 values.
  KV8 queries still perform their required H32 operation and later BF16
  conversion. The later grouped build compiles this source; values, fault
  injection and speed remain open.
  [Source receipt](benchmarks/2026-10-09/attn-prep-bf16-publication-source-r1.json),
  [build/PTX receipt](benchmarks/2026-10-09/mlx-bf16-publication-build-r1.json).
- [x] The BF16-cache (`BITS=0`) preparation branch now publishes the already
  rounded Q/K BF16 pairs and copies projected V as raw BF16 pairs, matching
  `_prep_row`'s store boundaries. LIE's nonfinite guard still checks the V
  exponent bits. KV8/KV4 quantization and query H32 are unchanged. This is a
  source correction; the later grouped build compiles it, and selected BITS0
  MODE0 PTX has no scalar BF16 conversion. Numerical/fault behavior and speed
  remain open. [Source receipt](benchmarks/2026-10-09/attn-prep-bf16-storage-source-r1.json),
  [build/PTX receipt](benchmarks/2026-10-09/mlx-bf16-publication-build-r1.json).
- [x] Preparation now promotes its final rounded BF16 Q/K values back to FP32
  only for quantized Q/K consumers, matching the pinned `_prep_row` branches:
  Q needs the value for H32, K for KV4/KV8 quantization. BF16-cache Q/K and
  index queries publish the packed words directly. LIE's final nonfinite
  guard reads the same BF16 exponent bits for every branch. The grouped `.158`
  build compiles and links this source; values, injected faults and throughput
  remain unverified.
  [Build receipt](benchmarks/2026-10-09/mlx-bf16-guard-build-r1.json).
- [x] Selected QSA pooling now uses the inspected original SM121 cubin's
  local `FMUL` plus three dependent `FFMA` square contraction pattern and
  fused `1/128` mean plus epsilon before the RMS root. Native previously split
  the last square and mean division/addition. This is source correspondence
  for one original specialization. The hash-matched original PTX confirms
  FP32-result mean additions with BF16 inputs, agreeing with pinned Python;
  native machine code and values remain open.
- [x] The selected MODE0 QSA pool now retains its final two packed BF16 words
  through the nonfinite check and stores those exact words. Read-only PTX of
  the preceding native object exposed four extra scalar BF16 conversions
  after its packed final conversion; the original stores the packed results
  directly. The original and native both use FP32x2 RoPE math and libdevice
  sine/cosine. The original computes both rotary half expressions before
  selecting one, while native computes the selected expression. This closes
  the redundant final rounding in source. The subsequent CUDA build confirms
  that four terminal scalar BF16 conversions disappear in selected PTX and
  the packed words feed its global store. Outputs, faults and speed remain
  unverified. [PTX and source receipt](benchmarks/2026-10-09/qsa-pool-final-bf16-source-r1.json),
  [build/PTX receipt](benchmarks/2026-10-09/mlx-bf16-publication-build-r1.json).
- [x] The selected QSA pool's final LIE nonfinite guard now checks the two
  published BF16 words by exponent bits. For every BF16 encoding this is
  equivalent to converting the value to FP32 and calling `isfinite`; the
  original arithmetic, single BF16 rounding and stored words are unchanged.
  The grouped `.158` build compiles and links this source; fault injection,
  model values and throughput remain unverified.
  [Build receipt](benchmarks/2026-10-09/mlx-bf16-guard-build-r1.json).
- [x] The selected QSA block-score local dot now starts with an FP32 multiply
  and accumulates the other seven BF16 products with FMA, matching the
  instruction shape of retained historical TensorFold PTX for the same source
  expression. The selected native source now retains raw BF16 operands for
  `fma.rn.f32.bf16`, with the historical 1,0,2..7 local channel order and an
  FP32 accumulator. The current-pin specialization and exact score/ranking
  values remain unverified.
  [Operation-shape receipt](benchmarks/2026-10-09/qsa-score-dot-source.json);
  [BF16 accumulation receipt](benchmarks/2026-10-09/qsa-score-bf16-fma-source.json).
- [x] Selected one-row tiled HC down and up/mix now use the existing paired
  asynchronous shared-memory path. The retained current-pin SM121 TTGIR uses
  four raw slots and five ordered outer group pairs; the preceding native
  one-row register specialization bypassed that transport. This closes the
  selected source dispatch difference, not generated-layout, numerical or
  performance acceptance. The latest HC source compiles and links, without
  model execution.
  [Source receipt](benchmarks/2026-10-09/hc-selected-async-source.json).
- [x] Selected HC up/mix now requests the original five GPI2 outer pairs
  expanded per stream. The retained original C1 cubin has 80 static BF16
  HMMAs, while the preceding native shared cubin had 16 inside a five-trip
  loop forced by `#pragma unroll 1`. Down already has eight static HMMAs on
  both sides and is unchanged. This is source scheduling correspondence;
  the later build confirms 80 native static HMMAs. Exact outputs and speed
  remain open.
  [Cubin/source receipt](benchmarks/2026-10-09/hc-upmix-unroll-source.json).
- [x] Selected tiled HC now waits for both members of each GPI2 pair before
  consuming either. The pinned down/up TTGIR has one dependency wait per outer
  pair; the preceding native source waited after each individual group. Native
  tail waits still drain actual commits. This is a source scheduling correction,
  not compiled-code, numerical or throughput acceptance.
  [Pair-wait receipt](benchmarks/2026-10-09/hc-pair-wait-source.json).
- [x] Selected HC shared down/up-mix now commits each original async input
  class separately (three/two per group), rather than one combined group,
  and submits the next two raw groups after both current dot/scale/bias
  consumers. The retained original PTX prologues commit 12/8 groups before
  `wait_group 6/4`; native source requests the same wait allowances and uses
  the original per-lane 8/4-byte copy widths and blocked producer coordinates.
  An exhaustive HOST check confirms unchanged up/mix ACT shared bytes. Native
  now submits masked groups 10–13 with admitted base pointers, empty/zero-fill
  commits and constant pair waits, as in the original TTGIR/PTX. The later
  `.158` build and read-only disassembly confirm down's 18 static commits,
  wait6/0, 8/4-byte copies and eight BF16 MMAs. Up/mix has 80 static MMAs and
  112 commits. The later `47728279` correction restores the 16 masked
  four-byte zero-fill copies: original and current up/mix now each emit 56
  four-byte and 56 eight-byte copies, including 16 `!PT` masked copies of
  each width. Shared matrix loads/barriers still differ: selected original
  PTX publishes exact BF16 nibble values to shared B storage and reloads
  them with `ldmatrix`, whereas native forms the same 0..15 B values in
  registers and feeds them directly to MMA. This identifies a transport
  difference, not a missing numerical operation. Dynamic scheduling and
  register values remain unverified. No model run qualifies this change.
  [Source mapping](CUDA-HC-DECODE-PAIRED-SOURCE.md),
  [final generated receipt](benchmarks/2026-10-09/mlx-hc-upmix-zero-fill-47728279-r1.json).
- [x] Selected HC tiled down/up-mix A shared tiles and MMA A/B/C fragment
  coordinates now have a hash-pinned symbolic source/ISA check: complete
  512-BF16-cell A tiles, 20,480 down A/B coordinates, 20,480 up A coordinates
  per stream geometry, 40,960 up B coordinates across four streams, and exact
  1,024/2,048 output-coordinate coverage. Generated register contents, async
  scheduling, actual arithmetic and matched performance remain open.
  [Reproducer](../tools/verify_hc_tiled_mma_coordinates.py),
  [current-source receipt](benchmarks/2026-10-09/hc-tiled-mma-coordinates-47728279.json).
- [x] The selected serial GDN chain now records the same final State, BF16
  output and FP32 group-sum nonfinite fields directly in its sticky guard,
  removing one separate scan launch per linear layer. This changes only LIE's
  fault observation, not the original DeltaNet arithmetic. CUDA compilation,
  injected-fault equivalence and net performance remain unverified.
- [x] A hash-pinned source verifier confirms that the serial GDN recurrent
  update is text-identical to the patched original and that its chain/replay
  CUDA bodies are text-identical after removing only native guards and fault
  observations. The selected NK16/NV48 launch keeps one 1024-thread block per
  value head. Generated code, runtime State values and other GDN paths remain
  open. [Verifier](../tools/verify_gdn_serial_source.py) and
  [receipt](benchmarks/2026-10-09/mlx-gdn-serial-source-r1.json).
- [x] The selected one-row serial text attention gate now consumes the
  completed attention status in its existing upstream check. The gate records
  the exact attention bits plus its upstream bit, and the unchanged post-gate
  sticky launch publishes both to the session guard. This removes the separate
  pre-gate sticky launch per attention layer in AR decode. Prompt, concurrent
  and MTP paths retain their original guards. The TensorFold numerical body is
  unchanged; current CUDA compilation, injected-fault equivalence and a
  measured decode effect remain open.
- [x] The selected attention gate's four-BF16 local sum now starts with its
  first rounded value, then adds the other three, matching the retained
  original PTX. Previously native source added all four to an initial `+0`,
  which could change signed-zero behavior. The historical generated gate's
  Python function AST equals the current pinned function AST. This is a source
  correction; current native code generation, values and timing remain open.
  [Source receipt](benchmarks/2026-10-09/attn-gate-first-lane-source-r1.json).
- [x] The selected attention gate now loads each four-channel BF16 input and
  projected gate as two words and stores its already rounded four-channel
  output as two words, following the retained original PTX. Public four-byte
  aligned spans use the existing scalar/word fallbacks; aligned selected model
  buffers take the vector path. Arithmetic, local reduction and fault guards
  are unchanged. Native compilation, numerical values and timing remain open.
  [Source receipt](benchmarks/2026-10-09/attn-gate-vector-source-r1.json).
- [x] The **single-stream original Engine** with `draft=False` and LIE
  `--mode ar --gdn-flow serial` create a lazy State-only twin without a graph
  cache; that component's prefill and decode are eager even if primary startup
  graphs are enabled. The five-stream recipe instead routes through
  `MultiDecoder`, so this source receipt does not qualify its C1 path.
  [Pinned component receipt](benchmarks/2026-10-09/ar-twin-graph-source.json).
- [x] Selected MLX **serial-engine component** caller order from prompt stage through layer,
  finish, commit and eager decode has a source handoff review. Prompt pieces
  use queue-ordered output clones and wait only before pinned staging-buffer
  reuse; this review does not establish the actual five-stream recipe's
  collective C1 decode, GPU overlap, intermediate values or numerical-kernel
  correspondence.
  [Caller ledger](MLX-AR-CALLER-LEDGER.md).
- [x] The selected world-one greedy text sampler takes the same BF16 argmax
  branch as pinned `Engine.sample`/`sample_rows`. The C group planner selects
  candidates zero and the CUDA reduction retains PyTorch's float-accumulator,
  lowest-ID tie rule; the C completion bridge reads its I64 result. LIE's
  numerical guard and reactive retirement remain additional control work.
  This closes source selection for greedy sampling, not current GPU numerical
  or timing acceptance. [Caller ledger](MLX-AR-CALLER-LEDGER.md).
- [x] Selected MLX router source/ISA coordinates now have a hash-pinned
  symbolic check for all four original BM/BN/BK and warp-grid shapes. Every
  native `cp.async` shared tile cell is written once; all A/B `ldmatrix.x4`
  provider sectors and MMAv2 operand coordinates cover their logical matrices;
  every output cell has one owner. The final 513th expert tile has one live
  row and masked zero-fill for the rest. This closes logical source-coordinate
  selection, not emitted register bits, dynamic async scheduling, numerical
  equality or throughput.
  [Reproducer](../tools/verify_router_mma_coordinates.py),
  [receipt](benchmarks/2026-10-09/router-mma-coordinate-source-r1.json).
- [x] Close the end-to-end **selected-path source correspondence**: actual
  caller and option selection, weight preparation, each numerical operation
  and BF16/F32 boundary, launch/staging order, State and KV transitions,
  startup behavior, sampling and final publication are covered by the source
  crosswalk and the 16/16 conversion gate. The current-source audit records no
  remaining selected source-operation mismatch. Generated register/asynchronous
  layout, compiled rotary math, numerical State/logit/token equality, faults
  and performance remain separate acceptance; they do not reopen this source
  algorithm checkbox. No test was run for this closeout.
- [x] The current prompt QSA callers now match the pinned source's placement
  and bounds: pool once before each segment's window loop, then score/select
  and attend with that window's end as the context. This holds in the actual
  collective prompt caller and the standalone storage/tiled alternatives. The
  older per-window-pool and whole-piece-end findings describe a historical
  SDK, not these current sources. Current numerical, fault and throughput
  acceptance remain open.
  [Hash-pinned source review](benchmarks/2026-10-09/mlx-qsa-hc-current-source-r1.json).
- [x] Read-only inspection of the currently built HC object identifies the
  selected `D2560/S4/slots11` BF16 write/norm entry and its BF16 fused residual
  operation, with the object and source hashes matched to this worktree. The
  retained original MODE2 PTX fixture has `slots9`, so it does not qualify the
  selected `slots11` generated layout or numerical result. That comparison
  remains open. [Exact source/build boundary](benchmarks/2026-10-09/mlx-qsa-hc-current-source-r1.json).
- [x] The `67cbe72f` build, including the corrected PLE gate dot order,
  generates the same 2048 output IDs as pinned TensorFold for one physical
  8192-token AR input. Both arms use SSD PLE, KV8, 2048-row prompt pieces and
  the 262144-token logical window; both exit 0. The independent postflight
  verifies the original lease free, own processes/containers absent, GPU free
  and 16 collected evidence hashes. This is a current-build output control,
  not intermediate numerical or performance acceptance. In this single run,
  native/original decode is 27.58/32.8 tokens/s; the gap remains open.
  [Exact receipt](benchmarks/2026-10-09/mlx-current-correctness-67cbe72f-r1.json).
- [x] The selected source edits through `72c3b0d8` now compile and link
  together on dedicated `.158`: attention gate first-value sum and vector
  transport, PLE gate BF16 pair product/vector transport, PLE convolution
  packed normalization/residuals and embedding vector publication. The
  latest `attn_prep.cu` and `qsa_score.cu` hashes also match their previously
  built remote sources. The device-hidden grouped build exits 0; independent
  postflight verifies its binary/source hashes and closure. The reused build
  label is older, and generated-instruction, numerical, fault and performance
  acceptance remain open. This supersedes the earlier “uncompiled” status
  for these source edits.
  [Build receipt](benchmarks/2026-10-09/mlx-current-cuda-build-r1.json).
- [x] Checkpoint `1d890e6a` linked `synapse-lie-bench` on `.158` after all
  4,607 tracked file hashes were verified. This is build integration only; the
  reused tree retained an older configured build label.
  [Exact receipt](benchmarks/2026-10-09/mlx-current-source-build.json).
- [x] Checkpoint `18d03bbf` compiled the corrected PLE CUDA object and linked
  `synapse-lie-bench` under the dedicated `.158` lease, without running it.
  [Build receipt](benchmarks/2026-10-09/ple-embed-build.json).
- [x] Checkpoint `da3d64ee` compiled the HC one-row dispatch correction and
  linked `synapse-lie-bench` under the dedicated `.158` lease, without running
  it. The new binary lists only the selected shared HC instantiations; its
  build label remains stale because the configured tree was reused.
  [Build receipt](benchmarks/2026-10-09/hc-async-build.json).
- [x] Checkpoint `06dded32` compiled and linked the HC up/mix unroll correction
  on `.158`. Read-only SASS confirms 80 static BF16 HMMAs, with no reported
  native stack/local allocation; original/native register and shared footprints
  differ. No model or benchmark ran; the configured build label remains older.
  [Build receipt](benchmarks/2026-10-09/hc-upmix-unroll-build.json).
- [x] Checkpoint `464292c4` compiles and links `synapse-lie-bench` on `.158`
  after all 4,618 tracked source hashes agree. This includes the selected QSA
  score, GDN guard and HC pair-wait CUDA edits. The configured build label is
  still older; no original-weight model, fault injection, numerical comparison
  or benchmark ran. [Build receipt](benchmarks/2026-10-09/mlx-current-source-build-464292c4.json).
- [x] Checkpoint `f61688ac` compiles and links `synapse-lie-bench` on `.158`
  under the original lease after verifying all 26 changed source hashes before
  and after sync. This includes paired RoPE and normalization, the selected
  serial attention changes and the SSD PLE benchmark default. Supervisor and
  child exit 0; independent postflight confirms the binary hash and free lease.
  No model, numerical test or benchmark ran; the configured build label remains
  older. [Build receipt](benchmarks/2026-10-09/mlx-source-build-f61688ac-r1.json).
- [x] The later `b5fc8b99` QSA guard and `9abb55bc` preparation BF16-promotion
  source both compile into CUDA objects and link `synapse-lie-bench` on the
  dedicated `.158`. The first supervised invocation exited 2 before source
  mutation because its capsule path was wrong; the corrected invocation,
  build and independent postflight exit 0. The lease is free, own process
  identities are absent in two scans, and no GPU client was observed. Only
  the two changed CUDA sources were pinned against the remote base; the reused
  build label is older and no model, numerical, fault or performance test ran.
  [Build receipt](benchmarks/2026-10-09/mlx-bf16-guard-build-r1.json).
- [x] A single matched-SSD `f61688ac`/original 8K AR case generates 2048
  identical output IDs with both arms and the controller exiting 0. Native/
  original prefill is 2346/2068 and decode is 27.70/32.75 tokens/s. This
  checks current whole-output behavior at one physical context; intermediate
  State/logits, source-wide algorithm identity and repeatable performance
  remain open. [Correctness receipt](benchmarks/2026-10-09/mlx-correctness-f61688ac-r1.json).
- [x] The later `d3a15261` KV8 attention source compiles and links, with the
  selected PTX retaining the original matrix and packed-arithmetic counts and
  one fewer native fault reduction. Its native-only 8K/2048 request matches
  the hash-verified original output sequence exactly. The focused synthetic
  target is absent from this benchmark build tree; injected GPU faults,
  intermediate tensors, longer contexts and balanced performance remain open.
  [Build/PTX](benchmarks/2026-10-09/kv8-attention-build-d3a15261-r2.json),
  [whole-model equality](benchmarks/2026-10-09/kv8-attention-native-equality-d3a15261-r1.json).
- [x] A subsequent source edit carries Q's nonfinite predicate into the first
  KV8/KV4 tile's K/V scale admission, removing one source-level collective
  check per active quantized chunk without changing numerical operations or
  BF16/legacy dispatch. It is uncompiled and unrun; its generated instruction,
  injected-fault, output and performance effects remain open.
  [Source receipt](benchmarks/2026-10-09/kv8-query-scale-fault-source.json).
- [x] Selected quantized attention now converts its accumulator to a
  four-FP32 global-store layout through shared memory, as the original PTX
  does. A HOST-only address check covers every staged/live value; a swizzled
  shared layout and aligned-store fallback are LIE translations, not a claim
  of identical generated addresses. The new CUDA source is uncompiled and
  unrun; numerical and throughput acceptance remain open.
  [Source receipt](benchmarks/2026-10-09/kv8-partial-output-layout-source.json).
- [x] The later selected KV8/KV4 source replaces that derived swizzle with the
  cached original `_chunks` PTX's exact shared writer/reader layout. A HOST
  mapping check covers 4096 unique staged and 3072 unique live output words
  per tested chunk/KV-group pair. Native global head addresses retain the
  additive original Python/TTGIR semantics. Cached PTX uses `or.b32` on its
  first two head addresses; the base is divisible by four and those offsets
  occupy only its two low zero bits, so the OR is identical to addition for
  every admitted selected row/chunk/head. The later `4f63be95` PTX also carries
  the same final 16 KiB shared writer/reader addresses as the original: all
  1024 vector writes and reads cover the arena once. Matrix input/register
  mapping and numerical acceptance remain open.
  [Source receipt](benchmarks/2026-10-09/kv8-partial-output-original-layout-source.json),
  [global address proof](benchmarks/2026-10-09/attention-output-or-add-proof.json),
  [shared PTX address proof](benchmarks/2026-10-09/attention-shared-output-ptx-proof.json).
- [x] Selected BF16 storage/multi chunks now reuse the same original final
  shared output exchange; the retained BF16 `_chunks_multi` PTX has identical
  writer/reader formulas and six active four-FP32 global stores per lane.
  Legacy standalone BF16 keeps its existing scalar publication. This is a
  source correction only: current BF16 CUDA compilation, generated layout,
  numerical output and performance remain unverified.
  [Source receipt](benchmarks/2026-10-09/bf16-partial-output-original-layout-source.json).
- [x] The remaining standalone BF16 chunk now uses the same shared
  MMA-to-blocked partial-output exchange as all other BITS modes, following
  Python `_chunk`'s common output publication. Its preceding scalar stores
  are removed. The retained BF16 multi and KV8 PTX support the chosen shared
  layout; direct standalone BF16 generated correspondence, outputs, faults and
  performance remain open. No CUDA build or model run qualifies this edit.
  [Source receipt](benchmarks/2026-10-09/all-chunk-partial-output-source.json).
- [x] The standalone attention merge now calls the same translated
  `_merge_row` as storage and multi, using the original `(rows, HK)`/four-warp
  geometry for BF16, KV8 and KV4. The validated row count preserves dense/QSA
  selection, and the old per-head scalar merge and four-element H32 helper are
  removed. This is source parity only; CUDA compilation, numerical/fault
  equality and throughput for the standalone path remain open.
  [Source receipt](benchmarks/2026-10-09/all-attention-merge-source.json).
- [x] Standalone BF16 attention chunks now instantiate the same `_chunk`
  translation as storage and multi: the original vector Q/K/V staging,
  kWidth2 BF16 matrix path, transposed V loads and common partial publication.
  The superseded standalone packed-kWidth4 branch is removed. Python standalone
  `_chunks` and `attn_multi._chunks_multi` both call the same pinned `_chunk`.
  This source correction remains uncompiled/unrun; direct standalone BF16
  numerical, fault and performance acceptance are open.
  [Source receipt](benchmarks/2026-10-09/all-attention-chunk-source.json).
- [x] Checkpoint `4f63be95` compiles the current common attention chunk/merge
  source and links `synapse-lie-bench` on dedicated `.158` under the original
  nonblocking lease. The selected KV8 storage and standalone BF16 chunks still
  contain 64 static MMAs each. Both now request six vector FP32 partial stores;
  the standalone KV8/BF16 merge PTX has the same selected instruction counts as
  its storage counterpart. The supervised build and independent postflight exit
  0, with the lease free, own processes absent and no GPU compute client. This
  supersedes the earlier "uncompiled" labels for these source edits, but does
  not establish numerical, injected-fault, current-original or performance
  acceptance. The reused build tree retains an older embedded build label.
  [Build and PTX receipt](benchmarks/2026-10-09/mlx-attention-build-4f63be95-r1.json).
- [x] Checkpoint `a7a3a844` compiles and links the selected HC input-class
  commits, original copy widths and masked async tail on dedicated `.158`.
  Supervisor, build and child exit 0; independent postflight matches both
  source hashes and the binary, finds the original lease free, no owned
  processes and no GPU compute client. The reused build label is stale. No
  current HC model run, generated-layout proof or benchmark follows from this
  build. [Build receipt](benchmarks/2026-10-09/mlx-hc-tail-build-a7a3a844-r1.json).
- [x] Read-only PTX/SASS inspection of that built HC object confirms down's
  original static async commit/wait and copy widths plus down/upmix BF16 MMA
  counts. It also exposes different static shared-register transport, with
  fewer upmix four-byte copies and fewer matrix loads/barriers. Those counts
  alone do not identify the dynamic path or prove a value mismatch. The
  current selected RoPE preparation object emits packed F32x2 multiply/FMA
  and BF16x2 conversion, as the original selected PTX does. Exact SASS
  dataflow, values and performance stay open.
  [Generated-code receipt](benchmarks/2026-10-09/mlx-generated-hc-rope-a7a3a844-r1.json).
- [x] Checkpoint `47728279` adds the original up/mix masked word zero-fill
  copies with an admitted base pointer and zero source size. The dedicated
  `.158` incremental build links successfully; independent postflight finds
  the original lease free and no owned processes or GPU clients. Its selected
  SASS now matches the original's 56 four-byte and 56 eight-byte static
  copies, including 16 `!PT` zero-fill copies of each width, plus 112 async
  commits and 80 BF16 MMAs. Down's original 6/12 copy split and eight MMAs
  remain. The original's extra B shared-store/`ldmatrix` path explains an
  identifiable class of matrix-load/barrier differences; dynamic execution
  and numerical results remain open. [Build/SASS receipt](benchmarks/2026-10-09/mlx-hc-upmix-zero-fill-47728279-r1.json),
  [current coordinate receipt](benchmarks/2026-10-09/hc-tiled-mma-coordinates-47728279.json).
- [x] The selected original KV8 `_chunks` PTX and current
  `chunks_storage<true,5,true,false>` source/PTX now have an exhaustive
  shared-address transport check across all 128 lanes. K scale/code writer and
  reader bases agree with the retained original formulas; each of the two K
  raw-code passes covers the same 8192 shared bytes. V's raw-code writers and
  readers each cover all 16384 tile bytes exactly once, with the original and
  native per-lane addresses equal. This closes the selected raw shared-address
  mapping only; emitted register contents/order, scale-matrix values, numerical
  outputs and performance remain unverified for this build.
  [Reproducer](../tools/verify_attention_kv8_transport.py),
  [receipt](benchmarks/2026-10-09/kv8-transport-address-proof.json).
- [x] Selected KV8 K/V MMA B inputs now have an exhaustive symbolic
  code-and-scale coordinate proof across the 128-lane tile. It propagates
  pinned Python `(key, dimension/group)` labels through both original-derived
  shared transports and the PTX `ldmatrix`/`stmatrix` fragment layouts into
  the native dequantization register pairs. All 16,384 K code, 2,048 K scale,
  16,384 V code and 16,384 V scale coordinates agree with the selected
  `dequant_group_8`/`_chunk` input geometry. This closes the source-level
  operand selection for that KV8 specialization; generated register values,
  FP32x2/BF16 arithmetic, faults and GPU numerical/performance parity are
  still open. [Reproducer](../tools/verify_attention_kv8_operands.py),
  [receipt](benchmarks/2026-10-09/kv8-mma-operand-coordinates.json).
- [x] Selected KV8 Q/P shared producer and MMA A-reader addresses now agree
  with the retained original `_chunks` PTX for all 128 lanes: 5,760 per-lane
  address checks, full Q writer coverage once and full Q/P reader coverage.
  The P `stmatrix.x4` row address also matches. This closes these address
  formulas only; P register payload, generated values, arithmetic, faults and
  throughput remain open. [Reproducer](../tools/verify_attention_kv8_qp_addresses.py),
  [receipt](benchmarks/2026-10-09/kv8-qp-shared-address-proof.json).
- [x] Selected KV8 Q/P MMA A-input coordinates now have a symbolic
  source/fragment check across all 128 lanes: 16,384 Q and 4,096 P register
  coordinates match the original logical matrices, including masked Q zeros.
  All 1,024 P BF16 cells are written exactly once through the documented
  `stmatrix.x4` distribution. The A K visits agree with the independently
  checked K/V B positions. GPU register bits, arithmetic, faults and
  performance remain open. [Reproducer](../tools/verify_attention_kv8_a_operands.py),
  [receipt](benchmarks/2026-10-09/kv8-mma-a-operand-coordinates.json).
- [x] The source-verified `464292c4` binary and pinned original each generated
  2048 identical IDs from the same physical 8192- and 65536-token prompts in
  one leased `.158` AR C1 campaign. The 8K native prefill was 2407 versus
  original 2227 tokens/s; at 64K it was 2349 versus 2487. Native decode was
  28.00/27.11 versus original 32.74/31.52 tokens/s. Native PLE was mapped RAM,
  original PLE was SSD. These single observations establish scoped output
  parity, but cannot qualify a storage-matched decode gap, intermediate
  numerical equality or repeatable performance.
  [Full receipt](benchmarks/2026-10-09/mlx-current-original-group-464292c4.json).
- [x] A public-prose generator using the pinned recipe, chat template and
  installed tokenizer prepared physical 131072 and 260095 IDs. Current-source
  LIE and pinned original generated 2048 identical IDs at each length. At
  128K, native/original prefill is 2138/2312 and decode 26.91/30.97 tokens/s;
  at 260095 it is 1740/2034 and 25.92/29.40. The first original near-256K
  arm exited 125 at the thermal supervisor's 5 C margin guard; a cooled retry
  exited 0 with 10 C minimum observed margin and full output equality. These
  are one-shot selected-path results with native mapped-RAM versus original SSD
  PLE, not storage-matched, intermediate numerical or repeatable throughput
  acceptance.
  [Long-context receipt](benchmarks/2026-10-09/mlx-current-original-long-464292c4.json).
- [ ] Run focused CTest plus ASan/UBSan for changed lifetime, parser and metrics
  boundaries after functional source closure. Old binaries and individual
  kernel results cannot qualify current source.
- [ ] Compare current-build intermediate State/logits and GPU faults on identical
  original/native prepared IDs and options. Current 8192/65536 full output IDs
  agree; the earlier scoped 131072 intermediate comparison applies only to its
  recorded source/input case. The recorded five-stream C1 8K/256 and 64K/256
  runs each pass all 692 raw fields and 256 output IDs on their captured build.
  A read-only current-source comparison on 2026-10-10 finds 62 hash differences
  among 732 common runtime files versus that build, so those receipts do not
  qualify the current worktree. The 64K runner also reused the 8K binary; both
  paths now transfer and build the complete current source before comparison.
  Other inputs, near-capacity context, fault
  injection and the distinct serial
  component comparison remain open. The
  [current serial observer](../tests/cuda_current_state_logits_capture.c)
  follows the C17 serial commit/GDN/sampler entries; the
  [original partner](../tools/tensorfold-v061/capture-original-current-state-logits.py)
  now explicitly selects upstream `streams=1, depth=0` and is only a serial
  component control, not the recipe's five-stream reference. Before that
  correction the new observer built and captured all 620 native fields at
  8K/256; the original arm exposed the mismatched five-stream path and no
  values were compared. No run of the corrected serial partner has occurred.
  The five-stream/collective observer covers the actual recipe for the two
  bounded 8K and 64K cases, not every source branch or context.
  The historical 128K observer remains unchanged.
  [Prior failed diagnostic](benchmarks/2026-10-09/mlx-c1-actual-executor-routing-r1.json),
  [8K collective result](benchmarks/2026-10-09/mlx-c1-collective-state-logits-r1.json),
  [64K collective result](benchmarks/2026-10-09/mlx-c1-collective-state-logits-64k-r1.json).
- [ ] After source and numerical gates, compare repeatable prefill and decode
  at physically occupied 8K, 16K, 32K, 64K, 128K and near-256K, plus
  applicable concurrency. The one-shot 131072/260095 runs above establish
  actual long-context execution but not variance or the missing 16K/32K
  points. The one current-source SSD-matched 8K observation above is a
  correctness control, not repeatable performance. A 1M CLI ceiling still
  requires separate model-capacity evidence.

No completion percentage can be inferred from source-file counts. The core
MLX AR path exists, and the recorded five-stream C1 build matched the patched
original at 8K/256 and 64K/256 State, logits, pending GDN rows and output IDs.
That build differs from the current source in 62 common runtime files, so
current-source numerical acceptance is still open. Broader fault cases and
repeatable matched performance acceptance also remain open. ModelOpt work below
is a separate optional model-family extension; no installed ModelOpt checkpoint
is identified on `.158`, so it does not replace or qualify the confirmed MLX
baseline.

## Separate ModelOpt TP1 text source work

Scope: TensorFold v0.6.1's ModelOpt source branches, one GPU, prepared
physical token IDs, serial text AR. The corresponding checkpoint identity is
not established; this is not the confirmed recipe baseline. MTP and vision
are owned by other forks.

- [x] C17 owner, complete CUDA text target and physical-token benchmark link.
- [x] Source wiring for mapped/SSD PLE, KV BF16/INT8/INT4 and opt-in FP8
  prompt/shared-MoE precision; ordinary serial decode selects eager forward.
- [ ] Finish a source-by-source correspondence ledger for the checkpoint's
  selected weight preparation, numerical dispatch and forward/commit/sampling
  order. The inspected forward/commit portion and its concrete prefill queue
  difference are recorded in [the TP1 ledger](MODELOPT-TP1-CORRESPONDENCE.md).
  The presence of code or a successful link does not close this item.
- [ ] Correct any remaining concrete mismatches found by that ledger. The
  ordinary full-keep prefill queue difference has a source correction with
  sticky GPU-fault validation, but CUDA compilation/execution is pending and
  the current review does not prove that no other mismatches remain.
- [ ] Run one grouped original/native comparison with identical prepared IDs,
  options and context: generated IDs plus intermediate State/logits at the
  first divergence. This has been postponed until the functional ledger closes.
- [ ] Then qualify optional precision/cache/storage branches and measure
  matched prefill/decode performance through the required long contexts.

Correction from the 2026-10-10 re-read of the pinned ModelOpt loader:
`weights.py::dense` selects block FP8 for E4M3 weights with
`.weight_scale_inv`, otherwise selects MXFP8 from U8 `.weight_scale`; its
unscaled plain branch accepts BF16/F16/F32. `load()` selects a block-FP8 head
when `lm_head.weight_scale_inv` exists, otherwise uses `weight_bf16()`.
Earlier text in this ledger that excluded those ModelOpt block-FP8 branches
was incorrect and is superseded by the existing
[ModelOpt correspondence ledger](MODELOPT-TP1-CORRESPONDENCE.md). The selected
checkpoint's header inventory remains unbound.

The optional ModelOpt benchmark exposes greedy TP1 serial inference. Full TensorFold
API coverage, collective serving, grammar artifact construction, MTP and
vision are separate from this baseline acceptance.

## ModelOpt SSD PLE selection in the actual client — source conversion, 2026-10-09

The pinned TensorFold `weights.py::ple_nvfp4` explicitly refuses
`--ple-on-ssd` for a ModelOpt checkpoint and uses mapped n-gram tables.
The native `--ple-on-ssd` route is an opt-in LIE extension requested for
shared cache/storage policy, not a source-identical TensorFold ModelOpt mode.
The ModelOpt C17 benchmark previously exposed only mapped
tables even though the shared SSD reader existed. `synapse-lie-bench
--backend modelopt --ple-on-ssd` now carries the choice through table planning,
deferred construction, cold startup, admission and JSONL metadata. The
selected path uses sixteen gather workers, omits mapped table pages from the
indexed capacity estimate, skips whole-table startup reads and page locks,
and leaves SSD off by default. Only mapped mode can be directly compared to
the pinned ModelOpt engine for 1:1 performance. The existing ModelOpt table APIs retain their
mapped default; new storage-selected variants and Model ABI 10 carry the
opt-in through the shared inference core. Strict local C17 syntax passed.
The dedicated `.158` incremental C17/CUDA link from commit `0d506d2e`
eventually exited 0 and produced remote-reported SHA-256
`7b13422c528274ca0c39fec484ce7f1fa90798b02f30446ec5fd3b63c9eb8647`.
The first leased attempt exited 125 after its 600-second timeout: archive
extraction invalidated many build timestamps and it stopped while compiling
an unchanged CUDA kernel. The second leased attempt resumed the object build
and exited 0 in 805.8 seconds; both actual results and logs are retained in
`evidence/modelopt-source-build-2026-10-09/`. No model was loaded or run, so
numerical and performance parity remain unqualified.

## Complete ModelOpt CUDA build — 2026-10-09

The dedicated `.158` Spark compiled and linked the full C17/CUDA
`synapse-lie-bench` target from the tracked source snapshot through commit
`c5a0f0dd`. The leased Makefiles job exited 0 and produced a 61,644,640-byte
binary with remote-reported SHA-256
`6a99d4439ea3a455f9dd2a602502e2d8ecf36f60737d62caf0de63f3b97a13b3`.
The first fresh configure attempt exited 1 because Ninja is absent on the
host; its failure log is retained. The successful job had 895 telemetry
samples, no recorded violations or GPU clients, and retired its child.
Both jobs' command logs, observations and actual exits are preserved under
local `evidence/modelopt-source-build-2026-10-09/`. This is compilation and
linkage evidence only: neither job loaded a model, executed inference, tested
numerical equality or measured throughput.

## ModelOpt optional FP8 prompt numerical path — source conversion, 2026-10-09

The precision selection also reaches shared MoE faces in decode windows.
Pinned `Buffers(prefill=False, moe_prefill=True)` still calls their prompt
arithmetic, and `Fp8BlockLinear.prefill`/`Mx8Linear.prefill` consult the same
process-wide FP8 choice. Decode scratch therefore reserves FP8 row buffers for
those faces while ordinary decode projections remain on their lane path. The
earlier resource selection incorrectly disabled FP8 for every decode window;
this source correction removes that algorithmic branch mismatch. CUDA output
equality for this branch remains unverified.
The capacity helper now charges both independent FP8 scratch allocations:
the admitted prompt chunk and the decode MoE rows. An FP8 opt-in with no FP8
faces adds no scratch. These are conservative source estimates, not measured
GPU memory fit.
The updated planner and client linked incrementally on `.158` from commit
`aba4f540` with exit 0; the job retired its child without running inference.

The pinned `qmm_prefill8w` CUDA device body is retained without numerical
edits behind a checked C17 ABI. A CUDA translation of `qmm.py::_quantize_rows`
produces its E4M3 fragment-ordered activations and F32 row scale; unused group
sums are omitted because the W8 kernel does not read them. Separate GPU
conversion materializes the original MXFP8 E8M0 powers of two or block-FP8
F32 scales into BF16 `[K/group,Npad]` input. The source preserves the original
group-32 MXFP8/64-input weight layout selector, three prompt tiles, and F32
accumulation/row-scale order. The numerical body is byte-identical to the
frozen upstream slice; the row quantizer and scale conversions still require
CUDA numerical comparison. The C17 face dispatcher now quantizes each prompt
input once per face and calls the pinned FP8 GEMM on MXFP8/block-FP8 runs;
plain BF16 runs and the original block-FP8 head `lane=True` stay on their
existing paths. Cold loading allocates the group scales only when opt-in is
selected, and the shared resource owner accounts for its GPU scratch. The
benchmark exposes `--prefill-fp8` and charges optional resident/scratch bytes
before context admission. The dedicated Spark CUDA build now links this path;
CUDA numerical/performance parity is not yet established.

## ModelOpt KV format admission — source conversion, 2026-10-09

The pinned Python cache accepts BF16, INT8 and INT4. The benchmark client now
exposes `--kv-bits 16|8|4` and uses that value in the original context/capacity
estimate. At the C State ABI it translates external BF16 `16` to the existing
internal `0` sentinel, while 8 and 4 pass through. Without the translation,
the default BF16 client would be rejected by `lie_cuda_qwen_slots_state_plan`
before inference. The ModelOpt resource and attention binders already forward
the internal selection to the CUDA cache implementation. This is source
wiring, not a numerical or memory-fit qualification for any format.

## ModelOpt MXFP8 prompt dispatch closure — source conversion, 2026-10-09

The complete ModelOpt text loader previously left every MXFP8 face's
`mx_prompt_fold` at zero, while prompt validation required a resolved value.
The cold weight-preparation owner now invokes the already ported GPU predicate
on each resident padded E8M0 scale array after packing it. The predicate
checks the same inclusive byte interval `[3,134]` as pinned
`Mx8Linear.prefill` and stores choice 1 (prompt GEMM) or 2 (lane GEMM) in the
face run before publishing the model. The temporary four-byte GPU result is
retired on the same queue. Python resolves this on first prefill; C resolves
it during cold preparation, before synthetic warm, so the numerical branch
and subsequent request path agree while startup timing differs. Strict C17
source syntax passes locally. CUDA build, output equality and matched
performance remain unverified.

## ModelOpt C17 benchmark client and reactive handoffs — source conversion, 2026-10-09

The CUDA benchmark executable now has `--backend modelopt`, a C17 client of
the shared ModelOpt runtime. It admits the pinned TP1 text weight estimate,
context geometry and optional idle prompt rows before borrowing the serial
consumer. It reads bounded physical token IDs, runs greedy text-only trials,
and emits JSONL plan, prefill, decode and exact output tokens. Its `--context`
path can request up to the checkpoint's native window when the estimate and
budget fit; it is not evidence that 256K or 1M fits or runs on the target.

The prefill chunk and decode graph warm controllers now cross host-only
handoffs in the same `advance()` call, instead of waiting for a nonexistent
completion notice. Startup similarly moves directly from graph capture to
synthetic prefill. Actual GPU frontiers still wait through the runtime's I/O
and CUDA completion descriptors. This corrects source-level reactive control;
no claim of GPU throughput improvement follows from it.

The bench client's component budgets are conservative envelopes around the
global queued allocator, not measured per-component peaks. Its current scope
is TP1 text serial, greedy, mapped tables and eager request decode. Prepared
grammar/probability request construction, MTP, vision, HTTP integration,
original-weight numerical equality, resource fit and matched performance
remain open. The later complete CUDA build above supersedes this entry's
original source-syntax-only evidence scope.

## ModelOpt shared client runtime — source conversion, 2026-10-09

The new C17 runtime owner composes a caller-admitted notified I/O queue,
queued CUDA allocator, ModelOpt model and serial consumer without HTTP or
benchmark types. After a non-ready startup or request transition, a client
can `poll` the I/O notice/watchdog and the model's CUDA completion
notice/watchdog, drain the I/O wake and advance the same inference state
machine. The CUDA bridge drains its own wake in `observe`. Ownership and
checked reverse teardown are shared with future clients. The benchmark client
above now supplies options and calls this runtime. No SDK or GPU execution is
asserted by this source block.

## ModelOpt header-only weight admission — source conversion, 2026-10-09

The C17 capacity planner now accepts a validated ModelOpt text catalogue and
applies the pinned TP1 `indexed_weights(world=1, mtp=False,
mapped_tables=True)` transform to its safetensors headers. It drops vision and
draft tensors, charges n-gram table bytes as mapped pages, applies the original
F32 casts and integer-code padding, and computes the same largest/layer-group
threefold staging estimate. The existing indexed geometry and shared binary
search feed the benchmark client's admission before cold load. No payload,
SDK or GPU measurement is used for the estimate.

## ModelOpt independent serial State — source conversion, 2026-10-09

Pinned `Engine.twin()` allocates an independent State only when the serial
path is first requested, while keeping the original weights and decode/prompt
Buffers shared. The C17 resource owner now reserves peak room for two States,
creates the serial State lazily on the same CUDA queue, and selects it only
between resource windows. The model owner gives serial requests their own
prefill and eager decode controllers, so a direct kept point and decode graph
remain bound to the primary State. Shared Buffers, numerical scratch and GPU
fault collection are reused sequentially. The serial controller returns to
the primary State after the final token is released. This preserves the
source ownership split; CUDA execution, memory fit, State isolation and
numerical/performance parity await the grouped qualification.

## ModelOpt warm sampling and serial twin dispatch — source conversion, 2026-10-09

Pinned `decode.py::warm` calls `prefill(..., sampling=None)` even when a later
request uses a non-greedy profile. The C17 warm controller now selects that
greedy profile before synthetic prefill and restores the model's default
after the completed State reset. Pinned `Engine.twin()` shares weights and
buffers but sets `graphs=None` for no-draft serial requests. The decode window
now carries an eager/graph choice: the serial controller selects eager CUDA
forward, while direct decode retains the original graph key path. ModelOpt
decode window ABI is 5. This corrects dispatch decisions in source; it does
not establish GPU graph/eager numerical equality or throughput parity.

## ModelOpt resumed reply controls — source conversion, 2026-10-09

Pinned `decode.py::prefill` accepts `constraint` and `probabilities` together
with a retained text point, resume and intermediate stop schedule. The C17
prefill API now carries prepared reply controls through fresh kept/stopped
prompts and same-State resumed prompts (with or without stops). The final
row still follows mask → sample → capture → grammar advance; earlier chunks
and snapshots retain their existing order. This removes a source-level bypass
that would otherwise drop reply controls on a cached prompt. The cache
manager and actual CUDA lifetime/numerical verification remain separate.
Top-level pinned `generate` still refuses simultaneous grammar and logprobs;
the serial request preserves that preflight.

## ModelOpt text reply grammar and logprob wiring — source conversion, 2026-10-09

The C17 serial request ABI 4 can now retain a prepared per-reply grammar and
CUDA mask, plus a probability collector and CUDA capture owner. Fresh text
prefill prepares the one-row grammar window after final prompt forward,
submits its mask before sampling, captures the chosen raw logprob while
logits remain borrowed, and then advances the grammar. Each serial decode
row follows mask → sample → capture → State commit → grammar advance before
the token is emitted. All GPU work uses the existing memory/completion queue;
direct prefill/decode callers must keep their prepared controls alive and
abort them on failure. Serial requests retain/release all four owners and
abort active controls on a poisoned close. The API currently requires a
caller-prepared mask/capture budget and text TP1 rows; it does not construct
grammar from an HTTP request. C17 syntax is the only local check. GPU
lifetime, masked logits/token/logprob equality and performance remain open.
The serial request follows pinned `generate` in refusing a simultaneous
structured constraint and logprob collector.

## ModelOpt request sampling profile — source conversion, 2026-10-09

Pinned `FlashNextEngine.generate` passes a sampling profile into both
`prefill` and `serial_decode` for each request. The C17 serial request ABI 4
now accepts the same per-request choice (or the model default), validates it
before GPU work, and reconfigures both idle sampler owners before prefill.
Each sampler retains its original dimensions and admitted resource budgets;
the unchanged-profile path keeps its existing allocations. A changed profile
closes the old sampler before creating the new one and poisons the consumer
if that rebuild fails. This closes a source-level control gap; it does not
qualify stochastic token equality, GPU lifetime, switch overhead or matched
throughput. Prepared grammar and raw-logprob owners were attached in the
subsequent source block above.

## ModelOpt graph replay binding — source conversion, 2026-10-09

The pinned Python `Graphs.forward` replays a captured key without rebuilding
the numerical layer descriptors. The C17 graph owner now retains bounded
bindings by `(rows, GDN parity)` for the active context bucket. A bucket
change binds once; subsequent matching replays reuse the original operand
descriptors while staging, fault sealing, sampling and commit remain outside
the graph. The binding storage is charged at graph creation. This removes one
known host-side O(layers) rebinding cost; C17 still validates the completed
fault/commit descriptors each round. No throughput gain or numerical equality
is claimed until the postponed CUDA qualification.

## ModelOpt serial callback stop — source conversion, 2026-10-09

The serial request can now stop immediately after the client takes a completed
token and before the next decode window starts. This matches the pinned
`serial_decode` `on_tokens` break point, including the first token after
prefill. The request can then release without computing another row. A stop
while a GPU window is in flight remains a separate cancellation contract.

## ModelOpt serial context limit — source conversion, 2026-10-09

The text serial request now applies the pinned `FlashNextEngine._limit` room
formula before prefill: `capacity - prompt_tokens - depth - 1`. A prompt with
no reply room is rejected, and a larger requested reply is capped to that
room. The limit uses the resource owner's capacity and configured depth, so
the reactive decode never starts a window beyond the admitted State.
As in Python's `max(1, min(max_tokens, room))`, a zero requested token count
still produces one token when room exists.

## ModelOpt decode graph warm — source conversion, 2026-10-09

The C17 startup warm now follows pinned `Graphs.warm`: for each recurrent
bank parity it stages zero-token decode windows from one row through the
configured maximum and runs the ordinary graph forward without sampling or
committing. Each completed window retires its flow frontier; one exclusive
State/resource ticket spans the full warm and retires after the original
HOST bank values are restored, before the synthetic prompt begins.
That prompt resets the GPU State before any client loan. Warm covers the
startup context bucket; higher context buckets retain their original
first-use capture. Graph and eager numerical equality, SDK compilation and
original-weight performance remain unverified.
The model readiness frontier now runs this graph warm and the synthetic
prompt automatically before exposing inference consumers.

## ModelOpt synthetic warm — source conversion, 2026-10-09

The C17 model owner now runs the original `decode.py::warm` text prompt on
demand: `min(prefill_rows + 19, capacity)` zero tokens, a kept point at
`max(1, length - 1)`, full first-token sampling, kept-point discard, and an
ordered State reset. Completion of that reset is observed through the existing
CUDA queue bridge before the owner admits a client. The warm controller holds
no new thread or stream. Graph warm and automatic startup selection were
added afterward; this is not yet a performance qualification.

## ModelOpt decode CUDA graphs — source conversion, 2026-10-09

The decode-only ModelOpt path now selects the pinned `Graphs.forward` key
`(rows, uniform GDN bank parity, min(capacity,max(8192,pow2(end))))`.
Staging stays on the shared compute queue. A new key runs the complete forward
eagerly, synchronizes through the existing graph context, captures only the
same numerical compute with the original thread-local/private-pool lifecycle,
then replays it. Existing keys replay directly. Sampling, accepted-prefix
commit and fault collection stay outside the graph. Graphs are enabled unless
the decode option explicitly disables them; graph metadata is charged before
the sampler is constructed. The source has no CUDA SDK compile, original-weight
execution or graph/eager numerical equality evidence yet. First-use capture
still has the original blocking barrier for keys outside the startup warm set.

## ModelOpt text kept point — source conversion, 2026-10-09

The new ModelOpt kept-point path follows pinned
`forward.py::_prefill_chain/cut_snapshot`, `decode.py::prefill_chunk` and
`state.py::snapshot/restore` for one text point. An interior chunk runs the
same front once, then two ordered GDN chain/back segments with the prefix
recurrent/conv snapshot between them. It leaves the original State bank
selected after the suffix, shifts the complete chunk into State.conv, clones
and shifts the PLE prefix tail before the main commit, and records the prefix
history. A point on a chunk boundary clones the selected recurrent bank,
conv and PLE tail after commit. Same-State resume restores bank 0 and the
retained HOST/DEVICE frontier before computing only the suffix. Attention
cache rows are deliberately not cloned; they must still reside in this State.
The owner now compares every retained prefix token exactly before a resume.
Its `stops` selector finds the next distinct in-range stop, truncates a chunk
at that boundary, gives an interior `keep_at` priority when that boundary
would otherwise coincide with a stop, and delivers each completed point to
a callback. A callback that keeps the point must enqueue its own copy on the
same CUDA queue before the owner's scratch can be reused. A resumed branch can
also schedule stops: it keeps the original retained point in a stable buffer
and uses a separate scratch for later callbacks.

The source is not qualified on CUDA. Durable multi-point prefix-cache
ownership, MTP tail/length, image rows, grammar and
probability capture remain separate. No performance comparison is justified
until the missing blocks and original-weight numerical checks are complete.

A shared C17 CUDA cache-prefix primitive now enqueues the original accepted
K/V, optional scales, index rows and `floor(position/index_ratio)` complete
pool rows between distinct States. The ModelOpt resource wrapper checks shared
model/allocator/queue identity and exclusive tickets, copies those rows, then
restores the retained State snapshot. This is a low-level source path; the
prefix-cache manager still has to own token identity, eviction, fault and
multi-point lifetime before it can admit a cross-request cache hit.

## ModelOpt serial autoregressive control — 2026-10-09

`lie_cuda_modelopt_serial` now composes the fresh prompt's first sampled token
with repeated one-row `serial_decode` windows. It uses the original pending
token, count bound and EOS check; each sampled token is copied out before its
decode result loan retires. A client `take` is required before the next window
is admitted, preserving LIE's inference backpressure. The original Python
sampling profile is the same across prompt and decode; request ABI 4 now
selects it before each prompt. The original Python implementation synchronizes
around wall-clock measurement; this C17 source does not provide that benchmark
timer. Prepared grammar masks and probability capture were attached in the
later source block above; in-flight cancellation and speculative MTP remain.
Numerical and performance parity are unqualified.

## ModelOpt fresh prompt control — 2026-10-09

The C17 `lie_cuda_modelopt_prefill` owner follows the fresh-text
`decode.py::prefill_begin/chunk/prefill` path: reset State in place, advance
through chunks of the admitted prompt width, request next-chunk mapped n-gram
rows using the history that the current chunk will leave, commit all current
rows, run the head only on the final chunk, and sample the first token at
position `len(prompt)`. It borrows the same exclusive resource ticket that
the decode owner now borrows per active window. The model owner creates both
consumers after CUDA initialization; current Model ABI 5 exposes them with
the serial request owner.

This entry records the earlier fresh-prompt slice. Interior `Cut`, stop-point
callback scheduling and one same-State resume are now connected in source as
described above. Durable multi-point cache ownership, MTP tail absorption,
vision rows, grammar masks and probability
capture are still absent. CUDA numerical parity is unverified.

## ModelOpt cold-to-decode ownership — 2026-10-09

`lie_cuda_modelopt_model` now owns the text TP1 startup sequence around the
existing pinned components. It opens each physical n-gram table binding from
the independently opened catalogue, creates the deferred mapped pipeline,
enables page startup, attaches it to the cold loader, and runs the original
weight-load order. Its C17 advance retires table reads before creating the
serial decode/prompt Buffers and State, optionally applies the original
post-State page-lock budget rule, and observes queued CUDA initialization
before constructing the shared serial sampler/decoder. Reverse-order checked
close retains live table or CUDA work for retry. The catalogue, generic CUDA
memory, direct I/O queue and wake are platform/core inputs; no HTTP object or
Python forward is part of this owner. Capacity selection, warm/graph capture,
prompt handling, MTP/vision and request routing are still separate. This is
source integration; no original-weight run or performance result exists.


## ModelOpt serial sampled window consumer — 2026-10-09

`lie_cuda_modelopt_decode` now joins the owned serial resources, reactive
forward flow and shared CUDA `sample_rows` profile for one text window. It
copies the pending token plus optional actual draft chain into stable HOST
storage, submits the CUDA forward with deferred commit, waits for its fault
seal, samples every row at `State.pos + 1 + row`, and keeps the root plus each
matching draft until the first mismatch or requested EOS stop. It then commits
that prefix and exposes the sampled tokens only after the second CUDA
completion. This follows the pinned `decode.py::serial_decode/mtp_decode`
ordering without a Python model forward or CPU neural calculation. The MTP
draft producer, grammar mask, log-prob capture, prompt first-token sampling,
client request loop and graph capture remain separate. The extra observed
commit frontier may affect latency versus the Python queueing schedule; no
performance parity is claimed before GPU measurement.


## ModelOpt sampled decode before State commit — 2026-10-09

Pinned `decode.py::serial_decode` calls `forward`, samples its logits, then
calls `commit(keep=1)`; speculative decoding likewise chooses a prefix only
after seeing the forward output. A serial decode window with `keep=0` now
stages and computes on CUDA, seals its device fault words, and exposes logits
after completion while leaving HOST State position/history/bank unchanged.
After the output borrower retires, `lie_cuda_modelopt_flow_commit(keep)` queues
the original accepted-prefix replay/window/history update and observes a
second CUDA completion before another window can start. A discarded decode
candidate leaves logical State unchanged. Prompt windows still require a
full-chunk commit because their GDN layer updates State during compute.
This restores the Python order for single-segment decode control; it does
not yet implement MTP verification, sampling, prompt cuts or multi-segment
windows. Strict local C17 syntax passed; CUDA numerical parity is untested.


## ModelOpt serial resource owner — 2026-10-09

`lie_cuda_modelopt_resources` now owns the storage needed by one original
serial TensorFold text State: decode Buffers with MoE prefill enabled, prompt
Buffers with the original default MoE choice, independent State, separate
mode-sized numerical scratch and one same-queue fault collector. Planning
adds their admitted device and pinned bytes before any allocation. A checked
exclusive ticket exposes the mutable HOST State bank/history and builds the
exact serial bind/commit/step descriptors from the owned views. The caller
still owns the cold weights, mapped-table pipeline, completion bridge and
tokens through actual retirement. The owner prepares GDN, window shift and
routed/NVFP4 expert launches once on its CUDA device. No GPU
model run has checked numerical or performance parity yet.


## ModelOpt reactive serial window control — 2026-10-09

`lie_cuda_modelopt_flow` now connects one owned-table row future to the
existing single-window stage/compute/commit entry. Start submits only the
original n-gram IDs to the bounded mapped-row pipeline; advance polls that
ticket and the pinned staging event without a blocking inference wait. It
then queues the complete CUDA path and status reduction, arms the shared
completion bridge, and reports output ready only after the completed status
word is zero. A fault poisons the flow, and checked close drains its own
partial queue before releasing borrowed metadata. The source follows the
same per-window order as pinned `forward.py`; it introduces no HTTP contract
or inference worker. The caller still owns the model, State, Buffers, scratch,
table pipeline, collector and completion resources. Multi-segment/mixed
windows, prompt kept-point cuts and runtime/serving integration remain open.
Local strict C17 syntax passed. No original-weight CUDA run was performed.

## ModelOpt completed fault boundary — 2026-10-09

The single-window submit path now requires a caller-owned, same-queue status
collector. Before staging, C17 builds and validates pinned descriptors for
embedding, every attached PLE stage, every attention branch, every decoder
MoE fault cell and optional multi-end gather. A prompt attention branch uses
its sticky tile fault word because its row scratch is reused at each tile.
After the original compute and accepted-prefix commit order, a generic CUDA
core kernel ORs those device status arrays, then copies one U32 to pinned
HOST storage. The owner must arm/observe a completion frontier and require
zero before publishing logits or State. Failure after any submission still
requires poison and drain. This diagnostic launch changes no model arithmetic.
The preflight rejects overlapping producer statuses: a later attention or
PLE layer cannot reset an earlier layer's fault before the final reduction.
The deliberate PLE upstream alias is represented by the previous MoE cell.
ModelOpt scratch ABI 4 now allocates one persistent status region for all PLE
and attention ordinals. The serial binder carves disjoint cells directly from
that region; the caller no longer needs to supply an unverified array of
fault spans. This resource is budgeted with numerical scratch and remains
borrowed through completion. Its rows are sized for the admitted window;
prompt attention reuses row scratch only within a single layer, where the
tile-control sticky cell retains faults from earlier tiles.
The same scratch owner now budgets full-window prompt GDN Q/K/V/gate/beta/Y
buffers once and reuses them across sequential linear layers. The serial
binder takes those spans from scratch and borrows the mutable HOST State.cur
for the original per-layer flip; it no longer needs a separate caller-defined
GDN work array. The serial resource owner now prepares the shift launch.
The model-independent C17 collector owner now provides its pinned descriptor
and result allocation plus DEVICE counterparts through the shared memory
queue. It is reusable by other executors; it does not itself observe
completion or publish a ModelOpt output.

The PLE upstream guard is now bound to the previous layer's distinct MoE
fault cell. At decoder layer zero, its standalone guard is reset on the
compute queue. This removes a stale or disconnected guard from the source
path. Generic collector descriptor storage is caller-owned and reusable
across future model executors; no HTTP or benchmark dependency is present.
Strict local C17 syntax passes. CUDA compilation, actual GPU completion,
original-weight numerical parity and performance remain unqualified.

## ModelOpt per-layer MoE fault retention — 2026-10-09

The original grouped-expert plan resets its 12-byte counts/status cell on
each MoE call. A single shared cell would therefore lose an earlier layer's
fault before the outer owner could inspect the completed forward. ModelOpt
scratch ABI 3 introduced a 16-byte-aligned cell per decoder layer, retained
in current ABI 4; both plain
and mixed-face MoE binders pass that layer's cell to the unchanged numerical
launches. Whole-chain validation rejects overlapping cells. This changes
only status storage, not expert arithmetic, launch count or Python layer
order. The single-window submit now queues collection of every cell; the
outer owner must observe and enforce its completed result. Strict local C17
syntax passes; CUDA behavior is unqualified.

## ModelOpt prompt attention tile context — 2026-10-09

Pinned `forward.py::attn_block` ignores the optional decode graph context for
a prompt. Its tile `r0` reads through `host_pos + r0 + n`. The serial C17
binder now takes the State's HOST start position and binds prompt attention
to `position + rows`, so each CUDA tile derives that exact end. Decode still
accepts an explicit context bucket; zero selects the actual window end.
The single-window submission checks that its commit State position is the
same position used to bind attention. This corrects source algorithm order;
numerical behavior has not yet been qualified on CUDA.

## ModelOpt single-window source submission — 2026-10-09

`lie_cuda_modelopt_step_submit` now joins the existing ModelOpt TP1 source
for one admitted serial text window. It binds the ordered decoder without
GPU work, checks the previous pinned staging event without waiting, copies
the token IDs and the cold-bound ready PLE result, records the staging event,
submits the complete CUDA numerical chain, then queues an optional known
accepted State commit and completed-status copy. A decode with keep=0
defers commit until after sampling. It returns a borrowed compute
descriptor for output retirement. Only the published single-PLE shape is admitted; the
table binding must be the same ordinal owned by the mapped pipeline.
`lie_cuda_modelopt_rows_gather/prefetch` derive the same n-gram IDs from the
State's I64 HOST history and the new I32 tokens, then submit those IDs to the
shared bounded table pipeline. The caller retains the ticket and observes its
result before step submission.

This submission entry does not create State/buffer/scratch/cold owners, drive
or observe reactive table tickets, decide speculative acceptance, inspect completed
device statuses or serve OpenAI requests. The accepted prefix must be known
before submission. `ready=0` means the previous pinned copy is still in
flight and no new work was submitted. Any later failure may leave partial
GPU work; the enclosing owner must poison and drain. Strict C17 syntax
passed; CUDA compilation and original-weight parity are still deferred.

## ModelOpt serial accepted-prefix commit source — 2026-10-09

`lie_cuda_modelopt_serial_commit_enqueue` follows the pinned Python
`forward.py::commit` for one already-submitted text segment. Decode replays
each GDN layer only for a shorter accepted prefix, flips its recurrent bank,
then submits the original all-layer convolution-window shift. Prompt GDN
already shifted and flipped each layer during compute and requires full-chunk
acceptance. Both modes shift PLE tail from the staged `ple_nrow` rows, update
HOST n-gram history in the original ascending-copy order, and queue a shared
GPU U32 State-position write. The physical State, compute and buffer loans
are checked before any queue submission.

This entry is not yet called by an outer ModelOpt owner. The caller must
retain all loans, check every device fault and poison State if any enqueue
step fails after prior submissions. Cache growth/publication, kept-point cuts,
multi-segment windows, MTP/vision and request integration remain separate.
Strict C17 syntax passed after one corrected State-capacity field error;
the CUDA scalar kernel and ModelOpt target have not been built or run.

## ModelOpt ordered TP1 serial binding source — 2026-10-09

`lie_cuda_modelopt_bind_serial_compute` now assembles every catalogue-ordered
ModelOpt text decoder layer into the existing C17 numerical chain for one
serial State/window. It binds the two resident HCs, an attached PLE with its
State tail and four fault words, the State's GDN or text-attention branch,
and the plain or mixed-face NVFP4 MoE. It then binds embedding and finish and
validates the entire array before publication. The routed-expert limit is
the pinned Python `Experts4` default of 0.0; the shared RoPE operand comes
from the same resident model. The caller supplies capacity-checked attention
and PLE status arrays, one queue, cache frontier/workspaces and State loans.

The serial prompt GDN now uses `front → chain → back`, shifts its own
convolution window from the projected rows before that buffer is reused by
another layer, and flips its State bank after shift submission. Decode still
leaves bank flip and accepted-prefix replay for the later commit. A bound
prompt descriptor cannot be replayed after that flip; the outer owner must
bind each window again, poison State on a partial queue error, and retire
device work before exposing it. This is one text segment with no interior
kept-point cut. It does not yet stage the selected windows, own the full
State/cache/fault lifecycle, implement decode accepted-prefix commit, or bind
a serving request. The local C17 syntax check is not CUDA compilation,
numerical equivalence or a performance result.

## ModelOpt token and n-gram row staging source — 2026-10-09

`lie_cuda_modelopt_stage_*` follows the pinned Python
`forward.py::stage/stage_ple_rows` copy sequence for a borrowed Qwen buffer
window. It polls the prior staged event rather than synchronizing the GPU,
copies I32 token IDs through pinned HOST storage, and maps a completed C17
reactive table-gather loan into the original affine4 triplet or BF16 row
buffer at the requested n-gram head-row offset. FP8 and NVFP4 rows arrive
already converted to BF16 by the original-format HostTable reader. Each
plane copies HOST-to-device on the same CUDA queue; `stage_finish` records
the event whose completion permits pinned-buffer reuse. Validation checks
the n-gram geometry, row layout and every HOST/device extent before writes.

The outer ModelOpt model owner has not yet selected windows, staged every
attached table, scheduled HOST copies off the reactor, or called `compute`
with owned State/cache descriptors.
Strict local C17 syntax passed with a CUDA API declaration stub. There is
no target CUDA build, numerical equality result or performance claim.

## ModelOpt mapped-table cold and reactive row path — 2026-10-09

The shared C17 PLE pipeline now accepts ordered ModelOpt table bindings as a
deferred mapped set. Its existing bounded I/O futures, worker admission,
per-shard gather, page prefetch, optional lock, completed-row loan and
retirement are reused without an MLX model-weight owner. It checks each table
against the ModelOpt catalogue's n-gram identity, format and row count.

The ModelOpt cold owner can attach that pipeline before loading. At each
original PLE loading point it passes the three already-retired GPU-to-HOST
hash vectors to the table binding, maps the table, reads optional scalars,
then starts page prefetch. Success seals startup only after the entire cold
resource chain retires; a failed load seals it as failed. The pipeline and
bindings remain caller-owned, and readiness still requires page-read
retirement. This removes the external mapped-table hook requirement for an
attached pipeline, while optional draft hooks remain independent.

The outer ModelOpt model owner still has to construct this set, admit a
request, compute n-gram IDs, stage gathered rows on the GPU, bind all State
and buffer loans, and inspect completed device faults. This is source-only:
strict C17 syntax passed using a local CUDA API declaration stub; no target
CUDA build, original-weight numerical result or benchmark was run.

## ModelOpt mapped n-gram table binding — 2026-10-09

The ModelOpt PLE catalogue can now bind its exact checkpoint shard names,
physical components and borrowed n-gram geometry to the shared C17 mapped
HostTable reader. The binding preserves affine4/BF16/FP8/NVFP4 row formats,
per-shard order and optional table scale indices. It owns only metadata and
affine shard views; ModelOpt retains ownership of the catalogue and n-gram
plan. The existing mapped reader performs the original component mapping,
page-range construction and selected-row conversion after the shipped hash
constants pass `check` or `check_views`.

The ModelOpt cold owner and reactive row pipeline do not yet create or consume
this binding; mapped table startup and sparse row staging remain an outer
integration task. Strict local C17 syntax passes. No CUDA compilation,
original-weight output or performance measurement is claimed.

## ModelOpt serial State GDN and dense attention — 2026-10-09

The serial decode GDN binder now selects the original State's per-linear
current/alternate recurrent banks, convolution history and four scratch
tensors, then joins them to the layer projection and resident ModelOpt
weights. It constructs a checked descriptor without advancing `State.cur` or
committing the convolution window. A no-cut prompt segment binds the same
State banks through the original front/chain/back numerical path, with
separate prompt-sized Q/K/V/gate/beta/Y and candidate convolution-tail loans.
It does not impose the State's decode-scratch row limit on a prompt chunk.
Interior
kept-point cuts and accepted State commit remain with the outer owner.

The serial text attention binder now maps the original State position and
six cache planes to the resident ModelOpt scales and global RoPE, shared
Buffers' Q/index/output arrays, and caller-owned device fault words. It
checks the attention layer index and cache bit format. Prompt windows use
the full-row output and tiled status control; decode uses the compact
scratch output. The caller still owns cache growth, frontier, status
allocation and completion. Image rotary history and multi-segment binding
remain separate work.

Attention ABI 2 separates the fixed `Buffers.AttnScratch` capacity from the
current physical State cache extent. The binder derives the latter from the
index-key cache plane; prep, QSA and attention use their existing storage
entries so keys/values/pool loans match that extent while scores and
partials retain fixed scratch strides. The logical context must fit the
physical cache. This matches the original State's incremental growth
contract without assuming the entire admitted window is allocated.

The original `AttnScratch` allocates no QSA score array at capacities of
2048 tokens or less and reserves only
`ceil(min(capacity,2051)/512)` partial chunks. ModelOpt attention now accepts
that absent score array, validates the dense status words and uses the
capacity-sized attention storage entry. Prompt windows write into the full
`Buffers.attn_o` result; decode borrows `AttnScratch.out`. It retains the original skip of
pool/score/select numerical launches below the QSA threshold. Larger
capacities keep the QSA path. This removes source-contract blockers; it does
not yet establish numerical parity or a complete outer model owner.

Strict local C17 syntax passed. CUDA compilation and original-weight
inference remain deferred until the full path is bound.

## ModelOpt decode with BF16 MoE pairs — 2026-10-09

Pinned TensorFold `decode.py` constructs its main decode `Buffers` with
`moe_prefill=True`. In `state.py` this selects BF16 MoE pair storage while
the surrounding GDN/attention and final head remain decode. The native
ModelOpt source previously required both modes to match, so it would reject
the original serial path. Scratch ABI 2 now records the independent effective
MoE mode, plans shared-output and face workspaces for that mode, and the MoE
binders use the buffer's `moe_prefill` for routed/shared launch and output
dtype. The deferred pending object records BF16 versus F32 pairs, and HC
writeback derives `y_f32` from that field rather than from the enclosing
forward mode. The next layer and final mixer permit the original decode
plus BF16-pairs combination.

This is source correspondence, not numerical or performance qualification.
Strict local C17 syntax passed; no model/GPU run was made.

## ModelOpt shared buffer binding source — 2026-10-09

The C17 binding source joins the already owned Qwen GPU buffer window and
ModelOpt numerical scratch on their identical compute queue. It constructs
validated BF16 embedding and HC arguments from the original tensor slots,
resident weights and F32 down/partial workspaces. Native faces borrow one
of two distinct scratch banks. Plain FP4 and mixed-face MoE binders join
the routed experts, shared gate/up, shared activation, shared down and
deferred pair output with prepared device launches. PLE binds the staged
affine4 or 16-bit table rows, resident BF16 key/value matrices, norms,
caller-owned State tail and distinct fault words. GDN and attention wrappers
join native input/output faces to supplied State/cache numerical descriptors
and the original shared projection/output slots. The final step selects
default, single or multiple prompt end rows, checks head output capacity,
and binds the final mixer and native face. It preserves the original
`finish` contract in which the last MoE pending writeback is supplied by the
complete compute chain. An assembler joins an already-bound ordered decoder
array with embedding and finish without a second whole-chain validation pass.
The scratch layout retains the admitted mode, row
window, max end count and compute major so callers cannot silently mix
incompatible resources. Mixed MXFP8 first-prompt folding must be resolved
before a face can validate.

This does not yet construct decoder GDN/attention State/cache descriptors,
stage IDs or n-gram rows, check completed GPU faults or
serve original-weight requests. Strict local C17 syntax passed; no CUDA
compilation, numerical comparison or performance result is claimed.

## ModelOpt numerical scratch owner — 2026-10-09

The existing Qwen `Buffers` and `State` constructors do not reject ModelOpt
metadata, but their BF16 `dn` tensor cannot hold the original ModelOpt BF16
HC's F32 down result. A new C17 ModelOpt supplement plans and owns that
result, separate down/up split-K partials, two disjoint shared-face banks,
device I64 prompt ends, selected BF16/F32 rows and embedding/gather status.
The two face banks satisfy the existing whole-MoE overlap checks for shared
gate/up and down; three independent arrays hold gate/up, activation and down
results. Earlier PLE key/value projections use separate bank partials.
The original ModelOpt NVFP4 shared width follows `moe_width`, as in pinned
`weights.py::moe_nvfp4`, not the MLX `shared_width` field. Mixed MXFP8 faces
reserve the lane fallback when the first-prompt exponent predicate is unknown.

The C17 size plan admits all requests before GPU allocation and returns
explicit bytes. The GPU owner uses the shared CUDA resident store for checked
cleanup. This is not yet a whole State/buffer binding or CUDA-qualified memory
fit; physical CUDA pool/context overhead is additional.

## ModelOpt text compute source — 2026-10-09

`lie_cuda_modelopt_compute_enqueue` submits the pinned TP1 text order for
one already-staged segment: BF16 token embedding, each catalogue-ordered
decoder with its attached PLE, then final writeback/mixer/head. The previous
MoE pair output is borrowed into the next layer's writeback; the last pair
feeds `finish`. Resident layer, PLE, embedding and tail pointers are checked
against the same cold-loaded catalogue. The embedding status is reset on the
creator's CUDA queue immediately before lookup. The caller must retain and
check all GPU status words after completion before publishing logits.

This composition does not yet own State/cache buffers, stage token/PLE rows,
bind serving requests, or handle image features and MTP. It is source-only:
strict local C17 syntax passed, while the CUDA targets and original-weight
outputs are unqualified.

## ModelOpt final mixer and head source — 2026-10-09

`lie_cuda_modelopt_finish_enqueue` copies the final residual streams, applies
the deferred guarded MoE writeback, selects the prompt's requested end rows,
runs the BF16 mixer readout and submits the prepared ModelOpt head face. Decode
uses all rows; a single prompt end follows the original row slice and PSS
copy; multiple ends use a reusable DEVICE I64 row gather for BF16 streams and
F32 PSS, then copy selected PSS into the leading rows. The gather preserves
raw element bits and leaves an invalid-index flag for the owner's completed
status check. `logits=0` still runs the mixer. No HOST row-by-row copy or
CPU neural arithmetic is introduced.

This remains unbound source: the complete outer State/buffer owner and PLE
table staging are absent. The new CUDA gather has not been compiled on the
target or compared numerically with TensorFold.

## ModelOpt single-segment decoder order — 2026-10-09

`lie_cuda_modelopt_layer_pre_moe_enqueue` now follows the pinned
`forward.py::_pre_moe` order on one CUDA stream. If PLE is attached it applies
the previous MoE writeback first, then runs the staged BF16 PLE, then the
mode-0 attention HC writeback. Otherwise the attention HC consumes the
previous deferred MoE directly. Attention HC readout precedes the selected
GDN/attention branch; that branch's BF16 result is written into the MLP HC,
then MLP HC readout supplies MoE input. `layer_forward_enqueue` appends the
original NVFP4 routed/shared MoE and returns its pair output, weights and
injection as a deferred mode-2 writeback. Resident weight pointers, stream,
rows and branch type are checked before submission; a device MoE fault word
guards the next writeback.

This composition covers one TP1 segment. The outer State/buffer owner,
multi-segment iteration, final mixer/head, PLE table staging and serving
binder remain open. Syntax validation is not CUDA compilation or numerical
parity evidence.

## ModelOpt cold-load resource owner — 2026-10-09

`lie_cuda_modelopt_cold` now owns the existing CUDA direct Reader, original
two-layer ReadAhead queue, creator/source pins, persistent GPU array store,
preparation scope and layer event window for the entire text load. It queues
current and next decoder groups separately, marks source shards for page
release, drops unused current results after layer submission, and admits
ModelOpt PLE table map/prefetch through an attached pipeline or external hooks. Checked close
retires preparation loans before joining readers and retiring resident GPU
arrays. The owner exposes completed source metadata only after a successful
load. No outer ModelOpt forward/serving binder uses it yet; the caller still
owns table binding/pipeline construction, and CUDA/numerical/performance parity
is unverified.

## Shared CUDA resident array owner — 2026-10-09

The new C17 store binds the existing CUDA memory queue to persistent model
weight arrays. Its allocate, original-loan take and temporary adopt callbacks
match the preparation contract without copying through HOST. A failed
allocation retains any published device pointer; checked close synchronizes,
retires every retained array and synchronizes again before unpinning. The
ModelOpt cold owner must still install the callbacks and bind Reader,
read-ahead and table maps. This is local source conversion, not a GPU or
numerical result.

## Shared CUDA direct Reader backend — 2026-10-09

A model-independent C17 owner now binds the existing original two-slot
`lie_direct_reader` algorithm to the creator's shared CUDA memory queue. It
retains per-slot CUDA events, pinned HOST allocations, blocking fallback
copies and checked drain/close semantics. This is the resource backend the
ModelOpt cold owner can use without borrowing the MLX weight store. The MLX
store still has its older private callbacks; replacement and CUDA parity
qualification are separate. Local syntax used declaration-only CUDA headers,
so no GPU upload or performance conclusion follows.

## ModelOpt complete text weight call order — 2026-10-09

The new `lie_cuda_modelopt_text_load` composition calls GPU norm
classification, embedding, each full decoder layer and attached PLE,
final mixer/head, optional draft hook and global RoPE in the pinned
`weights.py::load` order. PLE checks precede table mapping; optional table
scale reads precede prefetch; convolution/key/value/norm preparation follows.
Mandatory layer callbacks expose the original two-layer read-ahead boundary
and post-layer event/drop/release point to the owner that will supply the
actual Reader and persistent allocations. The composition records partial
progress for checked failure retirement and never claims that enqueued GPU
work is completed.

The shared C17 `qwen_weight_ahead` enumerator now accepts the ModelOpt text
catalogue directly. It retains checkpoint insertion order, excludes mapped
`.ngram_embedding.` table shards and queues current/next decoder groups as
independent original calls. A separately owned MTP successor is still absent.

The actual ModelOpt cold resource owner is still missing: no caller yet binds
these callbacks to Reader/ReadAhead, table mapping or persistent GPU storage,
and the serving catalogue still rejects ModelOpt. This is a coherent source
call graph, not a runnable whole model. Local strict C17 syntax passed; no
CUDA/model/performance qualification was run.

## ModelOpt attention branch forward source — 2026-10-09

The new C17 ModelOpt attention composition submits the prepared dense input
face, attention preparation, original QSA/attention sequence, gate and dense
output face on one CUDA stream. Decode uses one score/select/attention step;
prefill pools once and visits rows in the pinned `ATT_ROWS=256` windows, then
the gate and output face. Contexts at or below the 2048 QSA threshold skip
the QSA numerical launches and initialize only the LIE status buffers. The
same prepared F32 q/k/index scales and global RoPE loan feed the existing
attention kernels. This composition is for one sequence; the outer model
must bind each segment/cache and seal every candidate status before commit.

The existing attention numerical kernels are shared with the MLX route; the
ModelOpt projections retain their native BF16/MXFP8/block-FP8 face dispatch.
Strict local C17 syntax passes. CUDA build, numerical comparison and full
model service remain unverified.

## ModelOpt GDN branch forward source — 2026-10-09

The C17 `lie_cuda_modelopt_gdn_*` composition now submits a prepared
ModelOpt dense input face, the existing pinned DeltaNet GPU chain, then its
prepared output face for one segment. Its contract checks face widths,
parameter loans, stream and projection buffer identities. Decode uses the
serial GDN chain and leaves convolution-history shift to the later accepted
prefix commit; serial prefill shifts the State window from that layer's
projection before the buffer is reused and flips the State bank, preserving
`forward.py::gdn_block/_prefill_chain` order. Mixed MXFP8/block-FP8/BF16
faces retain their native numerical dispatch rather than a common BF16
dequantization.

The outer ModelOpt owner must still split and schedule segments, bind state
and call this composition. Strict C17 syntax passes, but the CUDA target and
numerical model output have not been compiled or qualified.

## ModelOpt PLE cold GPU source — 2026-10-09

The pinned `weights.py::ple_nvfp4` first checks three n-gram I64 vectors on
the GPU and compares each retired HOST copy with derived C17 hash metadata.
The new ModelOpt preparation entries perform that exact check before a table
owner may map shards. After table scalar reads and prefetch, they prepare the
convolution BF16 tensor, BF16 key/value matrices, and three F32 `cscale`
norms in original order. BF16 source tensors can transfer directly into the
persistent owner; F16/F32 conversion remains GPU work. Both optional n-gram
table scales have a GPU-to-HOST scalar path, with 1.0 for absent entries.

The outer ModelOpt owner must still map and stage the selected table rows,
call these entries in order, and bind the separate BF16 PLE forward. This block is
source-only: strict local C17 syntax passes with a declaration-only CUDA
stub, while CUDA compilation, numerical output and throughput remain open.

## ModelOpt BF16 PLE forward composition — 2026-10-09

`forward.py::ple_block` runs the selected-row embedding, BF16 key and value
projections, gate, then the convolution over each segment. The new
`lie_cuda_modelopt_ple_*` contract reuses the original PLE embed/gate/conv
GPU bodies and substitutes the pinned BF16 matmul for the two Q4 projections.
It admits the published 16-bit staged table rows and affine4 rows, checks
each BF16 split-K scratch loan and forbids cross-stage overlap except the
explicit in-place residual. The caller keeps segment-specific tail/state and
completion ownership; the outer ModelOpt model still has to assemble and call
this path. Strict C17 syntax passes. CUDA compilation, output comparison and
performance are unverified.

## ModelOpt global text weight phases — 2026-10-09

The C17 ModelOpt preparation scope now handles the global embedding before
the decoder loop and the final mixer/head after it. A BF16 embedding source
transfers its resident allocation directly when the native persistent owner
supports `take`, matching the original no-conversion `.to(BF16).contiguous()`
case; F16/F32 sources cast to BF16 on the GPU. The mixer uses the already
converted HC route, and the head uses the same plain or block-FP8 face
preparation as ordinary projections. The existing RoPE preparation remains a
separate call after any configured draft-head step, preserving its original
position rather than moving it ahead of MTP.

The complete outer ModelOpt owner must still call these phases around every
decoder layer and attached PLE. Source-only C17 syntax passed with a
declaration-only CUDA stub; no CUDA compilation, model output or performance
gate has run.

## ModelOpt norm convention GPU source — 2026-10-09

Before TensorFold loads any ModelOpt model weights, `norms_around_one` reads
the attention HC norm of each selected layer, casts it to F32, computes one
GPU mean, and retires that scalar to the host. The C17 ModelOpt calibration
now follows that sequence for BF16, F16 or F32 checkpoint norms and applies
the existing pinned median/fraction classifier. It uses the same creator
stream and checked GPU reduction policy as the qualified MLX calibration,
without changing that MLX path. The resulting scale/delta mode feeds the
new HC and attention resident preparation. No complete ModelOpt outer loader
calls it yet; local C17 syntax passed, while CUDA output parity is unverified.

## ModelOpt ordinary branch weight source — 2026-10-09

The existing `weights.py::face` GPU preparation is now exposed for every
ordinary ModelOpt projection, rather than only MoE shared experts. A C17
branch preparation follows the pinned single-rank loading order: GDN GPU
channels, input face, convolution BF16/index_select, A_log F32, dt_bias F32,
norm BF16, output face;
attention input face, output face, then q/k/index-q/index-k F32 `cscale`.
BF16/F16/F32 checkpoint parameters convert on the GPU. The prepared face
runs retain MXFP8, block-FP8 and BF16 storage instead of dequantizing all
linears to a common format.

The original GDN `conv.index_select` and its GPU channel construction are
now invoked by this ModelOpt branch preparation. The single-rank indices are
the identity, but the original GPU arange/add/cat/select operations still run
in the pinned cold-load order. The final convolution values are unchanged.
The outer ModelOpt model loader/forward still does not call this path. Local
strict C17 syntax passed with a declaration-only CUDA runtime stub; CUDA
compilation and model numerical/performance comparison remain unverified.

The decoder preparation now composes the same resident paths in
`weights.py::layer` order: attention HC, MLP HC, configured GDN/attention
branch, then plain or mixed-face MoE according to the bound shared weights.
Attached PLE loading remains the outer model owner's separate post-layer
phase. This composition does not yet admit a complete ModelOpt checkpoint.

## ModelOpt BF16 HC resident weight source — 2026-10-09

The C17 `lie_cuda_qwen_modelopt_hc_prepare` now follows
`weights.py::hc_nvfp4`: read BF16/F16/F32 down and optional injection,
convert each to BF16 on the GPU, stack their rows in checkpoint order, read
and convert the up projection, then read the norm and apply `cscale`.
The norm's `.float()` operation preserves F32 values and widens F16/BF16
without an intermediate BF16 round; delta mode performs the separate F32
`1.0 + value` operation. Persistent outputs use the existing resident CUDA
allocator and retain source/temporary loans until their stream work retires.
The no-injection mixer leaves stream count to the model config.

The loader has not yet been called by an outer ModelOpt model owner. Its
local C17 syntax was checked with a declaration-only CUDA runtime stub; this
does not compile the CUDA kernel or establish numerical parity.

## ModelOpt BF16 hyper-connection forward source — 2026-10-09

The C17 `lie_cuda_modelopt_hc_enqueue` composes the pinned
`forward.py::_readout_b16` operations in order: HC normalization, BF16 down
matmul with F32 output and ordered split-K reduction, HC activation/injection,
BF16 up matmul, and HC mix. It reuses the existing GPU glue kernels and the
separately translated BF16 matmul; no model arithmetic is moved to CPU. The
original BF16 down result stays F32 for both prefill and decode. The pending
branch writeback remains the existing separate HC operation.

This is a checked forward composition, not ModelOpt model admission. The
resident HC source loader above is separate and still needs outer layer
integration. GPU numerical comparison remains open. Local strict C17 syntax
passes; CUDA compilation was unavailable.

## ModelOpt mixed-face MoE and MXFP8 prefill dispatch — 2026-10-09

The C17 ModelOpt face MoE composition now follows the pinned
`nvfp4_moe.py::moe` stage order for a shared `Expert4` whose gate/up and down
are MXFP8 or mixed block-FP8/BF16 faces. Routed FP4 gate/up and down retain the
original grouped kernel; shared gate/up and down use their ordered face runs.
The shared SwiGLU operation and slot assignments remain between those stages.
For decode, the shared face returns BF16 and its assignment into the F32 pair
buffer widens each value, matching the original `Tensor.copy_` conversion.
Prompt pairs remain BF16.

`Mx8Linear.prefill` selects the pinned prompt GEMM at tile 4 only when every
E8M0 exponent byte in its padded scale array is in `[3,134]`; otherwise it
uses the lane GEMM. The C17 face dispatch now expresses that branch and
rejects prompt execution while the predicate is unresolved. A CUDA one-time
predicate reads the original tiled scale array on the creator stream and
publishes the choice after completion. The complete text loader now invokes
it during face preparation and retains that choice in the resident run, as
described above. The plain BF16 and block-FP8 face paths keep their dispatch.

These blocks are called by the complete ModelOpt text loader/forward source.
No CUDA compiler or leased GPU was used for this correction, so numerical
and performance parity remain unverified.

## NVFP4 grouped expert numerical source — 2026-10-09

The numerical body of pinned `cuda/nvfp4/experts.cu`, from `BLOCK4` through
`nvfp4_expert_kernel`, is now copied byte-for-byte into
`kernels/cuda/nvfp4_experts.cu`. Gate/up uses the original BF16x2 FP4 MMA,
per-16 E4M3 scales, per-expert F32 factors and SwiGLU epilogue; down retains
its F32 and BF16 epilogues. The C ABI borrows a shared GPU route plan and GPU
tensor spans, prepares the original occupancy bound on the creator's device,
then launches on the plan's stream. For prefill, the route plan explicitly uses
tile 16, matching `nvfp4/experts.py` rather than the older grouped BF16 tile
64. The kernel and its matrix arithmetic execute on CUDA; C17 owns validation
and scheduling.

The source comparison and strict C17 syntax check pass locally. The kernel is
not yet called by the ModelOpt model forward. CUDA compilation, output parity
and performance remain unverified; the local machine has no CUDA compiler.
The shared expert follows a different original path:
`families/qwen4_exp/cuda/nvfp4.py::_fp4mm` is a Triton BF16 dot over each
16-input FP4 block, followed by its block scale and ordered split-K reduction.
The CUDA `qmmf` and `prompt` ports serve `cuda/nvfp4/linear.py` and are not a
drop-in algorithmic replacement for this shared-expert path. That Triton
kernel and the outer ModelOpt dispatch still need conversion before 1:1
source closure can be claimed. The added CUDA shared-FP4 block below now
narrows that gap, but does not complete the forward.

## Shared FP4 Triton arithmetic translated to CUDA — 2026-10-09

The original `nvfp4.py::_fp4mm` consumes `[N/64,K/64,32,64]` packed
FP4 codes or `[N/64,K/64,64,64]` BF16 patterns. A CUDA translation now
preserves its BF16 dot over each 16-input block, FP32 block scale application,
shape-only split-K (including the three `SHAPES16` overrides), ordered F32
slice reduction and final BF16/F32 output. It also provides the shared
gate/up activation's intermediate BF16 SiLU rounding before multiplication.
The C17 contract describes GPU-resident loans and selects the original row
bucket, GPI, warp count and stage count. All matrix arithmetic remains on the
GPU. The translation uses CUDA shared-memory barriers rather than Triton's
asynchronous staging; this is a scheduling/performance difference, and the
numeric MMA/rounding correspondence requires a CUDA build and output check.

The plain BF16-shared ModelOpt MoE source composition below now calls this
target. MXFP8/block-FP8 shared faces and the outer ModelOpt model dispatch
remain open. Local strict C17 syntax passes; there is no CUDA compiler on
this machine and no GPU test was run.

## Plain ModelOpt NVFP4 MoE source composition — 2026-10-09

The C17 `lie_cuda_nvfp4_moe_pairs_enqueue` now follows
`nvfp4_moe.py::moe` on one creator-owned GPU stream: BF16 router matmul,
stable top-k, route plan with tile 16, routed NVFP4 gate/up, shared BF16-table
gate/up, intermediate BF16 SiLU activation, shared-slot copy, routed NVFP4
down, shared BF16-table down and shared-slot copy. It produces the original
pair outputs and router weights for the later HC write-back. The checked
contract ties every stage to the same plan, stream, shape and device and
rejects overlapping live GPU buffers. The router plan fault flag remains a
required completion check before results are published.

This source handles the plain BF16 shared-expert branch. It is not yet selected
by the ModelOpt model loader or outer forward, and does not handle mixed
MXFP8/block-FP8 faces. The shared FP4 CUDA translation still needs a build,
numerical check and staging-performance comparison before parity is claimed.

## ModelOpt mixed shared-face forward source — 2026-10-09

`lie_cuda_modelopt_face_enqueue` now consumes the prepared ordered `face`
runs. A plain BF16 run uses the existing original BF16 matmul; a pure MXFP8
run uses the pinned lane kernel's MXFP8 mode; a block-FP8 run uses its FP8G
mode with F32 per-64-input scales. When `Concat` has multiple runs, each
contiguous BF16 result is copied into its original output-column offset
before the next run. A single run writes directly to the final output. The
C17 contract checks run order, packed extents, workspaces and GPU loans;
all arithmetic and copies enqueue on the creator's CUDA stream.

This section describes the default BF16 precision path. The opt-in FP8
prompt staging path (`prefill8`) is now connected through the shared face
dispatcher as described above. Local strict C17 syntax passes; CUDA build,
numerical equality and performance are unverified.

## ModelOpt BF16 embedding source — 2026-10-09

The original `forward._embed` selects `exl3_mm.py::_embed` when the ModelOpt
embedding is one BF16 table. A CUDA translation now reads one device I32 token
ID per row, copies its BF16 table row and repeats it for each HC stream in
the same `[row,stream,dimension]` order. The C17 loan contract checks the
table/output extents. Invalid IDs set a device fault flag rather than
reading outside the table; the owner must zero and inspect that flag before
publishing output. The original valid-ID arithmetic is only a BF16 bit copy.

This primitive is not yet called by the outer ModelOpt forward. Local C17
syntax passes; CUDA build and model execution remain pending.

**Current source status:** the engine is not wholly 1:1. The
[remaining implementation gaps](#current-remaining-implementation-gaps--2026-10-08)
below distinguish actual missing/different paths from deferred validation and
intentional reactive ownership. The audit at `a3464f18` is followed by the
[G1–G3 source conversion](#ple-storage-and-segment-source-conversion--2026-10-09).
Those fixes, the [BF16 subset of G4](#bf16-ple-source-conversion--2026-10-09),
the [FP8/NVFP4 table conversion](#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09)
and the [G5 key-prefix increment](#checkpoint-key-prefix-source-conversion--2026-10-09)
are wired but unbuilt/untested. Neither throughput nor output
equality establishes implementation parity. Older unchecked lists in this
document are historical; they must not be read as a current missing-code list.

Retained KV8 integration evidence, 2026-10-08: the complete native benchmark builds
and executes the actual model. Corrected KV8 attention now matches every BF16
logit at the first three output positions of the retained 8k prompt. Full
2048-token output equality also passes on the uninstrumented engine at both
8192 and 65536 physical prompt tokens. Performance acceptance remains open:
the observed 8k decode gap is 10.7% (29.50 versus 33.03 tok/s), and the first
64k pair has a 5.0% prefill gap and 10.4% decode gap. The source-closure
checklists below retain their earlier chronology; current build/run evidence
supersedes compilation deferrals without inheriting unrun qualification gates.
[Current progress](PROGRESS.md#matched-nativeoriginal-ar-at-64k--2026-10-08).

## NVFP4/FP8 prompt GEMM source — 2026-10-09

The original `cuda/nvfp4/prompt.cu::prompt_kernel` handles BF16 prompt rows
against FP4, FP8 and MXFP8 weights, accumulates all K groups in one FP32
chain, and applies the tensor scale last. It has six original tile variants;
the selected `linear.py::_prompt` uses tile 4 by default. LIE now includes
that numerical kernel byte-for-byte, with a C17 shape/loan contract and a
Torch-free launch on the creator-owned stream. The contract retains the
original 128-row padded prompt-weight extent, BF16 row alignment and the
mode-specific block-scale bytes. The source-to-source comparison is exact for
the numerical region, while the wrapper has been replaced deliberately.

No model forward calls this target yet. `Fp8BlockLinear.prefill8` and the
opt-in FP8 prompt-glue path use additional `qmm_prefill8w` operations outside
this target. CUDA compilation, model numerical parity and matched performance
remain unverified.

## NVFP4/FP8 lane matmul source — 2026-10-09

The ModelOpt face audit corrected this target's C17 split-K policy:
`nvfp4/linear.py::_matmul` imports `cuda/kernels/qmm.py::split_k`
(64-input groups, target 192, at most eight slices). The earlier
group-32/target-160 rule belonged to a different Qwen affine4 path and could
change slice boundaries and F32 output. CUDA numerical parity remains open.

The numerical body of pinned `cuda/nvfp4/qmmf.cu` now lives in
`kernels/cuda/nvfp4_qmmf.cu` without its Torch/ATen launcher. Its BF16x2 FP4
and E4M3 reconstruction, 4-stage `cp.async` pipeline, 16-wide tensor-core
MMAs, per-16/per-32/per-64 scale application, cluster slice accumulation and
ordered noncluster F32 reduction are unchanged source. The
`stage_fp4_kernel` used by opt-in FP8 prefill is also unchanged source. A
local byte comparison found both numerical regions identical to the frozen
upstream pin. The C17 contract selects `cuda/kernels/qmm.py::split_k` from N/K, the
effective row bucket of the original launch, the SM90 cluster path for at
most eight K slices, and explicit F32 partial storage/reduction otherwise.
The C ABI borrows creator-owned GPU spans and one CUDA stream.

This does not yet wire the lane kernel into `forward._mm`, the shared expert,
or grouped MoE. The separate prompt GEMM is now source-ported above; opt-in FP8 prompt glue,
full loader and model dispatch remain. The local machine lacks a CUDA
compiler, so source identity and C17 syntax do not prove a CUDA build,
numerical equivalence or performance.

## ModelOpt mixed shared face source — 2026-10-09

The original `face` builds a `Concat` when an E4M3 block-FP8 projection
appears beside plain BF16 projections. It groups consecutive parts of the same
kind and preserves the output-row order. The C17 binder already records those
runs. The CUDA preparation owner now publishes one resident run per group:
fragment-order E4M3 plus F32 scale tiles for block-FP8; contiguous BF16 rows
for plain; one E4M3/E8M0 run for a pure MXFP8 face. Each run carries its
output-row offset and shape. The shared gate/up face and one-part down face
can therefore retain their original independent storage kinds without
converting FP8 to BF16. Router and routed expert preparation remain ordered
around these faces.

This is a weight representation and loading block. It does **not** execute
`Concat._run`, the MXFP8/block-FP8 lane matmul, grouped MoE or the outer
ModelOpt model loader. The loader may fetch and pack one completed run before
reading the next run, whereas Python forms the whole `got` list first; this
remaining cold-load scheduling difference is explicit rather than called
exact source-order parity. C17 syntax passed; no GPU/model/performance gate
ran.

## ModelOpt block-FP8 shared face source — 2026-10-09

For each shared projection with `weight_scale_inv`, the original `dense`
calls `Fp8BlockLinear.column_scales`: it casts `[ceil(N/128),K/128]` to F32,
repeats each output block 128 times, and repeats each input block twice into
64-input column scales. `face` concatenates those expanded rows beside the
E4M3 weight rows. `Fp8BlockLinear.from_rows` pads to 128 rows, permutes
weight bytes to the same fragment order as MXFP8, then tiles the F32 scales
to `[Npad/64,K/64,64]`, filling padded rows with exactly 1.0. The C-ABI
source now implements these two ordered stages for pure block-FP8 shared
gate/up and down faces on the pinned queue. Projection scale expansion happens
before the next projection is read, preserving the original `got` list order.

The later source increment above handles `Concat`'s block-FP8/BF16 run
representation but does not yet execute that forward, nor connect
the block-FP8 lane matmul, outer ModelOpt loader or grouped forward. Scale
payload conversion currently admits F32/F16/BF16 checkpoint tensors; other
`Tensor.float()` source dtypes still require a matching device cast. Local
C17 syntax passed; no CUDA compiler, model run or benchmark qualified it.

## ModelOpt MXFP8 shared face source — 2026-10-09

The original `face` branch reads each shared gate/up projection's E4M3
matrix and E8M0 `[N,K/32]` scale bytes, concatenates weight rows and scale
rows, then calls `Mx8Linear.from_checkpoint`. The C-ABI preparation now keeps
that source order on the pinned GPU queue. Its fragment kernel computes the
original `[Npad/64,K/64,8,32,2,8]` byte order using `fragment_index`'s lane,
half and byte mapping. Its scale kernel writes `[Npad/64,K/64,64,2]`, filling
padded rows with exponent 127; `Npad=ceil(N/128)*128`. Down is a one-part face.
The composed MXFP8 MoE weight route prepares router, shared face and routed
NVFP4 expert arrays in source order. No numeric dequantization or BF16
substitution is introduced in this route.

The subsequent source increment above covers pure block-scaled FP8 shared
faces. These arrays are not yet consumed by an outer ModelOpt loader
or the original MXFP8 lane matmul and grouped forward. C17 source syntax
passed locally; there was no CUDA build, model run or performance comparison.

## ModelOpt router and plain shared source — 2026-10-09

The source preparation now reproduces `weights.py::moe_nvfp4`'s single-rank
router construction and plain BF16 shared branch. The two raw router matrices
convert on the GPU to BF16 and concatenate as `[routed gate; shared gate]`.
Shared gate and up convert separately, concatenate in that order, and both
gate/up and down pass through `nvfp4.py::fp4_from_bf16`: their BF16 bit patterns
are permuted to `[N/64,K/64,64,64]` without quantization. The F32 scale grid
has `[K/16,N]` entries and the row scale has `[N]` entries, all exactly one.
The CUDA ABI owns no source or destination; the existing pinned preparation
scope owns the loans, retirements and failure drain. F16/F32 source casts use
device round-to-nearest BF16 before the bit permutation. The branch selected
by an E4M3 shared gate follows the separate MXFP8 preparation above when all
its parts are MXFP8. Its lane matmul remains to be connected.

The composed plain-MoE weight call follows the original router/shared-first
order. For each routed gate/up/down projection it reads all code tensors, all
block-scale tensors and all per-expert tensor scales before packing the three
projection grids. This corrects the previous source loader's interleaved
weight/scale reads and late scale reads. Neither
block is called by an outer ModelOpt cold loader or grouped forward, so this
is source conversion rather than a 1:1 executable engine. The installed MLX
affine4 model does not select this route. Local C17 syntax and diff checks
passed; CUDA build, numerical parity and performance checks remain deferred.

## ModelOpt config metadata source — 2026-10-09

`weight_types.Config.read` selects ModelOpt by `quant_method` and applies
defaults absent from the strict MLX fixture. The C17 parser now has a separate
ModelOpt metadata route: checkpoint `group_size` and `config_groups.group_0`
weight group, BF16 head geometry, original optional text defaults, sorted unique
PLE layer IDs, rope defaults and stop IDs. An absent `max_position_embeddings`
remains unspecified (`context=0`), rather than inventing a model limit. The
generation sidecar uses an optional pinned-index read; only `ENOENT` counts as
absent. The original MLX schema and affine4 binder remain separate. In this
checkpoint the catalogue returns `LIE_UNSUPPORTED` for ModelOpt instead of
misreading its BF16/FP8/NVFP4 tensors as affine4.

This does **not** admit ModelOpt inference. The config metadata does not bind
its linears, BF16 embedding/head or NVFP4 experts, and the standalone BF16
matmul below has no caller. MTP/vision ownership is separate; those paths are
not inferred from this metadata. Source syntax passed locally; focused parser
and sanitizer checks are deferred with the other source blocks under the user’s
instruction. No CUDA/model/performance run occurred.

## ModelOpt dense binding source — 2026-10-09

`qwen_dense_weights.c` mirrors the **whole-matrix, single-rank** part of
`weights.py::dense/face`. A pinned descriptor records the original weight and
optional scale tensors without reading payload. E4M3 with `weight_scale_inv`
selects 128x128-block FP8 and validates its grid; otherwise E4M3 requires U8
MXFP8 scales `[N,K/32]`. Plain BF16/F16/F32 weights retain the original
cast-to-BF16 obligation for the later loader. `face` keeps projection order,
adjacent block/BF16 runs and the original rejection of mixed MXFP8/other
storage. MXFP8 and block FP8 require the original K alignment.

This is **not yet connected** to the model catalogue, resident device weights
or `forward._mm`. The original TP row/column selections, physical transfers,
fragment/scale packing, FP8 kernels, FP4 experts, BF16 IO and output head,
and their dispatch still need conversion. It therefore changes no serving
capability or measured result. Strict local C17 syntax passed; model tests and
benchmarks remain deferred.

## ModelOpt NVFP4 expert source — 2026-10-09

`nvfp4_expert.c` ports the byte permutation in pinned
`tensorfold/cuda/nvfp4/experts.py::_pack` for the main routed experts. Each
32-output x 32-input block has 128 little-endian code words followed by 64
scale bytes (144 words). For code word `(gq,t,j)`, output row is `32*cb+8*j+gq`
and input column is `32*g+16*h+4*t+q`; its nibble slot is
`2*h+q/2+4*(q%2)`. Scale byte `(t,h,j,c)` reads row `32*cb+8*j+2*t+c` and
input 16-group `2*g+h`. These axes and the gate/up slot interleave follow the
original tensor reshapes and permutations; this code performs no dequantization.

`qwen_modelopt_moe_weights.c` binds the original per-expert U8 codes, E4M3
block scales and scalar `weight_scale_2` for gate/up/down, plus router and
shared gate. It chooses the original shared-expert route by the gate projection
dtype: E4M3 selects `face` for gate/up and down, while other dtypes preserve
the raw-to-BF16 path. The latter deliberately does not impose `dense` scale
semantics on its raw tensors. These are complete **single-rank metadata and
packing blocks**, not a resident CUDA weight path. The model catalogue still
returns `LIE_UNSUPPORTED` for ModelOpt; grouped CUDA execution, shared-expert
conversion, full loader and prompt/decode dispatch remain absent. MTP and
vision belong to the other fork. No model/GPU benchmark was run.

## ModelOpt text catalogue source — 2026-10-09

`qwen_modelopt_text_weights.c` joins the isolated metadata blocks into one
single-rank text-backbone catalogue, following the selected ModelOpt names in
`weights.py::load`: BF16-cast embedding, block-FP8 or plain head, non-injecting
global mixer, two injecting HC modules and one DeltaNet/attention face per
decoder, routed/shared MoE, then the configured PLE sources. The original
shared-expert gate dtype still controls its raw-BF16 versus FP8 `face` route.
For PLE, flat/nested shard names and the `open_table` format priority are
preserved; n-gram derived row count is checked without touching table payload.
All returned descriptors borrow the pinned index and are revoked on close.

This closes **source selection metadata only** for the ModelOpt text branch.
It does not reproduce the original payload read-ahead timing or layer upload
order, BF16 casts, fragment layouts, shared-expert FP4 conversion, MXFP8 and
block-FP8 kernels, grouped NVFP4 GPU execution or `forward._mm/_embed/moe_block`
dispatch. The main serving catalogue remains guarded by `LIE_UNSUPPORTED`.
Those are implementation gaps, not benchmark questions. MTP and vision remain
separately owned. No model, GPU or performance test ran for this increment.

## ModelOpt NVFP4 GPU pack source — 2026-10-09

The resident-weight CUDA library now exposes the original two operations for
main routed experts: pack each code/scale array to 144-word 32x32 blocks,
then stack gate and up as adjacent per-block slots. Down uses the one-matrix
pack. The CUDA kernel writes the same nibble and E4M3 scale permutation as
the pinned `cuda/nvfp4/experts.py::_pack`; the C17 contract checks full
`[E,N,K/2]`/`[E,N,K/16]` extents, grid dimensions, nonoverlap and the shared
compute-stream loan. The stack uses ordered device-to-device copies and
preserves the original pack-then-stack phase boundary. Per-expert global F32
scales remain a separate array, as in the original.

The kernel launch implementation differs from PyTorch's reshape/permute
lowering and has no generated-code or throughput correspondence claim. The
existing CUDA preparation owner now acquires every bound routed component,
copies each projection into expert-leading GPU arrays, packs gate and up
separately, interlaces their blocks, then packs down and publishes separate
F32 global-scale arrays. The later source increment above corrected the
checkpoint read order and added the router/plain shared route. No outer
ModelOpt cold loader calls this preparation yet; mixed block/BF16 forward, other
weight groups and grouped forward remain absent. C17 contract syntax passed
locally. The local compiler lacks CUDA
headers; a declaration-only API stub checked C syntax, not CUDA semantics.
CUDA compiler, model, numerical and performance gates remain deferred.

## ModelOpt BF16 matmul source port — 2026-10-09

The original `qwen4_exp/cuda/bf16.py` supplies the plain BF16 linear used by
`forward._mm` and the ModelOpt hyper-connection readout. New C17
`cuda_qwen_bf16_mm_contract.c` reproduces its shape-only split-K selection,
BK64/BN64 blocks, BM16/128 row choice, grid axes and F32 partial-buffer size.
The CUDA source follows its ordered K16 tensor-core accumulator steps within
each BK64 block, F32 slice output, separate slice-order F32 reduction and final
BF16/F32 boundary. Loans and stream remain caller-owned.

This is **not yet a model path**: the affine4-only catalogue, loader, config
admission and forward contracts do not select it. The original Triton matmul
uses three pipeline stages; this source uses shared WMMA staging with a block
barrier per BK64, so equal performance is unproven and may require a matching
pipelined lowering. Generated instructions, numerical equivalence, CUDA build,
memory fit and latency are unverified. ModelOpt's MXFP8/block-FP8 linears,
NVFP4 experts and BF16 IO still need their actual representation and dispatch.
The user requested completing source blocks before GPU/model benchmarks.

## Checkpoint key prefix source conversion — 2026-10-09

Original `weights.py::load` probes the two embedding keys separately. The
presence of `language_model.model.embed_tokens.weight` selects `prefix =
"language_model."`; the presence of `model.language_model.embed_tokens.weight`
selects `mbase = "model.language_model."`, otherwise `"model."`. Decoder
layers and the mixer use `prefix + mbase`; the MLX embedding uses `prefix +
"model.embed_tokens"`, and the head/MTP use `prefix` directly. C17
`qwen_weight_names.h` makes exactly those metadata decisions and the binders,
norm calibration, read-ahead and CUDA fallback planning consume them. The
independent choices are retained even if both probe keys are present.

This closes the hard-coded key-prefix part of G5 in source for the currently
admitted affine4/group32 loader. It does not admit ModelOpt: its BF16 embedding,
BF16/MXFP8/block-FP8 linears and NVFP4 experts still lack native representation
and dispatch. EXL3 is also absent. No build, tests, sanitizer, model load, GPU
run or performance comparison was performed for this source increment.

## FP8 and NVFP4 PLE table source conversion — 2026-10-09

This is another **source-only** G4 increment against the pinned, recipe-applied
TensorFold v0.6.1 tree. It carries the selected-row operations through the
actual C17 mapped owner, reactive current-gather pipeline and existing BF16
serial/collective GPU staging. It does not admit a complete ModelOpt checkpoint:
`ple_nvfp4` uses BF16 projections and the other model linears still need G5.

| Original `host_table.py` operation | Native source correspondence |
| --- | --- |
| `open_table` chooses `.scales`, F8 weight, `.weight_scale`, then BF16 | Per-shard format priority and homogeneous-shard validation; FP8 F8_E4M3 `[N,D]`, NVFP4 U8 `[N,D/2]` plus F8_E4M3 `[N,D/16]`. |
| `FP8Table` maps one encoded shard; builds 256-entry `bf16(e4m3(code) * float32(weight_scale))` LUT | One source mmap and one shard gather group; the C17 owner reads the optional scalar and builds the same round-to-nearest-even BF16 LUT, with E4M3 NaN codes forced to `0x7fc0`. |
| `NVFP4Table` maps code and block-scale shards; `_copy_rows` keeps pairs/order/duplicates | Separate component mappings, two-plane shard-group gather and same selected-row order; output is contiguous BF16 after low/high E2M1 unpack, per-16 E4M3 block scale, F32 global `weight_scale_2` and one final BF16 rounding. |
| `BF16Table`-derived `bits=16` and `stage_ple_rows` | Final rows enter existing `PLE_HV`/`PLE_V` branch, then the ABI3 BF16 embedding path with **unit GPU table scale**; FP8/NVFP4 scalars were already applied on host. |
| `NVFP4Table.lock()` returns false; `prefetch()` reads both component arrays | Cold startup page ranges follow component-major order; NVFP4 skips lock. Requested SSD still suppresses cold page reads/locks while effective row access remains mapped for these non-affine table encodings. |

The mapped plan charges physical gathered bytes and intermediate scratch
separately from final BF16 staging; `source_bytes` counts copied encoded rows,
`staged_bytes` counts BF16 output. `table_bits=16` names the **GPU representation**,
while `table_kind` identifies the stored format. Report fields distinguish BF16,
FP8 and NVFP4 counts. Format-specific scale metadata remains internal to the
mapped table owner and is not loaded again into the GPU embedding scale.

The subsequent scalar-source check found one format conversion omission: an
F8_E4M3 table-scale tensor was rejected at metadata binding, whereas original
`weights.py::table_scale` casts its one element to F32. The mapped FP8/NVFP4
table owner now admits that scalar dtype and uses the same E4M3 decoder used
for block scales before applying the existing finite-value guard. Affine4/BF16
table scales retain the original GPU pointwise copy and device-to-host scalar
read. That copy now has an E4M3FN-to-F32 source cast generated by the pinned
pointwise extractor. Finite E4M3 values map exactly to F32; NaN values reach
the existing finite-value rejection. The extractor records the added case
separately from its unchanged upstream DynamicCast body. This closes the
F8 scalar source dispatch for both table routes; CUDA compilation and actual
numeric acceptance remain deferred. The installed MLX checkpoint does not
select the FP8/NVFP4 table formats.

G4 remains partial because EXL3 table/codec dispatch is absent. G5 alternate
linears and complete checkpoint admission, and G6 TP2/broader geometry remain
open. The original ModelOpt `ple_nvfp4` additionally rejects `--ple-on-ssd`
and does not schedule the MLX table's cold prefetch; that model-level dispatch
belongs to G5. Numerical equivalence, lifetime checks, build, sanitizers and
GPU performance are deliberately deferred until the remaining source blocks
are complete. Neither a successful source read nor this mapping proves 1:1.
The [source receipt](benchmarks/2026-10-09/ple-fp8-nvfp4/checkpoint.json)
records the unchanged reference hashes, changed native files and deferred gates;
it is not runtime evidence.

### Parity gate for each benchmark model

The account must be closed for the **checkpoint and path being measured**.
For the installed single-Spark MLX affine4 model, G1–G3 source changes and
the selected HC/GDN/attention/MoE/PLE/State/rotary/numerical dispatch review
must first be built and qualified against the same original recipe and inputs.
The new FP8/NVFP4 table code is not selected by that model. An unchanged
FP8/NVFP4/EXL3/TP2 branch cannot explain a gap in its affine4 benchmark;
those branches require separate per-model acceptance before comparing their
own performance. This distinction does not waive the selected-path source,
correctness or lifetime gates.

The original EXL3 route is an entire alternate loader and executor dispatch,
not another `host_table.open_table` case. `cuda/exl3.py::load` binds a pack,
EXL3 matrices and routed experts, BF16 embedding/projections and the
`exl3_pack.NgramTable` codec; `forward._mm/_embed/ple_block/moe_block` select
its kernels. EXL3 table work therefore depends on G5's representation and
dispatch, rather than extending the mapped BF16/FP8/NVFP4 table owner alone.
The original rejects TP2 for EXL3, while MLX/ModelOpt TP2 remains G6. No
EXL3 source is claimed as converted here.

A [current source recheck](benchmarks/2026-10-09/selected-mlx-source-recheck.json)
binds the original and native serial/collective PLE forecast call sites to
their file hashes. Both sides derive the next-piece n-gram rows from history
extended by the current piece before the current forward; mapped RAM submits
no future read. This is call-site correspondence only, with no executed
overlap or timing claim. The same recheck records why the `tl.sin/tl.cos`
versus `sinf/cosf` binding remains a generated-code gate: the installed
trigonometric instruction, range handling and FTZ mode are not proved by the
source API names. A later [read-only original PTX inspection](benchmarks/2026-10-09/rope-original-ptx-readonly.json)
establishes libdevice `__nv_cosf`/`__nv_sinf` inlining with argument reduction
in cached SM121 `_attn_prep` and `_pool` specializations, with no direct
approximate trig instructions. Current native generated output and numerical
correspondence remain unaccepted. No source-only instruction substitution is
justified.

## BF16 PLE source conversion — 2026-10-09

This increment follows `462b96c2` and converts the BF16 table subset of G4.
It is source work only. It does not declare whole-family parity or numerical/
performance acceptance. The reference is the unchanged complete TensorFold
`17c73e18` import with its recorded official recipe patch already applied.

| Original operation | Actual native path | Preserved behavior |
| --- | --- | --- |
| `host_table.open_table/BF16Table.__init__` | `qwen_ple_weights.c::open/host_groups/host_create` | `.scales` first selects affine4; the BF16 alternative requires BF16 rank-2 weights and matching shard format/width/row totals. One component mmap per shard; shards sharing a file stay separate groups. No eager table conversion. |
| `BF16Table._where/gather/_copy_rows` | mapped owner → shared `row_gather.c` one-plane path | Global-to-shard/local indexing; ascending shard partitions; original selected order and duplicates; threshold 1024, up to `min(workers, rows_in_shard/512)` balanced pieces; temporary gather then scatter. |
| `forward.stage/stage_ple_rows` | serial and collective stage → `PLE_HV` → `PLE_V` | IDs first; one gather per stream segment; raw BF16 bits fill the HOST slice before the corresponding DEVICE copy; existing asynchronous current owner and checked cancellation/retirement. |
| `forward.ple_block` → `glue._ple_embed_bf16` | common collective/serial forward and graph descriptors → `ple.cu::embed_bf16` | One `(row,head)` program, eight masked groups of 32 values; unit scale copies BF16, optional F32 scale rounds to BF16; F32 group sums consume final rounded values before the same key/value projections. |
| `open_table` versus `engine/weights` requested SSD guards | per-table effective pipeline selection versus stored requested startup option | BF16 always maps and has no future lookup. A requested SSD flag still disables cold prefetch/lock even for BF16. These are separate original decisions. |

`lie_cuda_ple_args` is ABI3 and selects `table_bits=4/16` (zero keeps the
existing affine4 source initializer default). BF16 uses the first input span
and empty parameter spans. Every native object must rebuild; earlier binaries
cannot execute this descriptor. Shared C17 row/queue/resource/lifetime policy
is reused and no model-family serving controller is introduced. Extra native
shape/alias/file-identity/fault guards remain intentional and are not original
Python numerical operations.

The legacy pread-only gather refuses BF16; actual original serial/collective
clients use the mapped pipeline. Model configuration and non-table linears
still admit affine4/group32, so this source path can bind BF16 PLE tables within
that model contract, not an entirely BF16 checkpoint. FP8 and NVFP4 table
unpacking to BF16, EXL3, G5 and G6 remain open. The BF16 CUDA lowering preserves
source axes/rounding; correspondence with the original compiler's reduction
lowering remains part of the deferred numerical campaign, not a timing claim.

Prepared but **not executed**: single-plane gather thresholds/duplicates;
same-file BF16 shards and startup with/without requested SSD; no forecast;
borrowed-row close refusal; two-segment staging and cancellation; ABI2 rejection,
BF16 span/alias validation and report identity. GPU BF16 original/native
comparison, the grouped contract/sanitizer/build campaign and subsequent
matched performance runs remain deferred by owner instruction. No configure,
compilation, CPU/GPU test, model hash/conversion or benchmark ran here.
The [source receipt](benchmarks/2026-10-09/ple-bf16/checkpoint.json) records the
reference and changed-file identities; it is not test evidence.

## Implementation correspondence comes first

The owner reiterated on 2026-10-08 that algorithmic parity is established from
the implementations. Timings cannot establish it, and equal output sequences
or selected full logits only support their observed inputs and configurations.
The integrated AR path is operational; that is not a claim that every original
engine branch has been converted. Performance acceptance remains a later,
separate requirement.

For each actual native caller, compare the pinned original operation sequence,
reduction axes and order, precision/conversion boundaries, state updates, cache
encoding, dispatch conditions and launch parameters. Record intentional C17
reactive ownership and fault-guard additions separately. Resolve missing or
different inference operations directly; do not replace this comparison with
timing-led tuning, repeated model runs or an instruction-identity requirement.
The unbuilt attention barrier-folding experiment was withdrawn under this
priority; its barrier changes are absent from the KV4 conversion below.

### Current remaining implementation gaps — 2026-10-08

Initial reviewed native source: `a3464f18148f02774351cc36c753468734ffde16`.
The table includes subsequent source corrections for G1–G3; the original
audit receipt remains immutable and the linked follow-up records the delta.
Reference: the complete imported TensorFold `17c73e18` with the default official
recipe patch from `4c0dea8e` already applied. The reference manifest records the
patch and exact file hashes. This review covers the Qwen Flash Next inference
path, including optional branches in that family; it does not claim to audit
every model family in TensorFold. MTP/vision remain separately owned, and
HTTP/Jinja/tokenization are not inference conversion gaps.

#### Confirmed differences affecting the current family

| ID | Original implementation | Native implementation at this checkpoint | Status and scope |
| --- | --- | --- | --- |
| G1 | `host_table.open_table` selects mapped `HostTable` or `ReadAhead(SSDTable)` from `ssd`. The Python fallback in `ssd_table.py` distributes component-major runs over up to 16 executor tasks. Patched `SSDTable._gather_native` concatenates the same ≤1 MiB runs and calls `ssd_read.cpp` with `NATIVE_WORKERS=64`; `Pool::run` serializes batches, creates `min(run_count,64)-1` helpers before publishing the batch, and atomically claims every run. Thus 64 is the participant ceiling, including the caller. The recipe defaults `PLE_ON_SSD=1`. | `row_read.c` supplies the same byte sequence. The SSD PLE owner opens independent RANDOM descriptors; storage-selected pipeline planning, creation, cold startup and bench callers select it. The C SSD path serializes whole gathers, creates the required `min(run_count,workers)-1` helpers before publishing the batch, and drains every callback item regardless of batch length. SSD omits whole-table warmup, mapping and locks. | **Source wired, 2026-10-10; latest dispatch and stack-accounting correction unbuilt/untested.** This selects n-gram/PLE table storage, independently of KV storage. RAM results cannot qualify the SSD recipe. |
| G2 | `forward.read_ahead` calls only a table exposing `read_ahead`. Mapped `HostTable` exposes none, so RAM mode performs no future lookup. | Serial/collective/legacy-session future hashing and pipeline forecast admission now select SSD only. RAM current gathers retain asynchronous C17 completion; RAM `prefetch` is a no-op. | **Source wired, 2026-10-09; unbuilt/untested.** Existing bounded queues/owners remain intentional native resource work. No timing effect is inferred. |
| G3 | `forward.stage` uploads token IDs first, then gathers/copies PLE rows separately for each stream segment. `stage_ple_rows` fills all three HOST planes before enqueueing the three DEVICE copies. | Collective staging uploads IDs before its first gather, advances one segment at a time, fills all HOST planes and then issues the three copies at that segment's offsets. Public forecasts also retain separate stream keys. | **Source wired, 2026-10-09; unbuilt/untested.** Read-ahead/current loans and pinned segment slices survive asynchronous failure/cancellation. Dedicated serial C1 staging already had this order. |
| G4 | `open_table` also accepts BF16, FP8 and NVFP4 tables; `forward.ple_block/stage_ple_rows` selects BF16 rows (including host-dequantized formats) or EXL3 codec rows. | BF16, FP8 and NVFP4 selected-row table paths bind metadata, map/gather physical shards, and stage BF16 rows through serial/collective ABI3. FP8 LUT and NVFP4 unpack/scales are in the host owner. A separate ModelOpt BF16 PLE forward composition now queues embed, two BF16 projections, gate and conv, but the outer model does not select it. | **Partial source conversion, 2026-10-09; unbuilt/untested.** EXL3 codec and outer ModelOpt dispatch remain absent. |
| G5 | `weights.load` and `forward._mm/_embed/moe_block` dispatch ModelOpt NVFP4, BF16/MXFP8/block-FP8 linears and EXL3 packs as well as affine4/group32. Original loading also detects model key prefixes. | C17 selects ModelOpt text checkpoint sources as one catalogue (embedding/head, HC, branches, MoE and PLE). Resident GPU preparation includes PLE constant checks, table scalars and BF16/F32 projections/norms. Routed NVFP4 and shared plain/MXFP8/block-FP8/mixed faces have source-only preparation and partial forward compositions. The serving catalogue still rejects ModelOpt. | **ModelOpt source blocks only, 2026-10-09; model path unbuilt/untested.** Whole-model forward, remaining branch compositions and EXL3 remain unconverted. These are not missing arithmetic in the installed MLX checkpoint. |
| G6 | `engine.FlashNextEngine` has TP1/TP2 rank/communication branches; loading slices rank weights and `forward._gather` gathers ordered rank partials. Stage iterates attached PLE layers. | Actual serial admission requires at most one PLE layer and fixed attention geometry (24 query heads, 2 KV heads, head dimension 256, index 4x128/ratio4/budget2048). The collective contract is world1 and has no rank communicator. | **Narrower engine coverage.** Multi-request GPU batching exists; multi-GPU tensor parallelism and broader geometry are separate absent paths. The installed single-Spark geometry does not select them. |

Source anchors: [original table selection and read-ahead](../third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/host_table.py),
[original SSD gather](../third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/ssd_table.py),
[patched native SSD gather and worker loop](../third_party/tensorfold-path/src/tensorfold/families/qwen4_exp/cuda/ssd_read.cpp),
[original stage and forward dispatch](../third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py),
[native table pipeline](../src/models/qwen_ple_pipeline.c),
[serial staging](../src/cuda_qwen_serial.c),
[collective staging](../src/cuda_qwen_collective.c),
[PLE binding](../src/models/qwen_ple_weights.c),
[checkpoint admission](../src/models/qwen_mlx_config.c), and
[serial geometry admission](../src/cuda_qwen_serial_contract.c).
The [source receipt](benchmarks/2026-10-08/engine-source-gaps/checkpoint.json)
binds each finding to original/native file hashes and function/line anchors.

#### Present implementation versus remaining verification

The selected group32 QMM/expert numerical bodies have a direct source comparison;
their remaining differences are the documented fault guards/invalid-ID checks.
Selected HC decode/prefill dispatch, whole-piece QSA pool followed by 256-row
attention windows, short/long QSA selection, pending MoE writeback and final
prompt-row selection have source correspondence. KV4 and optional PLE scale
now have implementation bodies and actual caller wiring. None should be listed
as unimplemented merely because its validation is deferred.

There is still no complete signed-off operation/reduction/precision map for
every admitted branch. In particular, HC/attention Triton-to-CUDA translations
and rotary/normalization math retain open low-level correspondence items.
`rope_math.cuh` calls CUDA `sinf/cosf`; the reference expresses `tl.sin/tl.cos`.
That difference of API names alone is neither proof of equal lowering nor a
confirmed different algorithm. Compare the actual operations/lowering, not
timings, before closing those items. Exact SASS identity is not required.

Optional raw logprobs have a concrete C17 capture/collector and use unchanged
original LSE kernels through a compiled CUDA bundle. The C owner is present;
it is not a native numerical rewrite of those two Triton bodies. An admitted
bundle/artifact is still required to enable the path; the benchmark refuses it
when absent. Likewise, XGrammar source integration exists but the retained AR
build disables it. These are integration/artifact limits, not demonstrated
sampling-algorithm differences. They do not block ordinary prepared-ID AR.

Native guards, fault propagation, bounded loans, cancellation and nonblocking
completion are deliberate additional work. They preserve the required shared
C17 reactive engine and must remain visible in any later execution comparison;
they are not grounds for removing reactive ownership to imitate Python.

G1–G3 now have source corrections described below. G4–G6 remain explicit
broader-family limitations, rather than being silently included in an
installed-model 1:1 claim. The next source work covers remaining admitted
operation/reduction/precision correspondence and the unconverted family
branches. Benchmarks stay deferred until that implementation account is
resolved, followed by grouped correctness/numerical validation. No build,
test, benchmark or GPU work is performed for this source increment.

### PLE storage and segment source conversion — 2026-10-09

This follow-up converts the three operational gaps found by the implementation
audit. It uses the existing complete recipe-applied original source, without
modifying that reference or the installed model. The
[source receipt](benchmarks/2026-10-09/ple-storage-segments/checkpoint.json)
binds original/native file hashes; its directory location does not indicate
that a benchmark was run.

| Original operation | Actual native caller/body |
| --- | --- |
| `SSDTable._layout`: one buffered descriptor per first-seen file, Linux RANDOM advice | `lie_qwen_ple_ssd_create` groups shards by checkpoint file and `lie_weight_source_open_random` opens the pinned inode. No payload scan, table map or whole-table prefetch. |
| `np.unique(ids, return_inverse=True)` | Shared `row_read.c` sorts global `(shard,row)` selections, records unique rows and each original destination. Sorting implementation is C, with the same unique/order semantics. |
| Three `_reads` calls, component-major; file/physical-offset adjacency, maximum 1 MiB | `lie_row_read` builds separately bounded word/scale/bias runs, including physically adjacent rows spanning shard boundaries in the same file. |
| `batches=min(64,len(runs))`, dynamic `next.fetch_add`, `_fill` finishing short reads | One shared 64-participant SSD PLE pool (caller plus at most 63 helpers) dynamically claims runs; the checked buffered `pread` loop handles partial reads/EINTR and refuses EOF or changed file identity. |
| `out[inverse]` after every read batch retires | Caller scratch holds unique component bytes; inverse copies publish all requested rows/duplicates only after successful retirement. |
| `ReadAhead(SSDTable)` versus mapped `HostTable` | Additive pipeline storage selection preserves two-entry SSD read-ahead. RAM callers skip future hashing/submission; asynchronous current gathers remain. |
| SSD `prefetch()` returns immediately; no table `lock()` | Cold `PLE_MAP` opens descriptors after constant verification, optional scale retains its position, and `PLE` completes without page reads. Indexed capacity excludes table payload and lock is a no-op. |
| `forward.stage`: IDs upload before per-stream `stage_ple_rows` | Collective `gather` uploads IDs once, then obtains one segment. `stage` consumes that segment and admits its successor. The per-stream byte key matches its forecast. |
| Three HOST plane fills, then three DEVICE copies at `a0*heads` | Collective `stage` uses separate loops and immutable segment slices; the batch staging event follows its final segment. |

The shared C17 owner still supplies admission, immutable key copies, error
propagation, cancellation and nonblocking retirement. Decode/prefill roles
can retain independent pending I/O rather than blocking the inference owner;
this is intentional reactive scheduling, not a different row transform.
Partial SSD construction remains reachable by checked close. File identity
checks and bounded storage are native safeguards, separately identified from
the original byte algorithm. No CUDA numerical body changes in this increment.

The MLX benchmark now selects SSD PLE by default in original, collective and
serial flows; `--ple-on-ssd` keeps that choice explicit and `--ple-on-ram`
selects mapped RAM. SSD defaults to the native 64-participant pool; explicit 16 is
the Python-fallback comparison profile. Legacy eager flow retains mapped RAM.
The recipe wrapper defaults to SSD and explicitly fixes
`TENSORFOLD_PREFILL_ROWS=2048`; a future matching native run must verify SSD
storage in the JSONL plan and select `--chunk 2048`. Storage does not implicitly change chunk, sampling,
graphs, MTP, context or KV policy. JSON/reporting identifies the chosen storage,
forecast schedule and byte-accounting scope.

- [x] G1 original SSD byte algorithm, binding, cold path and actual client wiring.
- [x] G2 RAM/SSD forecast dispatch in serial, collective, legacy session and pipeline.
- [x] G3 per-segment gather and HOST/DEVICE staging order in collective source.
- [x] Prepare focused source fixtures for unique/duplicate bytes, file/shard
  adjacency, 1 MiB splits, dynamic 64-participant run assignment, failed-read drain, cold SSD startup,
  RAM no-forecast, segment copy order and cancellation, CLI/report identity.
- [ ] Compile and run grouped CTest/ASan/UBSan after functional source completion.
- [ ] Compare source-selected numerical frontiers with matched original settings.
- [ ] Resume matched benchmarks only after implementation and correctness gates.

This checklist closes implementation omissions in G1–G3, not their runtime
qualification and not the whole-engine parity goal. G4–G6, the remaining
low-level correspondence items and separately owned MTP/vision retain their
stated scope. No compiler, test, remote build, GPU job or performance run was
started for this increment.

### PLE table scale source conversion

Source comparison after `bbd09ed5` identifies and converts the optional scale
in the same affine4/group32 table path. The original implementation is
TensorFold `17c73e189f5e6a5304cda7ea37f086f9c49b4788`:

| Original operation | Native implementation |
| --- | --- |
| `weights.py::table_scale`, scalar `numel()==1`, missing -> 1 | `qwen_ple_weights.c` binds optional typed source metadata; accepts scalar or all-one shape. |
| `host_table.py::shard_keys` | Flat `shard_N.weight` preference, then nested `shards.N.weight`, independently for each shard. |
| `ple_layer/open_table`: check constants, map table, obtain scale, start prefetch | `cuda_qwen_weight_loading.c` orders `ple_check`, `PLE_MAP`, `ple_scale`, `PLE`; the pipeline keeps maps owned between the two notices. |
| `raw(name).float()` then HOST scalar | `cuda_qwen_weight_prepare.c` takes the original device source, selects unchanged pinned Copy/CUDALoops128x4 casting, and retires one F32 device-to-HOST read; F32 already aliases, missing field submits no work. |
| `forward.py::ple_block` passes `table.weight_scale` | Immutable PLE weight metadata feeds serial/collective and graph arguments. |
| `glue.py::_ple_embed` affine -> BF16 -> optional F32 multiply -> BF16 -> group sum | `ple.cu::embed` uses the same ordered operations for both stored vectors and the group-sum face; unit/nonunit template selection preserves the omitted unit operation. |

`lie_cuda_ple_args` is ABI2: callers explicitly supply the finite scale, with
1 for absence; zero is a valid value. LIE's finite checks, immutable guards,
borrow retention and checked close remain intentional execution safeguards.
The scalar HOST wait belongs to original cold loading, not token inference.
No new serving thread or scheduling layer is introduced. Legacy staging reads
the scalar directly; the actual native cold path performs the original GPU
conversion/read sequence. Other table encodings (BF16, FP8, NVFP4, EXL3) do not
become supported by this affine4 scale conversion.

- [x] Optional scalar source, exact operation order and actual caller wiring.
- [x] Original flat/nested shard selection and explicit unit specialization.
- [ ] Coherent build of this increment; prior KV4 build does not qualify it.
- [ ] Deferred CTest/ASan/UBSan for binding and mapped/copy failure lifetimes.
- [ ] Deferred original/native nonunit-scale rounding and typed scalar checks.
- [ ] Remaining whole-engine source comparison and later performance acceptance.

Existing fixtures are extended but unrun. The retained original PLE cubin is
SCALE=1 and now explicitly refuses use as a nonunit oracle. A matching original
capture is required for later nonunit numerical validation. Source regeneration
and `git diff --check` are source maintenance, not executed model validation.

### Four-bit KV source conversion

Checkpoint `c34f8abf` identified four-bit KV as an unconverted execution branch.
The current source supplies its numerical bodies and serial/collective wiring.
The integrated benchmark compiles and links on `.158`; KV4 numerical and
lifecycle checks remain deferred. The original v0.6.1 engine
implements four-bit KV alongside BF16 and int8.
Its `quant_groups_4` and `dequant_group_4` in
[`kvquant.py`](../third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/kvquant.py)
use H32, FP16 group scales, low-nibble-first packing, and
`(q - 7.5) * scale * 0.125` before BF16 conversion. Original attention and
preparation select this branch explicitly.

| Original implementation | Native source correspondence |
| --- | --- |
| `kvquant._quant_scale` / `quant_groups_4` | `kv_math.cuh::quant_scale/quant4`: existing five H32 stages, absmax plus `1e-10`, IEEE F32 reciprocal, ordered multiply/multiply/floor/add, clip to 0..15, adjacent low/high nibble packing and F16 scale conversion. |
| `glue._prep_row`, BITS4 | `attn_prep.cu::prep_row<4,MODE>` stores U8 `[capacity,2,128]` K/V with the original F16 `[capacity,2,8]` scales; Q keeps the existing H32/BF16 boundary. Scalar, guarded and multistream/storage entries select this specialization. |
| `kvquant.dequant_group_4` / `attention._chunk` | `attention.cu::quantized_code_inputs<true>` reads packed bytes and unpacks even/odd values in order; `dequant_pair<true>` subtracts 7.5, multiplies by the admitted F16 scale, multiplies by .125, then rounds to BF16 before the existing QK/PV operations. Dense/sparse IDs, tile/chunk order, softmax and merge stay. |
| `kvcache.KVCache` / `State` | C17 preparation/attention/State/cohort contracts admit bits 4 and its actual plane sizes. State growth, retention and accounting use 256 bytes per K or V row, 32 per scale plane and the existing index/pooled planes. Fixed state now zero-initializes the original KV/cache planes and allocates the two one-element F16 dummy scales for BF16, hidden from numerical views. |
| `kv_dtype=int4` client selection | `synapse-lie-bench --kv-bits 4` reaches session, dedicated serial and collective resource options without coercion to 8. CLI value 16 maps to the existing core BF16 value 0 on all three paths. |

The CUDA transport unpacks each four-bit code into a byte lane before reusing
the existing shared transpose and MMA operand mapping. This is native register
transport, not an int8 cache or requantization. The original arithmetic is
translated explicitly; original/native compiler layout and numerical acceptance
remain open. No change to guard/commit ordering or the shared C17 reactive owner
is introduced. The int8 recipe and its retained results remain separate.

- [x] Quantization, packing, preparation, attention and State/client source wiring.
- [x] Coherent native engine/benchmark build and link on `.158`, with independent
  source/binary identity and owned-job closure collection.
- [ ] Focused CTest/ASan/UBSan for changed admission/accounting.
- [ ] Original/native KV4 numerical, dense/sparse and lifecycle acceptance after
  implementation integration; the earlier KV8 results do not qualify KV4.
- [ ] Whole-engine implementation correspondence and later performance acceptance.

The [source/build receipt](benchmarks/2026-10-08/kv4-source/checkpoint.json)
records build `r18`, exit 0, and the new executable identity. No inference was
run with that executable, and it inherits no earlier numerical/performance
qualification. Source comparison, build success and runtime acceptance remain
distinct evidence.

## Current acceptance checklist

This list separates the integrated AR path from acceptance still required.
Earlier source-stage lists below retain their historical scope.

- [x] Complete native GPU loading and shared C17 serial engine/client integrate,
  build and execute the installed original model, without Python during requests.
- [x] Shared C17 reactive ownership remains in inference as well as client driving.
- [ ] Establish complete implementation correspondence with the pinned original,
  covering every in-scope inference branch and actual caller beyond the KV4
  mapping above. Runtime integration and numerical observations do not close
  this source-comparison item.
- [x] Both the 8192-input/2048-output and 65536-input/2048-output AR requests
  match all original generated IDs.
  The HC down register-transport observation also matches all BF16 logits at
  its first three 8k output positions; full logits were not captured at 64k.
- [ ] Close the measured decode and 64k prefill gaps against the original and
  establish repeatable performance; one faster observed 8k prefill is insufficient.
- [x] Execute one actual physical 131072-token and one 260095-token prompt
  against current native and pinned original, with all 2048 output IDs equal.
  These are single observations and do not establish intermediate numerical
  equality or repeatable timing.
- [ ] Complete the missing physical 16K/32K points and matched-storage repeats
  before assessing 1M. Logical State capacity or a CLI limit is not an
  executed prompt.
- [ ] Qualify remaining serial/collective branches, prefix reuse, pressure,
  cancellation/fault behavior and optional grammar/probability artifact paths.
  The current AR benchmark build has XGrammar disabled.

MTP and vision belong to the other forks. Native chat formatting/tokenization
and HTTP integration are separate client work, outside this prepared-ID engine
comparison. Source conversion is not a substitute for numerical or performance
acceptance across the remaining cases.

Inference conversion and native text serving are separate obligations. The
original/native inference comparison starts from identical prepared physical
token IDs: Jinja rendering, message normalization and complete prompt-tokenizer
encoding do not block that engine baseline. They remain native chat/HTTP client
work. Selected grammar/marker features still require their own actual artifacts.
The owner reiterated this priority on2026-10-08; remaining inference operations
and dispatch are completed before the postponed test campaign and frontend work.

## Conversion checklist, 2026-10-08

### Conversion closure priority

The owner identified excessive delay in the Python-to-C inference conversion.
Recent source-only audit checkpoints are not newly converted code blocks.
The implementation bodies and actual engine/benchmark source bindings listed
below are present. Checkpoint `18d03bbf` links the PLE correction; model
execution and parity remain unproven.

1. Freeze the original TensorFold/recipe baseline and implemented numerical
   bodies. Preserve operation order, precision, layouts, dispatch and the
   existing shared C17 reactive core. Correct only concrete missing operations
   or integration defects; defer additional refactoring and optimization.
2. One coherent engine/benchmark build/link passed for checkpoint `1d890e6a`,
   followed by an incremental PLE CUDA rebuild/link at `18d03bbf`. Do not substitute
   repeated open-ended source audits for the remaining functional closure.
   Frontend, Jinja and separately owned
   MTP/vision work do not block prepared-ID inference.
3. Keep tests postponed until functional integration is complete, then perform
   one grouped original/native correctness and matched PP/TG campaign under
   the existing ownership protocol. Do not resume per-block microbenchmarks
   or repeated baseline runs during source conversion.
4. Inspect generated PTX/SASS/resources during that validation when needed to
   explain numerical or performance differences. Exact binary instruction
   identity is not a prerequisite for finishing source conversion; original
   arithmetic/dispatch and real numerical/performance acceptance remain required.

Python already launches CUDA/Triton arithmetic. Changing the HOST language alone
does not establish equivalent or higher PP/TG. The full parity/performance goal
remains open; this priority correction makes no new qualification claim.

The first checklist records earlier selected C17 implementations and their
focused HOST controls at the recorded checkpoints. The new native cold-loader
selection below is source-only and does not inherit those test results.
Open qualification entries in that first list can have completed source bodies;
use the source conversion list below for the implementation status. The source
checkpoints did not establish a current build. Checkpoint `18d03bbf` linked
the benchmark after the PLE correction; tests and model execution remain postponed until
functional integration is complete.
These records do not establish current installed
CUDA SDK, original-weight numerical identity or matched performance. Numerical
CUDA/C++ ports remain isolated from C17 control; full CUDA removal is not claimed.

- [x] Shared engine/resource/State ownership and reactive scheduling, independent
  of HTTP and reusable by the benchmark and additional clients.
- [x] Original dedicated serial State, GDN chain/replay, main forward and
  accepted-prefix commit, with independent lazy AR twin and shared scratch.
- [x] Serial graph keys/buckets, capture/replay ownership and original warm/reset
  control; concrete Torch SDK capture/barrier equivalence remains below.
- [x] Original chunked prefill, kept State/Cut/snapshot/restore and four-prefix
  cache lookup/invalidation/marker control.
- [x] First-token sampling and complete AR/MTP outer loop, absorb/rewind/chained
  draft, accepted/returned/committed output order and final unused absorb timing.
- [x] Original request/draft configuration, depth0 load omission and effective
  loaded versus immutable checkpoint metadata.
- [x] Outer text weight-loading order: embedding, decoder with attached PLE,
  final mixer, head and optional MTP, with retained failed partial ownership.
- [x] Whole-table PLE startup: original 16 MiB/eight-reader page reads, all
  submitted work retired before State, conditional best-effort locks afterward.
- [x] Original Reader host/device byte flow: 64 MiB O_DIRECT, 4096 alignment,
  two pinned upload slots, alternating event reuse and EINVAL-only sticky
  buffered fallback. Actual embedding words/scales/biases select this path;
  native GPU preparation for remaining components is newly integrated below.
- [x] Serial client, raw original PP/TG reporting and CSV/plot export.
- [ ] Complete original weight ReadAhead: eight workers, 128 MiB runs/1 MiB
  gaps, current/next-layer queue, side-stream uploads, per-tensor GPU cuts,
  take/drop and completed-work retirement.
- [ ] Original GPU weight packing/stacking/tile preparation and two-layer
  event ring throughout cold loading.
- [ ] Exact fine-grained HC/GDN/MoE/PLE/MTP component loading/calibration order
  and FP64-to-F32 RoPE preparation before MTP loading.
- [x] Original `max(startup_peak,serving_peak)` capacity receipt and GB10
  idle prompt-workspace source formulas; physical allocation remains below.
- [ ] Equivalent installed separate-array mapping, actual startup/serving
  peaks and partial physical page-lock ownership.
- [ ] Current installed tokenizer/template-marker, generated Triton LSE and
  XGrammar artifact/version integration; source ports alone are insufficient.
- [ ] Whole current serial/collective State/logit/token parity, nonzero-
  temperature sampling, grammar/probability branches and pressure/fault cases
  on the original model and CUDA SDK.
- [ ] Matched repeated original/native cold/warm PP/TG performance, including
  the required long physical prompts and actual fit/quality boundaries.

Source-only ReadAhead/packing work now supplies eight per-run futures, original
insertion-order queue metadata, side-stream GPU cuts, shared native cached
stream/event retirement, typed whole-tensor projections, named/direct GPU
consumers and all typed component/decoder/MTP preparation bodies. Full-head
reread and original GPU draft-row selection source is present. Norm cast/add
and shared-router product/add preserve separate arithmetic stages. Complete
native loading/current-next/two-event selection is now connected in source;
Original fixed-parameter capacity formulas and native admission are now wired
in source; automatic idle prompt workspace is now connected; independent GPU
array/shared-frequency ownership is now wired to inference consumers. Original separate
table mapping and forward lock rollback are connected in source, unqualified.
Original GDN channel intermediates, GPU norm calibration,
global RoPE preparation and the shared two-event owner now have implementation
bodies; numerical, resource and launch equivalence is not established.
These bodies were compiled into the `18d03bbf` benchmark, but untested;
qualification entries above remain unchecked.
The owner requested postponing tests until the remaining
functional blocks are integrated. [Exact scope](CUDA-WEIGHT-READ-AHEAD.md).

### Source conversion and integration checklist

The following checks mean implementation bodies and source wiring are present
in this worktree. They are not build/test or original-model qualification. They complement
the actual-client checklist above; they do not replace its acceptance gates.
The historical entries below retain their status when written; references to
"uncompiled" predate the coherent `1d890e6a` benchmark link and later
`18d03bbf` PLE rebuild above. Those links do not qualify generated CUDA,
numerical behavior or model execution.

- [x] Original read-run grouping, eight independent worker futures, named
  take/drop and side-stream upload/cut implementation.
- [x] Shared native cached allocation, consumer record_stream retention and
  bounded reusable CUDA event ownership.
- [x] GPU fragment/tiled packing, complete expert packing and dimension3 stack.
- [x] HC input-fetch order and distinct norm cast/add operations.
- [x] Attention input stack, output fetch, four norms and output packing last.
- [x] MoE whole routed/shared projections, original expert packing order and
  separate shared-router F32 multiply/add/BF16 conversion.
- [x] PLE GPU-to-HOST constant checks, retained failed-copy buffers and
  conv-before-projection/norm preparation.
- [x] MTP norms-before-FC and decoder/mixer preparation composition.
- [x] Draft full-head reread, GPU row selection and packing implementation.
- [x] GDN original GPU channel intermediates and qkv/conv row selection,
  without a TP1 identity-copy shortcut.
- [x] GPU F32 cast/MeanOps calibration and original HOST threshold/median
  classification, selected by the native cold loader before timed embedding.
- [x] Global CPU F64-to-F32 RoPE preparation and retained blocking GPU upload;
  actual outer-phase binding is integrated; installed CPU pow remains to be accepted.
- [x] Shared two-layer compute event window and separate current/next original
  queue/run domains, with checked partial-event retirement.
- [x] Complete native loader and actual client source selection, current/next queue,
  two-layer events, unused-key dropping and shard/cache retirement.
- [x] Select original GPU norm calibration before timed loading and global
  CPU FP64-to-F32 RoPE after head/draft and before MTP in the complete loader.
- [x] Deferred PLE map/startup after GPU constant checks, retained failed source
  shutdown before worker joins/unpins, and shared notice lifetime through close.
- [x] Separate common/cold/serving admission scopes with phase maximum;
  cold estimates remain conservative all-read-run bounds, not original formulas.
- [x] Native HostTable separate shared words/scales/biases mappings per shard,
  first-use whole-file gather maps, original construction/startup array order,
  absolute pinned-file read offsets and complete mapping metadata admission.
- [x] Forward lock rollback/unlock with exact remaining interval and retained
  component mappings after failed retirement; physical OS acceptance is pending.
- [x] Shared original fixed-parameter peak-capacity/fit/receipt policy and Qwen
  world1 header/serial/indexed geometry, selected by native context admission
  and table-lock eligibility. Native context is logical and reserves depth+1
  physical slots; conservative owner bounds are reported separately.
- [x] Original automatic GB10 idle prompt workspace selection in shared C17
  metadata core, with explicit row overrides and actual native resource/prefill
  wiring. Baseline context and table-page choices are preserved; source only.
- [x] Independent persistent GPU matrix/parameter arrays at original loading
  operations, raw BF16 Reader-cut transfer without an extra copy, distinct norm
  stage acquisition/retirement and original router GPU cat.
- [x] One global resident frequency array shared by decoder/MTP attention and
  actual serial/replay/graph/collective parameter-consumer source bindings.
- [x] Original outer/context capture barriers, shared graph-private cached
  allocation domains, dedicated capture queue and main/MTP source selection,
  original instantiate/raw-graph lifetime and final warm synchronization.
- [ ] Installed capture/private-pool and allocation/launch acceptance.
- [x] Shared C17 original artifact input, actual model metadata/image digests,
  corrected original CUDA template reference and marker/TokenizerInfo/cubin
  source selection in real serial/collective clients. Preparation is unexecuted.
- [x] Engine graph metadata admission uses the actual `max(8,depth+1)` resource
  geometry, while explicit original startup warm stays at `depth+1`.
- [x] Original group32 prefill tile0..11 source dispatch and padded-column copy
  bounds, with unchanged selected tile0 and existing controls adapted but unrun.
- [x] QMM once-per-kernel dynamic shared-memory setup in the shared bounded C17
  core, borrowed from the CUDA memory parent by serial/twin/MTP/collective and
  shared-memory graphs. NULL standalone calls preserve per-call setup. Parent
  scoping and checked failure differ from upstream static state; unqualified.
- [ ] Installed setup identity/lifetime, warm/capture and extended ABI acceptance.
- [x] Shared C17 CUDA setter for QMM/router/grouped prefill and C17 grouped-expert
  preparation/admission/dispatch. Actual model constructors lend the existing
  parent registry; setter and decode-query envelope is now 81/128.
  Numerical kernels and public layouts stay. Eager/per-parent initialization
  remains an explicit difference; uncompiled/unrun.
- [x] Original grouped-decode capacity formula and exact 128-thread/zero-shared
  queries now use shared backend-neutral C17 result ownership. Repeated parent
  preparations skip SDK queries; private entry bytes are admitted upfront.
  Same kernels/grid and reactive ownership; NULL query behavior stays.
- [ ] Query parameter/result/alias/failure lifetime, changed metadata budget and
  actual SDK capacity/graph capture acceptance; builds/tests remain postponed.
- [x] Complete original v0.6.1 fragment helper body and selected group32 decode
  numerical source correspondence, including common LaneTile and original
  architecture branches. SM121 arithmetic is preserved; uncompiled/unqualified.
- [x] Separate HC original512/128 normalization and256/64 mix launch geometry,
  selected LOW320 vector4 activation, ordered SK32/stream specialization and
  group32 adjacent-four reduction source. Fused bodies stay; uncompiled/unqualified.
- [x] GDN serial chain/replay, F32 prefill and complete tree/multi-IO numerical
  body and original dispatch source review. Native guards/wrappers remain
  explicit additions; historical GPU results retain their recorded scope.
- [x] Selected MoE NE512/TOPK10 compile-time source loop and parallel weight
  normalization; standalone original512/128 combination with constant S11.
  Automatic shared model selection is present; new source is uncompiled/unrun.
- [x] Router source now selects original stages4/3, compiler-inferred WM1/WN4
  or WM2/WN2, three/two shared buffers and complete operand register tiles.
  Shared C17 opt-in ownership reaches actual serial/collective/graph callers;
  the extended MoE ABI and source are uncompiled/unqualified.
- [ ] Actual original/native router generated shared addresses, register packing,
  waits and instruction correspondence; grouped projection setup/dispatch
  installed acceptance. Cached original SM121 TTGIR/PTX now confirms the four
  selected shapes, warp grids, swizzle, x4 matrix-load type, wait-group constants
  and shared-byte declarations. A [source/ISA coordinate proof](benchmarks/2026-10-09/router-mma-coordinate-source-r1.json)
  covers native logical A/B operands and output cells; current native generated
  registers, addresses and async execution are still open.
- [x] Selected router D2560/NE513 compile-time parameters, compiler-inferred
  vec8/perPhase1/maxPhase8 shared swizzle and complete A/B x4 matrix-load source,
  with original operand register/MMA K order
  and unchanged staging/resource/reactive ownership. Generated acceptance stays
  open above; all builds/tests remain postponed.
- [x] Selected PLE heads16/DH160 word/layout flow, D2560/S4 gate constants and
  taps4/dilation3 vector convolution source; BF16 boundaries and separate tap
  multiply/add remain. Complete-head nonfinite rejection is an explicit guard
  change; source is uncompiled/unrun.
- [x] Attention BITS0/8 and rotary MODE constants, QSA pooling MODE and selected
  ratio4/top512/IDW2052 selection source dispatch, with existing stream/loan
  ownership and numerical geometry; uncompiled/unqualified.
- [x] Native serial storage selects the current shared attention body's BF16
  kWidth2 order used by multi; KV8 and historical standalone order stay.
- [x] QSA long-row histogram digit selection now uses the original parallel
  total/inclusive-prefix/max/above-count algorithm and full-position cutoff
  bytes. Common integer sum/prefix/max helpers use parallel cross-warp trees.
  Existing small/tiled launch policy, ordered listing, ties, tail and reactive
  ownership stay. Source is uncompiled/unrun; generated and numerical/resource/
  performance acceptance remains deferred.
- [x] Attention complete Q/K/P register inputs, BF16 Q/P matrix loads and V-before-QK
  sequence; BF16 storage/multi vec8 sectors, P matrix stores and transposed V
  loads. KV8/legacy retain packed order and complete V pairs. Same numerical
  MMA/softmax/rounding; source uncompiled/unrun.
- [x] Current BF16 global Q/K/V producers use original eight-channel vectors
  and warp+4*i rows; K conversion restores two N32 shared exchanges and x4
  reads. Softmax accumulator rescale precedes P store; denominator update
  follows PV. Earlier direct/register K interpretation corrected from PTX.
  Source is uncompiled/unrun; installed equivalence remains deferred.
- [x] KV8 complete raw scale/code conversion before final-register
  dequantization, original Q/P vector reads and packed FP32x2 arithmetic.
  P reuses retired raw space; packed BF16 probability conversion follows
  the original instructions. Source shared declarations decrease18432 bytes;
  no compiled allocation or performance gain is established. Source is
  uncompiled/unrun; historical BF16 standalone stays separate.
- [x] Actual serial-storage/multi shared merge source restores original
  eight-channel partial producers, independent metadata layout, paired F32
  accumulation, shared denominator conversion, explicit division and full KV8
  H32 shared/matrix/output stages. Existing four-warp grids and C17 reactive
  ownership stay. The later standalone merge change above reuses this body;
  both source changes remain uncompiled/unrun, with generated, numerical and
  performance acceptance deferred.
- [ ] Actual original/native attention matrix address/register/global/shared
  pipeline and footprint acceptance, including current serial/multi KV8
  specialization independently of the retained historical producer text. A
  [current KV8 PTX audit](benchmarks/2026-10-09/kv8-attention-ptx-f61688ac-r1.json)
  now confirms the selected matrix and packed-arithmetic instruction counts
  for the `f61688ac` build. The [subsequent one-file build](benchmarks/2026-10-09/kv8-attention-build-d3a15261-r2.json)
  retains these counts and removes one fault reduction in the selected entry.
  Generated address/register layout, dynamic instruction cost and numerical/
  performance acceptance remain open.
- [ ] Actual current serial compiler layout, generated instruction and numerical
  acceptance for the new PLE/attention source; historical component results do
  not qualify this checkpoint. The [edited KV8 native 8K request](benchmarks/2026-10-09/kv8-attention-native-equality-d3a15261-r1.json)
  now matches all 2048 retained original output IDs; this is one nominal
  whole-request point, not intermediate tensor/fault/long-context or generated
  resource/performance acceptance.
- [x] Shared preparation/pooling RoPE numerical helper with the existing F32
  position/frequency multiply, signed partner multiply, FMA and caller-owned
  BF16 boundary. Native math binding and reactive/resource ownership stay.
- [ ] Actual original/native trig flag, instruction, range and FTZ acceptance;
  cached original SM121 PTX proves libdevice sin/cos inlining for inspected
  preparation/pool specializations. The current `464292c4` native KV8/text
  preparation PTX matches the inspected libdevice coefficient family and
  normalization instruction classes, while its scalar layout differs from
  original packed F32x2. Full SASS dataflow and values remain unverified.
  [Generated-code receipt](benchmarks/2026-10-09/attn-prep-native-ptx-464292c4.json).
- [x] Complete original preparation/pooling partner producers: projected/cache
  rereads, ordered four-row partner mean and independent scale/BF16 boundaries
  before the existing shared RoPE helper. Native four/eight-channel vector
  inputs preserve aligned4 loans and score reduction/head order. Source is
  uncompiled/unrun; actual access widths, math/resources and model parity remain
  deferred. No throughput improvement is claimed.
- [x] Original embedding `[rows,D/32]` one-warp geometry and constant copy counts,
  selected D2560; unchanged affine4 FMA/BF16 and group fault contract.
- [x] Separate/fused HC writeback mode and selected D2560/S4/slots11/partial
  constants; ordered FMA/add/BF16, PSS and reactive ownership preserved. Mode0
  omits redundant exact-alias H stores; distinct HOUT still receives a copy.
- [x] RMS G2560/G10240 and stream-add D2560 constant source dispatch; original
  reduction/launch geometry retained. Attention gate source reviewed unchanged.
- [x] Complete selected RMS/add producers, paired F32 normalization, original
  packed BF16 addition and output; retained current original TTGIR/PTX guides
  this source. Separate HC four-channel producers preserve per-channel ordered
  slot/partial/stream math. Two-byte loans/odd RMS strides remain admitted.
  Generic/fused activation policy and shared C17 reactive ownership stay.
- [ ] Current embedding/HC/RMS generated-code and specialization numerical
  acceptance; all builds/tests remain deferred.
- [x] Original prefill HC MMA→BF16→blocked conversion before gate/mix, complete
  vector4 norm/optional-UP/MIXED producers and direct original grouped-layout
  sums. Selected stream/model constants, fused write/norm complete producers
  and decode down/up D2560/S4/LOW320/SK32/injection constants restored in source.
  Current shared arena declaration and C17 byte-check/fallback/reactive owners
  stay; source is uncompiled/unrun and generated/model acceptance remains open.
- [x] Complete original fused HC producer phases before branch/residual/scale
  consumers and before PSS/group reductions. Separate/fused HC outputs retain
  already rounded BF16 bits for raw stores and the same F32 reduction inputs.
  Retained original five-mode layouts and selected compiler-text passages guide
  this source; their slots9/parts3 fixture does not qualify current slots11/SK32.
- [x] Complete selected HC decode normalized vector4 and UP/NORMED producers,
  GPI2 group loops and retained raw BF16 mix-to-group transport. Original
  padded inverse/zero-XS semantics restored; C17 reactive ownership stays.
  Source is uncompiled/unrun; native packed/staged register mappings and
  generated/resource/math acceptance remain open.
- [x] Original eligible HC decode now selects resident tiled down/up words and
  unpadded group-major parameters in actual graph/serial/collective source.
  Raw adjacent-nibble MMA mapping replaces the cold fragment permutation;
  N324 parameter alignment/final mask follows the real stride. Original internal
  XS/UP remain internal; global NORM_SUMS/UP loans are empty in this branch.
  The appended HC source layout requires a coherent rebuild, still deferred.
- [x] Finish the selected-path numerical-operation and launch/source audit.
  The pinned-operation crosswalk and the 16/16 source-conversion gate connect
  cold load, prompt-only, decode-only and mixed callers to their C/CUDA owners,
  including selected dispatch, launch geometry, State frontiers and
  BF16/F32/quantization boundaries. Direct source review of the PLE n-gram,
  SSD row-gather and embed/gate/convolution paths found no remaining selected
  operation mismatch. Standalone unsummed/unknown-shape paths remain separate;
  generated-code, numerical, fault and performance acceptance stay open.
- [ ] Installed Triton LSE numerical integration acceptance. Tokenizer and
  XGrammar artifact acceptance are listed separately under native text work.
- [ ] Grouped HOST/sanitizer/CUDA/model correctness and matched performance
  acceptance, explicitly deferred until functional integration is complete.

### Remaining inference source work before the grouped test campaign

- [x] Current selected group32 QMM decode/prefill and expert helper/kernel/
  planner bodies reviewed directly against the pinned original. Remaining
  numerical-body differences are the explicit LIE fault guards/invalid-ID checks
  and provenance comments. Actual serial MoE-prefill binding, original tile
  choices and declared CUDA options are reviewed. This is source correspondence,
  not installed compiler, numerical or performance acceptance.
- [x] Selected HC decode tiled weight/parameter dataflow and actual inference
  binding, including omitted original internal-only global intermediates.
- [x] Selected HC decode complete normalized-input producers, rounded UP/
  NORMED producer phases, GPI2 loops and raw BF16 group conversion in source.
- [x] Complete raw-word/B/A producers before ordered HC dot consumers, N-first
  warp/register repetitions from the retained MMAv2 compiler reference, direct
  post-dot unpadded parameters and up/mix XS, and original launch coordinates.
  Native parameter/XS stage scratch is omitted; compiled acceptance stays open.
- [x] Selected HC direct-load ring now retains two original outer GPI2 pairs:
  four raw groups, consumption-time down H/SCALE normalization, explicit whole
  B/A register loans before slot reuse, g+4 prefetch and decreasing tail waits.
  Guarded/unguarded actual tiled launch wrappers select the paired executor,
  including one-row down and up/mix after the current source correction. The
  later input-class commits use constant original pair waits and masked tail
  commits rather than the earlier decreasing tail allowance.
- [x] Shared Triton-derived FP32 exp/full-div/sigmoid/SiLU source. Actual
  separate/fused/tiled HC uses the pinned lowering with original caller BF16
  boundaries; attention/PLE/router reuse the same helper. Original CUDA
  GDN/expert `expf` semantics remain. Source is uncompiled/unrun; installed
  generated-math and numerical/performance acceptance remains deferred.
- [x] Shared FP32 normalization bodies selected by HC/RMS, PLE, attention
  preparation and QSA pooling. FMA for pooling and separate division/addition
  for preparation, plus the other caller bindings, approximate-root FTZ
  binding and original reciprocal/BF16 positions remain
  explicit. Extraction adds no new operation/launch policy; generated-math
  correspondence and current model acceptance remain postponed.
- [ ] Finish original/native HC decode asynchronous and register-layout
  acceptance against the actual installed specialization. The current
  disassembly establishes matching static commit/wait and copy classes for
  down/upmix, including masked up/mix zero-fill, plus matching MMA counts.
  Dynamic paths, shared/register payloads and numerical values remain open.
  [Current receipt](benchmarks/2026-10-09/mlx-hc-upmix-zero-fill-47728279-r1.json).
- [x] The selected complete engine/benchmark target links at `a7a3a844` after
  the two HC headers changed from the previously linked `4f63be95` base.
  Original/native operation and dispatch correspondence still needs separate
  acceptance. Fix concrete missing bodies or bindings when found rather than
  repeat audits of already compared regions. Current checks do not certify
  every shape or generated instruction.

### Separate native text frontend work

These items are client integration and are excluded from inference conversion
completion on prepared physical token IDs. Jinja renders the chat prompt;
frontends expose requests and replies. Neither performs the GPU model forward.

- [x] Shared C17 original prompt-message normalization, leading instruction
  merge, late role mapping, text/visual-part guards and caller-preserving metadata
  projections; tool-argument object conversion follows message normalization.
  Exact sentinel probe body is present; actual template/client selection remains.
- [x] Existing native JSON syntax/Unicode/duplicate/numeric reader and serializer
  extracted into a shared C17 component used by grammar and prompt-message input.
  Original grammar capacity/precedence stays; new source is uncompiled/unrun.
- [x] Shared C17 BPE/ByteLevel output-decoder bodies, actual metadata reader,
  added-ID precedence/unknown-ID omission, whole-token fallback and joined
  UTF8 replacement. Per-decode complete byte production, explicit raw workspace,
  counted NUL support and core-only binding are present;
  source is uncompiled/unselected and not actual tokenizer/model acceptance.
- [x] Original StreamDecoder shared before/after windows, explicit EOS filtering,
  Unicode character comparison/suffix slicing, replacement withholding and final
  snapshot bodies. Original physical-tail StopStrings and full/partial visibility
  bodies use the shared decoder. Fixed ownership/no hot allocation; uncompiled/unrun.
- [ ] Connect actual tokenizer/output consumers, every-token stop checks and
  reply serialization to these shared text bodies.
- [ ] Installed tokenizer and XGrammar artifact integration acceptance for
  text/grammar clients; this does not block the prepared-ID engine baseline.
- [ ] Complete a shared native text frontend and original-model client/HTTP
  integration. The benchmark's physical-token-ID path still relies on external
  original rendering/tokenization; artifact input bindings alone do not finish
  this frontend. This separate client obligation does not block engine conversion
  or the later same-token-ID inference comparison.

Installed artifact/SDK/private-pool acceptance and numerical/resource/fault/
performance checks follow inference functional completion. They remain postponed; they
are not prerequisites for continuing the source conversion. MTP and vision
integration belongs to the separate forks and does not close these text gates.

[Original artifact ownership and exact remaining scope](ORIGINAL-ARTIFACTS.md).
[Shared native output decoding and remaining frontend work](TOKENIZER-DECODE-SOURCE.md).
[Original streaming and stopping source](TOKENIZER-STREAM-SOURCE.md).
[Original prompt normalization and shared JSON source](PROMPT-MESSAGES-SOURCE.md).
[Reviewed source correspondence and remaining audit](ORIGINAL-SERIAL-SOURCE-AUDIT.md).
[Current original prefill variants](CUDA-QMM-PREFILL-V061.md).
[Shared kernel setup ownership](KERNEL-SETUP.md).
[Current decode and complete shared helpers](CUDA-QMM-DECODE-V061.md).
[Current separate HC geometry](CUDA-HC.md).
[Complete HC/RMS/add producers and deferred acceptance](CUDA-HC-RMS-PRODUCERS-SOURCE.md).
[Complete fused HC source and remaining generated gates](CUDA-HC-FUSED-SOURCE.md).
[Complete HC producer phases and BF16 retention](CUDA-HC-PHASES-SOURCE.md).
[Complete HC decode producers and remaining mappings](CUDA-HC-DECODE-PRODUCERS-SOURCE.md).
[Selected original tiled HC decode and internal-only intermediates](CUDA-HC-DECODE-TILED-SOURCE.md).
[Complete HC operands and remaining outer-loop staging](CUDA-HC-DECODE-STAGING-SOURCE.md).
[Paired raw HC input prefetch and remaining installed acceptance](CUDA-HC-DECODE-PAIRED-SOURCE.md).
[Shared FP32 math and preserved original CUDA operations](CUDA-TRITON-F32-SOURCE.md).
[Current selected QMM/expert numerical bodies and forward binding review](CUDA-QMM-EXPERT-SOURCE-AUDIT.md).
[Current selected MoE source](CUDA-MOE.md).
[Current router source mapping and remaining generated-code gates](CUDA-ROUTER-PIPELINE.md).
[Current PLE and attention source constants and remaining gates](CUDA-PLE-ATTN-SOURCE.md).
[Current shared RoPE numerical source and compiler boundary](CUDA-ROPE-SOURCE.md).
[Current embedding, HC residual and RMS source constants](CUDA-EMBEDDING-HC-SOURCE.md).

Grammar, probability capture, sampling/reduction and copy-drafting source
ports are present in the shared implementation and selected request path;
their complete installed numerical/artifact acceptance stays unchecked above.
Historical C1/C2 GPU matches qualify only their recorded source/input branches.
Vision remains with its separate fork and requires separate integration.
See [resident array ownership](CUDA-RESIDENT-ARRAYS.md),
[the current loading contract](CUDA-SERIAL-LOADING.md),
[serial client acceptance](CUDA-SERIAL-BENCH.md) and
[historical GPU observations](CUDA-QWEN-COLLECTIVE.md).

## Current selected C17 startup/request path

The SDK serial client source now connects native GPU cold startup to the shared
C17 startup/request/decode path: complete Reader/ReadAhead/preparation and table
startup, then read/reader retirement, State, conditional locks and graphs/warm.
The new path has not been compiled or tested; earlier HOST/ASan controls qualify
their historical source scopes only. Separate component-map/lock source is
selected but physical OS acceptance remains. Fixed-parameter capacity source
is selected; automatic idle workspace and independent GPU array/shared-frequency
ownership are connected in source. Installed SDK semantics remain. No whole
algorithmic, installed SDK/original model or matched performance acceptance
follows from these controls. [Current loading scope](CUDA-SERIAL-LOADING.md).

Earlier checkpoint descriptions below retain their historical evidence scope.

## Current original serial/MTP outer loop — source WIP

Shared C17 source now selects actual initial draft before loop/EOS/count1 checks,
original trimmed window/main sampler, direct capture/commit, serial versus MTP
bookkeeping/advance/output order, full hidden overshoot and bounded callbacks.
Device start/end sync and clock order precede final unused absorb; committed and
returned prefixes remain distinct. Final same-queue HOST eligibility retirement
retains actual sources; no new inference queue/worker/event. All serial additions
remain uncompiled/unrun. Independent fallback, full synthetic warm, actual
constructor/request/client and one grouped SDK/real-weight/performance campaign
remain. Whole-engine1:1 is unproven. [Scope](CUDA-SERIAL-DECODE.md).

## Current original serial absorb/draft — source WIP

Source now connects original absorb/rewind/appends, mapped or ALL sample for
confidence0, original confidence packet including full positive top_k0, lazy
original map frontier, first/later low decisions and chained residual rows.
Count0 retains original head but adds no hot fence/readback; actual sources stay
held. Outer decode/final-absorb timing source is now connected as above; fallback/startup/client and grouped SDK/
real-weight/performance acceptance remain. Uncompiled/unrun; whole-engine1:1
is unproven. [Exact scope](CUDA-SERIAL-DRAFT.md).

## Current original serial first/main consumers — source WIP

Source now preserves sample_rows single1 for every main window, None-mask after
serial forward versus speculative pruning before forward, absolute positions,
direct prefix capture before commit, full overshoot grammar advance and first
advance before final remember. Complete draft/decode/final absorb/timing,
fallback/startup and client remain. Uncompiled/unrun; no whole-engine1:1 or
performance claim. [Scope](CUDA-SERIAL-SAMPLE.md). Earlier checkpoints follow.

## Current original serial cache/request prefill — source WIP

Dedicated shared C17 source now preserves original longest strict prefix/ties,
ancestor/hit retention, branch invalidation, last-three-plus-new replacement,
marker/assistant Boolean-mask decisions, MIN_GAP and kept callback/final remember
order through actual serial prefill. No Multi cache policy or KV snapshot clone.
Build-only original marker extraction is prepared. Actual sampler/grammar/
logprob/draft/decode, fallback/startup and client/default selection remain; all
source is uncompiled/unrun and whole-path parity/performance is unproven.
[Provenance, decisions and gates](CUDA-SERIAL-CACHE.md).

## Current original serial prefill loop — source WIP

Dedicated C17 source now selects original fresh/resume-tail MTP, chunk/stops/
interior Cut, clone-before-pbuf-reuse, shifted MTP, full main commit and kept
callback/final-State order. Original final logits/residual clones remain for
grammar/first sampling/capture/advance. Shared lifetime/admission/fault control
is explicit; no intermediate HOST frontier. Complete request cache/consumers,
synthetic warm and real client/default selection remain. All additions remain
uncompiled/unrun and whole-path algorithm/SDK/numerical/performance parity is
unproven. [Source and gates](CUDA-SERIAL-PREFILL.md).

## Current original serial kept State — source WIP

Source now preserves Cut's prefix/back/lazy-allocation/copy/suffix order, pre-MTP
point residual/PLE clones, post-commit boundary snapshots, bank0 restore and
accepted main/MTP cache-prefix copies including FLOOR pooled blocks. Numerical
bodies remain unchanged. Separate LIE admission/loan/guard/retirement work is
explicit. Full prefill/cache/resume/request/synthetic warm/client adoption remains;
all additions are uncompiled/unrun and whole-path parity is unproven.
[Contract, provenance and gates](CUDA-SERIAL-KEPT.md).

## Current serial MTP and original graph warm — source WIP

Primitive source now owns MTP stage/compute/graph dispatch, independent immutable
IDs and original drafted rewind/prefill/absorb/draft length ordering. Final
prefill clones can release pbuf eligibility before MTP/commit without a HOST
wait. Original graph warm runs both cur parities/all main windows, restores cur,
then all MTP windows without changing positions, on existing queue/I/O/completion.

The `decode.warm` synthetic prompt source operation is now represented by
`cuda_qwen_serial_prompt_warm.c`: it uses `min(prefill_rows+18+1,capacity)`,
keeps `entry_end(prompt)=max(1,rows-1)`, releases that kept State with the
prefill owner, and resets afterward. This is source correspondence only; the
full serial warm/runtime gate remains open.

Full serial prefill/kept-state/request/sampling/grammar, original synthetic prompt
warm/reset and client selection remain. All new/inherited serial source is
uncompiled/unrun; whole-path SDK/State/logit/token/performance parity is unproven.
[Scope and gates](CUDA-SERIAL-MTP-WARM.md).

## Current original serial graph cache/compute — source WIP

C17 now supplies original main/MTP keys, 8K/power-of-two/clipped-capacity buckets,
finite table admission, actual CUDA capture/replay/destruction and main serial
dispatch after staging. DEVICE positions remain dynamic inside captured bucket
launches; main saved GDN eligibility is published after successful submission.
Cached replay adds no HOST frontier or worker. The existing completion bridge
qualifies eager warmup. Torch global-barrier/pool/capture-stream SDK behavior has
not been qualified against that borrowed-queue boundary.

All new/inherited serial source is uncompiled/unrun. Dedicated MTP/full request,
original startup warm and real client selection remain, followed by one grouped
build/lifetime/sanitizer/SDK/original-weight parity and repeated performance
campaign. [Detailed scope and acceptance gates](CUDA-SERIAL-GRAPHS.md).

## Current dedicated serial reactive owner/staging — source WIP

Current C17 source now owns independent serial/twin resources, complete finite
controller reservations, original staging/read-ahead and bounded numerical
progress. Actual consumers retain queued views through later checked original
completion; no-logits prompt pieces retain allocations while continuing in
queue order. No new queue/event/inference thread or per-layer HOST frontier.
Partial failure retains resources, exact own I/O and family reservations.

The actual full request/prefill/kept-state/sampling/grammar path, graph capture/
replay/warmup/startup and client selection remain. All new source and prepared
metadata controls are uncompiled/unrun/unqualified; whole-engine1:1 and matched
performance remain unproven. [Current scope](CUDA-SERIAL-CONTROLLER.md).

## Earlier original serial compute and commit binding — source WIP

The original forward.compute helpers now have a private dedicated-State binding:
serial GDN, main serial attention, original HC/MoE/final mixer/head and optional
head suppression. Original accepted-prefix commit and a single contiguous
all-layer shift are present in source. Success means submissions and HOST
metadata only. No dedicated reactive owner/client selects the complete path
yet; staging/read-ahead, checked lifetimes, prefill/request adoption, graphs and
startup remain. New source and prepared metadata controls are uncompiled/unrun;
no State/logit/token/performance parity is inferred from this source block.
[Exact source scope and remaining gates](CUDA-SERIAL-FORWARD.md).

## Earlier dedicated serial resources and original GDN — source WIP

Current C17 source has independent full-capacity serial State, original
max(8,depth+1) buffer geometry, shared-scratch twin ownership and actual
serial chain/replay bindings without the early convolution-tail convenience
submission. Full serial forward/accepted-prefix commit, request integration,
graphs and remaining initialization remain. New source and prepared controls
are uncompiled/unrun; no historical GPU qualification extends to this block.
[Exact scope and remaining gates](CUDA-SERIAL-RESOURCES.md).

## Earlier configurable draft projection and request normalization — source WIP

Current C17 source selects the original default/prefix/file/ALL projection and
MTP depth0..15. ALL borrows the actual main head and preserves original
unmapped initial sample_rows on the same existing sampler/bridge. Request
normalization/refusal and cached model compiler preflight were saved in
4d39906e. These additions are uncompiled/unrun; original dedicated
SingleEngine/twin and remaining startup still precede grouped qualification.
[Current source scope](CUDA-DRAFT-SELECTION.md).

## Earlier original grammar collective/controller binding — source WIP

Current source connects original Constraint windows and CUDA masks to actual
collective/request/bench sampling, masked capture and post-commit advance; model
compiler reuse remains lazy and same-queue retirement adds no event or inference
worker. Whole-engine1:1 remains unqualified: wire specs/refusal/configuration/
single-engine and grouped controls/SDK/original-weight/performance gates remain.
[Current coverage](GRAMMAR-CONTROLLER.md).

Earlier source checkpoint scopes below are historical.

Original Torch grammar masking now has a concrete C17 shared-queue owner and
separate original CUDA operators in source. It preserves U8/bool/BF16 dispatch,
memcpy for contiguous clones/copies, original128x4 advanced indexing, eligible
vectorized16 and original bits/index transfer HOST frontiers. Final mask loans
retire only after a newer checked parent generation on the same bridge, with
no extra final mask event. Controller/client/spec/compiler reuse/configuration
still remain; new and preceding sources are uncompiled/unrun/unqualified.
[Coverage and grouped acceptance gates](CUDA-GRAMMAR-MASK.md).

Original grammar control now has shared C17 source for compiler ownership,
Constraint._window DFS, exact speculative rollback/reindex/think-end and
advance, with concrete Stream draft pruning before forward. The actual optional
original XGrammar dependency is retained, without a surrogate matcher or
TraverseDraftTree shortcut. Candidate0.2.8 source is independently pinned;
installed reference versions remain unknown. Original CUDA Torch masks and
collective/client/request-spec/model-compiler-reuse wiring remain, followed by
grouped checks; prepared source is uncompiled/unrun and implies no native
structured output, whole-engine parity or throughput. [Scope](GRAMMAR-CONSTRAINT.md).

Selected-row source now connects original first-dimension vectorized16 and
generic128x8 gather_out fallback beyond SmallIndex, with original eligibility/
geometry/byte-offset/load/store bodies and unchanged original chunk widths.
Capture admits variable bounded SDK profiles rather than refusing>16 rows.
This removes a functional source gap only; compile/test/SAN/SDK/GPU/model/
performance and whole-engine1:1 acceptance remain unproven.
[Source coverage and provenance](CUDA-LOGPROB-ROW-GATHER.md).

Current unqualified C17 source connects a concrete original raw-logprob capture
owner, original chunk/select/LSE/gather/key/I64 top-k order, three separate HOST
frontiers and collector.add for every selected Stream BEFORE State commit.
Slot/profile admission, prompt/decode control, close and actual bench selection/
output are connected. No build/test/SAN/SDK/GPU/model/performance run follows;
the original LSE builder is still unexecuted. The newer gather source above
advances that checkpoint's wider selected-row refusal.
[Source advancement and remaining grouped gates](CUDA-LOGPROB-CAPTURE.md).

The9de49759 numerical checkpoint provides original LSE artifact C17 ownership and the
separate original BF16 gather/SmallIndex and14 key operations. Installed
artifacts/SDK/device arithmetic remain unqualified. The complete capture provider
was not supplied by that checkpoint alone. No whole-path parity/performance follows;
broader >16 selected-row shapes need the original gather branch.
[Numerical source and remaining gates](CUDA-LOGPROB-NUMERICAL.md).

New source supplies original signed-I64 top-k/sort bindings and concrete shared
C17 probability collection, retaining integer padding/radix/order and strict
finite/replay/emitted semantics with sequential partial effects. Complete GPU
capture was not selected at87aacbe8 alone; the concrete owner above now connects
the raw Triton LSE, keys/gathers and three HOST frontiers before commit in source.
No compile/test/sanitizer/SDK/GPU/model/performance run follows.
[Unqualified source and remaining provider](CUDA-LOGPROB-COMPONENTS.md).

Current functional source adds the concrete shared C17 original CopyIndex:
frozen keys/chronological occurrences, longest/latest continuation and
max(room,8) before clipping. Actual request control queries after initial MTP
enqueue/length updates, preserving absorption for copied peers. Startup/warm/
bench configuration and finite metadata ownership are connected. No new wait,
event, queue or worker; no compile/test/sanitizer/SDK/model/GPU/performance run.
Logprob/grammar/window/configuration blocks remain before grouped checks.
[Unqualified scope and memory-fit gate](CUDA-COPY-DRAFTING.md).

Current functional C17 source also preserves accepted GDN K/V/G/beta operands
of omitted/waiting streams across shared-scratch generations, then restores
those exact inputs to the original tree. Ordinary all-selected rounds add no
preservation DEVICE copy/allocation. Shared metadata uses retained serial
ownership tickets; State reset/restore/close retires the loans. This is a
waiting-operand lifetime extension with unchanged CUDA numerical bodies, not
qualified pressure/whole-engine parity or a measured gain. Prepared controls
remain uncompiled/untested until the remaining functional blocks and grouped
checks. [Current scope and explicit limits](CUDA-PENDING-PRESERVATION.md).

Current functional source also selects original MultiDecoder.warm in the shared
C17 core, with exclusive startup, synthetic greedy/MTP prefill/cut/join/one-round
and drop/shrink/free. Per-Stream sampling reconfiguration retains model State,
buffers, queue/completion and cache policy. Original rounded Stream statistics
and continued() carry are exposed beside raw timings; the device bench reports
warmup separately and times decode before prompt joining. This source remains
uncompiled/untested pending the remaining functional blocks and grouped checks.
[Current source, contracts and remaining gates](CUDA-ORIGINAL-WARM.md).

Original text prefix admission, complete-front/interior GDN cut, owned
snapshot/restore/copy-prefix and saved-tail resume now select actual shared
C17 State/buffers and the device bench. This advances1:1 functional source
beyond9222e4d5 without build/test/sanitizer/SDK/GPU/model/performance acceptance.
Startup/warmup, pressure and remaining providers/configuration/statistics still
precede grouped verification. [Exact current scope](CUDA-PREFIX-STATE.md).

Current unqualified source now selects initial serial MTP in shared prompt
request control and both positive-confidence/confidence0 mapped producers.
The device collective bench adopts shared Stream/request completion for AR/MTP.
Functional work is proceeding before grouped checks, per the owner's current
instruction; earlier component passes do not qualify these new links. Warm/
cut/reset, providers/configuration/statistics, remembered-prefix restore and
waiting-State pressure still precede integrated GPU/performance acceptance.
[Current source boundary](CUDA-PROMPT-JOIN.md).

Original initial world1 Engine.sample_draft now has a distinct shared C17
producer/consumer. LSE precedes greedy max or unsorted top-k; top_k0 selects
full vocabulary, with original3/2*k+1 serial packets. Eight unchanged original
HOST endpoint controls match token/confidence bits; focused sanitizer11 pass.
This advances1:1 source conversion without CUDA/model/performance acceptance.
Prompt serial join/initial chain, serial attention/confidence0 mapped branches
and remaining whole-engine gates remain. [Scope](CUDA-INITIAL-PACKET.md).

Original decode request capture/commit/advance/draft/take order now has shared
C17 control and original Stream replay/counter metadata. The previous MTP
caller input was wrong: held GDN row indices are separate from sampled-token
`_draft_all` operands. Current source fixes it, with unchanged full round AST6,
Stream8/17 snapshots and separate updated chain16 controls, plus sanitizers.
Bench adoption, prompt initial drafting/providers/configuration and full
warm/cut/prefix/pressure/SDK/GPU/performance acceptance remain open.
[Exact correction and request source scope](CUDA-REQUEST-ROUND.md).

Original sample_streams/sample_rows now have a shared C17 GPU/HOST controller
selected by the actual collective and default collective bench in source.
Original nucleus-first/group launch/readback order, complete-order picker,
absolute State positions and producer-owned partial verification are connected.
Debug10/sanitizer10 and24 unchanged-original HOST cohorts/102 tokens/182 logical
operations pass over explicit synthetic readbacks. This advances functional
1:1 conversion without a new GPU/math/model/performance claim. Full request,
warm/cut/prefix/pressure and coherent integrated acceptance still remain.
[Current main selection boundary](CUDA-MAIN-SAMPLER.md).

Earlier component records below retain their original qualification scope;
the current producer advances their source-selection gaps, not GPU acceptance.

Original exact_sampling.choose_rows now has shared C17 full two-pass stable
I64/F32 indirect sort, original keyed score/mask order and first-index argmax.
The actual draft packet consumer selects it; heap candidate selection/mask
removal are not used there. Debug3/sanitizer3 and221 original HOST cohorts/
331 tokens/52 complete permutations pass;128 mapped draft tokens/confidence
bits also match. NumPy2.4.3 source is retained and local NumPy2.5.3 reference
scope is explicit. Main grouped/request selection, original installed vendor/
GPU and whole-engine/performance acceptance remain. [Scope](CHOOSE-ROWS.md).

Original one-rank unmapped nucleus_rows now has actual C17 mass/shares/draw/
whole-stream retry composition through the existing borrowed reactive
completion. Both original transfer frontiers remain; retry reuses mass and
adds no event/stream/worker. Debug3/sanitizer3 and216 unchanged-original HOST
controller cohorts/432 token-probability bit pairs/90 retries pass over explicit
synthetic readbacks. This advances1:1 source conversion; it does not measure
GPU arithmetic or a new performance gain. Main grouped/request selection,
copy-index/single/warm/cut/prefix/pressure and integrated SDK/GPU acceptance
still precede whole algorithm and performance qualification.
[Current source boundary](CUDA-NUCLEUS-FLOW.md).

Original unmapped one_rank shares now has actual C17 top-k/offset/padding/
mass-gather/shard-copy/sum/packed-readback composition. The original two transfer
frontiers and contiguous HOST value preparation remain. Debug/sanitizer and360
original AST cohorts/3384 operations pass. Main selection, mapped-ID
indexing and current coherent SDK/GPU acceptance remain, followed by request/
warm/cut/prefix/pressure and whole algorithm/performance gates. [Scope](CUDA-NUCLEUS-SHARES.md).

Original sampling cat now has C17 batched control and17 retained numerical
definitions. All four NVIDIA paths and original cumulative metadata remain.
Debug/sanitizer and4431 original HOST cases/5841 batch plans pass; HOST template
syntax passes. CUDA bit-copy and actual shares/group/main selection remain
unqualified, followed by request/warm/cut/prefix/pressure and integrated
SDK/GPU/performance gates. [Current scope](CUDA-CAT.md).

Original one-rank nucleus mass now has actual shared C17 composition of ten
separate stages, including both maxima and original temporal workspace reuse.
Debug/sanitizer controls and240 original HOST cohorts/2400 operation traces
pass;65535 original singleton-world metadata layouts match. Scaled/mass are
retained for shares, but main selection and CUDA arithmetic remain unqualified.
Padded shares/packet/retry, request/warm/cut/prefix/pressure and integrated
SDK/GPU/performance gates remain open. [Current scope](CUDA-NUCLEUS-MASS.md).

Original sampling elementwise source now supplies63 definitions and shared
C17 control for conversions/scaling/broadcast/exp/floor/fills. Separate NVIDIA
dispatch paths and HOST reciprocal lifting remain. One Debug/sanitizer control
and a HOST-only template syntax check pass. This advances source conversion;
CUDA arithmetic and actual mass/shares/main producer selection remain open,
followed by request/warm/cut/prefix/pressure and integrated GPU/performance gates.
[Current scope](CUDA-POINTWISE.md).

Original ordered top-k now composes unsorted selection, small/backup sort,
existing-ID gather and separate ID/value copies in shared C17 source. Four
Debug/sanitizer controls,408 original gather layouts and263 original top-k
orders pass. The main producer has not yet selected it; mass/shares/cast/cat/
readback, request/warm/cut/prefix/pressure and integrated SDK/GPU/performance
gates remain open. [Current scope](CUDA-TOPK-ORDER.md).

Original small/large backup sort now has standalone C17 control and preserved
source. Two Debug/sanitizer controls and1470 independent original metadata cases
pass;21 definitions are retained. The additive ordered composition above now
provides sort/gather/copy source; main producer selection and
new CUDA compilation/arithmetic remain open. Whole-engine/GPU/performance gates
stay open. [Current scope](CUDA-SORT.md).

Current original sampling numerical components now pass ARM64/SM121 SDK
compilation, retaining33 reduction/35 top-k definition hashes. This closes
component compile errors; device arithmetic, installed-vendor, main producer,
whole-engine/State and performance gates remain open. [Current SDK](CUDA-SAMPLING-SDK.md).

Direct BF16 argmax, paired F64 maximum and I64 sum now have shared C17 control.
Numerical source preserves the complete original ReduceOp, also used by F32
reductions. Debug12/sanitizer12 and2060 typed/960 F32 original HOST configurations
pass. SDK/vendor/math, BF16 singleton fill and main producer selection remain
open. Mass/shares/small/large sort/fallback and request/warm/cut/prefix/pressure/
GPU/performance gates remain required. [Current scope](CUDA-REDUCE.md).

Original main-cohort F32/F64 top-k and the nucleus1024 inplace medium sort
now have shared C17 control and preserved numerical source. Debug11/sanitizer11
pass;2088 original geometry/allocation layouts and208 original medium-sort plans
match. This does not qualify CUDA arithmetic or main sampler selection: BF16
argmax, F64/I64 reductions/mass/shares and original small/whole-shard sort/retry
still precede request/warm/cut/prefix/pressure and whole GPU/performance gates.
[Current typed numerical boundary](CUDA-TOPK-F64.md).

Original main `sample_streams` grouping and fixed-point nucleus `_draw` now
have shared C17 contracts. Debug11/sanitizer11 pass; 253 HOST packets, 392
token/probability bit pairs, 600 exact rational cutoffs and 24 original grouping
traces match. No GPU producer or collective/request selection is qualified:
main BF16/F32/F64/I64 numerical/readback flow still needs implementation and
fresh GPU acceptance before the wider warm/cut/prefix/pressure and performance
gates. [Current main sampling boundary](MAIN-SAMPLING.md).

Main speculative prefix verification and actual partial State commit now
have a C17 binding: completed sampled metadata feeds original acceptance,
GDN counts, PLE history/shift and positions. Debug10/sanitizer10 pass; 1,800
original HOST trees and 38 collective segments match original accept/keep/
commit. Main GPU sampling/request output integration, reconfiguration and
remaining copy/single/warm/cut/prefix/pressure branches still precede whole
GPU numerical and matched performance acceptance. Bench remains AR.
[Current verification boundary](CUDA-MAIN-VERIFY.md).

The preceding candidate checkpoint retains its recorded qualification scope.

Original candidate packet production is now connected to prepared collective
drafts in C17 source: ordered BF16 filtering/F32 conversion, original numerical
components, separate float indices, concatenation, one D2H and automatic mapped
HOST sampling before the existing completion's checked publication. Eight
Debug/sanitizer controls pass. Thirty original HOST packet cohorts match 38
physical picks/confidence bits; GPU numeric/vendor/State and speculative main
acceptance remain open. The next functional work is main verification/partial
acceptance, followed by original warm/cut/prefix/pressure and remaining branches.
[Current packet boundary](CUDA-DRAFT-PACKET.md).

The following component checkpoints retain their recorded qualification scope.

Original single/multiblock top-k now has independent C17 planning/submission and
mechanically preserved CUDA method bodies. 27 recorded source definitions and
1,088 HOST geometries/layouts match; seven Debug/sanitizer suites pass. Actual
SDK/CUB query, GPU selection and installed-vendor equivalence remain open.
Candidate packing/readback and collective selection still precede whole-model
acceptance. [Current top-k boundary](CUDA-TOPK.md).

Candidate max/first-index and full-row logsumexp now have independent C17
planning/submission and selected CUDA source translation from the recorded
PyTorch base. 960 original HOST geometries and six Debug/sanitizer suites pass;
CUDA compilation, installed-vendor equivalence, math and collective packet
selection remain unqualified. Original top-k/packing/single-readback integration
and whole-engine gates remain. [Current reduction boundary](CUDA-ROW-REDUCE.md).

Original MTP staging/prompt absorption now selects private compute inside the
actual shared collective flow via an additive entry. Saved residuals, shifted
IDs/LAST, separate MTP fills, original PLE history and prompt-before-decode commit
order are preserved. Four HOST traces match unchanged original methods;
Debug3/sanitizer3 pass. Bench requests remain AR. Warm/cut, prefix/resume,
chained drafts/sampling, pressure and integrated CUDA State/logit/performance
acceptance remain open. [Current boundary](CUDA-MTP-ABSORB.md).

The complete original MTP compute sequence now has private shared-core C17
composition, with independent head cache/positions and original F32 draft-MoE
slots, final mixer and last/all/skipped head branches. Actual AR/MTP HOST
wiring/owner/sanitizer controls pass. Original warmup/cut and chained draft
request selection are not yet connected; CUDA arithmetic/State/logit and full
algorithm/performance acceptance remain open. [Current scope](CUDA-MTP-FORWARD.md).

The original default reduced draft head now binds/loads in C17 using precisely
the pinned 79,591-ID set clipped to full vocab, original affine4 plane bytes,
fragment padding and I64 mapping. Focused source-bound HOST byte/lifetime and
sanitizer checks pass. CUDA MTP forward, sampling/acceptance and original warm/
cut selection remain open. [Exact current scope](CUDA-DRAFT-HEAD.md).

MTP input-stage source now composes the original six submissions and resident
bindings, including a single10240-wide norm before FC hidden's reshape. Actual
checkpoint headers and original compiled artifacts guide numerical translation;
focused C17 HOST wiring/guard/sanitizer controls pass. New CUDA compilation,
equal-input arithmetic and collective MTP/warm/cut selection remain open.
[Current input-stage scope](CUDA-MTP-INPUT.md).

Configured MTP weights now bind/load by default in C17. Four focused HOST tests
pass under ASan/UBSan/LeakSanitizer and the actual client object compiles. FC
checkpoint bytes are preserved, full-stream norms follow verified SCALE/DELTA
and main groups remain unchanged. This resolves original startup's missing
weight dependency. Its receipt predates the default draft-head addition above;
numerical forward, warm/cut, prefix and pressure integration remain open.
No new GPU rates follow.
[Loading receipt](benchmarks/2026-10-06/mtp-weights/verification.json).

Source `a0dd250a` now passes actual CUDA C1 8K/256 with all greedy IDs matching
the retained original. Raw prefill/decode is 2,315.07/31.05 token/s, improving
decode 37.73% versus the preceding native observation. One first trial and
different startup/cache history do not qualify causation or performance parity;
the original retained rates remain 2,722.83/33.10. Full GPU state/logit comparison,
stochastic sampling and original synthetic startup/cut remain open.
[GPU source and exact limits](benchmarks/2026-10-06/collective-sampling-gpu/verification.json).

Corrected source `3f242791` also completes native and fresh unchanged-original
C2 8K/256 controls with **512/512 identical greedy output IDs** and192 actual
mixed decode/prefill layers. Common-interval aggregate decode is 50.19/49.29
token/s, an observed **+1.83%** against original; cumulative prefill through
both first outputs is 2290.45/2643.87 and whole-generation throughput 29.62/30.98.
Original synthetic MTP warm/cut remains active and lacks a native counterpart;
both measured requests are AR. One trial per arm, differing startup/cache
histories and greedy ID matching leave full State/logits, stochastic sampling,
pressure, MTP/prefix and matched repeatable performance acceptance open.
[C2 source, formulas and scope](benchmarks/2026-10-06/collective-c2-gpu/verification.json).

This source also restores original selected-prompt read-ahead metadata and
I/O order in the shared core: mixed decode gather, forecasts, prompt gather.
Sixteen forecasts match unchanged original `_read_ahead` over inert list/integer
metadata; focused ownership/sanitizer and report checks pass. The source-bound
SDK compiles eight C17 units without numerical CUDA recompilation, and the
corrected C2 model passes as above. The preceding alignment failure remains
preserved. The historical checkpoints follow.

## Current completion boundary

Finish the remaining functional implementation before new GPU/evaluation
campaigns, following owner sequencing relayed by the main thread. The standalone
C17 checker now links the preserved numerical archives; its88 original/native
GPU cases are prepared but unrun. This does not reduce the functional groups
below or grant algorithm/performance acceptance. [Exact checker scope](CUDA-SAMPLING-SDK.md#remaining-acceptance).

The running C17 AR path now includes shared model/State/GDN resources,
collective decode, segmented prefill and joined MoE, original admission/reset,
prompt priority/starvation/share and selected-prompt PLE read-ahead. C1/C2
greedy output matches qualify those recorded executions, not every original
branch. Current unqualified source now includes actual AR/MTP request/client
selection, serial prompt joining/initial drafting, indexed copies, sampling
reconfiguration, constructor synthetic warmup/reset, interior prefix snapshots/
restore and waiting GDN operand preservation, plus concrete raw-logprob capture.
Those source advances do not extend historical GPU qualification.

Current unqualified source also connects original grammar/xgrammar window
pruning, pre-sampling masks and failure lifecycle, request normalization and
compiler reuse, configurable draft projection and original larger selected-row
gather. Dedicated serial resources/twin ownership and chain/replay bindings
are also present in unqualified source. Functional completion still requires
full serial forward/accepted-prefix commit, request integration, graphs and
remaining constructor/startup branches. Then perform one grouped coherent build/control/lifetime/
parser/metrics/ASan/UBSan pass covering the preceding unqualified blocks.
Installed original LSE artifacts/SDK, full intermediate numerical identity,
native fit, eviction and newest-request termination require GPU qualification.

Completion then requires a current source-bound stage/branch review and
equal-input intermediate State/logit/sampling checks, including temperature>0,
mixed/long-context cases and failure/pressure boundaries. Historical component
matches cannot substitute for this integrated acceptance. Vision remains in
its separate fork; any claim about the complete multimodal engine also needs
its model integration and qualification. There is no audited total-stage
denominator or reliable completion percentage yet. Algorithm acceptance
precedes matched repeated performance qualification.

## Historical scheduling and admission checkpoints

Original prompt/round scheduling now feeds actual collective inference from
the shared C17 core rather than a fixed benchmark-client loop. Priority,
starvation, live/idle row bounds, decode-share EWMA and actual prompt-join
decode order are integrated. Sixteen unchanged-original selections and six
EWMA observations match in focused HOST controls; owner/sanitizer checks pass.
SDK/model/state/pressure and matched performance qualification of this source
increment remain open. This does not replace the MTP-dependent cut/prefix
snapshot path or original synthetic startup. Preceding GPU observations follow.

Current source connects original request admission and MemoryGate to actual
collective State/allocator owners: full-prompt growth, count clipping, LIFO
slots, take/give/shrink/empty and oldest-first/newest-first pressure decisions.
The benchmark now uses the original logical+7 physical window. Focused HOST
owner/sanitizer and report checks pass. This admission increment at `872ef87f`
now builds on the CUDA SDK and matches 256/256 same-input greedy outputs.
The one-to-one conversion has positive measured observations at 8K: prefill
to first sample improves 2,296.66 → 2,312.43 token/s (+0.69%) and decode
21.18 → 22.54 token/s (+6.44%). One first trial per checkpoint cannot establish
repeatability or performance parity; retained original rates are 2,722.83/
33.10 token/s. A later source correction restores grow-then-reset ordering
before request publication; it is focused HOST/sanitizer-qualified only and
is absent from the reported GPU timings. Original synthetic warmup/cut,
remembered prefixes, waiting pending-stream suspension and full GPU state/
logit/pressure qualification remain open.
[Current result and exact scope](CUDA-QWEN-COLLECTIVE.md#admission-gpu-result-and-observed-improvements).
The following sections describe preceding checkpoints.

The actual collective CUDA benchmark at `7cb4366d` now passes one C1 8K/256
greedy-output comparison: all 256 IDs match unchanged TensorFold. This does
not establish full logit/state or algorithm parity. Original synthetic startup,
request admission/growth, MemoryGate and prefix/output policy remain open;
physical window limits also differ by the seven-row reserve. Raw first-trial
decode is 21.18 versus 33.10 token/s, so performance parity is not achieved.
[Exact parameters and remaining limits](CUDA-QWEN-COLLECTIVE.md#first-gpu-integration-result).
The preparation statements below describe the earlier HOST-only checkpoint.

The current collective C17 path is now selected by `synapse-lie-bench` and
composes the original shared buffer/State/GDN group, collective decode,
segmented prefill, exact-row GDN temporaries, attention tiles, PLE, deferred
HC branches and one joined MoE per layer. Full-window acceptance and cache
growth/shrink are integrated. HOST tests validate ownership and submitted
descriptors, not the resulting device arithmetic.

Fresh CUDA compilation and original-weight state/logit comparison are still
required before any performance conclusion. Original synthetic warmup/cut,
MemoryGate/eviction and complete shared prefix/request/output policy remain
open. New fault/status observations are additional LIE work and must be
accounted for in the comparison. MTP/vision algorithms remain separately owned.
[Current boundary](CUDA-QWEN-COLLECTIVE.md). The entries below are historical.

Original physical State/five-slot startup now composes the actual shared
buffers/GDN/pool owner in original order. Sixty-three focused HOST CTests and
129,600 preserved original tensor/order descriptors qualify this resource
boundary, including single CONV/double REC/global PLE and seven-row per-State
scratch. Collective graph/bench selection, State commits/growth and full policy,
original warmup and fresh CUDA/model/matched PP-TG remain required. No full
algorithm/performance acceptance follows. [Current startup boundary](CUDA-QWEN-SLOTS.md).

The shared GDN owner now follows original Tables/to_device logical allocation
order and exact payload lengths, with default pinned power-of-two/exact-bin/LIFO
reuse. Unchanged original methods over integer HOST-array/inert tensor endpoints
match all 535 payload elements/four I32/I64 copies for two reordered rounds per
configuration. Fifty-four focused HOST CTests pass in three configurations.
This establishes round-table ownership/submission metadata, not collective
model selection, general PyTorch multi-stream HOST allocator equivalence or
full numerical/performance parity. Physical state/five-slot startup, complete
collective/per-context commit composition, warmup and fresh GPU comparison stay
open. [Current source-bound receipt](benchmarks/2026-10-06/read-ahead/gdn-round-table-host-qualified.json).

Historical component qualifications follow. Their test counts and open-gate
statements apply to their recorded source checkpoints; the current GDN table
factory boundary is described above and in [the current owner contract](CUDA-QWEN-GDN.md).

Original shared Scratch and exact-row Y lifetime now have a C17 model resource
owner connected to original buffers/cycle/native allocator. Front precedes Y
allocation; complete actual-Y validation precedes tree/back and ordered return
follows back. 48 HOST CTests and 480 unchanged-original Scratch tensor-byte
comparisons pass. Collective graph/bench selection, original exact-round table
allocation, physical states/five slots, full cache/output policy and warmup,
fresh CUDA/model and matched PP/TG remain open. [Scope](CUDA-QWEN-GDN.md).

GDN cycles now accept separate original scratch and model-window loans through
an additive constructor, with complete-span exclusions, original parity/plane
strides and unchanged front/tree/back and two event frontiers. Thirty focused
HOST CTests pass, including legacy and separate-loan replay/failure campaigns
and dependent owners. The actual shared Scratch/buffer-group caller, original
exact-row transient-Y factory, five physical slots and whole collective graph
remain open before fresh SDK/model and matched PP/TG acceptance.
[Current DeltaNet boundary](GDN-FIELDS.md).

The complete original window allocation constructors now have a C17 owner and
buf/mbuf/pbuf group, preserving admitted decode capacity even at C1 and all MTP
scratch, prompt-ending rows, original expert item allocation/sentinels and both
PLE formats. Existing HC/MoE contracts can bind these actual loans. 78 HOST
CTest executions and 105,132 preserved original logical tensor comparisons
pass; the four-byte LIE counts guard suffix is separately reported. The group
still needs a collective model/bench caller, original shared GDN/state ownership
and fresh CUDA/full-model/PP-TG qualification. [Scope](ORIGINAL-BUFFERS.md).

The original pre-MoE/expert boundary is now explicit in selected numerical
layers, and the linear-cycle layer accepts real cohorts. The additive joined
stage preserves prompt-first rows, one grouped expert pipeline, original
64-row tile and exact deferred slices. 72 HOST tests/60 original stage records
pass; no collective model graph selects the join yet. Fresh SDK/model/full
algorithm and PP/TG acceptance remain open. [Boundary](MIXED-MOE.md).

The original-profile bench now selects the capacity/live memory observation:
integrated MemAvailable, discrete free/reserve, exact source rounding and
global available+reserved-allocated. 57 HOST CTests/1,920 preserved original
capacity/torch_live controls pass, with Linux/CUDA query faults and slot-ready
ordering. Existing conservative plans/current arena layout remain distinct
from original initial room. Collective round ownership and whole-cohort
policy/buffers/banks/transfers/batching/warmup still require implementation and
fresh GPU acceptance. [Current memory observation boundary](MEMORY-LIVE.md).

Original-profile native CUDA allocations now share a C17 pool and ordered
queue across weights, graph/preparation, state/cache, pending scratch and
sampling. 48 focused HOST executions qualify actual owner lifetime/reuse/fault
controls and retain 72 original cache/three admission controls. Global pool
selection is real in bench source; whole-cohort live admission/eviction,
source buffer layouts/banks/transfers, converged batches/five-slot startup,
original warmup and fresh CUDA model/performance acceptance remain open.
No full algorithm/performance parity is inferred.
[Current resource scope](CUDA-MEMORY.md).

Shared C17 cache-pressure policy now separately passes12 HOST CTests,447
complete resource records and6144 MemoryGate operations against unchanged
original methods. Growth/eviction/alone/shrink/finish/oldest-first room pressure
and output clipping are qualified for explicit callback metadata, including
authoritative failures. The policy is available through the core, but is not
selected by the CUDA model runtime; global live memory, model prefix
integration and retired-round cohort ownership remain open. No new native
GPU or performance qualification follows. [Exact policy scope](CACHE-POLICY.md).

The selected resident original-profile C17 bench now reuses retired text slots
through reset/shrink/rebind.45 HOST CTests,12 unchanged-original reset/shrink
controls,72 cache byte/operation cases and three round controls pass with
sanitizers. Shared MemoryGate arithmetic separately passes6144 original
metadata operations. Full global resource selection, original startup warmup,
five-slot shared buffers and batching remain open; no new native GPU or PP/TG
qualification follows. [Retired-slot scope](REUSABLE-SLOTS.md).

Current C17 source corrects the two real65996ae7 cache-control differences:
physical auxiliary head ownership/accounting and redundant first-decode room
check. Shared storage now partitions initialization and copies independent
per-layer frontiers; the AR head retains zero rows. All45 HOST CTests,72
unchanged-original State/KV byte/operation comparisons and three original
round/_fill-to-pre-forward comparisons pass. Existing method bodies and
numerical CUDA kernels remain unchanged. Its fresh source-bound SDK now passes
58 ARM64 HOST tests,13 C17 compilation units and actual bench linking; four
archives change and85 remain identical. The128K GPU R3 diagnostic matches2102
fields and256 outputs, with13 groups and255 room checks per backend; it reruns
only original and reuses unchanged native R2. The strict lifecycle gate retains
125 for C1/original3 cache versions after warmup. Independent full-binary
postflight remains pending. Whole global allocator/MemoryGate/eviction/output clipping,
shared35/7/2083 buffers/banks/transfers/converged batching and matched PP/TG
remain open. [Current HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).
[Current SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-sdk-qualified.json).
[Retained strict diagnostic](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-model-diagnostic.json).

The following GPU diagnostic remains bound to its earlier65996ae7 source.

The dynamic C17 native-profile pool/state/graph now reaches the original
pending cycle, shared read-ahead session/execution and actual C bench source.
Whole-prompt admission prepares prompt+8 once before prompt pieces at the first
credited dispatch, inside generation timing; AR decode checks position+8 before
rounds, both clipped to the physical limit. All45 focused HOST executions and
three unchanged-original Python control comparisons pass. The extra LIE
capacity guard remains in the first table upload. Fresh source-bound
ARM64/SM121 SDK verification now passes58 HOST controls,13 compiled C17 units
and actual bench linking; all numerical CUDA members are retained. Fresh128K
GPU diagnostic matches all2090 fields and256 outputs, independently verifying
4436 binary files. Its algorithm gate retains125: original AR allocates13
cache groups including its dormant MTP head; C allocates12 and makes256 room
checks against original255. Exact accounting/control parity is false. The
HOST oracle did not execute original round/_fill placement and missed the
extra first-decode check; its qualified method-body scope stays unchanged.
[Actual diagnostic and differences](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).
Full allocator/global memory gate/eviction/output clipping/shared buffers/
physical banks/transfers/converged batching and matched timing remain false.
Synthetic1M+7 geometry does not establish actual1M inference.
[Current scope](CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).

## Earlier source-bound checkpoints

The generic C17 owner now prepares same-queue deferred cache retirement without
per-group fences/polls, with6 HOST tests/108 retained original comparisons and
72 new ordered failures per configuration. Separate original-only CUDA storage
passes14 actual KV8/BF16 cases to262151 rows, observing Python3.12 retirement
K,V,KS,VS and Torch native allocator/empty-cache behavior. This fixes the next
backend's ownership target. Native CUDA allocator/dynamic state/graph selection
is still pending; no new native model/performance acceptance follows.
[Separate scopes and next selection](CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage).

The original-profile C17 model graph now selects the storage-bound prefill
entry.27 focused HOST executions pass78 graph cases and28 failure boundaries
per configuration, including short prompts. No wait/upload/worker is added.
Arena admission remains a conservative maximum across original/legacy layouts;
actual state still allocates its final extent. The separate current SM121 SDK
now compiles16 C17/four CUDA units and links the bench, with56 source-identical
ARM64 HOST controls. A fresh C1/128K/KV8 model case passes all2090 fields and
256 outputs, with complete binary/source/artifact/retirement verification.
Whole algorithm/performance qualification remains open.
Fresh leased operator/model acceptance and dynamic allocator/memory-gate/shared-buffer/
transfer/batching/matched timing gates remain. [Receipt](CACHE-STORAGE.md#original-profile-model-graph-selection).

Actual-cache text prefill block/deferred-layer composition now follows
unchanged-original input projection/prep, whole-piece pooling, 256-row windows,
gate/output projection and deferred HC/MoE order. Original fixed score stride,
compact NCH and numerical call suppression under the QSA threshold agree in
HOST controls: 33 focused CTest executions and 2,076 original structural
comparisons. The oracle keeps original 256-row scratch and compares used
prefixes. Seventeen legacy CUDA bodies and five legacy runtimes stay unchanged;
new scalar compact/grouped CUDA source compiles and passes the selected
C1/128K/KV8 model case, with broader GPU shape/fault coverage still open. This
closes the stated HOST prefill contract. Actual model selection, dynamic state,
original allocator/memory gate/shared buffers/transfers/batching and fresh
whole-model/matched timing gates remain. [Receipt](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

The current mapped-PLE/reserve path now passes a fresh source-bound ARM64 SDK:
40 focused Release/sanitizer controls,23 current C17 units and actual bench
linking, with68 archives and retained numerical members preserved. No CUDA
numerical unit is recompiled and no model forward runs in this build. Its fresh
selected C1/128K GPU comparison now passes2090 complete fields/2.83GB, all256
logits/samples/outputs, final pending metadata and original numerical dispatch.
The field manifest remains identical to the entire preceding2090-field case.
Current mapped gather/read-ahead and admitted reserve/score stride are used.
Fixed allocation, shared buffers,
transfer placement, broader batching and matched performance remain gates.
[Current integration evidence](CUDA-QWEN-PATH.md).

## Dynamic cache byte ownership prepared

Actual per-stream cache extents now reach C17 block/deferred-layer composition
through a derived storage binding. Original projection/attention/gate/HC/MoE
submission order is preserved.24 focused HOST executions and612 unchanged-
original comparisons pass, including90 enclosing-builder table/view cases.
Each configuration covers240 composed geometries and8347 injected failures.
Retained metadata/cache/capacity loans cannot alias the consumed previous
branch or pending output. Eleven CUDA bodies and three legacy runtime sources
stay unchanged. Original prefill and dynamic state/graph/session selection,
new DEVICE guard qualification and allocator/memory-gate/shared-buffer/
transfer/batching/full-model/performance gates remain. [Scope](CACHE-STORAGE.md).

Multi-stream C17 storage composition now retains actual per-stream cache
extents while preserving original fixed score stride and compact partial NCH.
15 focused HOST executions and522 unchanged-original comparisons pass,
including90 new Step/layer table/view cases. Eleven retained CUDA bodies stay
SHA-identical to6d9544b. New integer DEVICE capacity guards now compile;
their numerical execution, sealed capacity publication and model selection
are not qualified. Prefill and dynamic model state integration
remain before original allocator/memory-gate/shared-buffer/transfer/batching
and fresh whole-model/performance gates. [Exact scope](CACHE-STORAGE.md).

QSA primitive contracts now separate actual key/pool/rotary storage from fixed
score-column stride without changing its numerical source body.12 focused
HOST executions and432 unchanged-original shape/launch comparisons pass.
Actual prefill/model selection and per-stream DEVICE bound qualification, dynamic state and
CUDA wrapper/model qualification still require integration. These HOST controls
add no whole-engine/performance acceptance. [Scope](CACHE-STORAGE.md).

Shared C17 storage now reproduces original cache initialization and per-layer
resize byte operations in HOST controls: six focused CTest executions and108
unchanged-original comparisons pass, including whole allocated bytes, live
peak, growth, shrink and same-size versioning. The observed CPython3.14
retirement permutation is explicit test policy. No original source is edited
and no model executor selects this owner yet. Physical storage loans must be
separated from fixed QSA/workspace stride before actual CUDA state integration.
Original allocator/event scheduling, memory gate/eviction, shared buffers,
physical banks, transfers, converged batching and fresh full-model/performance
gates remain. [Exact coverage and receipt](CACHE-STORAGE.md).

## Physical cache reserve integrated and HOST-qualified

The original-cycle bench now selects reserve7 through shared C17 state/cycle/
graph/session/execution. Logical262144 becomes physical262151/QSA stride65538;
ABI3 token limits remain logical.60 focused HOST executions and486 unchanged-
original comparisons pass (432 new extent/shape plus54 preceding controls).
Real owner/stub checks include256K/1M, both KV dtypes, physical mismatch and
logical-padding refusal. This closes the stated HOST reserve/stride contract.
Dynamic256-row/8192-step growth, shared35/7/2083-row workspaces, broader batching,
transfer placement, physical allocation and fresh ARM64/GPU/model qualification
remain before whole algorithm or performance parity. Original small-context
unused native QSA scratch remains disclosed. [Contract and receipt](CACHE-EXTENT.md).

## Shared original read-ahead ownership prepared

The model-independent [C17 keyed future owner](READ-AHEAD.md) now reproduces
the frozen original's depth2 duplicate/eviction/pop-once rules and independent
future/direct progress in HOST controls. Nine unchanged-original comparisons
and six Debug/Release/ASanUBSanLSan CTests pass. This is a necessary shared
ownership component. The original-cycle bench now binds model-wide per-table
futures, actual next prompt pieces, predictive history and common readiness.
The model now shares a lazy gather pool between each table's current/future
dispatch lanes, with one future worker per table and one additional direct
I/O worker off the inference creator.24 focused HOST executions and30 exact
original comparisons qualify this wiring and full raw-to-pinned bytes.
The original also performs that pinned copy; its previous description as an
automatically additional native step was incorrect. The new
[HOST flow source audit](benchmarks/2026-10-05/read-ahead/host-flow-audit.json)
records the actual open differences: original per-file unsorted/duplicate
row copying and balanced parts versus native sorted/coalesced component reads;
whole transfer placement, physical storage, broader batching and memory.
The selected original-cycle path now replaces those sorted/coalesced reads
with shared C17 read-only byte-file maps and exact original per-file balanced
jobs, preserving duplicates. All jobs submit together, including batches over64.
33 current HOST executions and54 original comparisons pass, including actual
job indices and complete copied bytes. The preceding audit/receipts stay
immutable. [Mapped gather scope and source-bound evidence](ROW-GATHER.md).
Full physical/typed-map allocations, transfer placement, cache reserve/stride,
broader batching and a fresh source-bound ARM64/GPU/model witness remain gates
before the PLE or whole-engine algorithm gate can close.

## Original multi model graph C1 numerical/dispatch witness qualified

Original-cycle sessions construct the multi graph, charge pinned/DEVICE table
storage and select the deferred multi attention layer for decode. Tables come
from current state loans, with two exact uploads before embedding on the
borrowed stream. Fixed metadata/staging is immutable through READY/failure
drain; begin/step adds no allocation, wait, stream or worker. Seven focused
HOST CTests pass per configuration and18 ARM64 SDK Release/sanitizer controls
pass, with74 archives unchanged and no numerical/CUDA recompilation.

Actual C1 at prompt131072/output256 now passes2090 complete fields, all256
whole-vocabulary logits/device samples/output IDs, pending metadata,19200
complete prefill dispatch records and24 actual attention launch traces in
original stage order/grid/block geometry. Both paths check DEVICE tables at
all3060 decode-layer entries. R6 explicitly reuses source/executable-bound
native R5 evidence with2353 retained witness hashes and runs unchanged original.
No capture/replay, stream reassignment or duplicate numerical execution occurs
in these observers. All earlier failed diagnostics retain their actual exits.

This closes the stated selected-model numerical/observed-dispatch case, not
whole-engine algorithm parity. Original slots5/depth6/cache262151/stride65538/
bufferRows35 differ from native cache262144/stride65536 and conservative
maximum-row scratch. Physical reserve/stride/workspace/memory parity, PLE
next-piece read-ahead, broader batching, cache growth, whole-model graph
ownership, wider stage/shape reviews and matched uninstrumented performance
remain open. [Exact scope, fields, traces and receipts](CUDA-QWEN-MULTI-GRAPH.md).

## Multi attention connected to block/deferred-layer composition

An additive immutable C17 owner binding now connects multi prep/pool, per-stream
QSA, chunks/merge to projection/gate and deferred HC/MoE. Numeric descriptors
are derived from the enclosing block. Old layouts/entry points stay unchanged.
Whole validation covers all retained cache/table/HOST loans against the entire
layer and incoming deferred branch; pending output is preserved on every
submission failure. No wait, allocation, worker, HTTP or commit is introduced.

Four focused HOST CTests pass Debug/Release/ASanUBSanLSan for both cache dtypes,
one/three streams, two table layers, capacities128 through1M, dense/sparse
ends, BF16/FP32-slice output, both MoE modes and all failure/alias boundaries.
These fixtures are not GPU/model inference. The subsequent graph selection
above adds retained/pinned/sealed tables and passes the stated C1/128K GPU
witness. Wider algorithm/memory/batch/performance gates remain open.
[Scope and commands](CUDA-ATTN-MULTI.md#additive-block-and-deferred-layer-composition).

## Original multi attention GPU operator qualified

The current multi candidate now passes direct GPU controls against unchanged
TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788. A real first mismatch was
found in BF16 chunk partials: current original uses kWidth2, while the preceding
native body used kWidth4. The multi path now reproduces kWidth2 for BF16 and
kWidth4 for KV8. Current original TTGIR/PTX confirms both orders; upstream is
unchanged. Earlier single-entry arithmetic remains separate.

Dedicated `.158` native-attn-multi-equal-input-r5 finishes0/all8 arms. Thirteen
ordinary controls match **248 complete fields/2,607,220,968 bytes per phase**,
both direct and after two captured graph replays. Actual numerical kernel order,
grid and block geometry also match. Cases cover1..5 chunk strides, BF16/KV8,
1/2/3 streams, dense/sparse mixed rows, incomplete pooled blocks, the long
selector threshold and a synthetic1M bound (KV8; BF16 through256K capacity).
Fault/recovery and each of four CUDA tools pass the same two mixed-stream
controls/56 complete fields/98,437,808 bytes per phase. All tool summaries
report zero errors; racecheck has zero warnings/hazards.
[All source/artifact-bound controls](benchmarks/2026-10-05/model-cycle/attention-multi-qualified.json),
[complete ordinary field hashes and actual graphs](benchmarks/2026-10-05/model-cycle/attention-multi-fields.json),
[contract and limits](CUDA-ATTN-MULTI.md).

Only one numerical archive changes in a private SDK;81 others stay identical.
The facade links those actual archives without numerical recompilation.
Supervisor322512/start91727182 is absent, launcher reaped0 and all fresh lease/
source/artifact/reference STOP/configuration/free-GPU postflight checks pass.
Previous diagnostic/compiler/numerical failures remain intact.

This qualifies the stated multi operator matrix. The subsequent graph/session
selection now passes HOST/SDK controls and the stated complete C1/128K model
witness above. PLE next-piece read-ahead, wider stage/shape
reviews, dynamic cache growth, broader batching and whole-model graph ownership
remain open. Explicit LIE status/plan work, different shared allocation and the
extra small-capacity scratch reservation are recorded rather than treated as
execution/memory-performance equivalence. No new throughput comparison is admitted.
## Four original multi dispatches built in a private SDK

The next candidate implements prep and pool through the row/stream/cache
tables, sparse streams' individual score/selection windows, common chunks
and the original four-warp/two-KV-head merge. Whole C17 validation precedes
submission, with no new worker, stream, allocation, wait or commit. Explicit
LIE finite/status and retained-loan work remains visible. The previous
single-state entry stays available; the new model selection is not yet wired.

Four focused contracts pass Debug/Release/ASanUBSanLSan; eight ARM64 contract
controls and the SM121 SDK delta pass on dedicated `.158`. Six units compile,
three numerical archives change,76 old archives remain identical, and three
new C17 archives contain tables/contracts/composition. Controller/children are
retired and all lease/source/artifact/reference STOP/free-GPU checks pass.
[Contract, exact receipts and remaining gates](CUDA-ATTN-MULTI.md).

This is compilation and HOST ownership evidence. Equal-input original multi
GPU arithmetic/dispatch, fault/replay and actual model integration remain
unqualified. Small-capacity scratch still has an extra unused reservation.
PLE read-ahead, wider reviews and whole algorithm/performance gates remain
open; no comparative throughput is admitted.

## Original decode tables reproduced in the shared C17 core

The next decode restoration now has a generic `lie_row_tables` library linked
by `lie_core`. Each step packs current opaque cache loans, row positions,
stream IDs and stream first/counts in the exact original table order. It has
no numerical/device read, allocation, thread, wait or HTTP dependency and
preserves the shared reactive owner/completion contracts.

GCC and Clang each match the unchanged pinned `attn_multi.Step` constructor in
280 HOST cases:776 complete fields/1,135,208 bytes. Mixed rows, moved pointers,
ordinary/MTP and optional image-position metadata are included. Debug, Release
and ASan/UBSan/LSan ownership/refusal tests pass. This qualifies only HOST
metadata; MTP/vision computation stays in its separate fork.
[Contract and receipts](ROW-TABLES.md).

The decode discrepancy remains open until the four multi kernels, per-stream
sparse selection and actual model path use these sealed tables and pass GPU
comparison. The original multi merge grid is `(rows,kv_heads)`/four warps;
the current native single-state merge uses `(rows,query_heads)`/two warps.
That launch decomposition must also be restored, even though preceding numerical
fixtures agree. PLE read-ahead, wider reviews and the whole-path algorithm/
performance gate remain open. No new comparative timing is admitted.

## Original prompt stage order verified in the actual model

Runtime checkpoint `1f4cbe1` passes native-qsa-pool-model-r1 on dedicated `.158`.
Observer-build, native and unchanged original all exit0. The complete prefill
dispatch witness is byte-identical: **19200 records/499578 bytes**, covering
all64 pieces and12 attention layers. It records768 whole-piece pool launches,
then6144 windows each of score/select/attention, in the same order, with every
actual device position, row count and context bound checked. This verifies
once-per-piece pooling and each window's end for this physical128K fixture.

All **1944 numerical fields/2,825,683,824 bytes** remain byte-identical to the
unchanged original and to their preceding qualified values. Complete logits,
all256 device samples/output IDs, both pending state banks and final metadata
agree. Physical prompt131072/output256, cap262144/chunk2048/KV8/C1/I/O16,
no MTP. Original warmup state is preserved; only physical bank labels are
mapped to the request-relative witness. Shared reactive ownership stays.
[Terminal receipt](benchmarks/2026-10-05/model-cycle/qsa-pool-model-qualified.json),
[every dispatch record](benchmarks/2026-10-05/model-cycle/qsa-pool-model-dispatch.json),
[unchanged complete field inventory](benchmarks/2026-10-05/model-cycle/qsa-selector-model-fields.json).

The prompt pooling/window-bound discrepancy is addressed for this checkpoint.
Supervisor247090/start91069669 is absent, launcher reaped0; sources/artifacts,
reference STOP/configuration and free-GPU postflight pass. Both GPU peaks75C,
minimum firmware margins11C, no violations/tuning. Diagnostic waits exclude
throughput. Whole-path algorithm parity, decode attention multi tables, PLE
read-ahead, wider stage/shape reviews, model GPU fault/replay and actual1M model
inference remain open. This does not admit a new performance comparison.

## Whole-piece prompt pool and window launch bounds restored

The next candidate separates the original prompt stages. The C17 attention
composition pools all2048 piece rows once at the original piece position, then
scores/selects/attends each256-row window to its own end. Pool status stays
immutable through all windows; row status resets only for the current window.
Sticky faults, borrowed spans/stream and asynchronous publication remain.
No new worker, compute stream, host wait or allocation is introduced. Separate
pool/rows C entry points reuse the existing ABI; pool-only descriptors require
query/score/row-status spans empty and need no piece-sized scoring workspace.
The original score/pool arithmetic bodies and standalone combined entry remain.

Two focused contracts pass GCC Debug, Clang Release and ASan/UBSan/LSan.
Private `.158` native-qsa-pool-window-r1/capsule608cf19e1e9cd57b finishes0/all 17
arms: two ARM64 contracts in each Release/sanitizer configuration, three-unit
SDK delta, ordinary/sanitized diagnostics and all four CUDA tools. Only three
archives change;76 other archives remain identical. Forty complete QSA cases
match current original scores and check split-pool windows, preserved statuses,
faults and graph replay through synthetic1M. Thirty-six attention cases compare
complete output/cache state and sticky fault recovery at actual window bounds.
The historical MIT pool binary remains a supplementary unchanged control;
it does not establish current original pool ABI or vision acceptance.
[Operator/SDK receipt](benchmarks/2026-10-05/model-cycle/qsa-pool-window-qualified.json).

Supervisor233989/start91021083 is absent; launcher reaped0, all postflight
preservation/reference STOP/free-GPU checks pass. Actual-model campaign
native-qsa-pool-model-r1/capsule575b6f12491d4fb2 is admitted only after this
retirement. It checks all1944 preceding whole numerical fields and the complete
19200-record pool/score/select/attention dispatch order. The successful terminal
receipt is recorded above; prior model evidence was not automatically applied.
Attention multi tables, PLE read-ahead, wider
stage/shape reviews and the whole-path algorithm/performance gate remain open.

## Restored QSA selector verified in the actual model

Runtime checkpoint `2df8c5b` is now integrated in a private complete model SDK.
Only `qsa_select.cu` is rebuilt into `liblie_cuda_qsa.a`; 78 other archives
remain byte-identical to the output-slice SDK. Two focused ARM64 contracts
pass in Release and ASan/UBSan/LSan with CUDA devices hidden. All build arms
and the source/artifact/reference STOP/free-GPU postflight finish0.
[Source and artifact binding](benchmarks/2026-10-05/model-cycle/qsa-selector-model-preparation.json).

Actual `.158` campaign `native-qsa-selector-model-r1` finishes0 for observer
build, native model and unchanged original. All **1944 complete fields** match:
2,825,683,824 bytes. The preceding1848 fields retain their exact values;
96 added fields capture QSA scores, selected IDs, counts and sparse flags in
first/final decode at all12 attention layers. Every3060 decode selection uses
the original TB8192/16warp policy;6144 prefill selections are observed. All256
full-vocabulary logits, device samples/output IDs and final pending metadata
agree. Physical prompt131072/output256, cap262144/chunk2048/KV8/C1/I/O16,
no MTP. The ASan/UBSan/LSan diagnostic retains the previous output/HC witnesses.
[Terminal receipt](benchmarks/2026-10-05/model-cycle/qsa-selector-model-qualified.json),
[complete field hashes and sizes](benchmarks/2026-10-05/model-cycle/qsa-selector-model-fields.json).

This qualifies the restored selector's integration for the stated fixture.
Prefill still pools each256-row window and uses whole-piece-end launch bounds;
the original pools once and launches to each window's end. Both policies are
recorded explicitly. These differences, attention multi tables, PLE read-ahead
and wider stage/shape reviews remain open. Capture waits exclude throughput;
whole-path algorithm parity, model GPU fault/replay, batch/mixed forward and
actual1M model inference are unqualified. Supervisor223754/start90881295 has
retired, launcher reaped0; all postflight checks pass. Native/original GPU peaks
73/75C, minimum firmware margins11/11C, no thermal violations or tuning.

## Original long-QSA selection restored and qualified

The next numerical port now follows the frozen original long-selector policy:
four ordered-key byte-radix passes, TB4096/8 warps for windows of at least64
rows and TB8192/16 warps for smaller windows. Listing computes equal/chosen
prefixes across the entire TB tile, emits ascending IDs with lower-ID ties,
and stops after TOP blocks are placed. The short33-step cutoff path remains.
The C ABI, borrowed stream, capacities, guards and publication rules are unchanged.

Private `.158` campaign `native-qsa-selector-r1` exits0/all ten arms. Thirty
same-device, equal-input comparisons with the unchanged original `_launch_select`
match complete IDs/counts/sparse bytes: six context/row combinations with five
patterns, including ascending/descending inputs, ties and signed zero. They
cover the short/long threshold,63/64/65-row dispatch and256 rows at a synthetic
1048576-token bound. Full native Release/ASan small/long controls plus memcheck,
initcheck, racecheck and synccheck pass64 complete fixture cases, including
chunk invariance, graph replay/refusal and last-consumed-score numeric faults.

[Source/artifact-bound receipt and all controls](benchmarks/2026-10-05/model-cycle/qsa-selector-qualified.json).
The two focused CPU contract tests pass in GCC Debug, Clang Release and
ASan/UBSan/LSan. The retained sandbox CTest exit8 is LSan's ptrace refusal;
the same leak-enabled tests pass0 outside that sandbox.

This closes the long-selector policy/listing discrepancy at the operator level.
The isolated qualification was followed by the integrated SDK/model campaign
above; each result retains its own exact source/artifact binding.
Synthetic1M selection is not actual1M model inference. The original whole-path
review below remains bound to its preceding sources. Prompt QSA pooling/window
bounds, decode attention tables, PLE read-ahead and wider stage reviews remain
open; there is no new throughput or full-path algorithm acceptance.

## Output-slice restoration verified on the actual model

The subsequent native checkpoint `32a5209` restores the output-projection/HC boundary
for the opt-in original decode, in both linear and attention layers. Split-K
QMM emits all FP32 slices into preallocated graph storage; the following HC
sums them in slice order and rounds once before the original BF16 blend.
The standalone QMM contract is unchanged. Within these composed branches,
`output_f32=1` explicitly means retained `[split_k,rows,dims]` slices and is
refused for prefill or unsplit shapes. All slice extents participate in alias,
guard and budget checks. Attention's finite observer checks every FP32 slice.

The shared C17 state/session/generator, pending acceptance and borrowed stream
remain in use, without another worker, stream, per-round allocation or host
wait. The old reduced-BF16 path remains available. Seven focused metadata/
ownership tests pass in GCC Debug, Clang Release and ASan/UBSan/LSan, including
short buffers, last-slice alias/guard rejection, HC consumer binding and every
submission failure boundary. These tests do not execute model arithmetic.
The dedicated `.158` SDK delta and seven ARM64 fixtures in each of Release
and ASan/UBSan/LSan pass. Capsule `21556b627699f60a` rebuilds eight translation
units in seven private archives; 72 other archives remain byte-identical.
The build controller retains exit 125 because Docker returned identical mounts
in a different list order. Independent leased postflight
`native-output-slices-verify-r1` exits 0 after checking all mount fields,
source/artifact hashes and retired process identities. Both receipts remain in
the [preparation record](benchmarks/2026-10-05/model-cycle/output-slices-preparation.json).
The GPU is free and the reference remains stopped.

The subsequent `native-output-slices-model-r1` GPU campaign exits 0 for the
observer build, native model and unchanged original. All **1848 complete fields**
match byte for byte: 2,822,338,080 bytes. These include the preceding 984 fields
(unchanged values), every full-vocabulary logit/sample/output ID and 864 new
boundary fields across all 48 layers in first/final decode rounds. The new
fields capture BF16 input, FP32 input sums, all eight FP32 output slices,
incoming residual/injection, outgoing residual/PSS and HC mixed output/sums.
Every one of the request's 12,240 producer/consumer handoffs is checked.

This verifies the restored output-projection/HC boundary for C1 AR at physical
prompt 131072/output 256, capacity 262144, chunk 2048, KV8 and no MTP.
[Terminal receipt](benchmarks/2026-10-05/model-cycle/output-slices-qualified.json),
[all field hashes and sizes](benchmarks/2026-10-05/model-cycle/output-slices-fields.json).
The diagnostic program uses ASan/UBSan/LSan; its capture waits exclude throughput
interpretation. This is not full-model CUDA fault/replay qualification or batch/
mixed-shape coverage. The controller and owned children are retired, reference
STOP and free-GPU postflight pass. All previous failed receipts remain intact.

The output-boundary finding below is addressed for this new C1 model checkpoint;
the other reviewed differences and wider stage reviews remain open. This result
does not close the whole-path algorithm gate or provide a speed result. The frozen audit below describes its preceding model-qualified SDK;
rerunning that audit against this changed worktree correctly refuses stale
source attribution.

## Required comparison order

The native engine is **not yet an accepted one-to-one conversion** of the
frozen TensorFold path. The owner requires algorithm parity first, followed by
numerical verification and then a performance comparison of those same builds.
No new comparative throughput campaign is admitted while the known path
differences below remain unresolved. Diagnostic GPU runs needed to verify a
conversion are a separate step and retain the existing ownership protocol.

The previous actual-model comparison establishes exact values for 984 complete
named fields, all 256 full-vocabulary logits, device samples, output IDs and
final pending metadata at a physical 131072-token prompt. It does not prove
that the same intermediate operations produced those values. Previously
recorded timing controls remain observations of different implementations;
they cannot establish the cost of Python versus C or of reactive scheduling.

## Historical frozen source review before the restorations above

`tools/tensorfold-algorithm-audit.py` verifies all 815 imported original files
at source pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788` and recipe pin
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`, plus 230 production/build sources
against the manifest of the actual tested native SDK. One header has exactly
two subsequent documentation edits; reversing only those exact edits must
reproduce the whole compiled header hash. No executable source exception is
permitted. The original import, numerical binaries and retained GPU evidence
are unchanged.

The [source-bound inventory](benchmarks/2026-10-05/model-cycle/algorithm-audit.json)
contains file hashes and line anchors for every finding. It is a reproducible
record of a manual source review, **not an automatic equivalence proof**.
Nine further stage reviews remain explicit; neither source hashes nor matching
final outputs automatically close them. The table below records gaps at that
review's compiled SDK, not the current implementation: later restoration and
qualification sections above provide their subsequent evidence.

| Part of the active path | Frozen original | Audited SDK at this historical review | Gap identified then |
|---|---|---|---|
| Decode output projection to HC | Returns ordered FP32 K slices; HC reduces and rounds the branch | QMM cluster reduces to BF16 before HC mode 1 | Fusion/dataflow differs |
| Decode attention at C1 | `attn_multi.Step`, per-row stream/cache tables | Single-state attention block | Selected path differs |
| Prompt QSA pooling | Once for the entire prompt piece | Combined pool/score call for each 256-row window | Operation placement differs |
| Prompt QSA/attention launch bounds | Each 256-row window's end | Whole prompt piece's end retained in each window | Dispatch bounds differ |
| Long QSA selection | Four radix passes; TB4096/8 warps for rows >=64, TB8192/16 warps otherwise | Four radix passes; TB4096/16 warps for both, listing in 512-entry pieces | Geometry/listing decomposition differs |
| Next prompt PLE reads | Reads the next piece while the current piece runs | Current admitted window's jobs | Read-ahead path differs |
| Fault checks and publication | Original engine's mechanisms | Additional finite/status checks, credits, completion and drain ownership | Intentional LIE work to inventory separately |

The QSA selector uses the same ordered keys, short-path 33-step cutoff search
and long-path four radix passes. Its differing work partition is not evidence
of a different top-k mathematical rule. Likewise, an unfused reduction can
compute the same arithmetic result while executing a different GPU dataflow.
Both distinctions matter for the requested one-to-one baseline.

The earlier restorations of pending GDN state, HC prompt fusions, shared HC
buffers, deferred MoE and QSA score tile BB64 retain their existing evidence.
They do not close the remaining differences in this table. MTP and vision
continue in their separate fork. Batched/mixed forward, dynamic cache growth
and single-slot CUDA graphs remain whole-engine obligations; the current C1
fixture cannot qualify them.

## Acceptance order

1. Map each original stage and active branch to its native implementation:
   inputs, state frontier, shapes, layouts, quantization, accumulator precision,
   rounding/FMA boundaries, reduction order and outputs. Review prompt,
   first decode and subsequent pending rounds separately.
2. Restore the selected algorithms and execution decisions, including fused
   consumers, scratch reuse, launch bounds, table dispatch and PLE read-ahead.
   Explicit LIE lifetime/fault/credit work must stay visible and preserve the
   shared reactive core; silently bypassing it is not parity.
3. Verify equal-input intermediate values and state transitions on `.158`,
   then the complete model sequence. Bind all evidence to the exact original
   and native sources/builds. A failure stays recorded and prevents promotion.
4. Once those gates pass, compare uninstrumented runs with identical workload,
   sampling, warmup, repetitions and symmetric cooling/admission. Measure
   prefill, decode and load separately. Profiling instrumentation is excluded
   from throughput acceptance.

Algorithm/sequence review, numerical equality and execution parity are separate
decisions. Algorithm parity does not logically guarantee performance parity:
the generated device code, memory traffic and explicit runtime work can still
have different costs. The final performance objective remains open until it is
measured. No language-based speedup is assumed.

## Reproduce this source audit

The SDK manifest is retained at
`evidence/algorithm-parity-audit-r1/compiled-source.json`; its SHA256 must be
`f5e67c148dcb45649cfe33c0f8a266aae1da84a533c329ac3649e325330e3c8a`.

```sh
python3 -B tools/tensorfold-algorithm-audit.py \
  --compiled-manifest evidence/algorithm-parity-audit-r1/compiled-source.json \
  --output evidence/algorithm-parity-audit-r1/new-audit.json
```

The output file must not exist. A valid audit exits 0 and explicitly records
`algorithmic_parity_accepted: false`, `execution_parity_accepted: false` and
`performance_comparison_acceptance_ready: false`. Adding `--require-parity`
returns 1 for this open gate. This is an expected refusal, not a failed GPU
test. Stale or unrecognized source changes refuse the audit; the frozen report
must not be applied to a subsequent implementation. Initial audit preparation
failures and actual command exit codes remain under the same evidence directory.
<!-- SPDX-License-Identifier: MIT -->

## Selected patched TensorFold to C/CUDA source crosswalk — 2026-10-10

This crosswalk is limited to the pinned recipe-patched Qwen Flash Next path
defined in [the source-conversion gate](SOURCE-CONVERSION-GATE.md): five-stream,
world-one AR, affine4/group32 weights, SSD PLE and KV8, with MTP and vision
disabled. It indexes the detailed source ledgers; it does not turn the
historical 48/48 file correspondence into an algorithm-parity claim.

| Selected original operation and caller | Native owner | Algorithmic boundary recorded in the source ledgers |
| --- | --- | --- |
| Cold load/startup: `weights.load`, `MultiDecoder.warm`, capacity and State initialization | `qwen_mlx_config.c`, `qwen_ple_weights.c`, model/runtime owners | Original layer/read-run order, affine4 group32 packing and plane offsets, selected calibration, warm length/cut and reset order. Installed bytes and generated startup behavior remain later acceptance. |
| Admission/scheduling: `MultiDecoder.admit`, `_make_room`, `_fill`, `_pieces`, `_pass_rows`, `_order`, `_note_passed` | C17 admission and prompt-policy owners; collective begin/client continuation | Slot/eviction/growth decisions, row limits, stable ordering, starvation credit and 16-ending cap are recorded in the gate. These choose work but do not alter tensor arithmetic. |
| Prompt read-ahead/stage: `MultiDecoder._pass`, `forward.read_ahead`, `forward.stage` | `cuda_qwen_collective.c`, prompt-read-ahead and PLE pipeline owners | SSD n-gram forecast precedes the staging-reuse wait; IDs and per-segment PLE gather/copies retain source order and offsets. HOST values cross to DEVICE at the recorded copy/event boundary. |
| GDN: `gdn.py`, `gdn_multi.py`, decode chain and `keep` | `kernels/cuda/gdn_decode.cu`, `gdn_prefill.cu`, `gdn_multi_io.cu`, `src/cuda_qwen_collective*` | Wrapper scratch roles and argument order, FP32 recurrent/gate intermediates, BF16 V, chain/replay order, accepted-row bank selection and convolution/PLE prefix shifts are mapped in [the GDN](CUDA-GDN.md), [GDN cycle](CUDA-GDN-CYCLE.md) and State ledgers. |
| Attention/QSA/RoPE: `attention.py`, `attn_multi.py`, `glue.py` | `attn_prep.cu`, `qsa_score.cu`, `qsa_select.cu`, `attention.cu`, collective tables | MODE0 absolute positions; normalization/partner BF16 boundaries; KV8 code/scale conversion; QSA pool/score/select placement and tie rule; per-stream context bounds; BF16 probability and ordered chunk merge are recorded in the linked attention, merge and QSA ledgers. Generated math/layout acceptance remains open. |
| HC: `hc_fused.py`, `hc_upmix.py`, selected decode path | `kernels/cuda/hc_write_norm.cu`, `hc_prefill_upmix.cu`, `hc.cu` | Selected dispatch guards, ordered group32 affine operations, MMA/conversion points, gate/product BF16 stores, stream accumulation and group sums are recorded in the [fused](CUDA-HC-FUSED-SOURCE.md), [upmix](CUDA-HC-PHASES-SOURCE.md) and [decode](CUDA-HC-DECODE-TILED-SOURCE.md) ledgers. Installed register payload and generated-code acceptance remain open. |
| MoE/QMM: `moe.py`, `qmm.py` | Router, grouped expert, QMM and deferred HC-combine owners | Row-wise BF16 router, FP32 top-k/tie order, BF16 routed weights, shared gate, expert order and affine accumulation are mapped; explicit fault/invalid-ID guards are LIE additions. |
| Final projection and sample: `forward.py`, `_absorb`, `_joined`, sampler callers | Collective forward/final projection, request sampler and stream owners | Final-row selection follows prompt commit; selected greedy sampling uses the BF16 argmax branch and lowest-ID tie rule. Full output/logit equality is later numerical acceptance. |
| KV/PLE State and termination: `kvcache.py`, `state.py`, `decode.py`, `MultiDecoder.round/finish` | `cuda_qwen_state*`, collective request/accept/commit and cache-policy owners | Prompt, accepted decode prefix and mixed prompt-before-decode commit order; PLE tail/history and positions; terminal State reset/reuse are traced in the State ledger. |
| Failure/cancel/close | Original `_pass`/`round` exception boundaries; C17 request, ticket and owner-drain lifecycle | Request-local versus shared-forward failure boundaries are mapped. C retains asynchronous loans through drain where Python has no corresponding cancellation primitive; this is explicit LIE resource/fault ownership. |

The end-to-end prompt-only, decode-only and mixed ledgers connect these rows in
caller order and identify the reactive waits at staging reuse, device
completion and State publication. MTP, vision, TP2/ModelOpt alternatives and
HTTP/frontend behavior are outside this selected baseline; they are not marked
as converted by this crosswalk. The source crosswalk is complete for the
selected profile, while generated-code, numerical, fault-injection and
performance acceptance remain unclaimed and deferred. No build or test was
run. The detailed pinned operation/rounding maps are in [prompt staging](PROMPT-STAGE-SOURCE.md), [GDN](CUDA-GDN.md), [attention matrix](CUDA-ATTENTION-MATRIX-SOURCE.md), [attention merge](CUDA-ATTENTION-MERGE-SOURCE.md), [QSA selection](CUDA-QSA-SELECTION-SOURCE.md), [RoPE](CUDA-ROPE-SOURCE.md), [HC decode](CUDA-HC-DECODE-TILED-SOURCE.md), [QMM/expert](CUDA-QMM-EXPERT-SOURCE-AUDIT.md), [final projection](FINAL-PROJECTION-SOURCE.md), and [sampling](SAMPLING.md); request State and failure ordering is recorded above and in the linked source ledgers.
