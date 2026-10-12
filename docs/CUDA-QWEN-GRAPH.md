# C17 staged Qwen text graph

October12 the subsequent Q8 algorithm adaptation compiles and passes component
GPU gates: K32 integer-dot/original-F16-scale decode, independently rounded
single-BF16 prefill, 192 shape comparisons and 104 cluster/buffered comparisons.
The current headless client relinks while all 121 original link artifacts stay
unchanged. Original-model quality and phase-specific throughput have not been
tested for this arithmetic. The current interface still selects math by row
count; explicit caller mode remains open. IQ2/Q2 now pass independent phase
oracles with K32 signed-IQ2/K16 unsigned-Q2 dots and group scale/bias decode,
single-BF16 grouped prefill and aligned/unaligned fused gate/up. No model run
or performance measurement has used these new algorithms. Prefill/decode
acceptance and dispatch decisions remain independent: a benefit confined to
one phase selects its optimized path while the other retains its qualified
baseline. Inconclusive results remain pending. The measured results below
describe the preceding
`aa738517` checkpoint.

October12 the [IQ2 read-only table comparison](../evidence/qwen38-antirez-dgxspark/qwen38-iq2-readonly-model8k-20261012-r1/comparison.json)
preserves all six 8K/TG256 outputs. Median prefill is 506.549/544.360 tok/s;
decode is 8.606/9.066 tok/s with overlapping trial ranges. The subsequent trace
verifies 52 source hashes/all 22 imported-path checks and 26 graph replays.
The [original tensor inventory and source review](../evidence/qwen38-antirez-dgxspark/qwen38-weight-type-audit-20261012-r3/review.json)
distinguishes source Q8/IQ2/Q2/F16/F32/BF16 types from derived BF16 views and
transient MMA operands. That checkpoint's quantized GEMM uses three-component
arithmetic rather than the reference group-dot/scale decode and single-BF16
prefill strategies. Executed tiling/prefetch/fusion mechanisms therefore do
not establish complete algorithmic parity. The detailed differences remain
in the existing [progress record](PROGRESS.md#actual-weight-formats-and-remaining-algorithm-differences).

October12 the shared intermediate-prefill controller now follows the source
`logits=end==limit` policy. The complete CUDA client links against unchanged
qualified numerical archives. An8K/TG16 trace confirms16 vocabulary projections
instead of19 and1,840 F16 upmix calls instead of1,843, while all1,880 dense wide
calls,192 IQ2/192 Q2 grouped calls and 26 graph replays remain active. Two
unprofiled8K/TG256 trials preserve the preceding full outputs exactly; focused
CPU, ASan/UBSan and target-host composition checks pass. The
[current controller review](../evidence/qwen38-antirez-dgxspark/qwen38-intermediate-head-model-20261012-r1/dispatch-review.json)
records this qualification. Headless windows retain PLE/state/status order and
stay outside decode capture, including one-row chunks. The matched8K N64 versus
wider128 comparison predating this controller change improves median prefill
from453.803 to505.804 tok/s; decode ranges overlap. No original-reference quality
or matched head-omission speedup follows. Earlier numerical trace counts below
describe their own recorded inputs and checkpoints.

October12 [current wider-prefill audit](../evidence/qwen38-antirez-dgxspark/qwen38-wide-prefill-model-20261012-r1/dispatch-audit.json)
verifies940 dense128x128 and192 grouped64x128 calls, both with eight warps,
register reuse/swizzle/raw prefetch and zero reported local-memory spill.
The dense source-default tile0 and expert Pre64x128 geometry are selected;
all12 optional dense shapes pass192 exact GPU comparisons. Native K32 source
stages retain asynchronous prefetch, original N64 split policy and exceptional
fallback boundaries. Grouped results now store directly from registers.
Their total CUDA blocks fall by 49.94% versus N64 (F16 N320 tails:40%);
54,464 kernel calls,42,900 graph-node
calls,52 replays, fusion/short-row counts and all four2K/8K TG16 checkpoint
outputs remain exact. Five focused normal/sanitized CTests, extended grouped
GPU cases and both filtered racechecks pass. This closes the recorded prefill
mechanisms. Original-reference quality, matched throughput and physical
long-context acceptance remain open. N256 is fixture-qualified; the normal
model dispatcher retains source-default tile0. These observations are from
the complete-model CUDA `synapse-lie-bench`; its HTTP backend integration
remains open. Earlier records below describe
their historical tile choices and scopes.

October12 [preceding prefill execution audit](../evidence/qwen38-antirez-dgxspark/qwen38-prefill-register-model-20261012-r1/dispatch-audit.json)
verifies1,132 BM128/grouped register-prefill calls, in addition to17,044
short-row register calls. Dense BM128 decodes each original weight fragment
once per warp/K16 and reuses it across eight M16 tiles;12 MiB L2 row bands use
64-bit flattened-grid arithmetic. Grouped IQ2/Q2 use64-route items, shared
route metadata, four-M16 reuse and inactive-tile skipping. XOR activation
swizzle and raw-byte prefetch execute throughout these paths; shared decoded
weight planes are removed. Dense dynamic shared memory falls16/24 KiB/CTA;
grouped64-route kernels use6 KiB less than the preceding16-route kernels,
with higher register counts and zero reported local-memory spill. The same
54,464 kernels,42,900 graph-node calls and52 graph replays execute. All four
2K/8K TG16 trials preserve checkpoint tokens. Twenty-five BM128 comparisons,
L2 grid bijection,16/64-route/65-row expert cases, filtered racecheck and three
normal/sanitized CTests pass. No public ABI/version, arena loan, host thread or
wait is added. Wider N tiles/source shape policy, reference quality and
comparative throughput remain open. Earlier statements below are historical.

October12 [actual-model cluster audit](../evidence/qwen38-antirez-dgxspark/qwen38-cluster-model-20261012-r1/dispatch-audit.json):
ordered DSM split-K executes8,310 Q8 and1,440 F32 calls. Total kernels fall
from64,214 to54,464 and graph-node executions from51,350 to42,900, while eight
graph captures/instantiations and52 replays remain successful. All four2K/8K
TG16 outputs preserve the pre-cluster checkpoint exactly. Native F16 BM16
uses32 slices and therefore retains the buffered reducer; its2/4/8-slice
cluster mechanism is verified by the component fixture.104 bitwise GPU cases
and filtered racecheck pass. No host wait, allocation, new thread, resident
conversion, public ABI or arena change is introduced. The prelaunch capability/
occupancy check can select buffered fallback; errors after cluster submission
propagate without a retry. Original K-slice addition order and final rounding
are retained. BM128/grouped-expert prefill still uses shared weight planes and
WMMA: full prefill mechanism adaptation, reference parity and comparative
performance remain open. Earlier statements below describe prior checkpoints.

October11 dispatch audit: two original-model2K/context256K/TG16 Nsight trials
verify the adapted Q8/IQ2/Q2 and native F16/F32 Tensor Core paths, cross-CTA
split-K, within-layer HC write/norm, shared GDN, bounded QSA and PLE. Eight
decode graphs instantiate and replay52 times successfully. The preceding
trace exposed a Q8-only HC fusion that was never selected for this model's
F16 up weights. Its source-native F16 adaptation now executes3,104 fused
upmix kernels, with zero separate mix launches. Exact synthetic projection/mix
comparisons pass18 Q8/F16 cases including M2048. HC readout ABI5 permits the
F16 intermediate to be omitted; two prefetch stages and two transient BF16
planes preserve original source bytes and rounded boundaries. F32 BM128
now uses two prefetch stages, fitting GB10 shared memory, and its pipelined
variant executes96 times in the latest model trace. A missing producer/
consumer barrier in IQ2 short-row gate/up is corrected; its distinct-weight
regression passes with the correction and fails with the old library.
Warp-local Q8
split-K is superseded by supplied cross-CTA scratch. These are execution
observations for2K physical prefill, not full-model parity or performance
acceptance. That trace's2K output differs at the first token, preventing its8K
arm. The subsequent decoder repair restores the missing ordered HC PSS
producers before layer0 and after PLE, using the shared CUDA mode0 reduction
without altering H or adding a device wait. Four original-model trials now
pass exact16-token repeatability at2K/8K physical input and256K capacity;
reference parity, quality and performance acceptance remain open. See the
[pre-PSS-repair dispatch audit](../evidence/qwen38-antirez-dgxspark/qwen38-native-prefetch-iq2-model-20261011-r1/dispatch-audit.json).
The [PSS repair review](../evidence/qwen38-antirez-dgxspark/qwen38-pss-refresh-model-20261011-r4/repeatability-review.json)
binds the corrected client and unchanged numerical libraries. The original
affine weight kernel is not selected for this checkpoint. The later shared
LaneTile/ldmatrix/register-MMA adaptation now executes17,044 calls across
Q8/native BM16 and IQ2/Q2 short-route kernels; ten synthetic GPU cases match
WMMA bitwise, and all four2K/8K TG16 outputs remain exact. BM128/grouped prefill
arithmetic, graph/fusion counts and thread count stay unchanged. Source hashes
and actual kernel variants are retained in the
[current register dispatch audit](../evidence/qwen38-antirez-dgxspark/qwen38-register-decode-model-20261011-r1/dispatch-audit.json).
The subsequent direct-lane adaptation removes shared BF16 weight planes from
Q8/native BM16 and IQ2/Q2 short-route kernels and applies the source-derived
XOR activation swizzle. Thirty GPU comparisons pass bitwise; original-format
component fixtures and filtered racecheck pass. The
[current direct-lane trace](../evidence/qwen38-antirez-dgxspark/qwen38-direct-lane-model-20261011-r1/dispatch-audit.json)
confirms17,044 active calls and16/24 KiB less dynamic shared memory per CTA;
all four2K/8K outputs remain exact. BM128/grouped prefill keeps shared weight
planes. Cluster split-K remains open. No complete decode-efficiency parity,
original-reference parity or speedup is established.
The preceding [inter-layer model trace](../evidence/qwen38-antirez-dgxspark/qwen38-grouped-norm-model-20261011-r1/dispatch-audit.json)
also verifies the newly wired decoder/FFN grouped-MoE write/next-attention-norm
continuation:1,472 fused calls,46 per forward, with64 plain boundary writes
and96 standalone HC norms. All26 synthetic GPU cases match separate kernels
bitwise; all four2K/8K TG16 outputs exactly preserve the pre-fusion checkpoint.
The common attention-normalization arena loan prevents REC/QSA scratch aliasing;
the same stream/capture scheduling remains, with52 successful graph replays.
This confirms execution and token preservation for these cases, not original
reference parity, physical 256K acceptance or comparative performance.
Earlier validation statements below describe their preceding checkpoints.

October 11 r2: the current Antirez runtime and numerical paths below compile
and link on the dedicated DGX Spark with CUDA13.0.88/SM121, including all four
declared numeric fixture executables. None is executed in that build-only
window. Numerical/performance gates remain open; preceding statements about
unverified compilation describe the earlier local checkpoints. See the
[build receipt](../evidence/qwen38-antirez-dgxspark/qwen38-spark-port-cuda-build-20261011-r2/collection-review.json).

The additive [original multi graph](CUDA-QWEN-MULTI-GRAPH.md) now owns budgeted
pinned staging and separate DEVICE row/cache tables. Original-cycle sessions
select full-row multi decode; prefill keeps bounded windows. Begin repacks
current state loans, first step uploads exact prefixes before embedding and
retirement retains them through READY/failure drain. Seven focused HOST tests
pass in Debug/Release/ASanUBSanLSan. SDK linking and actual128K model comparison
remain open; no new numerical body or throughput qualification is introduced.

The [deferred-flow candidate](DGX-DEFERRED-FLOW.md) updates stage ordering to
the complete v0.6.1 reference: one mutable H, shared HC scratch, preceding MoE
folded at HC1, in-place PLE after pending writeback, and separate final stream
copy/readout. HEAD_NONE now runs the mixer and validates its selected candidate,
then seals without vocabulary projection or an output loan. Reserved arena
slack preserves the preceding admission plan. Seven Debug/seven sanitizer CPU
fixtures pass; current GPU/model/performance acceptance remains open.

Base-model MoE dispatch now follows complete v0.6.1 multi-decoder policy:
grouped expert arithmetic and BF16 pairs for decode too. Other operators keep
their own modes, and the planner sizes the corresponding validated buffers.
The [first-decode comparison](DGX-MOE-POLICY.md) is exact; full sampled-output
quality/performance gates remain open. This changes no public ABI layout,
reactive demand, completion ownership, thread count or host wait.

`lie_cuda_qwen_graph` composes embedding, PLE, complete linear/attention layers
and the final vocabulary head outside HTTP and client code. It owns a reusable
device workspace, pins the shared weight store, and borrows one active
[session-state transaction](CUDA-QWEN-STATE.md). Submission, completion, output
consumption and accepted-state publication remain separate operations.

This is first-party MIT C17 composition of the existing numerical ports. Stage
order and bindings follow the pinned TensorFold `qwen4_exp/cuda/forward.py` and
`state.py` at `191188075bca56a7c71074a79375eb4c1cb22e1c`. The existing
`third_party/TensorFold-LICENSE` and component provenance apply; this increment
imports no new numerical source or dependency. Spark's `feature/dgx-spark` at
`89eb38d9f552a1b7e8eb0379c7a152baf8e702d4` is the performance reference; the
Antirez Qwen4Exp runtime is the adaptation target. This shared
`lie_cuda_qwen_graph` remains an ordered model execution plan and does not
itself capture CUDA graphs. The separate Antirez Qwen4Exp runtime now has an implementation-stage,
decode-only capture path: it captures the compute prefix and PLE suffix
separately on the owner's stream, keyed by state parity, KV allocation capacity
and context bucket. Prefill remains direct so SSD PLE gathering can overlap the
prefix. First use executes the direct path once while recording both captures;
later matching one-row decode windows replay them. A capture-only failure drops
the cache and keeps the direct path. The path has host key-policy tests only;
CUDA compilation and GPU correctness remain unverified.

The Antirez dense bridge also adapts Spark's WMMA tile/prefetch/split-K policy
to wide original-format F16/F32 projections. Transient BF16 components retain
source precision, with a source-load recomputation for exceptional values.
BF16 dispatch now accepts the shared arena's partial loan and the Spark split-K
planner. All projection scratch remains ordered on the owner's stream, outside
HTTP and client code; the legacy `q8_partials` field carries this dense loan.
Host dispatch/workspace checks pass; the numerical CUDA fixture remains unrun.
Source review corrected the Q8 warp-local split-K path to consume all four
K16 operands per staged K64 block. Q8 and Q2 WMMA arenas/store tiles now have
explicit 32-byte alignment. The expanded Q8 GPU fixture isolates each operand
band across local and cross-CTA splits; these corrections still await CUDA
compilation and numerical execution.

Q8_0 HC up projection and ordered mixing now adapt Spark's fused upmix: 32x128
prefill tiles, 16x64 short-row/fallback tiles, three-stage activation/compressed
weight prefetch and original-format Q8 component expansion. HC readout ABI 4
allows its intermediate `up_output` span to be omitted for this source format;
a supplied span still records the rounded BF16 projection. Layer arena planning
can omit this storage, while the generic head binder conservatively retains
its admitted span. Other source formats keep separate operators. Host span and
composition checks pass; CUDA compilation, numeric parity and performance are
still unverified for this new fused path.

Within each Antirez attention/recurrent layer, HC residual writeback now also
normalizes the next FFN readout in that launch. Private continuations consume
this normalized input without a second norm launch or residual reread. Parent
validation checks the paired H/partial-sum loans and stream before submission.
Original BF16 branch-product/add rounding is preserved. The grouped-MoE
writeback across layers remains separate. Focused CPU contracts pass; CUDA
compilation and numerical qualification remain open.

## Workspace and ownership

The pure C17 planner uses a bound host catalogue, without CUDA calls or payload
reads. It calculates the maximum stage workspace over every layer and PLE
insertion in both PP/TG modes at `max_rows`, and the head at `logits_rows`.
`logits_rows=0` preserves the full-window capacity; explicit values from one
through `max_rows` bound simultaneous vocabulary rows. Two residual banks, final
producer partial sums, two status scalars and `[logits_rows, vocabulary]` BF16 logits
remain outside the shared working arena. The separate status banks prevent
scratch reuse from overwriting the preceding stage's immutable guard.

`device_bytes` is the aligned total. `residual_bytes` includes the residual,
partial-sum and status region; `logits_bytes` and `working_bytes` describe their
own regions. Additional 16-byte alignment between regions means these three
lengths need not sum to the total. Weights, session state, host I/O staging and
CUDA/allocator overhead are excluded. The generic head builder conservatively
reserves unused HC input/partial-sum scratch before aliasing the persistent
producer outputs. In the legacy planner and original prefill, attention windows
above 256 rows reuse a 256-row QSA score,
selection and attention-partial arena. QKV preparation, cache append, output
gating and both projections retain the full window. The planner includes the
two-word device position/fault control and the full attention output. This
follows the pinned reference's bounded attention workspace without adding a
host wait or changing accepted-state publication.

Creation requires every text weight group resident and ready. It checks the
workspace budget before allocating metadata/resources, pins the weight store,
prepares numerical launch settings and allocates one device arena. Partial
failure can return a poisoned handle for checked close. The creator thread and
current CUDA device own every operation. The graph creates no stream or thread;
all stages use the attached state's compute stream. Same-stream ordering permits
working storage to be reused after the previous stage's final consumer/check.

## Stages and transactions

`begin` attaches one matching ACTIVE ticket and takes an external state hold.
It validates geometry, capacity, KV representation and current row count,
without submitting GPU work. Mode 0 selects TG, mode 1 PP. Head modes are
ALL (0), LAST (1) and NONE (2). LAST projects only the final row; NONE is allowed
only for PP and skips the terminal head. Decoder layers process the whole window
in all modes. NONE still seals with the final decoder's propagated status.
ALL refuses an input window larger than its planned logits capacity before
borrowing/holding state or submitting work. LAST admits any decoder window with
one vocabulary row, and NONE uses no output rows. The session plans one logits
row for AR; direct graph callers can retain full or bounded multi-row heads.
Only text RoPE is admitted (`rope_axes=0`). Direct attachment checks geometry,
not checkpoint identity. The [shared session](CUDA-QWEN-SESSION.md) now creates
state and graph from the exact same store; portable checkpoint identity remains
separate work.

Each `step` submits one ordered stage without allocation or a GPU wait:

| Stage | Work and ownership |
| --- | --- |
| Embedding | Stage token embeddings into the first residual bank and initialize its status. |
| PLE | Yield a layer/ordinal/byte requirement until gathered rows are supplied; enqueue H2D, PLE and candidate-tail materialization. |
| Decoder | Construct the complete linear or attention descriptor and propagate the preceding device guard; read accepted recurrent state and write the other bank. |
| Head | ALL/LAST consume final residual/partial sums and project BF16 logits. NONE skips projection. Both paths seal with propagated status. |

PLE runs before its configured decoder layer. Successful submission returns
MORE, PLE or SEALED progress; `LIE_OK` never means completed inference. Numeric
fault guards suppress downstream numerical consumption/writes. Cache producers
must retain the state's append-prefix invariant. A cancelled ticket seals an
aborted outcome without submitting later stages.

Logits can be borrowed only after the state reaches READY with zero numerical
status, a completed head and no cancellation. A valid NONE window returns
`LIE_INVALID` from the
logits accessor without changing its output arguments; numerical failure and
cancellation retain their respective outcomes. Output transfers/consumers must
finish before `retire` releases the graph's state hold. Retirement does not
accept a candidate. The owner subsequently resolves the whole state window,
after all other holds are released. Discard leaves accepted banks/history and
prefix frontier unchanged; numerical failure alone does not poison a reusable
graph. The graph does not sample or publish tokens.

## PLE read-ahead and failure retirement

At a PLE stage, `step(NULL, 0, ...)` returns the exact raw triplet byte count
without submitting that stage. The caller may already have submitted a
[bounded sparse read](IO.md) derived from immutable token/history loans while
preceding GPU stages execute. Resume with the exact gathered layout in pinned
host memory. An incorrect size is rejected before the copy and may be corrected.

The caller owns the I/O ticket and host buffers. Keep the host input immutable
through device completion, including partial submission failure; a failed
completion requires checked draining before release. Hold state while I/O uses
its token/history loans. The graph neither cancels an external I/O job nor
releases its result. Temporary I/O completion and H2D consumption are distinct
lifetime boundaries.

CUDA/launch failures and failed weight-view borrowing poison the graph, which
must be retired rather than resumed. `abort` latches cancellation and seals an
aborted transaction after any submitted stages, including partial stage failure.
Normal retirement requires READY. If the attached state is FAILED, graph close
drains its borrowed stream before releasing the state hold. A failed drain,
free or unpin retains the handle and remaining resources. The graph never
destroys the borrowed stream or resets the device. All external I/O and output
consumers must be quiescent before close.

## Qualification

The [bounded-logits increment](benchmarks/2026-10-03/dgx-logits-memory/verification.json)
passes four focused native Debug/ASan tests, including 78 CPU graph cases,
12 capacity refusals and 31 failure boundaries. The GPU graph fixture runs
78 windows: 48 valid, 18 numerical faults and 12 cancellations. A one-row graph
agrees bitwise with full-storage last-row logits and candidate fingerprints for
PP/TG at rows1/7/33; compact state-only recovery also passes. Graph and session
memcheck/initcheck report zero errors. The original-model chunk2048 metadata
plan saves 1016622080 device bytes per AR session; original payload/runtime fit
are outside this qualification.

The [state-only increment](benchmarks/2026-10-03/dgx-prefill-state/verification.json)
passes six focused native Debug and ASan/UBSan CTests. The CPU graph owner now
covers **30 mode/geometry cases** and the same **31 failure boundaries**. The
real GPU graph has **63 windows**: 39 valid, 15 numerical faults and nine
cancellations. PP NONE/full-head candidate fingerprints match at 1/7/33 rows;
accepted state-only prefixes continue through exact TG recovery. Graph memcheck
and initcheck pass with zero errors and identical emitted records. The following
initial qualification retains its historical suite and racecheck scope.

On dedicated `.158`, **34/34 native Debug and ASan/UBSan CTests** pass with leak
detection. The graph fixture executes real C17 descriptor/alias validation with
a deferred CUDA stub: **24 combinations** of PP/TG, BF16/int8 KV, full/last-row
head and 1/17/33 rows. It injects **31 failure boundaries** across creation,
weight-view borrowing, stage submission, copies, sealing and retirement. These
are ownership/contract tests with no CPU numerical forward.

The real CUDA fixture loads a complete synthetic checkpoint: D512, vocabulary
129, one linear layer, one attention layer, two routed experts/top1 plus shared
expert, and one PLE before layer zero. State capacity is 64 with a 33-row window
and int8 KV. One real I/O worker serves sparse reads through the bounded queue,
with eventfd completion, pinned staging and explicit state/output holds.

Six PP/TG suites at 1/7/33 rows exercise **54 windows**: 36 successful forwards,
12 injected numerical faults and six cancellations. Repeated discard/recovery
has bitwise-identical logits and candidate-state fingerprints; the last-row
head equals the full head's last row. Failed/cancelled candidates preserve the
accepted prefix. Subsequent decode after acceptance, including PP-to-TG, also
recovers exactly after failure. Twelve windows are explicitly accepted. Valid
logits are finite and nonzero. The fixture synchronizes to inspect completion
and device bytes; it is not a production reactor implementation or an overlap
measurement.

Memcheck and initcheck cover all 54 windows with zero errors. Racecheck covers
the nine-window one-row suite in both PP and TG, with zero hazards/errors/
warnings and one analysis worker. These sanitizer runs use capsule
`3c2eed805bb4e62c`. Final capsule `ab07f714e2a68a90` adds graph poisoning on
failed weight borrowing and the corresponding CPU failure injections; Debug,
ASan and the full GPU fixture pass again. Numerical kernels and descriptor
wiring are unchanged between those capsules.

The [receipt](benchmarks/2026-10-03/dgx-graph/verification.json) verifies **22/22
native attempts**, three immutable source capsules and **96 collected files**.
At **2026-10-02 23:55:36.491524 UTC**, all 44 recorded owned identities are
absent and the same lease is free. The loaded reference identity and checkpoint
metadata/shard stats are unchanged. GPU/platform peaks are 48/62.3 C; minimum
sampled MemAvailable is 12710055936 bytes. ACPI is not per-core CPU telemetry;
admission estimates are not reservations/caps and coexistence with the reference
does not provide clean performance isolation.

## Remaining model and performance work

The subsequent [completion bridge](CUDA-COMPLETION.md) replaces the fixture's
initial graph-completion stream drain with pollable notice/watchdog FDs and
owner event observation. Later inspection-transfer drains remain. This advances
device notification without changing numerical kernels or state acceptance.

The complete GPU fixture uses synthetic weights and dense short-context
attention. No original whole-model forward, generated text, sparse/long-context
whole-graph result, BF16 whole-graph numerical qualification, model fit or
throughput result follows from it. Earlier original component and long-context
selector checks retain their own narrower scopes.

The [shared session owner](CUDA-QWEN-SESSION.md) now binds one exact weight
store, graph/state, bounded PLE reads and completion/readback. It advances the
graph without normal stream waits and accepts/discards whole windows. Its
synthetic GPU qualification includes 12 bitwise comparisons against direct
full-head graph execution. Next are tokenizer/sampling, portable checkpoint
identity and committed output through the production shared reactor/core. Executor
ABI 2 still promises completed calls; enqueue cannot satisfy that promise.
Native multi-sequence batching, MTP saved intermediates and accepted-prefix
replay, vision, RAM prefix reuse and optional SSD state persistence remain open.
Shared scratch currently overwrites intermediates that MTP replay may need;
those require separately budgeted preservation or qualified recomputation.
Small-row fused HC, tiled attention scratch, CUDA qualification of the separate
Antirez decode-graph path, and matched C1/concurrent
quality/context/performance measurements remain required.
