<!-- SPDX-License-Identifier: MIT -->
# Experimental transitional execution ABI 2

Shared GDN source ownership update (2026-10-10): the public
`lie_cuda_qwen_gdn_view` layout and ABI remain unchanged and still expose the
primary cycle. The shared owner privately retains a second cycle with its own
round controls, event and tables. The collective selects complete rounds
alternately through its private slots owner (`993bde5a`). GDN acceptance has
a separate completion bridge (`bb902005`); `lie_cuda_qwen_collective_fd`
returns one pollable Linux `epoll` FD aggregating both bridges' notice and
watchdog FDs. The function signature and public view layout are unchanged;
the borrowed FD must be polled, not read by clients. Build and lifetime
checks for this source increment are deferred.
The collective's `accept`/sampled verification may return in IDLE after the
ordered GDN commit is queued, before its GPU result retires. Its private
queued ticket and tables remain owned; another cohort can begin on the other
cycle. `step` also reaps an old result in IDLE, and every nonfailed owner entry
checks it before more work. A later failure poisons the collective. This
source-level sequencing is unbuilt and does not change public layouts.

ModelOpt step ABI 5 (2026-10-09) adds `fault_series` for ordinary full-keep
prompt chunks. `SINGLE` keeps the one-window completion contract. `FIRST` and
`MIDDLE` return queue-only descriptors after their work is submitted on the
same CUDA stream; `LAST` observes the complete series and permits output
publication only when the sticky GPU fault OR is zero. Status descriptors are
copied to DEVICE before the reusable staging event, and cannot be rewritten
until that event reports ready. The flow retains the stream and drains queued
work on checked close before the owner releases State, buffers or collector.
Kept/stopped/callback/controlled prompts continue to use `SINGLE` and a
per-chunk completion. CUDA build and original-weight qualification are pending.

ModelOpt FP8 prompt source update (2026-10-09): face ABI 2 adds an explicit
opt-in FP8 dispatch and borrowed E4M3 row/scale scratch. Scratch ABI 5 and
resource ABI 3 account for those arrays only in prompt mode. Cold ABI 2
selects persistent BF16 group-scale preparation before loading any face;
model ABI 10 requires the cold/resource precision choices to match, and runtime
ABI 2 carries the model options. The default is BF16. ModelOpt's block-FP8
head retains `lane=True`, even when opt-in is active. The borrowed scale and
scratch lifetimes are held by the existing resident store and resource ticket.
The ModelOpt ABI 10 client and engine link on the dedicated `.158` Spark;
original-weight CUDA behavior remains unqualified.

ModelOpt model ABI 10 also adds `table_storage` to startup options. Zero
keeps mapped RAM; opt-in SSD selects the shared sparse PLE reader, allows a
zero-byte whole-table startup budget and disallows page locking. The
storage-selected ModelOpt table plan/create/startup APIs preserve the older
mapped entry points. The benchmark reports `ple_storage` in JSONL.

ModelOpt model ABI 1 borrows an independently opened text catalogue, queued
CUDA memory, direct I/O queue and shared wake. It owns each mapped table
binding, deferred table pipeline, cold resident weights, serial resources,
completion bridge and decode consumer. `advance` progresses table-page and
CUDA-init frontiers; a READY decoder has an exclusive checked loan returned
with `model_decode_release`. Checked close follows reverse dependency order and refuses an active result or
unretired owned frontier.


ModelOpt decode ABI 1 owns one shared-sampler profile and borrows one
exclusive resource ticket for its lifetime. `begin` copies a pending token
and optional draft chain; `advance` progresses table, CUDA forward, sampling
and commit frontiers without blocking. A DONE result loans HOST picks through
`release`. Failed teardown aborts only its own sampler and flow before
retiring the resource ticket. The caller keeps model, tables, memory and
completion alive through checked close.


ModelOpt step ABI 2 accepts `commit.keep=0` only for decode. It submits
stage/compute/status without changing HOST State position/history/bank. Flow
ABI 1 then requires completed output retirement followed by `commit(keep)`
or `discard`; accepted commits have a separate CUDA completion frontier.
Prompt still commits the whole chunk during the forward sequence.

ModelOpt serial resource ABI 1 binds one creator/current-device State and
decode/prompt Buffer pair to a single CUDA memory queue. A window ticket is
exclusive; its retirement is permitted only after row, completion and output
borrowers finish. `lie_cuda_qwen_slot_view.cur/history` are mutable HOST
pointers under that loan (their binary layout is unchanged). The step binder
borrows the resulting descriptors and this owner's prepared numerical launches;
it does not own or copy token, table or layer storage.

`lie_cuda_modelopt_flow` borrows one ModelOpt step descriptor, mapped-table
pipeline and CUDA completion bridge. `start` returns accepted=0 without an
inference submission if the row pipeline refuses admission. `advance` polls
the row ticket and stage event, submits stage/compute/commit/status, arms the
completion, then requires the copied status word to be zero before entering
OUTPUT. `output` loans the completed compute descriptor until
`output_retire`; all borrowed State, Buffer, scratch, table and status memory
must outlive this flow. A failure poisons output/State and checked close
drains submitted GPU work before releasing its metadata. It does not own a
model loader or make an HTTP response. [Scope](ALGORITHM-PARITY.md#modelopt-reactive-serial-window-control--2026-10-09).

ModelOpt step ABI 2 requires a `lie_cuda_status_collect_args` workspace.
`lie_cuda_modelopt_faults_capacity` gives an upper descriptor bound before
binding. The shared `lie_cuda_status_collector` owner budgets and allocates
that many pinned HOST and DEVICE descriptors plus separate DEVICE and pinned
HOST U32 results on the existing memory queue. Borrow its view only after the
previous frontier retires. `lie_cuda_modelopt_faults_prepare` fills
the pinned list and preflights all spans before staging. Producer status spans
must be disjoint through completion, including across decoder layers; the
previous MoE fault used as a PLE upstream guard is listed only once. The step queues the
generic reducer and one D2H result copy after compute/commit. The caller
arms `lie_cuda_completion` after submission, retains every loan until it
reports ready, then rejects a nonzero `host_result` before publishing any
candidate. The collector itself does not arm or retire completion. Any partial
queue error poisons the outer owner. PLE upstream guards alias the previous
layer's MoE fault cell; the first layer's independent guard is reset before
embedding. [Scope](ALGORITHM-PARITY.md#modelopt-completed-fault-boundary--2026-10-09).

ModelOpt scratch ABI 4 budgets a durable DEVICE status region for each PLE
and attention ordinal. `lie_cuda_modelopt_status_work_borrow` carves four PLE
U32 cells and the attention scalar/row/tile cells from this region without
GPU work. The serial binder invokes it directly; its resource descriptor no
longer accepts external fault-span arrays. All cells remain live through the
step's completed diagnostic. Prompt row scratch is reused across tiles only
within its own layer, with the sticky tile cell preserving earlier failures.
The owner also budgets prompt GDN Q/K/V/gate/beta/Y for the admitted row
window. The serial binder borrows these spans and requires a mutable HOST
State.cur pointer identical to the held State view. Its prepared window-shift
launch remains an external device-owner resource.

ModelOpt scratch ABI 4 reserves 16 aligned DEVICE bytes per decoder layer
for the grouped-expert plan's 12-byte counts/fault cell. The serial binder
passes one distinct cell to each layer's unchanged NVFP4 numerical path;
whole-chain validation rejects overlap. The step's status collector reads all
cells after the forward and commit; the outer owner validates its completed
result before publishing output or reusing scratch.
[Scope](ALGORITHM-PARITY.md#modelopt-per-layer-moe-fault-retention--2026-10-09).

`lie_cuda_modelopt_serial_bind.position` is the State's HOST position at the
start of the text segment. The binder uses `position+rows` for prompt
attention, matching each tile's actual key end in TensorFold. Decode may use
an explicit larger context bucket; zero means the actual end. The step entry
requires this position to match the mutable commit State position.
[Scope](ALGORITHM-PARITY.md#modelopt-prompt-attention-tile-context--2026-10-09).

`lie_cuda_modelopt_step_submit` borrows a cold-bound single-PLE pipeline,
ready row result, accepted token window, complete serial binding resources,
caller-owned layer array and commit State. It checks staging readiness without
a blocking wait and returns `ready=0` without new submission if the pinned
HOST copy is still active. On success it returns `ready=1` and a borrowed
compute descriptor; neither means GPU completion or validated output.
`lie_cuda_modelopt_rows_gather/prefetch` use the catalogue's n-gram plan and
the State's I64 history to submit copied row IDs to that same reactive
pipeline. The caller owns the ticket, result observation and release.
The outer owner retains every loan and poisons/drains after a partial error.
[Scope](ALGORITHM-PARITY.md#modelopt-single-window-source-submission--2026-10-09).

`lie_cuda_modelopt_serial_commit_*` borrows one already-enqueued ModelOpt
compute descriptor, its matching State/buffer views, mutable HOST State
bank/history/position fields and a prepared window-shift launch. Validate
preflights replay and window-shift descriptors; enqueue preserves original
decode replay/flip/shift and PLE/position order. The model-independent
`lie_cuda_scalar_u32_enqueue` queues the DEVICE position write. A success
means queue submission and HOST metadata advancement, not GPU completion.
The caller owns retained loans, final device fault checks and poisoning after
partial enqueue failure. [Scope](ALGORITHM-PARITY.md#modelopt-serial-accepted-prefix-commit-source--2026-10-09).

`lie_cuda_modelopt_bind_serial_compute` constructs one ordered TP1 text
segment from a borrowed catalogue, resident model, shared buffer/ModelOpt
scratch views and State/cache work. The caller retains the output layer
array, State and all other loans through actual completion. Distinct
attention/PLE status cells are carved from the scratch owner. RoPE is bound
from the resident model. A failed
bind leaves the output layer array undefined; no GPU work is submitted.
Serial prompt GDN shifts each State convolution window before the projection
workspace is reused, then flips its bound State bank. The caller must rebind
after each prompt submission, poison the State on any partial enqueue error
and retain all loans through completed fault checks. Graph replay requires
its own State-bank protocol and is not yet supported. Decode accepted-prefix
commit and cache/frontier publication remain with the outer owner.
[Scope](ALGORITHM-PARITY.md#modelopt-ordered-tp1-serial-binding-source--2026-10-09).

`lie_cuda_modelopt_stage_*` borrows a held Qwen buffer view on one CUDA queue
and a completed PLE pipeline result. The caller polls `stage_ready`, stages
token IDs and disjoint n-gram head-row ranges, then calls `stage_finish` to
record the CUDA event. The table ticket may be released after its bytes have
been copied to pinned HOST storage; the buffer hold remains until H2D copies
complete. Reusing any pinned staging range before `stage_ready` reports ready
is invalid. A returned CUDA error may leave partial queue submissions and
poisons the outer inference owner.
[Scope](ALGORITHM-PARITY.md#modelopt-token-and-n-gram-row-staging-source--2026-10-09).

`lie_qwen_ple_pipeline_*_modelopt` borrows an ordinal-ordered table-binding
set and the ModelOpt catalogue. Plan/create admit the same bounded mapped
reader and reactive row futures as the MLX path; startup map requires the
already-checked table binding and startup readiness requires every started
page read to retire. `lie_cuda_modelopt_cold_attach_tables` borrows this
pipeline and its mutable bindings after startup enable, checks their identity
and shared reactor wake, then handles PLE map/start at the original cold-load
points. The GPU constant
bytes are published through `lie_cuda_qwen_modelopt_ple_check_table` without a
second payload read. The caller closes cold, drains and closes the pipeline,
then closes bindings and catalogue/index. Failed loads seal startup as failed.
[Scope](ALGORITHM-PARITY.md#modelopt-mapped-table-cold-and-reactive-row-path--2026-10-09).

`lie_qwen_ple_weights_open_modelopt` converts a borrowed ModelOpt PLE
catalogue view into the shared C17 mapped HostTable binding. It owns affine
shard views, borrows the index and n-gram plan, and checks that every physical
component still matches the catalogue. Close the mapped host reader first,
then the table binding, then the catalogue/index. The table must pass the
shipped-constant check before gather. No mapping or payload read occurs in the
binding call. [Scope](ALGORITHM-PARITY.md#modelopt-mapped-n-gram-table-binding--2026-10-09).

`lie_cuda_modelopt_bind_serial_gdn` borrows the original State layout and
view and binds the current/alternate recurrent banks, per-linear scratch and
convolution history for a decode GDN branch. The caller retains the State and
launch through completion and owns State advancement.
`lie_cuda_modelopt_bind_serial_prefill_gdn` binds a no-cut prompt segment
with separate prompt-sized Q/K/V/gate/beta/Y and convolution-tail candidate
loans; kept-point cuts remain with the outer owner. The serial prompt binder
also takes a prepared window-shift launch and mutable State.cur loan so its
GDN branch can shift and flip at the original per-layer point. The ModelOpt attention
contract admits the absent QSA score buffer at capacity <=2048 and validates
the actual capacity-sized attention partials.
`lie_cuda_modelopt_bind_serial_text_attention` maps one State position/cache
to the shared Buffers, resident scales and caller-owned fault words; it takes
an explicit logical context and cache bit format and makes no cache commit.
Attention ABI 2 records the physical `cache_capacity` separately from fixed
scratch capacity; zero retains the fixed extent for existing constructors.
The outer owner must supply and seal completed GPU faults.
[Scope](ALGORITHM-PARITY.md#modelopt-serial-state-gdn-and-dense-attention--2026-10-09).

`lie_cuda_modelopt_bind_*` converts borrowed shared Qwen buffer and ModelOpt
scratch views into checked GPU arguments for embedding, BF16 HC, native
faces, routed/shared MoE, PLE, GDN/attention branch faces and finish. The MoE
binders require previously prepared launch descriptors and reserve three
independent shared output
arrays; they return deferred pairs, never a combined model output. PLE binds
the original staged affine4 or BF16 table rows, key/value projections and
resident norms, while the caller owns its State tail and four device status
words. Branch binders wrap caller-owned GDN/attention State/cache descriptors
and check their original shared buffer slots before composing native faces.
`lie_cuda_modelopt_bind_compute` joins an ordered caller-owned decoder array
to the shared embedding and final step; the compute entry performs its
whole-chain validation once immediately before submission.
The scratch layout retains its admitted rows, max ends, mode and compute
major; its view exposes the pinned creator queue. Both views must use that
same queue. Finish returns `pending=NULL` for the complete compute chain,
which derives the last deferred MoE output; standalone callers must install
their own pending and validate before enqueue. Multiple prompt ends require
separately staged DEVICE I64 indices. No binder submits GPU work.
[Scope](ALGORITHM-PARITY.md#modelopt-shared-buffer-binding-source--2026-10-09).

`lie_cuda_modelopt_scratch_*` supplies ModelOpt-only numerical arrays beside
the existing Qwen State/Buffers owner. Its C17 plan derives maximum BF16 HC,
face, PLE and plain shared-FP4 scratch from cold-loaded resident weights and
one window geometry. Scratch ABI 2 records the normalized independent
`moe_prefill` mode: 2 means follow `prefill`, while 0/1 choose the MoE pair
dtype explicitly. A borrowed view contains two disjoint face banks and
status/row-selection arrays; the caller keeps it alive through actual GPU
completion. Partial create/close uses the shared resident-store contract.
[Scope](ALGORITHM-PARITY.md#modelopt-numerical-scratch-owner--2026-10-09).

`lie_cuda_modelopt_compute_*` is the C17 one-segment TP1 text numerical
chain. It borrows cold-loaded ModelOpt weights and caller-staged GPU IDs,
PLE rows and per-layer State/buffer descriptors. A NULL caller `previous`
is replaced with each preceding layer's deferred GPU MoE result. Success is
queue submission; the caller checks embedding, attention, MoE and gather
faults after completion before exposing model output.
[Scope](ALGORITHM-PARITY.md#modelopt-text-compute-source--2026-10-09).

`lie_cuda_row_gather_*` is a model-independent first-dimension GPU copy for
contiguous BF16/F32 rows, with DEVICE I64 indices and a cumulative U32 fault.
`lie_cuda_modelopt_finish_*` binds the deferred MoE result, selected prompt
rows, BF16 mixer and native head face. The caller must retain and check the
gather/MoE fault words after actual stream completion before publishing logits.
[Scope](ALGORITHM-PARITY.md#modelopt-final-mixer-and-head-source--2026-10-09).

`lie_cuda_modelopt_layer_*` accepts prepared ModelOpt resident weights and
caller-owned GPU buffer/cache arguments for a single segment. It validates
the selected branch and MoE weight binding before enqueuing the original
Python decoder order. The returned pending pair output is a borrowed,
asynchronous mode-2 writeback with an immutable device fault word; it remains
owned by the caller until the next layer/final mixer and stream completion.
[Scope](ALGORITHM-PARITY.md#modelopt-single-segment-decoder-order--2026-10-09).

`lie_cuda_modelopt_cold_*` owns a one-shot ModelOpt text loading chain over
the shared queued CUDA memory parent. The caller gives explicit Reader,
read-ahead, source, resident and HOST metadata budgets, plus an attached PLE
table pipeline or explicit PLE hooks.
`weights()` returns a borrowed pointer only after successful cold submission;
the caller must retire all model/table borrowers before checked close.
`snapshot()` separates layer submissions from GPU completion.
[Scope](ALGORITHM-PARITY.md#modelopt-cold-load-resource-owner--2026-10-09).

`lie_cuda_resident_store_*` is a creator-owned, budgeted array registry over
the shared CUDA memory queue. It supplies the `allocate`, `take` and `adopt`
callbacks of `lie_cuda_qwen_weight_resident`. A successful transfer owns the
exact original device array; a failed call may poison the store and retain a
partial array for checked close. The model borrower must close first.
[Scope](ALGORITHM-PARITY.md#shared-cuda-resident-array-owner--2026-10-09).

`lie_cuda_direct_reader_*` exposes one borrowed original Reader over the
shared CUDA memory queue. The wrapper owns two upload events and the queue
pin; source/ReadAhead borrowers must close before it. Failure retains the
wrapper until checked reader drain, event destruction and memory unpin.
[Scope](ALGORITHM-PARITY.md#shared-cuda-direct-reader-backend--2026-10-09).

`lie_cuda_modelopt_text_load` groups the existing ModelOpt preparation
entries into the original text-backbone cold order on one borrowed creator
scope. The caller supplies resident arrays and mandatory callbacks for
two-layer read-ahead, post-layer release, PLE mapping/prefetch and any draft
head. Partial spans and counters survive failure for checked retirement;
`submitted` is source submission, not GPU completion or model readiness.
The ModelOpt catalogue exposes its borrowed weight index to the shared
`lie_qwen_modelopt_weight_ahead_*` layer enumerator/queue; table shards remain
outside the queued weight source.
[Scope](ALGORITHM-PARITY.md#modelopt-complete-text-weight-call-order--2026-10-09).

`lie_cuda_modelopt_attn_*` borrows prepared ModelOpt face weights and one
sequence's attention/cache descriptors. It requires the pinned face widths,
scale/stream identities and `min(rows,256)` prompt tile, then submits input
face, prep, QSA when needed, attention, gate and output face. The outer owner
must retire all spans and inspect completed stage statuses before publishing
cache/output candidates. [Scope](ALGORITHM-PARITY.md#modelopt-attention-branch-forward-source--2026-10-09).

`lie_cuda_modelopt_gdn_*` accepts one prepared ModelOpt GDN branch and its
single-segment input face, DeltaNet and output face GPU arguments. The
contract ties projection/state parameter loans to the resident branch,
checks dimensions/stream identity and submits them in TensorFold order.
Decode uses the serial chain without a premature convolution-tail shift;
serial prefill shifts the same State.conv from the original projected rows
before buffer reuse and flips the recurrent bank. Partial enqueue failure
poisons the outer owner; segment ownership stays with that owner.
[Scope](ALGORITHM-PARITY.md#modelopt-gdn-branch-forward-source--2026-10-09).

`lie_cuda_modelopt_ple_*` borrows the canonical PLE GPU buffers and two
independent BF16 matmul weight/split-K loans. Validation checks their exact
connections and all cross-stage overlaps; enqueue submits embed, BF16 key,
BF16 value, gate and conv in one stream. The old Q4 PLE ABI stays unchanged.
The outer model owns selected table-row staging, segment tail binding and the
completion boundary. [Scope](ALGORITHM-PARITY.md#modelopt-bf16-ple-forward-composition--2026-10-09).

`lie_cuda_qwen_modelopt_ple_check` pins one borrowed catalogue PLE view to a
creator-owned preparation scope after three exact GPU I64 hash checks. The
same view supplies `lie_cuda_qwen_modelopt_ple_scale` (two optional scalar
selectors) and `lie_cuda_qwen_modelopt_ple_prepare` (resident BF16 conv,
key/value and F32 norms). The caller owns table mapping/prefetch and must
retain the catalogue until the scope closes. These entries submit or retire
GPU work on the same stream; they do not publish a served model.
[Scope](ALGORITHM-PARITY.md#modelopt-ple-cold-gpu-source--2026-10-09).

The additive ModelOpt global preparation entries publish a resident BF16
embedding loan and a final mixer/head pair. A complete BF16 source can be
transferred through the existing persistent `take` callback; other plain
source dtypes cast on the creator's CUDA stream. The head keeps its native
BF16 or block-FP8 face format. RoPE remains a separate existing API so an
MTP draft-head phase may intervene at the pinned `weights.load` point.
[Scope](ALGORITHM-PARITY.md#modelopt-global-text-weight-phases--2026-10-09).

`lie_cuda_qwen_modelopt_norm_calibrate` borrows the immutable ModelOpt text
catalogue, reads each decoder attention HC norm on the pinned GPU stream,
reduces an F32 mean, synchronizes once per selected layer, and returns the
same scale/delta convention used by the existing C17 classifier. It must run
before ModelOpt resident loading; failure poisons the preparation scope and
retains uncertain loans. [Scope](ALGORITHM-PARITY.md#modelopt-norm-convention-gpu-source--2026-10-09).

`lie_cuda_qwen_modelopt_dense_face_prepare` now accepts any bound ModelOpt
face, and `lie_cuda_qwen_modelopt_branch_prepare` groups GDN or attention
faces with their typed resident parameter arrays. Both borrow the existing
creator-owned preparation scope and persistent allocation callbacks. The
branch ABI carries element counts and kind, without HTTP or benchmark state.
Its GDN path now builds I64 q/k/v channels and runs GPU convolution
`index_select` even for the one-rank identity mapping.
`lie_cuda_qwen_modelopt_layer_prepare` composes the two HC preparations,
selected branch and MoE within the same pinned scope, and reports which
plain or shared-face resident union member is live. Attached PLE and the
model-wide embedding/mixer/head/RoPE phases remain with the future outer
owner.
[Scope](ALGORITHM-PARITY.md#modelopt-ordinary-branch-weight-source--2026-10-09).

The additive `lie_cuda_qwen_modelopt_hc_prepare` ABI consumes the borrowed
ModelOpt HC catalogue view and a checked norm mode, then publishes resident
BF16 down/up matrices and an F32 scale array. The down projection includes
optional injection rows in original order. The sibling
`lie_cuda_weight_plain_f32_*` ABI handles BF16, F16 and F32 source norms
without a BF16 intermediate. The preparation owner retains every in-flight
loan on failure; callers keep resident allocations through the model lifetime.
[Scope](ALGORITHM-PARITY.md#modelopt-bf16-hc-resident-weight-source--2026-10-09).

The additive `lie_cuda_modelopt_hc_*` ABI borrows independent GPU spans for
the ModelOpt BF16 HC weights, glue buffers and split-K partials. It validates
the two BF16 GEMM plans and all cross-stage buffer lifetimes, then enqueues
normalization, F32 down, activation, BF16 up and mix on one creator stream.
Submission is not completion; all loans survive through the stream drain.
[Scope](ALGORITHM-PARITY.md#modelopt-bf16-hyper-connection-forward-source--2026-10-09).

The `lie_cuda_nvfp4_face_moe_pairs_*` ABI extends the plain routed-FP4 MoE
composition to shared ModelOpt faces. It accepts prepared MXFP8 or ordered
mixed block-FP8/BF16 runs, writes BF16 prompt slots, and widens the shared
BF16 down result into the F32 decode slot. A face's MXFP8 prompt run requires
the one-time exponent predicate, represented by `mx_prompt_fold` (0 unknown,
1 prompt kernel, 2 lane kernel). `lie_cuda_modelopt_mx_fold` reads the tiled
E8M0 scales on the creator stream and synchronizes once to publish that
choice. ModelOpt face preparation now invokes it after packing each MXFP8
run, before the cold owner publishes the weights to prompt consumers. The
result stays in that resident run. This moves Python's lazy first-prompt
decision into cold preparation but keeps the predicate and selected GPU
forward path. [Scope](ALGORITHM-PARITY.md#modelopt-mixed-face-moe-and-mxfp8-prefill-dispatch--2026-10-09).

The additive `lie_cuda_modelopt_embedding_*` ABI borrows a device I32 token
array, one BF16 `[vocab,dims]` table and BF16 `[rows,copies,dims]` output.
The creator zeroes the device U32 status before enqueue, retains all loans
through stream completion and checks status before publication. It follows
the pinned single-table embedding selected by ModelOpt's outer forward, which
is not yet wired. [Scope](ALGORITHM-PARITY.md#modelopt-bf16-embedding-source--2026-10-09).

The additive `lie_cuda_modelopt_face_*` ABI accepts ordered prepared ModelOpt
face runs, BF16 input and BF16 output, one reusable run temporary for mixed
faces and a reusable F32 split-K partial loan. Plain runs select the BF16
matmul; block-FP8 runs select the original lane-kernel mode. MXFP8 runs use
the lane kernel for decode, and on prefill use the prompt kernel only when
the original exponent predicate is true. The
`column_copy` primitive reproduces `Concat`'s ordered output assignment on
the same GPU stream. This selects default precision, not opt-in FP8 prompt
staging. The outer model has not yet selected the ABI.
[Scope](ALGORITHM-PARITY.md#modelopt-mixed-shared-face-forward-source--2026-10-09).

The additive `lie_cuda_nvfp4_moe_pairs_*` C ABI composes the plain ModelOpt
MoE on a single borrowed GPU stream. Its router/select entries reuse the
existing CUDA MoE primitives, then the NVFP4 routed and shared expert entries
produce pair outputs plus weights for downstream HC. The route includes the
shared expert as the last entry, while the NVFP4 weight spans include only
routed experts. The contract requires tile 16 for prefill, exact stage/plan
loan identity and disjoint live storage. A nonzero `counts[2]` is a device
fault and forbids publication. The outer model has not yet selected this ABI.
[Scope](ALGORITHM-PARITY.md#plain-modelopt-nvfp4-moe-source-composition--2026-10-09).

The additive `lie_cuda_nvfp4_shared_*` C ABI describes the original
shared-expert FP4 matrix operands as borrowed GPU spans. `packed=1` uses FP4
code bytes, E4M3 block scales and F32 row factors; `packed=0` uses BF16
pattern tiles and F32 block scales. Split-K partials are explicitly supplied
when the source shape policy selects more than one slice. The `split_for`
shape overrides apply for every row bucket; only the source's
GPI/warp/stage tuning override is limited to the 16-row bucket. The split-K
reduction uses the pinned 1,024-cell/four-warp launch geometry and ordered F32
slice sums. The separate `shared_act` entry takes contiguous BF16 gate/up and
writes contiguous BF16 activation, retaining the original intermediate SiLU
rounding. Both enqueue on a creator-owned stream and require retention until
completion.
[Scope](ALGORITHM-PARITY.md#shared-fp4-triton-arithmetic-translated-to-cuda--2026-10-09).

The additive `lie_cuda_nvfp4_expert_*` ABI borrows the existing GPU grouped
route plan, BF16 activations, packed NVFP4 expert weights, F32 expert scales
and BF16/F32 output on the plan's stream. Its prepared launch descriptor is
bound to the creator's CUDA device. `lie_cuda_expert_plan.route_tile=16` is
required for NVFP4 prefill; zero retains the existing tile-64 plan for other
consumers. The enlarged plan is guarded by `struct_bytes`, so all callers
must rebuild. Route first, then enqueue gate/up and down using the same plan;
the device fault flag in `counts[2]` still requires checking before publication.
[Scope](ALGORITHM-PARITY.md#nvfp4-grouped-expert-numerical-source--2026-10-09).

The additive `lie_cuda_nvfp4_prompt_*` ABI borrows aligned BF16 prompt rows,
the packed FP4/FP8/MXFP8 GPU weight planes and a creator-owned stream. It
checks the original prompt tile, padding and mode-specific scale geometry
before launch. The target remains uncalled by the model forward.
[Scope](ALGORITHM-PARITY.md#nvfp4fp8-prompt-gemm-source--2026-10-09).

The additive `lie_cuda_nvfp4_qmmf_*` C ABI borrows BF16 input, packed GPU
weights/scales, output, optional F32 split-K partials and a creator-owned CUDA
stream. Its version-1 plan selects the pinned shape-only split-K and SM90
cluster policy; unsupported geometry or overlapping outputs fail before any
launch. `lie_cuda_nvfp4_stage_fp8_*` exposes the separate FP4-to-FP8 prompt
weight stage. These are uncalled numerical primitives until ModelOpt forward
composition is connected. [Source scope](ALGORITHM-PARITY.md#nvfp4fp8-lane-matmul-source--2026-10-09).

The additive `lie_qwen_ple_weights_table_kind` getter identifies stored
affine4, BF16, FP8 or NVFP4 table rows. `table_bits=16` continues to mean
**BF16 staged GPU input**, including rows converted from FP8/NVFP4 on host.
Shared `row_gather` now accepts two contiguous physical planes for NVFP4;
FP8 uses one encoded plane and a bounded selected-row conversion scratch.
No PLE GPU primitive ABI change follows from the encoded table formats.
`lie_qwen_ple_weights_scale` supplies unit GPU scale for FP8/NVFP4 because
the mapped owner applies their format-specific scale before staging. Source is
unbuilt; lifetime/numerical checks remain deferred.
[Mapping](ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

PLE primitive **ABI3** adds `table_bits`: 4 (or zero for existing source
initializers) selects affine4/group32; 16 selects contiguous BF16 input in
`WORDS` with empty `SCALES/BIASES`. The raw input is distinct from `VALUES`,
the value projection output. BF16 input alignment is two bytes. ABI1/ABI2
binaries are rejected; every caller/kernel object must rebuild together.
`embedding_scale` remains explicit and finite, with absent metadata mapped to 1.
The historical ABI2 paragraph below describes the preceding source increment.

The additive `lie_qwen_ple_weights_table_bits` and per-table pipeline storage
getters expose immutable representation/effective routing. Shared `row_gather`
accepts three nonempty planes or one nonempty first plane with the other two
widths and source views empty. The PLE raw layout carrier uses all three end
offsets equal to the total bytes for BF16. Its legacy pread gather explicitly
refuses BF16; mapped pipeline consumers handle it. The requested SSD option
retains its separate cold-start policy. Source is unbuilt and tests deferred.
[Mapping](ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

PLE storage selection is additive through `plan_storage`, `create_storage`
and `startup_plan_storage`; existing option/public structure layouts and mapped
constructors stay. `LIE_QWEN_PLE_SSD` requires 16 gather workers. Shared
`row_read.h` borrows immutable sources/selection and exclusive caller scratch/
output through every dispatched batch's retirement, including failure; it
owns no threads or descriptors. The separate SSD PLE owner borrows checkpoint
metadata and retains its independently opened buffered descriptors until all
readers retire. Partial construction remains closeable. Native collective
segment/ID staging fields are private; dependent C17 objects rebuild together.
Source is wired but unbuilt; lifetime/parser/sanitizer checks are deferred.
[Operation mapping](ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

PLE primitive ABI2 adds explicit finite `embedding_scale` beside epsilon.
Absence must be represented as 1; zero and negative values are valid scales.
ABI1 callers are rejected even where the new field occupies former alignment
padding. Resident PLE weight metadata and every consuming object rebuild
together. Additive `PLE_MAP` loading notice precedes scale preparation; the
existing `PLE` notice still starts table prefetch. Existing notice IDs remain.
`lie_qwen_ple_sources` exposes an optional scalar component (`info==NULL` when
absent). The original pointwise ABI1 adds typed scalar-to-F32 operations without
changing existing op values or descriptors. These source changes are unbuilt;
focused lifetime and numerical checks remain deferred.
[Source mapping](ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

The existing CUDA preparation/attention/State fields now admit `bits=4` in
source, alongside core `0`/BF16 and `8`/int8. Four-bit K/V loans are packed U8
`[capacity,2,128]`, even channel in the low nibble; both scale loans remain F16
`[capacity,2,8]`. No public structure or function signature changes. Scalar,
guarded, serial-storage and multistream callers retain their existing borrowed
span, completion and fault contracts. This additive format requires the updated
native implementation; old binaries reject it. The integrated build passes;
focused contract and numerical checks remain deferred.
[Source mapping](ALGORITHM-PARITY.md#four-bit-kv-source-conversion).

Shared FP32 exp/div/sigmoid/SiLU is a private CUDA numerical helper selected
by existing HC/attention/PLE/router bodies. It adds no public C17 layout or
signature. Original caller BF16 boundaries stay; current source is uncompiled.
[Scope](CUDA-TRITON-F32-SOURCE.md).

Paired HC raw-input kernels select through the existing guarded/unguarded C17
entries. Shared F32 transport, ring policy and operand loans are private CUDA
interfaces; public layouts/signatures stay. Old binaries do not qualify current
source. [Scope](CUDA-HC-DECODE-PAIRED-SOURCE.md).

The subsequent selected HC operand/parameter/grid increment changes only
private CUDA bodies and declared stage arenas. The extended `d921ce85` source
ABI and borrowed-span/stream/guard contracts stay. Builds remain postponed.
[Scope](CUDA-HC-DECODE-STAGING-SOURCE.md).

HC source ABI1 appends `weight_layout` to `lie_cuda_hc_args`; all nested
layer/head and HOST/CUDA consumers must rebuild together. Fragment0 retains
the existing contract. Eligible original decode selects tiled1: raw tiled words,
unpadded group-major parameters and empty NORM_SUMS/UP loans. Existing spans,
guards, scheduling and model/State formats stay. This source is uncompiled;
old binaries cannot qualify it. [Exact contract](CUDA-HC-DECODE-TILED-SOURCE.md).

Additive `prompt_messages.h` ABI1 owns counted message/request JSON admission,
original normalized message output, source-only status and the late-system
render probe. Raw input is copied; normalized JSON stays borrowed through close.
Options explicitly admit all metadata/decoded/output/numerical scratch ceilings.
Native template input borrows an internal immutable value graph. Optional JSON
export is materialized only on get; zero output capacity disables that projection.
The private shared JSON tree replaces grammar-local parsing without changing
existing public grammar layouts or request precedence. Actual model/HTTP/State
ABIs stay; source is uncompiled/unselected. [Contract](PROMPT-MESSAGES-SOURCE.md).

Additive `tokenizer_decode.h`/`tokenizer_stream.h` ABI1 provides shared C17
metadata, ByteLevel decode, Unicode streaming and stop ownership. Raw/before/
after/tail/output buffers are disjoint counted caller loans; no upstream SDK
types enter the contract. Immutable decoders outlive stream/stop consumers;
stream mutations and owner close require the creator. Hot calls allocate no
storage or worker. Existing model/HTTP/State formats stay; source is uncompiled
and not selected by an actual model client. [Text contract](TOKENIZER-STREAM-SOURCE.md).

Selected MoE routing and standalone combination change private numerical
dispatch/body only. Public ABI/layouts, admitted shapes, guarded invalid picks
and pair-output composition stay. All new numerical source remains uncompiled.
[Exact source scope](CUDA-MOE.md).

Separate HC vector geometry changes only private numerical bodies/dispatch;
public fields/signatures, validation, guards and borrowed-span completion stay.
The source is uncompiled; historical objects/results do not qualify this change.
[Current source scope](CUDA-HC.md).

The current original QMM helper/decode source increment adds no public field,
signature or ownership change. Decode now uses the original common LaneTile
and architecture branches. All common-header consumers need a coherent later
rebuild; this supplies no installed SDK or older-platform acceptance.
[Unqualified numerical source scope](CUDA-QMM-DECODE-V061.md).

QMM/HC ABI1 argument structures now append a borrowed opaque `lie_kernel_setup`
pointer. Containing contracts grow; all source consumers must rebuild together,
and old binary objects are incompatible. CUDA memory status appends setup
ownership/counters; its plans charge the finite shared registry. Public numerical
function signatures stay; NULL standalone arguments retain per-call configuration.
The shared C17 setup API supplies plan/create/borrow/require/snapshot/close with
creator/lifetime/alias constraints. Existing HTTP/persisted State formats stay.
Source is uncompiled/unrun, with qualification postponed. [Contract](KERNEL-SETUP.md).

QMM ABI1 prefill `tile` now admits original values0..11; decode still requires0.
Additive `LIE_CUDA_QMM_PREFILL_TILE_COUNT` names the bound. That earlier range
increment changed no layout; the subsequent setup increment above does.
Tile0 remains the selected model default.
Source and adapted controls are uncompiled/unrun; checks remain postponed.
[Numerical launch contract](CUDA-QMM-PREFILL-V061.md).

The engine graph metadata plan now charges the same `max(8,depth+1)` table as
actual native attachment, preserving the original `depth+1` warm count. No layout,
function signature or persisted State change; larger correct HOST admission can
refuse a previously understated ceiling. Uncompiled and untested by owner
instruction. [Source audit](ORIGINAL-SERIAL-SOURCE-AUDIT.md).

## Original artifact input — unqualified source

Additive `original_artifacts.h` provides creator-owned startup open/get/close,
finite HOST admission and immutable original marker/TokenizerInfo/LSE loans.
The view retains no upstream SDK types and belongs to a shared HTTP-independent
library. Clients close every numerical/compiler consumer before its package;
failed retirement retains the package. Existing request and HTTP ABI is unchanged.
[Exact scope and package format](ORIGINAL-ARTIFACTS.md).

## Original graph context source extension — unqualified

Additive `cuda_graph_context.h` exposes stable creator-owned opaque graph
records and checked context/capture/end/replay/destruction APIs. No CUDA/Torch
type enters C17 contracts. The generic cache allocator adds generation-checked
private identities, reference-scoped routing and metadata snapshots under its
existing budgets. CUDA queued metadata now admits the lazy capture queue as
well as compute/upload; actual creator retirement resolves allocation origin.

Serial graph snapshots append runtime state; enlarged entry/resource/context
plans require all source consumers to rebuild. Numerical capture bindings are
temporary overrides inside one exclusive creator call and restore afterward.
Failed operations keep their exact handles/references/pins. Executor/HTTP and
persisted prefix/cache layouts are unchanged. Source is uncompiled/untested;
installed runtime/artifact and numerical/performance acceptance is deferred.
[Graph context contract](CUDA-GRAPH-CONTEXT.md).

## Native resident array source extension — unqualified

Native branch and PLE weights append a separate-parameter selector and actual
array spans; global weights append one shared frequency span. Checked inline
consumer projections select native arrays or legacy composite offsets, with
no allocation or copy. The ReadAhead backend appends optional `detach` for an
already-viewed independent cut; source and preparation expose persistent
transfer callbacks. Every consumer must rebuild the extended layouts together;
old objects are not interchangeable and legacy profiles require zero fields.

Successful transfer retains allocation ownership before return, excludes it
from packet/source cleanup and keeps the recorded memory/queue parent alive
through checked weight-store close. The additive array snapshot distinguishes
live arrays from failed acquisition slots and borrowed global RoPE aliases.
The loading plan appends registry capacity and HOST metadata bytes. Executor,
HTTP and persisted prefix/cache layouts are unchanged. Sources remain
uncompiled/untested; tests are explicitly deferred. [Contract](CUDA-RESIDENT-ARRAYS.md).

## Original idle workspace source extension — unqualified

`qwen_capacity.h` adds metadata-only original prefill-row parsing and prompt
workspace choice. Typed capability/world/vision/FP8/affine facts select 2048 or
budget-admitted 4096 rows for the original measured MLX shape. A returned choice
owns a receipt value; it borrows no configuration/geometry pointer. Caller must
supply a baseline of 2048 rows and bypass choice for explicit rows.
Failure leaves outputs unchanged; no resource/SDK/environment operation occurs
in the core. The native serial client source observes capability and replans
actual resource envelopes before creation while preserving baseline capacity
and page-retention decisions. Existing structures/layouts are unchanged. This
source is uncompiled/untested. [Contract](CUDA-CAPACITY.md).

## Original capacity policy source extension — unqualified

Additive `capacity.h` ABI1 exposes checked C17 weight estimates, borrowed
immutable geometry callbacks, binary-search plans, optional peer settings and
receipts. The callback/context must outlive every plan/receipt use and perform
metadata arithmetic only. Failed planning/selection leaves outputs unchanged;
no resource, model forward, HTTP or upstream type enters the policy. Rank
settings must agree; this is capacity selection, not tensor-parallel execution.
`qwen_capacity.h` projects indexed world1 headers and serial/multi coefficients
without retaining model pointers or reading payloads.

Additive memory-live host-staging and CUDA observation entries expose the
existing observation's raw counters alongside its calculated budget; they add
no query to that observation. The native SDK serial client source selects the
original receipt for admission and table-lock estimates. Its logical context
has `depth+1` additional physical cache slots. Per-owner bounds remain separate.
Existing executor/HTTP and persisted State layouts are unchanged. These sources
are uncompiled/untested; installed SDK semantics, numerical and performance
acceptance remain deferred. [Contract](CUDA-CAPACITY.md).

## Native table mapping and lock interval source extension — unqualified

`weights.h` adds metadata-only component mapping plans, read-only shared whole-
file/component constructors, source views and actual mmap-length accounting.
Mapping owners retain their absolute file offset; buffered reads add it to the
pointer-relative position. Legacy whole-file creation remains private. PLE host
adds native plan/create, and pipeline adds the matching deferred plan. Deferred
startup/client source selects native component maps after GPU constant checks.
Partial map failure retains its concrete creator-owned handles through checked
close. No upstream/Python/HTTP type enters these contracts.

`lie_table_page_locks` appends `first` to describe the exact retained interval
`ranges[first .. first+held)`. All source consumers must rebuild together; old
binary objects are not interchangeable, and zero initialization is required.
Rollback/unlock follows forward array order, advancing only after successful
physical unlock. Failure retains the remaining interval and mapping/file parents.
Executor/HTTP/persisted State ABI is unchanged. These sources are uncompiled,
untested and await grouped physical/lifetime/SDK/model acceptance after remaining
functional conversion; historical fixture results do not qualify this extension.

## Weight preparation source extension — unqualified

Additive `cuda_i64.h` and `cuda_weight_window.h` expose model-independent GPU
integer operations and C17 two-layer event ownership. GDN source views gain
explicit key/value/conv dimensions. The shared reduction adds MEAN_F32 without
changing existing argument sizes/operation IDs. Original GPU calibration and
global RoPE helpers return caller-owned convention metadata and a scope-owned
immutable frequency loan. Preparation snapshots append persistent-loan/RoPE
state; all consumers must rebuild this extended unqualified snapshot structure.
Actual outer-loader selection and SDK/numerical/resource acceptance remain.

`cuda_qwen_weight_prepare` now supplies all typed component bodies, complete
decoder/MTP composition and full-head reread/draft selection. Attention RoPE
remains incomplete until explicit global-frequency binding. Resident output
publication still belongs to the uncompleted outer loading coordinator.
`cuda_weight_select.h` adds opaque BF16/U32 first-dimension index_select with
original SmallIndex/gather dispatch and caller-admitted SM/grid metadata.

Norm args gain a disjoint F32 intermediate for DELTA and separate cast/add
entry points; all users must rebuild these extended unqualified ABI1 structs.
PLE exposes checks of already-retired I64 views, exact lengths/values and
metadata, without another payload read. Preparation snapshot reports retained
source/temporary/HOST-copy ownership, not completion. Executor/HTTP ABI stays
unchanged; numerical private facades expose no Torch types to C callers.

`cuda_weight_allocator.h`, `cuda_weight_source.h`, `qwen_weight_sources.h` and
`cuda_qwen_weight_prepare.h` now supply the native shared allocation adapter,
bounded named GPU tensor loans, metadata-only typed projections and HC/GDN/MTP
GPU preparation scope. Complete tensor identities and relative plane offsets
allow one original rank-3 upload rather than per-expert whole-tensor rereads.
Reader, ReadAhead and preparation borrow the same compute queue; resident
outputs stay caller-owned. Failed operations retain concrete loans/temporaries.

Queued cache/memory creation is additive. Legacy creator-only entry points
retain their profile; upload allocation requires explicit creator-held worker
borrows. Native event callbacks retain failed recordings and recycle only
completed events. Queued metadata/event bounds are admitted separately from
shared segment reservation. ReadAhead/backend structs add ordered-consumer
capability and allocator record_stream; all users must rebuild against these
unqualified extended ABI1 sizes. Existing executor/HTTP layouts are unchanged.

Additive headers `weight_runs.h`, `weight_ahead.h`, `qwen_weight_ahead.h`,
`cuda_weight_ahead.h` and `cuda_weight_pack.h` add bounded cold-loading
preparation contracts. Existing executor/model/state argument layouts stay
unchanged. The generic and CUDA upload backends use explicit ABI1 sizes;
their contexts and model/index/Reader/notice parents remain borrowed through
actual callback, packet and consumer retirement. Reader adds a metadata-only
complete host allocation plan. The index adds insertion-ordinal lookup and
immutable physical source projection without changing name-sorted indices.

ReadAhead worker callbacks own byte I/O, H2D upload, D2D cuts and upload-event
recording only. Model forward remains on the inference creator. Named take
waits its HOST future, then borrows a GPU cut after a compute-stream wait.
Explicit ordinary consumer release requires actual completion and adds no GPU
fence. Ordered retirement instead requires all consumers submitted on the
recorded compute stream; native allocator events retain actual GPU readers.
CUDA allocation callbacks must support the side queue and foreign workers;
the existing creator-only inference allocator cannot satisfy that contract.
Packing APIs take disjoint borrowed device spans and enqueue without allocation,
CPU readback, dequantization or host synchronization. Partial enqueue failures
retain all input/output/stream parents until checked completion.

These additions are uncompiled, untested and not selected by the resident
loader. Tests are deferred at the owner's request until remaining functional
integration. [Scope and acceptance](CUDA-WEIGHT-READ-AHEAD.md).

## Selected original checkpoint reader

`direct_reader.h` adds an opaque C17 host/device byte reader with an explicit
ABI1 allocation/copy/event backend. Planning includes metadata and exactly two
full pinned pieces; device admission also reserves a complete pageable fallback.
The backend sees the copy's slot before submission, so a failed copy or event
record can invalidate its old event and require checked stream retirement.
Blocking fallback uses `slot=UINT32_MAX` and retires before successful return.

Pin/unpin belongs to the creator; a borrow permits foreign host reads and
checked host allocation loans. Loans/callbacks prevent reader close. A failed
host read can return a nonnull allocation handle if cleanup release also failed;
that handle must be retired before the reader. Source/file parents remain
borrowed until all reads retire. No model, thread pool or HTTP types cross this
ABI. Existing executor/weight option/state layouts are unchanged.

`weights.h` adds immutable physical source extents and exact affine-plane
projection; these metadata operations read no tensor payload. CUDA weight
reader planning and `load_text_direct` are additive. The shared table loader
and serial client select direct embedding upload; remaining original weight
ReadAhead/GPU packing/overlap is not implied. [Scope](CUDA-SERIAL-LOADING.md).

## Selected shared cold-table lifecycle

`table_pages_io.h` adds an opaque creator-owned operation with metadata-only
admission, start, nonblocking named-result/reader retirement, snapshot and
checked close. It borrows immutable range/mapping/FDs and a notified queue.
Read failure is reported only after the invoked work retires. A failed result
release retains its exact borrowed ticket for retry, never a second take.

Additive PLE pipeline startup APIs own those operations and their ranges,
seal loading success/failure and drain every started read before State. Sparse
lookup/session pins refuse incomplete or failed startup. Close preserves maps
through active reads and failed component unlock. Public sparse option/status
layouts and legacy creation remain unchanged; private storage growth is planned.

`lie_cuda_qwen_weights_load_text_tables` composes the existing loader and table
startup in the shared core. `lie_cuda_qwen_serial_engine_create_tables` requires
successful retirement before State and selects PAGES before GRAPHS. PAGES is
appended to the phase enum without changing prior phase values. Private engine
metadata growth is included in its plan. Legacy engine create remains unchanged.
These contracts do not establish full cold/SDK/model/performance parity.

## Shared loaded-model and whole text-loading contracts

`lie_qwen_model_weights_bind_load` adds explicit Boolean MTP loading selection.
`config()` returns effective bound-module geometry; `checkpoint_config()` returns
the unchanged copied checkpoint geometry. With loading disabled, unused draft
selection is not inspected. Existing bind functions retain their default MTP
behavior. Public config/group layouts and group IDs remain unchanged.

`lie_cuda_qwen_weights_load_text` adds a creator-owned whole loading operation
and optional copied ABI1 `lie_cuda_qwen_weight_load_control`. Its callback runs
before each named outer component, can inspect snapshots, and cannot load,
unload, pin or close the same store. Callback cancellation and execution failure
poison the operation without retry; close retains concrete allocations through
actual stream retirement. Complete budget refusal precedes reads/mutation.
External table I/O submitted by a callback remains its owner's responsibility;
this operation alone does not implement whole cold-table startup.

## Shared original table-page helpers

`table_pages.h` adds generic mapped component ranges, exact page-read plans and
caller-owned lock sets. Prefetch borrows scratch/ranges and a bounded dispatcher
through full completion. The dispatcher admits the planned jobs, executes each
once with at most the admitted readers concurrently and drains every invoked
item on error. The helper allocates nothing and creates no threads. Existing
public structure layouts stay unchanged; private mapping storage grows for
outstanding locks, reported by its storage planner. Checked mapping and
mapped-PLE close refuse those locks. Whole cold-loader selection is pending.

## Serial client metadata and dependency ABI

Engine metadata planning exposes complete primary/optional twin/cache/request/
graph/fallback known envelopes and explicitly unknown runtime SDK storage.
Request/engine status appends actual State position and `io_waiting`, distinct
from speculative `io_pending`. Idle checked prefix clear drops reuse without
disabling attention KV State. The shared core is selected by the serial bench;
local HOST compilation/limited lifecycle controls pass. Installed SDK/GPU and
whole-model acceptance remain. [Current scope](CUDA-SERIAL-BENCH.md).

## Original serial engine/request ABI — source WIP

Typed ABI1 engine, request, prompt-warm and fallback headers now expose actual
startup, copied/held input admission, bounded progress, HOST results/release,
status/FD/abort/close. Engine borrows resident weights/allocator/I/O/pipeline/
completion; facade/marker metadata has a separate exact admission deducted from
the model-family ceiling. Request result preserves prefill/cached/drafts and
optional decode stats. Serial status appends warm/fallback/request/lazy-twin/
tail presence/activity. Primitive tickets remain unchanged. Callback reentry,
unfinished startup and HOST-loan close are refused. Uncompiled/unrun.
[Contracts](CUDA-SERIAL-REQUEST.md).

## Original serial decode ABI — source WIP

`cuda_qwen_serial_decode.h` adds typed ABI1 admitted storage/options, current-first
begin, bounded progress, HOST result/release, status/FD/abort/close. Results expose
returned and committed counts, full internal output count, original counters,
keeps/widths, seconds/TPS and pending source. Serial status adds decode presence/
activity. `sample_unborrow` returns only a result loan while retaining DONE.
Consumer holds/callback reentry refusal and same-queue final-source ownership are
explicit. Original start/end device sync remains blocking. Uncompiled/unrun.
[Contract](CUDA-SERIAL-DECODE.md).

## Original serial draft ABI — source WIP

`cuda_qwen_serial_draft.h` adds typed ABI1 confidence options, actual current
first/main-source begin, bounded progress, HOST proposals/release, later original
source retirement, status/abort/close. Serial status appends draft presence/activity/
pending source. Existing primitive options/tickets stay unchanged. Main profile
holds and prefill pins prevent premature close; unused-source retirement never
creates or steals an event. Uncompiled/unrun. [Contract](CUDA-SERIAL-DRAFT.md).

## Original serial first/main consumer ABI — source WIP

`cuda_qwen_serial_sample.h` adds shared typed ABI1 options, exact first/main
admission, progress, completed HOST result/release, status/abort/close. Serial
status appends consumer presence/activity; primitive options/windows/tickets
stay unchanged. Result point precedes queued main commit, not a generation-end
fence. Borrowed reply/artifact and owned concrete profiles are explicit.
Uncompiled/unrun/unqualified. [Contract](CUDA-SERIAL-SAMPLE.md).

## Original serial cache ABI — source WIP

`cuda_qwen_serial_cache.h` adds typed ABI1 copied markers/prompt override,
create/begin/bounded progress/queued output/later consumer retirement/release/
status/abort/close. Additive serial status reports cache presence/activity/keys.
Options/windows/tickets stay unchanged. Cache/State branch invalidation and
snapshot pins are core-owned; counts/READY remain HOST ownership, not completed
DEVICE evidence. Uncompiled/unrun/unqualified. [Contract](CUDA-SERIAL-CACHE.md).

## Original serial prefill ABI — source WIP

`cuda_qwen_serial_prefill.h` adds typed ABI1 immutable prompt/stops, same-State
resume, bounded progress, callback handle transfer, queued clone view and later
original-sampler retirement/status/abort/close. Serial/kept status append prefill
retention/activity and reference pins. Raw family advancement refuses an active
prefill owner; parent close refuses its retained handle. No main options/window/
ticket change. Uncompiled/unrun/unqualified. [Contract](CUDA-SERIAL-PREFILL.md).

## Original serial kept-State ABI — source WIP

`cuda_qwen_serial_kept.h` adds typed ABI1 plan/bind/prepare/finalize, queued view,
ordered eligibility, restore/copy/status and checked-close contracts. Parent
serial status appends kept counts; options/window/tickets remain unchanged.
Snapshots retain original lazy allocation order and exact family reservations;
READY is HOST ownership, not completed DEVICE data. Uncompiled/unrun/unqualified.
[ABI and lifetime boundaries](CUDA-SERIAL-KEPT.md).

## Current grammar collective/controller/client ABI — source WIP

Additive grammar configure/create/bind/window/resource APIs belong to the shared
C17 request controller; appended GRAMMAR and PROMPT_MASK enum values keep existing
values/layouts. Generation/descriptor checks refuse stale windows, and checkpoint
stop IDs validate original TokenizerInfo before constraints. Current collective
private reservations have an additive snapshot. Core-owned versus borrowed reply
lifetimes and bytes are distinct; external exact bytes unknown. Uncompiled/unrun/
unqualified. [Contract](GRAMMAR-CONTROLLER.md).

## Original CUDA grammar operation/mask ABI — source WIP

`cuda_grammar_ops.h` adds independent ABI1 original U8/bool/BF16 pointwise and
I64/opaque BF16 advanced indexing contracts. Iterator byte32 eligibility and
alignment are checked C17 metadata; split64-bit cases refuse. Only original
masked_fill_ self/output alias is permitted; other used spans/guard are disjoint.
Contiguous same-dtype copies preserve original CUDA memcpy selection.

`cuda_grammar_mask.h` adds a bounded owner on the SAME borrowed allocator queue/
completion, per constraint/device lazy shifts, private HOST metadata copies and
nonblocking original bits/index transfer frontiers. SUBMITTED is not completed;
take requires a newer checked/retired SAME bridge generation. Abort drains only
this queue and never retires parent tickets. Partial creation/failed loans remain
closable only after checked retirement. No existing public layouts change and
no complete native controller/client capability is established by this source.
[Scope and remaining gates](CUDA-GRAMMAR-MASK.md).

## Shared original grammar constraint ABI — source WIP

`grammar.h` adds ABI1 options and independent model compiler/reply owners.
Original XGrammar C++ types stay private; compiler/model/window/advance contracts
are C17 and HTTP-independent. `LIE_XGRAMMAR=ON` selects the actual pinned
external library; absence explicitly refuses creation. TokenizerInfo is the
original serialized HF-derived object, prepared by an unexecuted build-only
tool. Candidate dependency pin does not prove installed reference identity.

Reply windows borrow immutable kept tokens/parents/sorted row indices/I32 bit
arrays until next window/advance/close. Explicit holds prevent close; constraints
retain the compiler. Compiler close is exclusive. Parent-first trees and finite
first-party scratch admission are checked before walking; original matcher
errors poison only the reply. Original opaque allocation estimates/unknown
flags are separate from exact first-party bytes. No prior engine layout changes
and no complete native CUDA mask/controller/client capability is established.
[Scope and remaining gates](GRAMMAR-CONSTRAINT.md).

Additive rows_gather ABI1 wraps existing selected-row args plus admitted
max_grid_y; reports exact original iterator and vectorized16/generic128x8
selection. Existing SmallIndex and last-axis gather public layouts/entries stay
unchanged. Capture now selects the original fallback and owns bounded variable
SDK profile metadata rather than a16-entry cap. Split64-bit TensorIterator
cases still refuse. All new source is uncompiled/untested.
[Source contract and pending gates](CUDA-LOGPROB-ROW-GATHER.md).

Additive cuda_logprob_capture.h ABI1 owns finite startup buffers and borrowed
existing completion/queue/immutable LSE bundle. begin retains private HOST
metadata and immutable DEVICE source/guard through take/checked abort; registered
holds prevent close. The core adds probabilities_bind/logprob_resources without
changing existing request/Stream option layouts; CAPTURE appends to the request
phase enum. Reset/forget release slot bindings, while prepared profiles can
survive resident trials. The newer original selected-row gather fallback above
advances78708f2b's wider-batch refusal in source.
The probabilities vocabulary getter is additive. All new APIs are uncompiled/
untested; [complete source contract and gates](CUDA-LOGPROB-CAPTURE.md).

Additive raw-logprob LSE/pointwise/rows/keys ABI1 APIs own bounded numerical
admission/dispatch without upstream types. The LSE descriptor borrows immutable
qualified original CUDA artifacts until checked queue-draining close. Keys
validate the full14-operation program/lifetime aliases before submission;
pointwise supports three explicit inputs, with BOOL/I32 private dtype binding.
BF16 gather adds typed entry points without changing existing ABI1 layouts.
Original SmallIndex covers<=16 rows; its additive gather fallback covers larger
selected-row paths. These
uncompiled/untested numerical APIs are now connected by the concrete capture
owner above; the9de49759 numerical checkpoint alone did not supply that owner.
[Contracts and qualification gates](CUDA-LOGPROB-NUMERICAL.md).

Additive probabilities.h ABI1 owns bounded absolute-position metadata,
completed F32 observations/I64 alternatives, emitted loans and provider holds.
Failure preserves prior sequential add effects; close refuses holds. Additive
I64 top-k/sort/ordered entries retain ABI1 layouts; eight-byte geometry does
not encode scalar identity, so typed SDK query/execution must consistently use
I64. Original integer traits/bounds extend unchanged pinned numerical bodies.
This component source remains uncompiled/untested; the87aacbe8 checkpoint alone
did not supply a complete capture provider.
[Contract and pending frontiers](CUDA-LOGPROB-COMPONENTS.md).

Additive copy_index.h ABI1 owns bounded frozen-key/occurrence token metadata
and borrowed continuation output. Stream adds copy_plan/prepare/propose/
resources_get without changing ABI1 option/status layouts. Its total ceiling
includes the index, with no hot allocation; continued() does not carry it.
Draft chain appends ABSORBED and splits frontier accounting, copy injection and
row selection; existing computed remains their composition. Startup-only
requests_copy_configure defaults0. Actual warm/controller/bench binding queries
after MTP enqueue with no new queue/event/wait. Private sizes and new archive
lie_copy_index require coherent rebuild. Links remain uncompiled/untested.
[Ownership and qualification limits](CUDA-COPY-DRAFTING.md).

Additive pending_rows replay ownership APIs transfer accepted rows to an exact
caller-retained operand loan and attach their count at a disjoint restored
preceding-bank range. Stable owner/ID/nonwrapping serial refuses stale tickets.
Logical pending_streams includes detached rows; selected detached contexts must
restore before begin, and IDLE close refuses external replay loans. Existing
public structures/layouts stay unchanged; private bounded registration storage
and its planned metadata size increase. Pure metadata does no device work.

The actual collective adds budgeted same-queue GDN operand capture/restore and
additive replay_snapshot. Its submitted-copy counters are not completion proof.
Normal all-selected rounds perform no preservation copies; State reset/restore/
close retires private loans after consumers. Failed partial work stays poisoned
through checked own-queue drain. All links remain uncompiled/untested and require
coherent rebuild and grouped lifetime/metric/sanitizer/GPU qualification.
[Full contract and numerical/pressure limits](CUDA-PENDING-PRESERVATION.md).

Additive cuda_qwen_warm.h ABI1 drives exclusive original startup over existing
collective owners with supplied monotonic timestamps and borrowed fd/wake
observation. Other inference mutation is refused until DONE; cancel/checked
close retain and retire the helper's owned Stream/prompt on the same queue.
Additive sampling_configure copies coherent per-slot profiles between retired
rounds, preserves State/shared resources/policy, expires prior sampled loans
and poisons partial replacements without publishing mixed profiles. Additive
forget drops real prefixes and resets/shrinks/frees even an already idle State.

stream.h adds rounded original statistics and prefill timing/cache accounting.
Existing public structures retain their ABI1 layouts. continued() retains both
raw and rounded carry internally; counter overflow refuses a snapshot. Timing
has no implicit core clock and binary64 additions are compiled without fast
math/contraction. All changed private sizes/link closure require coherent
rebuild; these sources are uncompiled/untested WIP.
[Ownership, statistics and validation limits](CUDA-ORIGINAL-WARM.md).

Additive cuda_qwen_text_request/admit_text owns prompt/point metadata and
selects the original bounded text-prefix State path. RESUME_STAGE/RESUME_DEVICE
are appended; existing public layouts remain unchanged. Snapshot ownership
stays in the C core, retained through same-queue completion/checked failure
drain. Device/metadata budgets precede mutation. Coherent rebuild and grouped
control/sanitizer/GPU qualification remain pending.
[Unqualified contract and limits](CUDA-PREFIX-STATE.md).

Unqualified additive source introduces cuda_index.h and cuda_mapped_sample.h,
original serial prompt request binding and initial-draft admission/begin.
Existing public options/status/request structures retain their layouts; new
prompt-request structures and phase values are additive. Private collective
storage/link closure changes require coherent core/numerical/client rebuild.
Borrowed mask/capture rows, callbacks, Streams and maps remain retained until
their same-queue completion or checked own-queue failure drain. Qualification
is deferred to the completed functional blocks, not inherited from earlier
component receipts. [Detailed contracts and limits](CUDA-PROMPT-JOIN.md).

Additive initial packet/sampler constructors preserve public ABI1 layouts and
use the existing submit/retired consumer/close contract. Physical-slot options
are copied, the immutable ID map borrowed, and one serial source/head row is
accepted. LSE-only and max-index numerical entries keep existing row-reduction
ABI1 spans/layouts. Private sampler/packet storage and the numerical link closure
changed; coherent core/SDK/client rebuild is required before GPU qualification.
Existing _picks entries retain their behavior. [Scope](CUDA-INITIAL-PACKET.md).

Independent stream.h ABI1 admits copied bounded prompt/output/context/commit/
owed/proposal/window metadata with explicit timestamps and fresh-only callback
emission. Borrowed views expire on mutation/close; retained or callback-active
streams cannot close. take/count/commit/window have no allocation/device work.
Additive cuda_qwen_requests.h binds completed collective picks to capture,
checked commit, optional grammar advance, existing original MTP packet/chains
and draft-before-emission. Per-cohort bindings retain streams/callback contexts/
copy continuations through DONE or checked close. Active mutation and callback
reentry refuse; failures retain loans until drain. Private collective storage
and C17 dependencies changed, requiring coherent SDK/core/client rebuild.
Original draft begin now requires completed verified physical tokens and no
longer fabricates row-index IDs; public draft request layouts remain unchanged.
[Correction, ownership and HOST-only scope](CUDA-REQUEST-ROUND.md).

Independent cuda_sampling_streams.h ABI1 admits immutable per-slot sampling,
all reachable SDK shapes and bounded private DEVICE/pinned/HOST storage through
shared resource ownership. It exclusively borrows the existing idle completion/
queue, copies HOST frame/position metadata and retains BF16/guard loans through
take or checked abort. Nonblocking observe preserves original nucleus/group/
single-row transfer order; staged physical picks publish atomically after checked
retirement, without accepted State/client emission. Failed drain retains loans.
No new event/stream/worker/hot allocation or SDK query is added. Idle nucleus
rebinding preserves creation capacity and generation, completion/queue/device.

Additive collective sample_prepare/resources/begin/join_begin/get/verify_sampled
keep ABI2 layouts and append SAMPLING/SAMPLED enum values. Startup admission
precedes any request; prompt joining follows checked main commit. Sample records
borrowed from the core expire at begin/reset/make_room/close. Verification binds
completed core producer IDs to original partial acceptance; request grammar/
emission remain separate. Private ownership and dependency changes require a
coherent provider/core/client SDK rebuild before GPU use. Typed reduction inputs
now follow actual scalar/output-vector alignment of unchanged numerical source.
[Actual selected source and HOST-only qualification](CUDA-MAIN-SAMPLER.md).

Independent choose_rows.h ABI1 owns bounded HOST complete-order/sort/score and
staged-output storage. F32 values and optional I64 physical-ID planes use
explicit element row strides; ID stride0 broadcasts and NULL IDs produce
original arange. Positive sampling and original Python position-sequence dtype
inference are preserved. Draw has no allocation/device/State publication and
copies results only after every row succeeds. Caller use is exclusive; input/
output loans cannot alias owner storage. Prepared draft consumer now selects
this entry and admits full-order storage/I64 map bytes; public draft layouts
remain. Main GPU/request binding and installed-vendor acceptance remain open.
[Scope](CHOOSE-ROWS.md).

Independent cuda_nucleus_flow.h ABI1 owns bounded HOST control/draw/pick storage
and exclusively borrows an existing completion/queue plus mass/shares/status
loans. Creator/current-device use, both-frame admission and compiled SDK checks
precede submissions. A flow generation spans both original transfer frontiers
and optional whole-stream retry; each frontier uses a fresh ticket on the same
bridge/event. Observe is nonblocking and reads HOST packets only after checked
retirement. Take atomically copies staged picks without accepted ModelState,
grammar or token emission. Pending/failed drain refuses close. Borrowed storage
and the bridge outlive the owner; no stream/event/worker is created. The additive
completion_stream getter checks creator/device and returns that borrowed queue
identity; existing ABI layouts/capabilities remain unchanged. Main request
selection and integrated SDK/GPU acceptance stay open. [Scope](CUDA-NUCLEUS-FLOW.md).

Independent cuda_nucleus_shares.h ABI1 binds original unmapped one_rank shares
in two queue phases at the original HOST-shard transfer frontier, followed by
retired HOST value preparation and packed integer views. Caller serializes
phases and uses existing checked completions; no event/query/allocation/worker/
wait or State/token publication is added. All borrowed HOST/GPU loans and the
immutable descriptor survive completion/failed drain. Main selection remains
open; no existing ABI layout or capability changes. [Scope](CUDA-NUCLEUS-SHARES.md).

Independent cuda_cat.h ABI1 supplies2-D equal-width scalar2/4/8 concatenation
on axis0/1. HOST descriptors are immutable through return, and every used GPU
loan survives completion/drain. Read-only input overlap is allowed; output/
guard alias is refused before submission across all batches. Original prefix
alignment/max/offset metadata is C17-owned. No existing layout, capability,
hot allocation/query/readback/event/worker/wait or State publication changes.
New numerical source/main selection need coherent later acceptance. [Scope](CUDA-CAT.md).

Independent cuda_nucleus_mass.h ABI1 composes ten original one-rank stages on
the borrowed stream. Checked component and cross-stage bindings precede any
submission. Only documented exact temporal bindings may overlap; scaled/mass
survive for shares and every private loan survives caller completion/drain.
No allocation/query/readback/event/worker/wait, capability or accepted State
publication is added. Existing component layouts/bodies remain unchanged.
Main request selection and coherent SDK/GPU acceptance stay open. [Scope](CUDA-NUCLEUS-MASS.md).

Independent cuda_pointwise.h ABI1 adds twelve sampling-domain cast/scalar/
broadcast/exp/floor/fill operations. Private type facades stay inside numerical
CUDA; C17 owns actual-pointer geometry, reciprocal scaling, stream/extent/
alignment/alias validation and ordered guarded submission. Refusal is atomic;
all loans remain private through caller retirement. No existing public layout,
executor capability or accepted State publication changes. The new optional
target requires a coherent SDK/provider/consumer build; HOST-only checks do
not qualify CUDA arithmetic or main sampling selection. [Scope](CUDA-POINTWISE.md).

Independent cuda_gather.h ABI1 and cuda_topk_order.h ABI1 add original contiguous
I64 last-axis gather and all-admitted-width sorted F32/F64 top-k composition.
Exact shape/direction/stream/guard/SDK bindings and cross-component consumed
extent checks preserve intentional producer/consumer aliases; all other loans
are private/disjoint through caller retirement. Metadata/SDK refusal precedes
submission; backup sort uses a separate gathered-ID loan and separate ID/value
D2D copies. CUB/copies may access private loans after nonzero guard; this does
not promise accepted State/output atomicity. No allocation/query/readback/event/
worker/wait or capability is added. Existing top-k/sort public layouts and
medium-only entries remain unchanged. New libraries require a coherent SDK/
provider/consumer build after functional integration. [Scope](CUDA-TOPK-ORDER.md).

Standalone cuda_sort.h ABI1 adds INPLACE supplied-key/I64-pair sort for1..4096
and OUT_OF_PLACE sorted-key/row-column-permutation backup for>4096. SDK admission
binds shape/dtype/direction/mode/occupancy/CUB version/storage. Unused loans are
empty; used spans are checked/disjoint. Private CUB input/results/scratch can
still be accessed after guard; retain loans through retirement. No accepted
State/publication or engine capability follows. Existing public layouts remain;
new provider/consumers need coherent SDK rebuilding after functional integration.
[Original sort boundary](CUDA-SORT.md).

Current source's typed/F32 reduction, F32/F64 top-k/sort and draft packet
component provider archives now compile coherently on ARM64/SM121. Public
layouts remain unchanged; corrected private CUDA launch bindings/flags still
require rebuilding all affected future consumers. No whole-engine link,
executor capability or GPU numeric acceptance follows. [SDK scope](CUDA-SAMPLING-SDK.md).

Independent cuda_reduce.h ABI1 adds BF16 argmax, F64 max with both values/
indices and I64 sum. Whole1..65535-row plans retain original byte-index bounds
and calculator dimensions/strides. Used loans are disjoint; unused outputs/
scratch must be empty. Refusal preserves plans and submits nothing. Retain
loans through caller completion/drain after partial failure. No allocation/
query/readback/event/wait/State publication is added. F32 public layouts are
unchanged; new libraries/private ReduceOp/CUDA flags require coherent SDK
rebuilding. HOST/source checks confer no model capability. [Scope](CUDA-REDUCE.md).

Additive `cuda_topk.h` F64 and sorted entries retain ABI1 args/sizes/scan layouts.
The shared row limit grows to65,535 within the checked byte-index bound; F64
plans carry eight-byte values/desires and original count widths. Sorted entries
currently admit129..4096 candidates with original CUB medium-sort geometry;
unsupported widths refuse before submission. Loan ownership/frontiers remain
unchanged. Private stage/layout and CUDA instantiations have changed: all
affected C17/CUDA objects and consumers require coherent SDK rebuilding.
HOST geometry/source qualification does not confer main inference capability.
[Exact typed scope](CUDA-TOPK-F64.md).

Standalone `nucleus.h` ABI1 owns only budgeted HOST stable-sort/output storage;
completed F64/I64 packet loans support original contiguous/packed strides.
ready0 requests whole-stream fallback without changing picks. Errors preserve
both outputs; ready1 publishes the cohort atomically. No device/completion or
State owner is created. `sampling_groups.h` ABI1 copies original grouping/
source/packed-offset metadata with atomic refusal. Existing sampling and
collective public layouts are unchanged. New library units must be included in
a coherent rebuild when selecting the main GPU producer; no MTP executor
capability follows from these standalone contracts.
[Exact main sampling scope](MAIN-SAMPLING.md).

`draft_accept.h` ABI1 exposes model/platform/client-independent planned HOST
tree acceptance, with disjoint caller dictionary/path loans and atomic refusal.
Additive collective `verify`/`verified_get` preserve options/status/phase layouts
and ABI2. Immutable accepted counts remain borrowed through queued commit;
verified output loans publish only after checked completion, and expire at
begin/reset/make_room/close. Main sampling production and stream-output policy
remain separate. Private owner layout and new C17 compilation units require a
fresh coherent provider/core/client rebuild before CUDA use.
[Exact contract and scope](CUDA-MAIN-VERIFY.md).

Independent `cuda_draft_packet.h` ABI1 owns shared-pool DEVICE/scan and pinned
packet loans plus HOST sampling metadata. Enqueue adds one small packet/status
D2H, with an explicit four-byte suffix outside the original numeric columns.
No event/worker/wait/query/allocation or accepted State update occurs in submit.
The enclosing same-queue completion/drain MUST retire before HOST sample/close;
partial failures retain every loan. Additive collective `draft_prepare` enables
automatic packet sampling, copies settings, owns the default map and accounts
remaining budgets. Public options/status/phase layouts remain unchanged; private
owner layout/dependencies require coherent rebuild. Actual CUDA/math and main
speculative acceptance remain open. [Contract](CUDA-DRAFT-PACKET.md).

Standalone `cuda_topk.h` ABI1 exposes plain C17 geometry, actual device
attributes, checked borrowed spans and admission-only CUB temporary plans.
The compiled SDK version must match before numerical submission; used ranges
remain disjoint. No ownership transfer, event or accepted State change occurs.
Keep every loan through caller retirement after partial failure. Numerical
CUDA source, C17 HOST qualification and pending integration are separate.
[Exact top-k boundary](CUDA-TOPK.md).

Standalone `cuda_row_reduce.h` ABI1 exposes caller-owned F32 row/temporary/
max/index/LSE/guard spans and explicit device attributes. The C17 component
plans and enqueues original reductions without ownership transfer or accepted
State publication. Invalid loans submit nothing; all loans survive the caller's
event/drain frontier after partial failure. No executor capability or collective
selection follows. CUDA build/arithmetic and original packet integration remain
open. [Exact contract and HOST qualification](CUDA-ROW-REDUCE.md).

Additive collective draft entries append STAGE/DEVICE/PICKS, preserving old
values/layouts. One owner derives kept metadata and borrows residuals on its
queue. DEVICE logits/row selectors and unverified proposals require retirement
before invalidation. Working/checked HOST MTP frontiers remain distinct. Invalid
picks preserve ready state; failures retain loans through close. Controller/
kept scratch are accounted; changed core/header consumers must rebuild.
GPU packet production/executor MTP acceptance remains open. [Contract](CUDA-MTP-DRAFT.md).

Independent draft ABI1 loans bounded metadata windows, pick rows and proposal
results to one exclusive numerical owner. It owns no GPU/model/accepted State;
retire all loans before begin/close. The mapped candidate consumer requires
completed original top-k/max/logsumexp packets and a borrowed immutable ID map.
Atomic outputs and explicit planned budgets cover all allocations. Additive
`lie_sampler_candidates_f32` leaves existing sampling layouts/behavior intact.
Rebuild the changed sampling/header consumers. No executor MTP capability or
live CUDA chain selection follows. [Contract](DRAFT-POLICY.md).

Additive collective absorb/begin and residual/accepted-MTP-position getters
preserve public options/status layouts. Begin owns token metadata. Saved
same-queue loans require retirement before next begin/reset/room/close. Plans
include clones/immutable arrays; changed header consumers must rebuild. This is
prompt absorption, not chained-draft executor capability. [Contract](CUDA-MTP-ABSORB.md).

Private collective MTP compute/table helpers change no public options/status
layout and advertise no executor MTP capability. Rebuild the changed core;
its plan includes dedicated flags/pinned/table metadata. Compute borrows held
weights/buffers on the same queue; partial submission failure poisons its owner.
Chained draft request/acceptance selection remains open.
[HOST-qualified composition, GPU pending](CUDA-MTP-FORWARD.md).

Additive default-draft catalogue/view and pinned device-loan APIs leave existing
public layouts/group IDs unchanged. The final MTP group now includes reduced
head plus I64 map before MTPW. `lie_qwen_model_weights_draft` borrows the host
binding; `lie_cuda_qwen_weights_draft` requires creator/device, pin and whole
final-group readiness. No executor MTP capability follows from loading.
[HOST-qualified ownership and remaining CUDA scope](CUDA-DRAFT-HEAD.md).

Independent ABI1 `cuda_rmsnorm.h`/`cuda_mtp_input.h` add borrowed numerical
stage descriptors without altering existing layouts. Complete MTP input
validation precedes enqueue; four U32 statuses preserve the guarded order.
Resident/buffer binding is metadata-only and leaves caller outputs unchanged
on refusal. Success means submitted; retain all loans through completed event/
checked drain, including partial failure. No executor MTP capability is added.
[HOST-qualified wiring, CUDA acceptance pending](CUDA-MTP-INPUT.md).

Additive MTP weight APIs preserve existing public layouts and group IDs.
`lie_qwen_model_weights_groups` includes the final configured MTP group and
`lie_qwen_model_weights_mtp` borrows its host binding. Device getter
`lie_cuda_qwen_weights_mtp` requires a pin, creator thread/device and whole-group
readiness. Store READY now includes configured MTP. These loading contracts add
no MTP executor capability, acceptance or warm/cut support.
[HOST qualification](benchmarks/2026-10-06/mtp-weights/verification.json).

CUDA sampling ABI1/layouts remain unchanged; its workspace plan now includes
eight-byte tail alignment in scratch extent. Numerical tile layout is unchanged.
All allocator/budget/retirement consumers use the returned extent. HOST controls
validate packed C1..C16 workspaces; the actual preceding C2 exit3 is retained.
Corrected `3f242791` passes its source-bound eight-C17 SDK and C2 model/control
check, matching 512/512 greedy IDs. No public layout or numerical kernel changed.
[Source/command receipt](benchmarks/2026-10-06/collective-c2-gpu/verification.json).

Additive `lie_prompt_policy_forecast` and collective `prompt_forecast`/
`begin_prefetched` preserve ABI2 and layouts. The pure C17 policy forecasts
selected unfinished prompts at full configured width. IDLE forecast uses core
selection; staged forecast uses copied segments. The benchmark attaches IDs;
the core submits read-ahead before current prompt gather (after decode gather
in mixed passes). Input/forecast geometry refusal preserves IDLE; failure after
submission poisons the owner until checked close. Future tokens are hashed
synchronously and never retained. Focused HOST/original metadata/sanitizer
controls qualify this increment; it is now included in the successful
`3f242791` SDK/C2 result above. Full algorithm/State/logit qualification remains open.

Qwen-collective options ABI2 owns the shared model execution lifecycle:
plan/create, request admit/make_room/admission_snapshot, copied windows,
optional prompt prefetch, bounded step/snapshot,
full-window accept, reset/cancel and checked close. It borrows resident weights,
the native allocator/queue and shared PLE pipeline until close succeeds.
ABI2 explicitly requires admission before windows; existing public layouts
are unchanged, and old ABI1 options refuse safely. An explicit memory-options
constructor keeps environment parsing in the client. Policy/gate metadata
joins owned accounting and retirement; request snapshots are additive.
Successful admission now orders State growth then reset before publication,
matching original prefill_begin. Partial reset failure leaves caller outputs
unchanged and retains the poisoned owner's checked-close obligation. This
private correction changes no public layout and is HOST/sanitizer-qualified;
`a0dd250a` C1 and `3f242791` C2 model runs include it and match original greedy
IDs. GPU fault/pressure and full state comparisons remain open.
READY logits remain DEVICE loans through acceptance; IDLE follows the actual
commit frontier. Existing GDN ABI gains checked abort for abandoned mutable
cycles, without changing public layouts. The benchmark opt-in uses this ABI;
HTTP integration and complete model qualification remain open.
[Contract](CUDA-QWEN-COLLECTIVE.md).

Additive collective prompt/decode selection, priority/share, timing and policy
snapshot functions preserve options ABI2 and all existing public layouts.
The pure C17 `lie_prompt_policy` contract is model/platform-independent; its
read-only selection preserves outputs on refusal. Actual begin alone advances
starvation counters; only completed decode rounds accept one EWMA observation.
Clients attach token IDs to selected pieces; policy owns no HTTP or token loan.
Original prompt-join order determines LIVE decode order. These additions have
focused HOST/sanitizer and original scheduling metadata checks and are selected
by the C1/C2 model runs above; complete algorithm/performance parity remains open.

Additive `lie_cuda_qwen_collective_logit_position` retains options ABI2 and
existing layouts. On READY it returns the absolute RNG position of a selected
DEVICE logit row: role0 decode rows or role1 prompt endings. Refusal preserves
the caller's output, and no state mutation, copy, allocation or wait occurs.
Clients capture this value before acceptance invalidates the logit loans.
Focused HOST/sanitizer tests cover mixed prompts, multi-row windows and
invalid phase/role/row/null-output refusal; GPU sampling qualification remains
open for this source increment.

Historical component contracts follow.

Additive Qwen-slots ABI1 exposes complete shared startup and original typed
physical State geometry, actual whole-group tensor loans and checked close.
Legacy state/graph/session public layouts remain unchanged and separate.
Planning distinguishes initial payload, maximum admitted cache/transient
payload, pinned backing and auxiliary metadata. No collective graph/bench
selection follows from resource construction. [Contract](CUDA-QWEN-SLOTS.md).

The additive GDN table-factory ABI 1 supplies copied acquire/retire operations
for exact pinned/DEVICE I32/I64/count loans. `cycle_create_factories` requires
all transient fields genuinely absent; `cycle_factories_plan` reduces private
pinned staging to count/status controls. Public existing structs and legacy
constructors remain compatible; opaque storage accounting includes the copied
factory state. New window-shift factory preflight permits only absent DEVICE
counts and checks every available operand; full enqueue still requires actual
counts. [Ownership/lifetime contract](CUDA-QWEN-GDN.md).

Historical component qualifications follow. Their test counts and open-gate
statements apply to their recorded source checkpoints; the current GDN table
factory boundary is described above and in [the current owner contract](CUDA-QWEN-GDN.md).

Additive GDN Y-factory operations/constructor and preflight validators retain
existing public cycle/round layouts. Opaque cycle storage grows and planners
count it. A preflight round requires truly absent tree/back Y; existing complete
validators still require its real allocation. Copied operations/context stay
alive through close, cannot reenter and must retire invalid/partial loans after
successful failure drain. Additive Qwen-GDN ABI1 owns original Scratch and holds
the group's decode role/same allocator queue. Borrowed window bytes, fixed
metadata, maximum transient Y and pinned/owned metadata budgets remain distinct.
48 HOST CTests qualify this boundary; collective graph and GPU gates are open.
[Contract](CUDA-QWEN-GDN.md).

Additive GDN-cycle field sizes/descriptor/constructor retain cycle ABI1 and
existing public layouts. Opaque cycle storage grows and both planners count it.
The fields planner sums logical DEVICE extents without arena padding; resource
owners admit full backing spans. The copied descriptor and complete DEVICE
loans last through checked close, including failed-drain paths. No DEVICE span
or borrowed queue is freed by this constructor. Thirty focused HOST CTests
qualify this boundary; collective model/Y-factory and GPU gates remain open.
[Contract](GDN-FIELDS.md).

Additive `cuda_qwen_buffers` ABI1 exposes original typed tensor geometry,
separate logical/allocation byte accounting, creator/device-bound resource
holds and numerical HC/MoE bindings. A group admits original decode/draft/prompt
resources before allocation, refuses held roles before any release, and drains
the existing shared queue once. Failures retain remaining resources and pins.
Existing graph/state/session/execution layouts stay unchanged. 78 HOST CTests
qualify ownership only; model selection/GPU gates remain open. [Contract](ORIGINAL-BUFFERS.md).

Additive pre-MoE entries retain existing layer layouts. The original linear
cycle accepts multiple GDN sequences while HC streams retain their model
meaning. New mixed-MoE ABI1 joins original BF16 expert rows and returns borrowed
pending descriptors and a shared fault word. Generic CUDA copy has no model
state type. HOST output/metadata/loan refusals are qualified; collective graph
and GPU acceptance remain open. [Contracts](MIXED-MOE.md).

Additive memory-live ABI1 carries typed capacity observations/options/results.
Pure C17 calculation/parser outputs remain unchanged on refusal. The bounded
Linux/CUDA readers preserve original memory-domain/reserve ordering; a shared
owner's creator/current device and healthy pool are required for live bytes.
Query faults preserve allocation/pin ownership and do not poison the pool.
No existing state/session/execution ABI layout changes. 57 HOST CTests and
1,920 preserved original arithmetic comparisons pass; whole-cohort, GPU and
performance qualification remain separate. [Contract](MEMORY-LIVE.md).

Additive `lie_cuda_memory` ABI1 owns bounded native-pool metadata and one
creator/current-device ordered CUDA queue. Queue pins and exact allocation
loans are independent close guards; backend retirement failures retain the
owner. Shared constructors preserve existing public Qwen option/status/view
layouts and execution ABI3; opaque storage planners include their new fields.
State byte geometry preserves outputs on refusal; explicit retired resize
advances the actual epoch even at the same capacity. Shared graph begin
checks queue identity before acquiring consumers. Existing dynamic planners
remain conservative private-resource upper bounds.48 HOST controls pass;
new CUDA SDK/model/performance and full cohort selection remain open.
[Resource and lifetime contract](CUDA-MEMORY.md).

Additive `lie_cache_policy` ABI1 is a shared C17 metadata owner with copied
options/operations, borrowed backend context and creator-thread operations.
Plan/budget/snapshot include both owned allocations; the additive
`lie_memory_gate_metadata_bytes()` reports gate storage without changing its
existing options/status layouts. Resource operations preserve result outputs
on callback errors while completed mutations remain authoritative. Borrowed
termination-index lists last through the next mutation/close. Backend owners
enforce real GPU/I/O loans; close never retires backend work or buffers. The
new policy is HOST-qualified and not selected by the frozen CUDA SDK/runtime.
[Contract and runtime boundary](CACHE-POLICY.md).

Additive dynamic text state reset/recycle and reusable execution constructor/
rebind preserve existing public state/session/execution ABI layouts. The
opaque execution owner storage size grows and its planner reports that size.
IDLE/no consumers is required before accepted context reset; generations and
cache epochs stay monotonic. A retired reusable execution snapshot is RETIRED
until explicit successful rebind; its empty retained cache remains observable.
Old generators and descriptors must be retired/closed before rebind. Failed
slots cannot rebind. [Retired-slot contract](REUSABLE-SLOTS.md).

Additive `lie_memory_gate` ABI1 is linked through the shared C core. Its copied
options and borrowed live-query callback/context support creator-owned
fits/take/give/wait/end/snapshot/close without device allocation or workers.
The original nonnegative uint64_t arithmetic and callback ordering qualify
on HOST; live-query errors preserve outputs/state and unrepresentable updates
preserve all counters. Global CUDA allocator/slot selection remains separate
integration work. [Memory admission contract](MEMORY-GATE.md).

Shared cache storage adds ordered partitioned initialization and per-layer
resize/ensure frontiers, with validated/copied input loans. Existing ABI1
options/status/callback layouts are unchanged; metadata planning includes two
U32 arrays per layer. The dynamic Qwen state physically owns an auxiliary head
cache when configured, exposes additive index0 borrowing and includes it in
cache accounting. Its AR frontier stays zero. Session first-decode placement
now follows original round/_fill without a duplicate room check.45 HOST CTests,
72 original byte/operation comparisons and three original round controls pass.
New source-bound SDK/GPU/whole algorithm/performance qualification remains.
[Current contract](CACHE-STORAGE.md#partitioned-initialization-and-independent-accepted-frontiers).

Additive cache-pool ABI1, dynamic state constructors/planner/snapshot/ensure
and storage graph constructors/planner preserve existing public option/size/
state/view layouts and execution ABI3. The pool is creator-owned on a single
immutable ordered queue. State growth requires IDLE/no holds; existing borrowed
cache views end on growth. Published capacity/version are separate from fixed
logical/physical limits and conservative planning budgets. The storage graph
checks the limit plus exact actual loans and owns separate immutable capacity
metadata through READY/failed drain, included in two existing table uploads.
The dynamic constructor requires the original cycle at graph begin; additive
cycle/read-ahead session/execution constructors now select it in the original-
profile bench. The separate `lie_execution_admission` ABI1 capability supplies
whole-prompt resource preparation without changing execution ABI3. Generator
creation validates/copies the required admission and optional prompt-window
providers with matching executor context. Prepare runs once at the first
credited dispatch, before any prompt piece. No credit/cancel-before-dispatch
means no preparation. Failure uses existing checked executor retirement and
flow reservation cleanup.45 focused HOST executions and three original Python
control comparisons pass; fresh GPU/model and performance acceptance remain.
[Contracts](CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).

These additive interfaces now compile in a fresh source-bound ARM64/SM121 SDK:
58 ARM64 HOST controls,13 C17 units and actual bench linking pass, preserving
all numerical CUDA members. No further public layout or execution ABI changes
are introduced by qualification. Fresh128K GPU diagnostics match2090 fields
and256 outputs, with4436 binary files independently verified. The algorithm
gate fails125:13 original cache groups against12 C and255 original room checks
against256 C. This is a selected numerical match with open resource/control
parity. [SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json),
[retained model failure](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).

Cache-storage ABI1 gains an additive ordered-ops type/constructor without
changing legacy options/status/ops structs or its completion-fenced contract.
The backend's retire callback must enqueue safe reclamation after all preceding
same-queue readers; failure retains ownership. Ordered READY/borrow authorize
subsequent same-queue work, not unordered HOST/other-queue reads. Checked close
drains before and after retirement and preserves the creator-owned handle on
failure. This mode now backs the HOST-qualified dynamic CUDA state selected
by the original-profile bench. Fresh GPU/model qualification remains pending.
[Contract and evidence](CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage).

The original-profile graph now selects the additive actual-cache prefill entry
without changing public ABI/layouts. Short prompts retain explicit tile control,
compact partial prefixes and empty scores under the fixed QSA threshold; arena
admission keeps the maximum of legacy/original layouts.27 focused HOST
executions pass78 graph cases and28 failure boundaries per configuration.
Current state still uses final fixed extent. The separate current SDK passes
56 ARM64 HOST controls and compiles16 C17/four CUDA units without changing
these layouts. Fresh C1/128K/KV8 numerical/model qualification passes all2090
fields and256 outputs; actual dynamic allocation and broader shapes/faults remain.
[Selection scope](CACHE-STORAGE.md#original-profile-model-graph-selection).

Additive scalar attention `*_storage` entries and prefill block/deferred-layer
entries take actual cache capacity separately from the existing fixed
`args.capacity`. Existing public structures and entries remain unchanged.
Prefill requires text rotary mode, input mode 1, BF16 output and
`tile_rows=min(rows,256)`. Exact six-plane cache loans and all duplicate used
prefixes are checked before submission. Incoming branches cannot alias retained
position/cache metadata; pending HOST output is disjoint and written only after
successful submission/check. No frontier publication is introduced. 33 focused
HOST executions and 2,076 original structural comparisons pass; new CUDA
dispatch compiles and the graph selects prefill. The fresh C1/128K/KV8
model case passes; broader numerical shapes/faults remain. [Contract](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

Additive `lie_cuda_attn_multi_storage_binding` ABI1 borrows the existing
base binding plus HOST/DEVICE capacities for block/deferred-layer composition.
Descriptors are derived, not independently supplied. New `*_multi_storage_*`
block/layer entries preserve original projection/HC/MoE order. Full ownership
checks precede submission; disjoint pending HOST output is written only on
successful submission/check. Existing structures/entries stay unchanged.
24 focused HOST executions and612 original comparisons pass; dynamic multi
model selection and new CUDA fault qualification remain. [Scope](CACHE-STORAGE.md).

Additive `lie_cuda_attn_multi_storage` ABI1 borrows an existing multi descriptor
plus exact HOST U32 capacities and its sealed DEVICE copy. Existing structures
and entries stay unchanged. Actual cache loans are exact for every stream and
layer; fixed score stride and original compact NCH remain independent. Full
validation precedes submission; all operands/metadata survive completion or
failed draining. No allocation/upload/wait/thread/frontier is introduced.
15 focused HOST executions and522 original comparisons pass. New CUDA bounds
now compile; actual dynamic multi model selection and numerical qualification remain.
[Contract and receipt](CACHE-STORAGE.md).

Additive QSA `*_storage` functions take actual cache capacity separately from
existing `args.capacity` fixed score/workspace extent, preserving every public
structure layout and legacy entry. Pool/score/guard span validation uses actual
storage, with scores retaining their original fixed stride.12 focused HOST
executions and432 original shape/launch comparisons pass. CUDA wrapper
compilation and the selected C1/128K/KV8 model case pass; broader GPU faults/
shapes and dynamic state integration remain.
[Contract and receipt](CACHE-STORAGE.md).

Additive `lie_cache_storage` ABI1 owns generic C17 byte planes/groups and
creator-thread asynchronous zero/copy/retirement through borrowed backend
callbacks. Existing execution/state/session/metrics layouts remain unchanged.
Checked retirement permutations and separate initial/resize traversal preserve
the stated original HOST flow. Six focused CTest executions and108 unchanged-
original byte/order/peak comparisons pass. It is linked by shared core but not
yet bound to the CUDA model; actual storage extent/fixed workspace stride and
fresh GPU/model gates remain. [Exact contract](CACHE-STORAGE.md).

The current mapped-gather/read-ahead/reserve APIs now pass40 focused ARM64
Release/sanitizer controls and23 current C17 compilations in a fresh linked
SDK. Existing public layouts remain unchanged. This build runs no GPU/model
arithmetic. The subsequent fresh C1/128K model witness now passes2090 complete
fields, current DEVICE tables and original numerical dispatch with admitted
reserve/score stride matched. It changes no public ABI/layout; whole allocation,
batching/fault and algorithm gates remain separate.
[Source-bound integration receipt](CUDA-QWEN-PATH.md).

Additive `lie_cache_extent_plan` is model/platform-independent C17 metadata
linked by the shared core. Explicit `*_reserved` state/cycle/graph/session/
execution APIs preserve all existing public layouts and ABI3. Options/binding
capacity remains logical; old constructors use reserve0. Immutable creator/
device-only `lie_cuda_qwen_state_cache_capacity` reports physical storage extent.
Numerical shape contracts admit1M+16 physical positions; state admission remains
bounded by its logical capacity (at most1M). Canonical multi descriptors use
physical extent; actual stream endpoints retain the logical limit. The bench
original profile explicitly selects reserve7.60 focused HOST executions and486
original comparisons pass; fresh actual GPU/model gates remain.
[Cache extent contract](CACHE-EXTENT.md).

The additive [shared keyed read-ahead API](READ-AHEAD.md) uses opaque C17 owners,
exact byte keys, monotonic consumer tickets and caller-owned I/O lanes/readers.
Six HOST CTests and nine unchanged-original comparisons qualify its lifetime
and key behavior. It changes no existing execution/session/model public layout;
the separately qualified model prompt-window binding is additive.

`lie_execution_prompt_window` ABI1 and `lie_generator_create_window` supply
current and actual next physical prompt pieces while preserving execution ABI3
and all existing public layouts. Provider context must match the execution;
keys are copied before return, accepted0 grants no inference ticket or input
loan. The common borrowed wake replaces the individual I/O FD during WAIT_IO.
`lie_io_create_notified` publishes completion/exit to this wake as well as its
own FD; wake lifetime includes partial creation and checked producer joins.
Additive model-wide PLE pipeline and session/execution ahead constructors
borrow the model/index/direct lane, retain future buffers and preserve explicit
GPU/consumer retirement.21 focused HOST executions and15 original comparisons
pass at its preceding checkpoint; source-bound ARM64/GPU/model qualification
remains required. The additive generic `lie_io_pool` now supplies a borrowed
`lie_io_batch` shared by two I/O dispatch callers, lazy workers bounded by an
admitted ceiling and checked caller/worker retirement. It is linked by the
shared core, with no model/HTTP/device types. Pipeline struct layouts are
unchanged. `background_workers` counts future workers plus maximum gather
helpers; the configured gather count includes its future-I/O caller, so a
64-participant SSD gather admits at most 63 helpers and still completes every
submitted read run. Gather-pool `worker_stack_bytes` accounts helper stacks
only. `gather_pool_workers` records configured participants and
`gather_pool_helper_threads` records helpers. The caller stack is included with
the future queue. `own_host_bytes` includes gather-pool metadata. An additive
gather snapshot reports actual startup/retirement.24 current HOST executions and30 original
comparisons qualify those preceding changes. New additive `lie_weight_mapping`,
`lie_row_gather` and `lie_qwen_ple_host` APIs restore mapped per-file gathering;
the original-cycle model pipeline selects them without changing existing public
layouts. `lie_io_pool_plan_sized/create_sized` admit all jobs in one batch;
legacy constructors retain64-item defaults. `lie_row_gather_inspect` returns
borrowed actual destination partitions from completed caller scratch. An
additive mapping snapshot reports virtual address bytes independently of heap.
33 current HOST executions and54 original comparisons pass. Full transfer/
memory/batch and fresh actual-model GPU gates remain. [Contract](ROW-GATHER.md).

Additive `lie_cuda_qwen_graph_multi_sizes`, `multi_plan` and `multi_create`
admit pinned HOST/separate DEVICE tables without changing existing public
graph/options/session/executor layouts. Original-cycle sessions select this
constructor; fixed current-cache bindings and two exact async uploads retain
the existing borrowed-stream completion and explicit acceptance contracts.
Seven focused HOST CTests pass per configuration; the source-bound SM121 SDK
links the actual bench and passes nine ARM64 Release and nine sanitizer CTests.
The actual C1/128K model witness passes2090 complete fields and observed
numerical dispatch; broader batching, physical stride/memory, whole-engine and
performance gates remain open. [Contract and receipt](CUDA-QWEN-MULTI-GRAPH.md).

The additive multi owner-binding ABI1 and block/deferred-layer entry points
derive numeric descriptors from an existing block and retain raw C17 HOST/
DEVICE/table/position/cache loans. Existing structures, metrics, state, session
and executor layouts are unchanged. Whole validation includes all enclosing
stage and incoming deferred-branch aliases before submission; pending output
is assigned only after success. They add no CUDA SDK/Torch/C++ public type,
allocation, wait, worker, upload or commit. Four focused HOST tests pass in
Debug/Release/ASanUBSanLSan. Subsequent retained/sealed graph selection is
HOST-qualified, with the selected C1 GPU witness described above. Broader
model/shape acceptance remains open. [Full scope](CUDA-ATTN-MULTI.md).

The additive [multi attention ABI1](CUDA-ATTN-MULTI.md) exposes plain C17
row-table/position loans, raw DEVICE spans, primitive descriptors and a borrowed
opaque stream. It introduces no CUDA SDK/Torch/C++ public type or change to
executor/state/session/generation/metrics layouts. Whole validation precedes
four numerical dispatches and each sparse stream's QSA; every loan remains
owned through completion/drain. ARM64 HOST controls and the SM121 SDK compile
pass. Thirteen GPU controls match248 complete fields before/after two graph
replays and original numerical grid/block/order; mixed-stream upstream refusal,
recovery and all four CUDA tools pass. Twelve private diagnostic layouts/all141
field offsets agree with compiled C. Public layouts remain unchanged. Physical
device/table sealing and retained async owners remain caller obligations; actual
model selection and whole-engine qualification are open.

The additive [shared row-table ABI1](ROW-TABLES.md) uses only C17 HOST spans,
contiguous stream descriptors and opaque integer pointer loans. It packs exact
I32 row/stream/frontier/count and I64 layer/field/stream tables into caller
storage, validating disjoint used prefixes before any mutation. It has no
CUDA/model/HTTP type, allocation, scheduling, wait or publication side effect.
Existing executor/state/session/generation/metrics layouts remain unchanged;
the consumer retains and seals all table/cache loans through actual completion
or failure drain. HOST original-constructor equality and sanitizer/refusal
fixtures pass; numerical adapter and selected GPU model integration remain open.

## Additive original Qwen cycle and asynchronous acceptance

`cuda_qwen_cycle.h` and `cuda_linear_cycle.h` expose raw C17 contracts and opaque
owners; public headers contain no CUDA SDK/Torch/C++ type. Existing structures
and enum values remain; state appends `COMMITTING`. Session remains `WAIT_GPU`
during admitted acceptance. Internal execution ABI3 retains its layout and
synchronous providers; its resolve contract now permits asynchronous acceptance
with the old ticket/rows/position retained until advance reaches IDLE.
Shared generation retains one sampled token/credit and publishes only at that
completed frontier. Cancellation during admission cancels delivery, not commit.
Cycle constructors explicitly opt in; old constructors retain eager behavior.
[Complete ownership and current qualification scope](CUDA-QWEN-CYCLE.md).

CUDA cycle ABI1 adds `accept_convolution` without changing any public structure
layout or prior enum value. Its opaque owner retains the prepared window launch
and one-shot submission flag; the device planner charges a separate frozen-count
slice. All existing core/executor/session/metrics interfaces remain unchanged.
Fifteen compiled C17 layout inventories agree with the private ctypes test
boundary. Actual GPU cycle/commit qualification remains open.

The additive [window-shift ABI1](CUDA-WINDOW-SHIFT.md) exposes plain C17
geometry/prepared-launch structures, raw spans and an opaque explicit stream.
It has no public CUDA SDK, Torch or C++ type and changes no existing executor,
generation, cycle, state or metrics layout. HOST witnesses describe immutable
sealed DEVICE controls and exclusive mutable windows; the numerical owner
retains every loan through actual event completion or drain. It is not selected
by the current model executor.

The additive [CUDA GDN cycle ABI1](CUDA-GDN-CYCLE.md) exposes an opaque C17
owner, bounded device/pinned/metadata planning, raw CUDA spans, a borrowed opaque
stream, retained round/commit views and nonblocking completion queries. It adds
no CUDA SDK/Torch/C++ type to public headers. Pending-row ABI1 appends
COMMITTING=5 without changing old enum values or public layouts; two-phase
acceptance freezes counts before irreversible commit. Executor/generation/
session/metrics layouts are unchanged. Host fixtures and actual SDK linking
pass; real GPU cycle and selected-model gates remain open.

The pending-row ABI1 now adds `publish_queued_accept`,
`settle_queued_accept` and `queued_generation` without changing public
structure layouts or existing enum values. The opaque owner retains at most
one unresolved accepted generation while its current phase may be IDLE or a
successor cohort. A failed GPU result poisons that cohort and any dependent
work. The selected GDN cycle calls these operations after ordered commit
enqueue and at checked completion respectively. At that earlier checkpoint
the collective still waited for completion because its cycle/FD owner was
singular; the newer private dual-cycle path is described above. Source and
fixture changes are not current-build GPU qualification.

The additive [pending-row ABI1](PENDING-ROWS.md) has opaque shared-core and
CUDA metadata owners, creator-thread tickets and copied/immutable HOST views.
The generic owner has no model, platform, CUDA or HTTP type. The numerical
boundary retains raw CUDA spans without exposing Torch/C++ objects. Existing
executor, generation, graph/session and metrics layouts remain unchanged.
Host fixtures and strict C17/C++17 header compilation pass; actual model
selection, device table sealing/completion and end-to-end gates remain open.

The additive [original multi IO/round/tables ABI1](DGX-GDN-MULTI.md) keeps raw
CUDA spans/opaque streams in numerical contracts and real immutable HOST spans
in metadata contracts. Complete front/tree/back descriptors are validated before
first submission. Table packing and accepted-prefix calculation preserve outputs
on refusal and never publish scratch parity. They change no existing executor/
generation/state/metrics layout and are not wired into the current model owner.
SM121 compilation and34 complete original/native GPU operator cases pass,
including guards, capture/replay and all host/CUDA sanitizers. Model selection,
completion-bound publication and complete-model gates remain.

The [complete original prefill restoration](DGX-GDN-PREFILL.md) changes only the
selected numerical body, preserving existing GDN ABI1 raw spans/F32 QK launch
and all executor/generation/state layouts. Complete original BF16 templates
are retained but are not selected by that interface. Source/dispatch checks
pass. This replacement passes24 complete original/native GPU cases through
guards and captured replays, including host/CUDA sanitizers. Its same-source
128K comparison matches all 548 equivalent-frontier fields and 256 full logits/
device token-status records. Complete original pending-owner state and broader
model/performance acceptance remain open.

The additive [original GDN tree/replay ABI1](DGX-GDN-TREE.md) exposes raw CUDA
spans, opaque streams and immutable HOST descriptor arrays. It changes no
existing executor/generation/state/metrics layout. The C17 validator checks
loans and original launch geometry; the model owner must seal pointer/index
tables and retain every host/device loan through completion or failure drain.
The complete SM121 numerical body passes154 private original/native GPU cases,
including guarded suppression, capture/replay and all four CUDA sanitizers.
This evidence qualifies the numerical entry only; the model owner has not
selected it or implemented original table sealing/pending publication.

The additive [host tree plan ABI1](DGX-TREE-PLAN.md) exposes generic int32
schedule metadata and caller-owned workspace only. Refusals preserve entries,
starts and info; immutable inputs and mutable used prefixes remain disjoint.
It changes no existing executor/generation/model/state ABI or numerical entry
point and is not selected by the current model graph. GPU pointer/state loans
and numerical dispatch remain separate completion-bound ownership obligations.

The [deferred-flow candidate](DGX-DEFERRED-FLOW.md) adds explicit mutable
linear/attention and in-place PLE entry points without changing their existing
ABI1 structures. Exact same-role HC workspace aliases are required, injections
remain independent, and unrelated/partial overlaps remain forbidden. Existing
immutable/full-layer APIs retain their original contracts. Pending branch
metadata is copied into the opaque graph owner only after successful submission;
its device operands remain pinned until stream completion. Final readout now
runs for HEAD_NONE while no logits loan is exposed. State/public metrics layouts
and reactive completion/publication contracts stay unchanged. This wiring has
CPU-contract/sanitizer evidence only; fresh GPU/model acceptance remains open.

The subsequent source-bound preparation changes no runtime ABI. Qualification
driver/new-copy NVCC compilation and16 CPU fixtures in three .158 variants pass;
the full CUDA build is active. New observer hooks record actual deferred linear,
attention and no-logits submissions; they are diagnostic-only and are not linked
into uninstrumented performance controls. GPU/model acceptance remains open.

The [final HC readout preparation](DGX-HEAD-READOUT.md) adds
`lie_cuda_head_readout_enqueue` without changing head/profile layouts. It
validates the full canonical descriptor, submits guarded HC and checks the
mixed candidate while leaving vocabulary projection/output unconsumed. Its
private copied check descriptor has zero projection geometry; the caller's
descriptor and loans remain unchanged. Existing full-head entry points retain
their semantics. No wait, allocation, thread, state or metrics change is added.
The new API is now graph-selected by the deferred-flow candidate above; its
fresh GPU/model qualification remains open.

The [private HC self-check generator](DGX-HC-CHECK-RNG.md) adds an independent
ABI1 for checked private seed/offset/geometry, asynchronous CUDA output and
original GPU weight packing. It changes no existing HC, model/state, reactive
or metrics ABI. The C17 caller owns counter commits and drain-before-retirement;
enqueue performs no allocation, host wait or process-global RNG mutation.
The qualified candidate remains unlinked/unselected by the model. Existing HC
APIs still promise every intermediate; future production omission of UP must
use an explicit contract with original owner eligibility/self-check/fallback.

The [rebuilt HC loader model controls](DGX-HC-TILED-MODEL.md) change no production
ABI or contract. All183 runtime/build hashes and six qualified binaries stay
identical while fresh full128K logits/equivalent-state and uninstrumented AR
controls repeat. Diagnostic copies/waits remain outside performance evidence;
the dormant prefill fusion and unobserved original pending state remain open.

The [HC tiled/fragment loader](DGX-HC-TILED-LOADER.md) appends tiled layouts to
the host HC metadata and tiled matrix loans to `lie_cuda_qwen_hc_weights`.
Old field offsets remain, but structure/enclosing-view sizes change; rebuild
every static consumer together. Existing `down`/`up` loans remain fragment,
with separate `down_tiled`/`up_tiled` views. Both layouts are charged to group
arena/staging admission and stay pinned through upload/drain. No public
executor/state/metrics ABI or reactive contract changes. This weight-byte
qualification does not qualify a new model forward or select the dormant fusion.

The [router rounding restoration](DGX-ROUTER-ROUNDING.md) changes only private
CUDA exponential/division instructions before BF16 weight stores. Public ABI,
spans, fault guards, state transactions, shared C17 reactive scheduling,
resource accounting and metrics remain unchanged. Diagnostic captures are
separate from production execution and performance evidence.

The [original QSA64 restoration](DGX-QSA-LAYOUT.md) changes only private CUDA
score layout. Score/selector ABI1, spans, fault bits, stream ordering, state
transactions, accounting and public metrics remain unchanged. No inference
thread, allocation or host wait is added; observer waits are diagnostic only.

The [complete-path execution audit](DGX-EXECUTION-PATH.md) and matched CUDA
profiles preserve all179 qualified native production/build hashes. No ABI,
state, resource, reactive lifetime or public metrics contract changes. Equal
outputs do not qualify different kernel layouts, fusion and branch-buffer reuse
as one-to-one conversion; those execution gaps remain explicit acceptance work.

The [QMM dispatch correction](DGX-PLE-DISPATCH.md) preserves ABI layouts,
state transactions, resource accounting and metrics schemas. Only the private
C17 shape policy changes; demand, readiness, cancellation and completion
ownership retain their qualified hashes. The observable split-K plans now
match the current original graph, including its output-shape override.

The [selected decode/frontier observers](DGX-DECODE-FRONTIER.md) change no
production ABI, numerical/runtime source, state transaction or metrics schema.
All179 qualified production hashes remain identical. Diagnostic stage/position
selection and GPU snapshots reside only in the dedicated capture target;
their waits are excluded from inference performance evidence. Native credit,
cancellation, borrowed-span lifetime and completion remain in shared C17 code.

Native Qwen base-model composition now selects grouped BF16 MoE pairs in
decode too, matching complete v0.6.1 multi-dispatch. Expert arithmetic and
HC/GDN/attention modes are independently validated, with writeback dtype
derived from the MoE descriptor. Public ABI layouts, C17 demand, completion
and resource ownership are unchanged; no inference thread or host wait is
added. Captures and complete-output gates remain separate from performance.

The [RMS FMA correction](DGX-HC-NORM.md) closes the captured initial native
prefill while preserving HC ABI1, asynchronous execution ABI3, credit/demand,
guards and borrowed-span retirement. The dimension reciprocal is a private
kernel-launch argument, not a public layout change. No inference thread,
allocation or host wait is added. Full decode/provider acceptance remains open.

The [HC decode fusion](DGX-HC-FUSION.md) changes private dispatch/kernels only.
HC ABI1, executor ABI2, complete borrowed intermediates, guard behavior,
asynchronous completion and state/metrics contracts remain unchanged. Eligible
small decode rows use three submissions; other shapes/prefill use five.
This adds no public capability, thread, allocation or host synchronization.

The historical [HC writeback warp tree](DGX-HC-WRITEBACK.md) preserved the
preceding native implementation's FP32 pairs. Subsequent original GPU captures
require adjacent-four reductions, explicit normalization instructions and one
BF16 branch FMA. These private arithmetic corrections preserve HC ABI1,
borrowed-span lifetimes, guards and shared asynchronous generation contracts.
They add no thread, host synchronization or HTTP capability;
[reduction scope](DGX-HC-ORDER.md) and [single-FMA/full-forward scope](DGX-HC-BLEND.md).

The [CUDA benchmark client](CUDA-BENCH.md) consumes the shared generation API
without altering it. Its separate `synapse-lie.cuda-bench.v1` JSONL schema contains
plan, exact input, run, request and final completion records; native C token
frames remain internal. CUDA and existing Gufo build variants currently have
different benchmark CLI/schema coverage. This adds no HTTP/provider capability.

Explicit CUDA resident trials use the separate `synapse-lie.cuda-bench.v2`
JSONL contract: one loaded weight/I/O owner, ordered fresh-session trials with
warmup markers and per-trial completion, then campaign completion. Single loading
and shared setup are separated from session setup/generation/retirement. The
report preserves one shared input and excludes only declared warmups from
measured distributions. Default single-run v1 remains available. This changes
no native token frame, executor, generation or state ABI; see
[record/lifetime details](CUDA-BENCH.md) and [qualification](DGX-RESIDENT-BENCH.md).

The fixed I/O read pool extends internal `lie_io_options` with `workers`
(0/1 means serial, 2..64 means a precreated pool), and `lie_io_state` with worker
count and requested stack bytes. All static consumers must rebuild; these are
not binary-compatible snapshot layouts. The standalone C17 `lie_io_batch`
contract lets weight formats borrow a blocking, drain-before-return dispatcher
without owning a scheduler or depending on HTTP/CUDA. No public executor ABI
or asynchronous generation capability changes. New CUDA v1 benchmark plans
add optional I/O worker/stack metadata, preserving historical report ingestion.

The [asynchronous generation contract](GENERATION.md) adds internal
`lie_execution` ABI 3 with copied descriptors, monotonic submission tickets,
explicit completion/logit loans, whole-window resolution and checked retirement.
It is separate from executor ABI 2 and the existing generation-options ABI 1.
Internal ABI3 adds an optional idle sampling configuration callback and an
immutable sampled I32[1] TOKEN loan. It permits device selection inside the
existing completion boundary; providers returning selected=0 retain BF16/F32
host rows. ABI1/2 descriptors are rejected and static consumers rebuild. The
generator validates token shape/range before whole-window acceptance and output
publication. This does not change the completed-call executor ABI2. See
[CUDA sampling selection and lifetime](CUDA-SAMPLING.md).
Internal ABI 2 replaces the begin prefill boolean with DECODE, PREFILL or
PREFILL_STATE. State-only readiness still requires completed device validation;
the consumer does not request logits. Old ABI 1 descriptors are rejected.
`lie_generator_options.keep_prefill_logits` defaults to zero; static consumers
rebuild for this internal layout. Existing public generation-options ABI 1 is
unchanged.
`lie_generator` borrows the execution/flow and owns copied physical input plus
sampler state. Output frames carry native C token/position/ordinal values,
without wire or text encoding. The CUDA binding keeps Qwen session types outside
the generic controller. `lie_flow_state.chunk_bytes` permits output admission;
static consumers rebuild for this snapshot layout. Existing threaded core/HTTP
jobs are not redirected by the new library linkage.

The [shared keyed sampler](SAMPLING.md) adds a model-independent C17 handle with
immutable configuration, workspace planning and completed-host-logit selection.
BF16/F32 calls consume one exact vocabulary row at an explicit absolute position;
there is no RNG advancement, model-state commit or output publication. Invalid
input/failure preserves the output token. The handle requires exclusive use,
without thread affinity. These internal interfaces do not change generation ABI
1, executor ABI 2 or advertised model capabilities; penalties/logprobs remain
separate processing. The shared generator composes these calls; production
worker integration remains work.

The [shared CUDA Qwen session](CUDA-QWEN-SESSION.md) adds opaque C17 ownership,
budget planning, begin/advance tickets, explicit readiness phases, borrowed
completion FDs and READY-only immutable host logits for logits-producing modes.
Successful PREFILL_STATE windows refuse logits loans without changing outputs.
Whole-window acceptance
remains explicit and counts absorbed inputs, not published outputs. Its exact
in-process weight-store binding is not a portable checkpoint identity. The
shared I/O API adds creator-only `lie_io_take_ticket`, `lie_io_is_owner` and
descriptor capacity in `lie_io_state.argument_bytes`; static consumers rebuild
for that snapshot layout. Graph metadata size is available for session budgeting.
These internal APIs do not alter executor ABI 2 or add a complete CUDA provider.

The [C17 completion bridge](CUDA-COMPLETION.md) adds creator/device-owned stream
observation, monotonic tickets, borrowed notice/watchdog FDs and explicit READY
retirement. Its generic wake component contains no model or CUDA types. Arm is
submission, never completed inference. The stream outlives the bridge; close
drains even after retired generations before freeing callback data. No executor
ABI or advertised model capability changes.

The [staged CUDA text graph](CUDA-QWEN-GRAPH.md) adds an opaque C17 owner with
workspace planning, state attachment, one-stage submission, PLE demand, checked
logits loans and explicit retirement. It pins weights and holds state while
attached. MORE/PLE/SEALED describe progress, never completed inference. No
executor capability or completed-call promise changes. New state-configuration
and weight-catalogue getters return immutable owner-lifetime loans.
Internal graph options now include `logits_rows`: zero preserves full-window
capacity; explicit one through `max_rows` bound head scratch and vocabulary
output storage. ALL exceeding that capacity is refused before state borrowing.
The AR session chooses one; static consumers must rebuild and initialize this
field. This does not change numerical operator ABIs or add MTP acceptance.

The [CUDA session-state owner](CUDA-QWEN-STATE.md) adds an opaque C17 handle,
borrowed views and monotonic transaction tickets. Enqueue, event completion and
explicit acceptance are separate operations. Successful begin/seal do not
satisfy ABI 2's completed-call promise or advertise a CUDA model executor.
Only whole-window acceptance is supported by this new state interface.

The [shared I/O queue](IO.md) exposes opaque C17 queue/task handles, monotonic
tickets and copied descriptors. Completion and consumer release are distinct;
callbacks return their actual status independently of cancellation. This adds
no executor capability and does not change ABI 2's completed-call semantics.
The PLE adapter borrows immutable bindings/IDs and exclusive staging buffers,
retaining them through the consuming transfer, outside HTTP and CUDA types.

Additive [cross-layer device guard APIs](CUDA-LAYER-GUARDS.md) preserve operator
ABI 1 structures and ordinary entry points. They require an immutable aligned
U32 disjoint from all canonical operands. Nonzero suppresses numerical work;
complete linear/attention status becomes upstream bit 32/16 respectively.
Attention preparation uses upstream bit 16. Control frontiers remain initialized
for composed attention. Status is valid only after device completion; no
executor capability or completed-call semantic changes.

The [shared C17 weight catalogue/loading owner](CUDA-MODEL-WEIGHTS.md) adds
opaque host/device ownership handles, explicit group budgets, typed immutable
loans and consumer pins. Loading publishes whole completed groups; failures
poison the store and retain resources for drained retirement. Pins require
caller-proven completion and add no asynchronous executor/provider capability.
The catalogue/index must outlive all device users. Current READY includes
configured MTP weights; vision remains separate. Loading readiness does not
establish MTP or model-forward readiness.

The additive [PLE ABI 1](CUDA-PLE.md) validates 27 canonical device spans,
separate key/value projections and explicit producer-sum aliases. C17 submits
the ordered branch and separate accepted-prefix tail materialization. Its final
status requires device completion; no executor capability is added. Host
n-gram plans and sparse weight views borrow a pinned index and do not own a
session, I/O thread, cache or HTTP object.

The additive [embedding/head ABI 1](CUDA-MODEL-IO.md) exposes checked token
lookup and C17 final HC/projection submission on borrowed streams. Head validates
24 canonical spans and consumes the producer's immutable residual/PSS. Both
operators require device completion and zero status before output use; they add
no executor capability or sampling guarantee. Independent embedding/head weight
bindings borrow the pinned index and preserve affine4 quantization.

The additive [complete attention-layer ABI 1](CUDA-ATTN-LAYER.md) connects
HC, the projected attention branch and deferred MoE through one C17 submission
contract. It validates 97 canonical spans and the current device before enqueue.
Reusable guards extend HC readout, qmm explicit partials and deferred MoE; they
do not alter executor capabilities or imply completed-call semantics.

The additive [attention-block ABI 1](CUDA-ATTN-BLOCK.md) validates and submits
both affine4 projections, preparation, QSA, attention, gate and final candidate
check from C17. Its scalar status is valid only after device completion; it
adds no executor capability. A guarded qmm entry suppresses operand reads and
output writes on a nonzero immutable device status. The weight-binding handle
borrows the index and requires an explicit checkpoint norm convention.
Its internal descriptor now includes `tile_rows` and `tile_control` for bounded
QSA/attention scratch. Zero selects the prior full-window behavior. The exact
`struct_bytes` check rejects descriptors built against the old layout; rebuild
all composed block/layer callers together. Executor ABI and persisted state
formats are unchanged.

The DGX Spark fork makes no executor ABI change. The additive
[`lie_weights` input API](WEIGHTS.md) owns bounded shard metadata/FD reads and
affine4 byte staging. It now owns a complete checkpoint index, pinned directory
and shard FDs, with additive lookup/read/sidecar/binding entry points.
The separate [Qwen MLX configuration API](QWEN-MLX-CONFIG.md) returns typed model
facts; neither changes executor/provider capability or state formats. Its
[TensorFold extraction](TENSORFOLD-EXTRACTION.md) requires a future committed-token
vector extension for MTP and explicit CUDA affine32/int8-H32 state identities.
The current scalar ABI and live-process prefix domain must not advertise those
capabilities, asynchronous completion, or cross-provider restore.

The separate [CUDA affine32 operator ABI 1](CUDA-QMM.md) accepts C dimensions,
bounded buffer spans and an opaque caller-owned stream. `enqueue` success means
submission, requiring an event or stream drain before buffer reuse. It does not
change the executor's completed-call semantics. C17 validation is independently
available without CUDA; CUDA/C++ types stay inside the selected numerical port.
Its current ABI1 source appends `partials` to `lie_cuda_qmm_args` and
`partials_bytes` to `lie_cuda_qmm_sizes`: ordinary decode shapes selecting
16/32 K slices loan disjoint F32 `[split_k,m,n]` storage through completion.
Explicit partials use their existing output span. The exact `struct_bytes`
check requires a coherent rebuild of callers and the CUDA library; this
source change has not yet been built or qualified on GPU.
The additive [grouped-expert ABI 1](CUDA-EXPERTS.md) follows the same ownership
rule, with explicit preparation on the current device, caller-owned picks and
private plan scratch reused for gate/up and down. `counts[2]` is a device fault
flag that must be checked after completion before any output is published.
An enqueue return cannot replace that check or authorize early buffer reuse.
Explicit affine plane bindings support rank-three expert weights; the earlier
rank-two binding contract is unchanged.
The separate [MoE composition ABI 1](CUDA-MOE.md) uses those same borrowed
buffers and completion/fault rules. It submits router, selection, grouping,
projections and combination from C17 after validating the entire composition.
It adds no executor capability or completed-call guarantee. A captured graph
retains its fixed shapes/pointers; the owner must keep every allocation alive.

The additive [DeltaNet ABI 1](CUDA-GDN.md) composes one sequence using explicit
state, projection and scratch spans. C17 validates the whole call before enqueue;
CUDA types remain private. Decode, prefill and prefix replay share the same
submission/lifetime contract, with distinct input/candidate states and zero-row
replay support. It adds neither model execution nor MTP capability to executor ABI 2.

The additive [DeltaNet block ABI 1](CUDA-GDN-BLOCK.md) connects both qmm
projections to the recurrent primitive, validates the complete borrowed-buffer
graph before enqueue and reuses output group sums. The new qmm summed entry
point consumes caller-provided sums without recomputing them. The C model-weight
binding is an independent loading API, not a provider capability.

The separate [HC ABI 1](CUDA-HC.md) composes normalization, projection, activation
and mixing from C17. It validates all readout spans before submitting on one
caller-owned stream. Writeback permits exact H/HOUT aliasing only. The additive
qmm partial API returns F32 `[parts,rows,columns]` slices without final reduction,
borrowing group sums and checking the full output extent. Neither changes the
completed-call executor contract or introduces implicit allocation/publication.
The [HC weight binding](CUDA-HC.md#original-weight-binding-and-native-result--2026-10-02)
owns two/three affine views while borrowing the index. Its separate bounded
normalization-convention detector publishes output only on successful calibration.
These are loading APIs; no new provider or asynchronous executor capability is
advertised by their availability.

The separate [linear-layer ABI 1](CUDA-LINEAR-LAYER.md) composes both HCs, GDN
and MoE with explicit cross-stage connections and disjoint candidate states.
It adds deferred MoE combination, GDN input-sum reuse and guarded HC writeback
without changing existing structs or completed executor semantics. Its device
status must be zero after successful completion before any candidate is used.
The C MoE binding and CUDA affine4 expansion are loading interfaces, not new
provider capabilities. Shared completion-ticket integration remains pending.

The [QSA selector ABI 1](CUDA-QSA.md) accepts explicit score/ID/metadata spans
and a device position that can change between captured graph replays. Its C17
contract separates cache capacity from the current launch bound. Enqueue is
asynchronous; every row's completed status must be zero before IDs are used.
The separate score ABI 1 fixes ratio4/dimension128/four query heads, borrows
absolute rotary history or a device offset and validates all spans before enqueue.
Its aggregate pool/per-row score statuses can feed the additive guarded selector
entry without a host wait. The latter checks both status extents/aliases and
returns upstream-fault bit 4 without reading scores or writing IDs. Existing
selector structs and the unguarded entry remain unchanged. Neither ABI adds
completed model execution or long-context provider capability.

The [attention preparation ABI 1](CUDA-ATTENTION-PREP.md) borrows projected
BF16 rows, norm/rotary inputs and disjoint candidate Q/K/V/indexer caches.
It supports BF16/int8 with explicit scale spans and an aggregate device status.
An additive guarded score entry validates an immutable upstream status, then
suppresses reads/writes and sets pool bit16 when preparation fails. Existing
scoring and selection structs/unguarded entry points remain unchanged.
No completed model execution or serving capability is advertised by these APIs.

The [attention and gate ABIs 1](CUDA-ATTENTION.md) borrow selected cache rows,
upstream statuses, five-chunk scratch and separate candidate outputs. All used
spans are aligned/disjoint. The planner guards preparation and selection;
chunk status is separate from immutable plan status, and the gate consumes the
completed aggregate attention status. The calls enqueue on one borrowed stream
without allocation, thread creation, host wait or frontier commit. Successful
completion and zero device status are required before use; partial failures
retain every submitted buffer. Executor ABI 2 and provider capabilities remain
unchanged.

The adapter delegates to Gufo Model/Session. **This is permitted for bootstrap,
not proof of an autonomous LIE backend.** [BACKEND.md](BACKEND.md) defines the
subsequent requirement-driven replacement gates. It now links into the optional
HIP server and is connected to the C worker/flow/HTTP path. A bounded original-weight
C1 HTTP/SSE smoke passed on Strix Halo (`t0-model-smoke-r4`); full numerical and
hardware qualification remain open. The eventual owned numerical ABI remains
separate; keep upstream types inside the adapter.

`include/lie/executor.h` is C17-compatible and contains only fixed-width types,
lengths, opaque handles and caller-owned error buffers. No C++ types are public.
`adapters/gufo.cpp` compiles against upstream `f783fedb` only with the explicit
`LIE_GUFO_ADAPTER_OPT_IN` definition. The following describes the experimental
contract, not hardware qualification. `LIE_GUFO_HEADER_CHECK` remains object-only;
`LIE_GUFO_RUNTIME` explicitly links verified private upstream archives. ABI 1
receipts remain historical. `lie_backend_open` is the selected composition binding
(`adapters/gufo_binding.c` for Gufo), not an implicit fallback. Provider name,
source pin and ownership queries expose delegation; the explicit factory
`lie_gufo_open` remains available and is not relabelled as an owned engine.

## Ownership and completion

- `lie_gufo_open` creates a model handle. Output handles must initially be NULL.
- The opening thread is the exclusive device worker. All operations except the
  cancellation latch require this thread. Wrong-owner calls refuse before work.
- Sequences pin the model runtime independently, so closing the public model
  handle cannot destroy a model still referenced by a sequence.
- Arguments are borrowed synchronously. Token/logit/text output is copied into
  caller buffers. Required size is reported on `LIE_BUFFER_SMALL`; token text
  is raw bytes, not NUL-terminated and not necessarily complete UTF-8. HTTP must
  assemble UTF-8 without reordering tokens; the current HTTP path does so with
  a shared streaming/nonstream replacement decoder.
- Prefill takes a cumulative physical prefix, verifies the existing frontier,
  token ranges, context and configured delta before Sync. It cannot truncate a
  recurrent state by merely shortening a token list.
- Decode is AR (greedy by default), one confirmed token maximum, per-sequence SamplerState.
  No shared RNG/sampling state. Stop and output count are separate, each 0 or 1;
  a successful return either emits or stops. Position is the previous completed
  position plus emitted count, including un-emitted EOS (no position advance).
  Emitted tokens must be within the model vocabulary. The worker checks these
  invariants before token lookup/publication and fails closed on a contract
  violation. Reported token-text size must fit its caller buffer. MTP is not
  advertised; native AR multirow submission uses the additive contract below.
- The inspected upstream Forward completes `hipStreamSynchronize` before
  returning host logits. This is a synchronous completion API, not enqueue.
  It must run off the HTTP loop. There is no exported async ticket/poll API yet.
- Cancellation is an atomic latch, not device preemption. No subsequent step is
  admitted; an already submitted step finishes and its output is suppressed.
  The caller must pin a sequence while any thread can cancel/use it, join/observe
  completion and only then close it. The worker/job gate serializes latch calls
  against sequence detachment, never holding the gate across blocking execution.
  Synthetic tests exercise deterministic lifetime edges. The original-weight
  `t0-model-lifecycle-r1` run also observed cancellation during prefill/decode
  owner dispatch, suppressed further publication and safely retired/reused the
  runtime. It does not prove GPU-kernel preemption or qualify GPU failure paths.
- Invalid parameters are nonmutating refusals. A backend exception/forward
  failure poisons the runtime; it cannot be retried or downgraded to a cache
  miss. Loaded-runtime failure drains HIP work before returning failure; an
  unsuccessful drain exits the process with 70, without retry or core dump.
  Successful operations add no new device-wide synchronization. Model loading's
  internal cleanup remains upstream-owned. Hardware/fault qualification is open.
  Cleanup is the only legal path. No CPU-forward fallback exists.

`lie_model_chat_tokens` retains its ABI-2 signature/layout and now delegates to
the additive `lie_model_chat_tokens_ex` entry point. The latter takes a borrowed
`lie_chat_template`: up to 1024 message spans with optional tool details, typed
argument values, up to 128 declarations and a required-call flag. No executor
struct layout/version change or numerical operation is introduced; older binaries
without the new symbol cannot be linked as the new adapter. The `LIE_CHAT_TOOL`
role is appended; developer messages map to leading system messages in C.

The C17 parser owns normalized JSON and message content. The HTTP shim copies
normalized input into the core and frees/zeros the parsed request on successful
admission; refusal preserves caller ownership. The UI retains a deep, independent
schema copy. No admitted core job retains a json-c object. Adapter translation bounds aggregate spans/strings
to 32 MiB (four times the body bound); HTTP requests have a separate 8 MiB cap. The native renderer applies its
context-derived output bound (at least 1 MiB). The adapter validates the GGUF
template before model load, then invokes the pinned Qwen renderer/tokenizer with
thinking disabled, structured calls/results and real tool declarations. Buffer/
physical-context refusal precedes session mutation. Plain formatting remains
byte-identical in the CPU formatter test. Raw tokenization remains distinct.
No tool code executes here. Snapshots and MTP remain absent. Native decode batching uses the additive contract below.
An owned or selectively ported renderer must preserve the applicable, separately
qualified GGUF template/reasoning/tool semantics. Do not fabricate ChatML, normalize input
to gain cache hits, or leak upstream Model types into the HTTP/scheduler contract.

The server worker now measures `lie_sequence_prefill`/`lie_sequence_decode`
call wall time using `CLOCK_MONOTONIC`, retaining the completed-work semantics.
No additional device synchronization or executor ABI/version change is made.
Timing fields are internal worker snapshots, not additional fields in executor
ABI 2. The versioned JSON/SSE extension and invalid-clock/null rules are in
[HTTP.md](HTTP.md#per-request-executor-timings). They do not measure HTTP latency
or establish GPU performance qualification.

This experimental layout is not a stability promise. Keep engine selection
(e.g. `lie_gufo_open`) at the composition/binding boundary; neutral runtime clients
must not assume Gufo ownership/layout. Introduce capability/versioned changes for
batching, state and later owned implementations; never relabel delegation.
If reactive inference motivates an asynchronous ABI, add explicit submitted versus
completed outcomes, tickets and retained lifetimes. Do not change `LIE_OK` from
completed to enqueue-only silently. See [INFERENCE-REACTIVE.md](INFERENCE-REACTIVE.md).

## Additive generation configuration

`lie_generation_options` has its own ABI 1 version and exact struct size.
`lie_sequence_configure` runs on the model owner before prefill; a started
sequence or invalid/nonfinite/range-invalid option is refused. Existing ABI-2
model/message layouts are unchanged. Parsed requests own their scalar controls;
there are no upstream types. Temperature, top_p, frequency/presence penalties
and seed bind a per-sequence sampler. Its penalty history is initialized from
the entire completed prompt immediately before first decode, not the first
prefill chunk. Ordinary benchmark callers may retain the default greedy sampler
without calling the additive entry point. Invalid configuration closes only the
new sequence; backend/close failure still poisons the runtime.

## Additive completed batch contract

`lie_backend_open_batch(path, options, width, ...)` explicitly admits width 1..8
and binds upstream workspace policy before model load. The old open and all
ABI-2 layouts retain their original meanings and width 1. Model info reports
the admitted native batch capacity. `lie_sequences_decode` accepts unique
sequence handles from the same model/owner and one outcome per row. Cancelled
rows expose no tokens; cancellation is cooperative and completion-based.
Any non-cancellation execution failure poisons the model, suppresses all outputs
from that call, and is never retried by LIE. The pinned upstream implementation
may internally recover an untouched row; this remains delegated behavior.

`lie_inference_prepare` obtains bounded output reservations from ready rows.
`lie_inference_run` calls scalar decode for one selected row, batch decode for
multiple rows, and performs no work for zero rows. No waiting/coalescing timer,
background GPU thread or per-kernel callbacks are added. All completed frontiers
are validated before any caller can publish: token count/range, EOS and position.
The caller retains handles and commits/aborts every reservation after completion;
on a fatal return it must retire the model, not retry. The worker also validates
all token-text sizes before any batch output publication.

The reusable dispatcher is C17, independent of HTTP, used by both the worker
and `synapse-lie-bench --execution reactive`. Prefill remains completed bounded
chunks. Numerical kernels and upstream synchronization are unchanged. This
implements reactive admission of actual batched inference work; it does not
claim an asynchronous dependency graph inside a single model forward.

HTTP admission now permits 262144 total tokens, an 8 MiB JSON body and 1024
messages. These are bounded frontend limits; existing executor ABI-2 layouts
remain unchanged. `lie_model_tokenize` uses the same 8 MiB input bound. Model
admission and qualification remain specific to context and active sequence count.

## Implemented component-state extension (state ABI 1)

`lie/state.h` is an additive C17 contract; executor ABI-2 structs stay unchanged.
`describe(NULL)` plans capture; `describe(source)` validates a prospective restore
into an empty sequence without mutating it. Sections carry role/layer, dtype,
rank, dimensions, checked size and aligned offset. Generic C code validates
length arithmetic, unique components, physical-token/logit sections and complete
layout equality before allocating/copying or admitting a restore. Immutable
handles expose read-only descriptions/tokens; no untrusted byte import exists.

`lie_state_plan/capture/restore/destroy` own host storage and lifecycle;
`lie_sequence_state_describe/read/write` are provider bindings invoked only by
the device owner at a completed frontier. Read/write returns only after transfers
finish, including cancellation/error cleanup. A mutating failure is fatal and
never triggers fallback prefill. `LIE_RESOURCE_LIMIT` is a nonmutating optional
capture allocation/budget refusal. Existing executor status values retain their
numbers. The C17 Qwen layout module supplies the model-specific components;
Gufo types, private-field access and HIP copy operations stay inside the adapter.

`lie_core_options_init` defaults RAM retention to 4 GiB. The appended
`prefix_cache_bytes` option is an explicit byte budget; zero disables retention.
All consumers of this experimental static core API must be rebuilt together.
Backend state capability is explicit; missing support with RAM enabled refuses
readiness. Model-open domains prohibit cross-instance/restart restores. SSD
requires a separate stable identity/codec and remains pending.
See [STATE.md](STATE.md) for compatibility, budgets, exact prefix/chunk eligibility
and independent sampler semantics. The two new executor phases are `capture`
and `restore`; their wall durations are separate from executed PP/TG.

## Planned state, MTP, vision and owned execution contracts

The remaining items below are requirements for future contracts. RAM prefix
state is implemented by the separate extension above; SSD/exact resume, MTP
and vision are not capabilities of executor ABI 2. Keep completed scalar/batch semantics.
Negotiate state, MTP, vision, format/dtype, native batch capacity and context/RoPE
profiles explicitly; refusing an unsupported capability must precede mutation.

The client-facing core API is distinct from this provider/executor ABI. The
shared core owns jobs/sessions, scheduling and resource/cache policy; HTTP,
direct benchmark and future chat/eval consume owned normalized inputs and typed
events. Input paths must include physical tokens as well as messages, with
explicit capability-gated scoring/logit operations for evaluation when added.
Core headers and admitted jobs must not depend on HTTP parser trees, socket
types, SSE options or wire status codes. The implemented copy/release rules
below replace the former worker ownership of `lie_chat_request.json_owner`.
Historical low-level executor diagnostics remain labelled separately from full
core lifecycle tests. See [the core extraction contract](ARCHITECTURE.md#shared-core-and-client-boundary).

- State: exact model/input identity, kind and payload version, bounded immutable
  capture, pure validation before mutating restore and explicit component
  completeness. Only the device owner captures/uploads model state; C cache and
  disk workers consume immutable host payloads with pinned lifetimes. A failed
  mutating restore poisons the session/runtime according to the execution failure
  contract, never becomes an ordinary cache miss. See [STATE.md](STATE.md).
- MTP: bounded ordered vectors of verified committed output plus actual token
  count, completed position, stop status and per-row outcomes. Reserve output
  capacity for the maximum admitted burst, then commit actual tokens and release
  unused credit. Do not reinterpret scalar `emitted` (0/1), expose drafts, share
  RNG or let a blocked row consume a peer's credit. Separate draft/accept/reject
  accounting from committed token usage; represent pending accepted output and
  rollback lifetime explicitly.
- Vision: bounded owned/prepared image inputs, encoder/preprocessing identity,
  image placement and physical positions. Parsing/upload preparation is separate
  from device-owner encoder/forward work. Refuse unsupported modality before
  opening a mutable sequence; declare byte/pixel/patch/context/workspace budgets.
  Text-only token IDs cannot identify image state.
- Owned numerical boundary: versioned C buffer/tensor descriptors with dtype,
  packing, shapes/strides/alignment, residency, lifetime and arithmetic identity;
  explicit workspace and fused/native-batch capability. The C model layer owns
  topology/state and invokes qualified operations. Keeping an opaque whole Gufo
  Model/Session behind an operation table is still delegation.
- Async evolution: distinct submission/completion handles and per-row outcomes,
  device completion/failure, cancellation and retained buffers. Add only when an
  actual overlap implementation needs it; `LIE_OK` remains completed today.

Each contract must have a real producer/consumer and focused lifetime/parser
sanitizer checks before integration, followed by original-weight GPU gates.
Language/build ownership and feature qualification remain separate; see the
[separation assessment](BACKEND.md#separation-assessment--2026-10-02).


## Shared confirmed-window gate

`lie/round.h` adds a model/HTTP-independent C17 helper over the existing flow.
Its creator owns numerical begin/emit/complete/accept/pump/fail/finish; output consumers use
the borrowed flow, and snapshots are mutex-protected cross-thread copies.
The fixed budget and maximum quantum1–64 bound confirmed residual output.
Another numerical window cannot begin until that residual drains. This does
not change executor ABI2/3 or make their AR providers speculative-capable.

`lie_flow_return_empty` retires a matching RUNNING reservation only after an
actual completed no-output step, refunding its credits without terminating an
ACTIVE flow. Cancelled in-flight work still retains its loan until completion.
Existing zero-output/no-stop AR decode validation is unchanged. Terminal
metadata precedes final output publication; staged final chunks delay completion.
Confirmed/published/staged counters remain distinct from proposals and delivery.
`lie_flow_hold` attaches an independent span to a matching RUNNING loan;
`lie_flow_unhold` retires the same span only after actual device completion.
Early confirmed output can be committed, consumed and released while this span
remains held. Terminal observation, idle finish and destruction still refuse
outstanding device spans. `lie_flow_state` appends `device_in_flight`; callers
must rebuild for this experimental layout. This pin creates no CUDA event.
`lie_round_emit` publishes incremental confirmed callbacks without completing
the numerical span; `lie_round_complete` retires it. `accept` combines both for
single-callback providers and preserves the prior completed-window semantics.
[Full ownership, states, metrics and qualification](ROUND.md).

## Shared core client API 1

The separate experimental complete-path boundary in `lie/tensorfold_path.h`
is now ABI2. Its appended version/source-root/vision options select the complete
v0.6.1 import; a null version selects v0.6.1 and a null source root uses the
binding root. Callers must rebuild for the new option layout. Original upstream
and Python types remain inside the adapter. It still permits one creator-thread,
process-lifetime engine, completed-trial immutable JSON loans and failure
latching. It does not implement the shared-core client API below or execution
ABI3, and it cannot be substituted for their credit/cancellation/retirement
contracts. The explicit creator-thread `lie_tensorfold_path_enable_reactive`
addition gates original numerical admission and rounds through the same shared
C17 flow/window source, with bounded confirmed-token loans. It must be enabled
before inference; its numerical provider is still Python/Torch/Triton. This
experimental completed-trial API has not become a streaming core-job or HTTP
provider. Shared-core job integration requires its own measured acceptance gate.

`lie/core.h` is an experimental C client contract, distinct from executor ABI 2.
`lie_core_request_init` sets required version/size tags, greedy generation
(`temperature=0`, `top_p=1`, `seed=-1`) and output limit 128. The caller chooses
exactly one input: normalized messages/tools, physical token IDs, or raw UTF-8
text (no implicit chat template). Initialize `*out` to NULL before submit.

`lie_core_submit` borrows input only during the call and deep-copies nested
arrays/strings into one bounded arena. Successful submission never steals caller
storage. Return codes are 0 admitted, 1 not ready/stopping, 2 admission full,
3 invalid input/allocation failure. Copy reservations plus queued/active jobs are
bounded to eight, with at most 32 MiB normalized input per admission. Vocabulary,
formatted physical context and provider checks precede sequence mutation on the
owner; asynchronous refusal is reported through the job terminal. No queue or
provider call runs on a protocol-owned JSON tree.

The core grants eight initial output credits. Clients release each output loan,
then return demand through `lie_flow_request`; without more credit a row cannot
advance. A job has one consumer reference plus the core's in-flight reference.
`lie_job_release` cancels unfinished consumption; release outstanding output loans
first. After `lie_core_stop`, wait for STOPPED, release all consumer references
and quiesce every client API call (including concurrent submit) before destroy.
STOPPED alone does not authorize racing destruction against client calls.

`lie_job_prompt_tokens` requires a prepared job. Both it and
`lie_job_output_tokens` copy a metadata-protected snapshot and return
`LIE_BUFFER_SMALL` with the required count when capacity is insufficient. No
partial copy or provider call occurs. Output IDs describe validated generation,
not delivery; cancellation may discard an undelivered generated token. Physical
prompt storage (up to context times four bytes) and output IDs (up to output limit
times four bytes) remain until the last job reference. Retired jobs held by a
client therefore retain memory; clients must release them. These witnesses are
not reusable KV checkpoints. Request-copy storage is freed at retirement.

The HTTP legacy submit shim preserves its transfer-on-success interface by
freeing the parsed request after the core accepts its independent copy. The
core and its public headers have no JSON, libuv, llhttp or socket dependency.
`lie_flow` retains Linux eventfd/pthread dependencies; this extraction does not
claim cross-platform portability. CPU acceptance is in [CORE-EXTRACTION.md](CORE-EXTRACTION.md).
## Full state/logits diagnostics

The [state/logits observers](DGX-STATE-LOGITS.md) are separately linked and
read existing owner-thread state loans only after completion or at equivalent
linear-layer input frontiers. No ABI, production lifetime, bank-publication,
reactive scheduling or metric contract changes. Diagnostic waits are excluded
from performance evidence; final original pending recurrent state is excluded.

## Independent HC prefill candidate

`lie_cuda_hc_prefill_upmix_args` ABI1 explicitly borrows original tiled U32
words `[wide/64,low/32,64,4]` and group-major BF16 scales/biases. Metadata-only
C17 layout/validation rejects invalid shapes, insufficient capacity, pointer
overflow, overlap, missing nondefault stream and overlapping immutable U32
guard before enqueue. `store_up=0` requires an empty UP span; `store_up=1`
writes every BF16 projection. Mixed BF16 and F32 group32 sums are always outputs.

Enqueue never allocates, synchronizes, resets status or dereferences device
memory on the host. Nonzero upstream guard suppresses every operand read/output
write. One current-device owner keeps borrowed buffers/stream alive until
completion or drain, including failed enqueue. Capability/shape eligibility,
once-per-device self-check and released fallback belong to the explicit prompt
model integration below. The existing HC ABI keeps its intermediate-validity
promise; reactive state publication, ownership and metrics contracts are
unchanged. [Exact qualification scope](DGX-PREFILL-UPMIX.md).

## HC prompt integration

The [writeback/normalization candidate](DGX-HC-WRITE-NORM.md) adds
`cuda_hc_write_norm.h` ABI1 and explicit prompt composition entry points.
Existing HC/writeback/layer/profile layouts remain unchanged. The new contract
accepts modes0..4, normalizing mode4 to mode3 only inside the released fallback;
the old writeback ABI still rejects mode4. Exact H/HOUT aliasing or disjoint
loans are allowed; every other consumed loan and immutable guard is disjoint.
Mode0 copies a disjoint HOUT for the immutable-input owner.

Private preparation retains one independent per-device decision. Its admitted
scratch shares the startup arena, retains no GPU/model/stream loans and caches
released fallback after a drained error or mismatch. Undrained failure is fatal
and preserves retirement ownership. A separate graph snapshot reports the
decision and two write/norm submissions per successfully submitted eligible
layer; these are enqueues, not completed device work. Existing upmix snapshot
layout and selection remain independent. Its frozen build now passes all47
original private byte fields,60 guarded cases per control and host/CUDA
sanitizers. Separate full128K model activation matches all548 fields,256 full
logits/IDs and actual6144 write/norm enqueues. Separate uninstrumented controls
and all raw collections/postflights complete, with every1802 archive member
verified locally; complete performance acceptance remains open. Two additive,
unselected readout API source changes are
excluded from that frozen source qualification.
[Exact qualification](DGX-HC-WRITE-NORM.md).

`cuda_hc_prompt.h` adds an explicit ABI1 profile without changing previous HC,
linear/attention/head argument layouts. Active eligible prompt profiles borrow
three disjoint tiled group32 UP weight planes and may omit the UP intermediate.
Existing entry points retain their full-intermediate promise. Compositions
validate those loans against their entire canonical span topology and guards
before any enqueue; inactive profiles require zero loans.

`lie_cuda_hc_upmix_prepare` is blocking preparation only and borrows admitted
scratch/nondefault stream;8478740 bytes is included in the pure graph planner's
peak. A process-lifetime per-device C17 decision caches success or released
fallback, with no retained GPU/model loans. Failed completion retains a poisoned
owner's private stream/arena/weight pin until a successful drain/retirement.
A cached undrained device failure refuses later prepares. Pending private DMA
has a process-lifetime destination distinct from the published decision.
Begin/step/enqueue add no host wait, allocation, thread or publication.

The graph owner snapshot discloses check/cache/mismatch/backend-exception and
upmix submissions; a submission is not device completion or a throughput claim.
The activated .158 build matches the frozen original self-check and all548
observed128K model fields, full256 logits and256 outputs, with6144 submissions.
Previous device receipts remain checkpoint-bound; the new complete build has
its own source, activation and uninstrumented control proofs. Remaining
execution branches and performance acceptance stay open. [Exact scope](DGX-HC-PROMPT.md).
