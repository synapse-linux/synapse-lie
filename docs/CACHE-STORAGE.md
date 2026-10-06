<!-- SPDX-License-Identifier: MIT -->
# Reactive cache byte-storage ownership

## Partitioned initialization and independent accepted frontiers

Additive `lie_cache_storage_create_ordered_partitioned` validates/copies
nonzero partition sizes covering every layer. Initialization visits all
layers group by group inside each partition, then proceeds to the next;
resize remains complete-layer order. Old constructors use one partition.
`resize_layers`/`ensure_layers` validate/copy one frontier per layer before
accepting work. `status.keep` is their maximum; all frontiers must fit current
and target extents. Invalid inputs/budget refusal preserve status and invoke
no backend callback. Input loans end at return, so caller mutation cannot
change pending copies. No-op ensure changes neither version nor frontiers.
Metadata plans include two U32 arrays per layer; old public ABI1 layouts stay
unchanged. No queue/wait/poll/fence/worker is added.

Dynamic original-profile Qwen state selects an auxiliary head group whenever
model configuration has MTP layers, even with AR drafting disabled. Initialization
partitions main attention caches before the head. Main frontiers preserve
accepted text; the owned head's frontier remains zero and submits no copy.
Its allocations contribute to actual payload/pool/accounting, including BF16
dummy scales in payload only. `lie_cuda_qwen_state_auxiliary_cache_borrow`
exposes index0 under existing creator/queue/hold/growth loan rules; this is
storage ownership, not an MTP forward or prefix-accept capability.

Session first decode skips the room check already represented by whole-prompt
admission, as original round/_fill join does. Later decode checks remain.
45 focused HOST CTests,72 unchanged-original State/KV byte/operation comparisons
and three unchanged original round/_fill controls pass with ASan/UBSan/LSan.
Auxiliary creation/copy39 and cycle creation47 fault boundaries per mode are
retired without leaks; input mutation, distinct prefix bytes, zero-head copies
and auxiliary-partition failures are covered. Original3.14 HOST retirement
policy remains explicit and separate from actual Python3.12 CUDA policy.
[HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).

Fresh ARM64/SM121 SDK and actual unchanged-original/native model comparison of
this correction remain required. The following GPU evidence retains its
earlier65996ae7 source; global memory policy/shared buffers/banks/transfers/
converged batching and matched timing remain open.

## Selected dynamic SDK and fresh GPU witness

The dynamic original-profile cycle/session/execution/bench now has an actual
source-bound ARM64/SM121 SDK at production checkpoint65996ae7. The584-file
manifest isb1c75e441dc9cdafaf9d8f1f80c37acdb20825ef42e752867e053906b15a554f.
Twenty-nine Release and29 ASan/UBSan/LSan controls pass;13 C17 units compile
and the bench links. All numerical CUDA members are retained, with79 identical
archives, nine changed C17 archives, one new cache pool and90 bound artifacts.
SDK arms expose no GPU and run no model. Supervisor/container retirement,
source/artifact/reference STOP/configuration/free-GPU postflight and lease
closure pass. [SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json)
190cdf02fb3a368d1ada2b4f5345fc264ce448f6aa2109a60ca7605792ef55b3.

A distinct fresh GPU comparison at prompt131072/output256 completes in
native-qwen-dynamic-model-r2. Original R1 observer compilation1/controller125
is preserved; its diagnostic header dependency is corrected without changing
the engine. All five R2 arms pass0, but its cache-accounting gate retains125.
All2090 numerical fields/256 logits/samples/outputs and final pending state
match; independent read-only verification rehashes4436 actual binary files,
source/artifact bytes and all process/container retirement. The24 sampled
numerical launch traces and19200 prompt dispatch records agree.

Both caches grow once from256 to139264 rows. Native accounting is2353004544
bytes for12 groups; original is2549088256 for13, including the dormant MTP
head even with drafting off. The187MiB extra original group is physically
owned; changing a reported number cannot close this difference. Native makes
256 room checks; original255, because the source joins completed prefill and
first decode in one round after its earlier room check. The HOST oracle never
executed this round/_fill placement. Installed original Torch allocator
settings now confirm the observed default native profile. Whole global
allocator/MemoryGate equivalence remains open.

The [diagnostic receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json)
preserves controller125 and the complete selected numerical match separately.
Both supervisors are absent, owned containers removed, launchers reaped and
leases closed. No full model/algorithm/performance acceptance follows.
Next: correct head-cache ownership and first-decode check placement; shared
buffers/physical banks/transfers/global memory policy/converged batching and
uninstrumented timing remain open.

## Dynamic session and whole-request admission

The original-profile bench now selects additive dynamic pending-cycle,
read-ahead session and execution constructors. They share the existing
pipeline, completion/wake path and sampling lifecycle with the reactive C17
generator. Fixed legacy constructors remain available. The model-independent
`lie_execution_admission` ABI1 capability is separate from unchanged execution
ABI3 and optional prompt-window capability; provider contexts must match the
exact executor. `lie_generator_create_admitted` validates/copies capabilities
but performs no resource preparation at creation.

On the first credited dispatch, before prompt-window submission, the generator
calls prepare once with the complete physical prompt length and requested
output count. No credit or cancellation before dispatch means no preparation.
This keeps cache growth inside generation/prefill timing. The selected frozen
depth6 C1 AR session prepares min(physical limit,prompt+8); each subsequent
one-row decode checks min(physical limit,position+8). Prompt pieces must stay
within the admitted whole prompt and never cause separate growth. Zero prompt,
oversized output budget and pre-admission windows are refused without frontier,
history or I/O mutation. This profile rejects oversized output requests rather
than porting original Core output-count clipping; full Core admission is open.

Growth is IDLE/no holds and preserves accepted state. Failure latches the
session and retains partial resources for existing checked retirement/close;
the generator publishes no token/frontier on admission failure. Native
allocation/free may synchronize internally. No new inference worker or stream
is introduced. Pending/GDN scratch still follows max_rows rather than original
35/7/2083-row shared geometry; recurrent/convolution/PLE physical banks and
global MemoryGate/retained-prefix eviction are not ported by this increment.

Fifteen CTests in gcc Debug, clang Release and gcc ASan/UBSan/LSan pass45
executions. All41 new dynamic-cycle creation faults pass per configuration.
Whole-prompt8184/outputs3/chunk33/logical8192/physical8199 checks exactly
needed8192/8192/8193 and two growths8192/8199. Three comparisons execute the
unchanged frozen recipe-patched Python admit/_slot_for/_grow/_make_room method
bodies with metadata-only slots/state and an always-fitting memory gate.
They confirm this control sequence, not global allocator/eviction equivalence
or inference. Final raw records: `evidence/dynamic-session-host-r4` and
`evidence/dynamic-session-san-r2`; initial compiler2 is retained separately.

The [receipt](benchmarks/2026-10-06/read-ahead/dynamic-session-admission-host-qualified.json)
binds135 source/reference files,219 artifacts,23 final records and33 preparation
files. It qualifies actual bench source selection and HOST ownership only.
The later source-bound SDK above passes; its new GPU diagnostic preserves
the cache-accounting/control failure described above. The preceding
128K model executable remains fixed-cache and cannot qualify these new sources.
Physical buffers/banks/transfers/global memory policy/converged batching and
matched PP/TG remain before full algorithm/performance parity.

## Dynamic CUDA state and graph HOST checkpoint

`lie_cache_pool` is shared C17 policy, independent of HTTP and numerical
backend types. Its default single-queue native profile rounds requests to512
bytes, uses separate <=1MiB and large pools, requests2MiB small segments,
20MiB segments below10MiB, otherwise2MiB-rounded segments, chooses best fit,
splits prefixes and merges idle neighbors. Retirement allows subsequent
same-queue reuse without claiming GPU completion. Empty releases whole idle
large segments before small; backend native free supplies safe deallocation
and may implicitly synchronize. Null-output resource OOM empties/retries once
and remains recoverable at pool level; failed model relocation still poisons
the byte/state owner. Raw outputs on failure remain owned for checked close.
Metadata, partial-segment ownership and drain/release failures are tested.
Nondefault configurations, capture, cross-stream event recording and full
Torch global allocator equivalence are outside this profile's qualification.

`lie_cuda_qwen_state_*_dynamic_reserved` owns this pool and the ordered byte
owner. Actual capacity starts at min(256,physical limit), increases by8192
and clips at the physical limit. IDLE/no holds is required for explicit ensure;
begin refuses an unallocated window before copying IDs/publishing a ticket.
Accepted prefix, position/history and recurrent/convolution/PLE banks survive
growth. The caller must admit the entire prompt once, then check each decode
round as upstream Core does; growth at each prompt piece is not equivalent.
After actual growth, idle cached segments are emptied. No explicit per-group
event/wait or inference thread is introduced. BF16 dummy physical scales are
initialized/retired but stay absent from unused numerical descriptors.

`lie_cuda_qwen_graph_multi_storage_*_reserved` keeps fixed workspace capacity
separate from the published actual cache extent. The state limit must still
match the graph; exact actual plane lengths are checked before holds. Prefill
receives actual capacity directly. Decode keeps immutable HOST/DEVICE capacity
loans and uses the storage multi layer. The used integer table prefix carries
one additional U32 capacity, then the original pointer prefix follows as the
second upload. This is explicit LIE metadata work, not a byte-identical claim
for original transfers. No third upload, per-step allocation/wait/worker is
added. Growth/moved cache pointers repack between completed windows on the
same graph. Legacy fixed APIs/options/layouts remain unchanged.

Twelve focused CTests in Debug/Release/ASan/UBSan/LSan pass36 executions. Per
configuration:36 BF16/KV8 prefill/decode graph extents and58 injection points,
33 state creation/copy/OOM cases, plus pool policy and retained-error controls.
Synthetic graph limits through1M+7 are not actual1M context/memory-fit evidence.
Raw records: `evidence/dynamic-cache-host-r3`, `dynamic-cache-san-r1`.
The [receipt](benchmarks/2026-10-06/read-ahead/dynamic-cache-state-graph-host-qualified.json)
binds124 source/reference files,207 artifacts,11 final records and20 preserved
preparation files, including compiler2 and test8 followed by corrected0.
The source bodies checked by the retained legacy audit remain unchanged.

At this preceding checkpoint, the original pending cycle/session/execution and
bench still selected fixed-cache constructors. The subsequent HOST integration
above now selects dynamic state/graph and whole-prompt/decode admission;
fresh source-bound SDK/operator/model tests remain required. The preceding
128K numerical receipt cannot qualify these changed sources. Global memory
gate/eviction, shared buffers/banks/transfers/batching and timing remain open.

## Same-queue retirement and original CUDA storage

The additive `lie_cache_storage_create_ordered` constructor accepts backend
allocate/zero/copy/drain/retire callbacks on one queue. One step submits one
group and retires its old planes without fence/poll/device wait. The backend
must keep old storage valid for all preceding readers and may reuse it only
in that queue's ordered future. READY/borrow means fully submitted and permits
subsequent same-queue work. The existing completion-fenced ABI1 create/ops and
public layouts remain unchanged. Holds prevent resize; partial failures retain
owned buffers. Close drains before freeing and after queued retirement; either
drain failure preserves the checked handle. Payload live/peak counts exclude
backend pool and pending physical reclamation.

Six focused Debug/Release/ASan/UBSan/LSan CTests pass with leak detection enabled.
The retained completion-fenced controls match108 unchanged-original HOST byte/
order cases. New ordered controls inject72 allocation/zero/copy/retire failures
per configuration, submit consecutive resizes before completion and exercise
cancel/holds/rejected callbacks/retryable final-drain failure. These are byte
lifetime fixtures, not GPU or model execution. Raw records:
`evidence/cache-storage-ordered-host-r2` and `cache-storage-ordered-san-r2`.

`original-cache-cuda-r1` on dedicated `.158` completes0 under a fresh original
device66306/inode35395086 EX|NB lease. The diagnostic imports unchanged upstream
State/KVCache/MultiDecoder modules, uses real Torch CUDA tensors and original
attention geometry12 layers/HK2/D256/index128/ratio4, with synthetic byte
prefixes and no linear/PLE/MTP/model forward. Both KV8/BF16 pass all seven phases:
ensure257→8192, grow8193→16384, grow131079→139264, grow262151→262151,
shrink8192, same-size resize8192 and ensure8192 no-op. Complete72-plane prefix
and zero-slack checks pass each phase and at initialization.

Fresh Python3.12 weakref callbacks retain only integer metadata. Observed old
planes retire K,V,KS,VS,index,pool within each layer, while earlier Python3.14
HOST evidence has its own K,KS,V,VS policy. Actual Torch native allocator traces
record72 alloc/free-requested/free-completed events for each relocation and
none for no-op. `_grow` calls `empty_cache` after each actual grow. BF16 physical
payload includes48 bytes of fixed dummy scales omitted by original row-byte
accounting. Trace free-completed is allocator reuse readiness, not proof that
preceding GPU copy kernels have finished. Diagnostic waits occur at input/
readback boundaries, outside original resize/grow, and exclude timing claims.

Supervisor875308/start95294560 is absent, its owned container removed and actual
local launcher finishes0. Source manifests2/849/581 are rechecked; reference
STOP/configuration/free-GPU postflight passes and the lease closes. Nine raw
files are SHA-bound under `evidence/original-cache-cuda-read-r1`.
[Combined, explicitly separated receipt](benchmarks/2026-10-06/read-ahead/cache-storage-ordered-qualified.json)
b3a6b2d070168bb1d8001713a73538c35a14d7c658828ec9cbafdea07048a5c0.
Assembly: `evidence/cache-storage-ordered-receipt-r2/assemble.py`.

The new native ordered mode has no selected CUDA allocator/state/graph/session
binding yet. Next selection must start at256, grow8192, use the actual Python3.12
retirement policy, refresh cache loans/version and publish actual per-stream
DEVICE capacities separately from fixed score stride, without extra hot-path
uploads/waits/workers. Torch native pool reuse/memory gate/eviction, original
shared35/7/2083-row buffers/physical banks/transfers/converged batching and a
fresh source-bound whole-model/matched timing campaign remain. Current actual
model state still allocates final capacity. The original-only CUDA witness
does not qualify native GPU storage or whole algorithm/performance parity.

The selected prefill SDK now compiles on dedicated `.158`:16 C17 units,
four CUDA units, actual bench linking and89 bound artifacts. Twenty-eight
Release plus28 ASan/UBSan/LSan ARM64 controls pass on identical source bytes.
The failed R1 builder guard and successful source-identical R2 are retained.
This proves compilation. A separate fresh C1/128K/KV8 GPU model comparison
now passes all2090 fields/2.83GB and256 outputs;4436 actual binary files and
all process retirement are independently verified. Broader GPU faults/shapes,
dynamic model memory and whole performance remain separate. Actual model
state still allocates final capacity.
[SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-prefill-sdk-qualified.json),
[fresh model campaign status](CUDA-QWEN-PATH.md).

## Original-profile model graph selection

The real C17 model graph now selects
`lie_cuda_attn_layer_deferred_prefill_storage_enqueue` in original prompt mode.
Its builder binds tile control for short prompts too, allocates compact partial
prefixes and leaves scores empty when fixed capacity is at most2048. Decode
retains the existing multi entry; legacy execution retains its existing entry.
No prefill table upload, wait or worker is added. The graph/state physical
capacity agreement is still fixed: current state allocates its final admitted
extent. Dynamic allocation/growth is not selected by this change.

Arena planning takes the maximum across original and legacy layouts. Reserved
slack is not shared-buffer/allocation parity or a measured memory saving.
Incoming pending branches remain immutable and the graph supplies a distinct
local pending HOST output. Publication follows successful layer submission;
all resident loans remain held through completion or checked failed draining.

Nine focused suites pass in Debug GCC, Release Clang and ASan/UBSan/LSan,
27 executions. Per configuration,78 selected prefill graph cases cover BF16/
KV8, short logical128/reserve7 and logical8192/262144/1048576 with reserve0/7/16,
rows1/17/33/257/513 and end-of-capacity positions.28 acquisition/consumer/seal
failures retain owned resources until checked retirement.144 retained multi
graph cases and existing projection/layer/session/row-table/block-lifetime
controls pass. Resident weights/cache/runtime are synthetic; no numerical
CPU/GPU model forward or actual1M context/fit qualification occurs.

Final records are `evidence/qwen-prefill-graph-host-r2` and
`evidence/qwen-prefill-graph-san-r2`; offline assembly is
`evidence/qwen-prefill-graph-receipt-r1/assemble.py`. The
[source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/qwen-prefill-graph-host-qualified.json)
has SHA256 `8f476e3e6201defdc430f5d5178f5311b4f32417e02bdb3ea3a252a664b62986`.
It binds97 direct pre/post-hashed files,48 artifacts/build records,11 final raw
records and18 preparations. R1 passed but printed an incorrect hard-coded114
count; R2 counts the actual78 cases. All prior records remain immutable.
The predecessor prefill receipt below remains bound to its own checkpoint.
CUDA SDK compilation is now qualified separately above. Broader operator
faults/shapes need their own fresh leased `.158` execution; the selected
C1/128K/KV8 model case passes separately above.
Whole algorithm and matched timing remain open.

## Text prefill with actual cache extents

Additive C17 text prefill block/deferred-layer entries take actual cache
capacity separately from existing fixed `args.capacity`. Exact six cache-plane
loans use actual positions; scores keep `ceil(fixed/4)` columns and partials use
`NCH=ceil(min(fixed,2051)/512)`. Input mode 1, BF16 output projection, text rotary
mode and `tile_rows=min(rows,256)` are required. Existing public layouts and
legacy entry behavior stay unchanged.

The path preserves original input projection/preparation, one pooling launch
for the entire piece, per-256-row scoring/selection/attention windows, gate and
BF16 output projection. Fixed extents at most 2048 skip numerical pool/score/
selection, as in the original. Explicit LIE status reset/control remains.
Each window keeps its own context end and slices Q/IQ/output at the original
row offsets. A submission error stops immediately. No allocation, upload,
worker, wait or accepted frontier is introduced by this composition.

The deferred layer preserves first HC, attention, second HC, MoE and check
order. Previous branches may reuse released numerical scratch but cannot alias
retained position/cache loans or immutable HOST metadata. Pending output is
aligned/disjoint from HOST owners, guards and used DEVICE spans; it remains
unchanged on every refusal or callback failure. Prefill QMM intentionally
ignores sums while retaining its HC connection, validated by the HC owner.
Cache candidates remain borrowed until completion or checked failed draining.

New scalar CUDA source uses compact NCH and original grouped HK merge geometry
`(rows,2)` with 128 threads, derived from the existing attributed multi merge.
It calls the retained chunk body. No compilation, numerical-equivalence or
actual-model claim follows from this source preparation. Seventeen legacy
CUDA bodies and five legacy C17 runtime files remain SHA-identical to their
recorded checkpoints. The new merge is explicitly a new unqualified entry;
the source audit does not imply that the entire numerical source is unchanged.

Eleven focused HOST suites pass in GCC Debug, Clang Release and ASan/UBSan/
LeakSanitizer: 33 executions. Each configuration covers 244 block and 244 layer
geometries, KV8/BF16, fixed extents 128 through 1048583, actual extents 17 through
1048583, rows 1/33/257/513/2048/2083 and first/end-of-capacity windows. Each
configuration injects 9,912 block and 22,576 layer submission errors; all layer
contracts pass 840 initial/prior-branch and fused/unfused scenarios. Metadata,
cache/guard/operand overlap and pending-output refusal controls pass.

The HOST oracle executes unchanged frozen `KVCache`, `State.__init__`,
`AttnScratch.__init__`, `qsa_pool`, `qsa_rows`, `attention`, `_caches` and
`attn_block` bodies with shape-only tensors and recorded numerical calls. The
original scratch owns 256 rows even for a short piece; only the native used
prefixes are compared. Each configuration passes 488 original prefill cases
plus retained multi-composition30/multi30/QSA144 cases: 2,076 structural
comparisons total. There is no CPU numerical forward, real 1M model context,
GPU memory-fit, model throughput or reactive-gain evidence.

Final records are `evidence/prefill-storage-host-r3` and
`evidence/prefill-storage-san-r3`; offline assembly is
`evidence/prefill-storage-receipt-r1/assemble.py`. The
[source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/prefill-storage-host-qualified.json)
has SHA256 `4eacd07c690e30584a0d7c6f78664e74d8225d595511124f2731233a5a4be585`.
It binds 76 direct pre/post-hashed files, 57 artifacts/build records, 71 final
raw files and 27 separate preparation records. Preparation build/fixture/
inventory failures and the UBSan descriptor-array bounds failure retain actual
exits. The extra HOST owner now has its own array slot. Leak detection remains
enabled. No remote/GPU action or reservation occurs.

Next are original-profile model selection, dynamic state/graph/session and
sealed DEVICE capacities, original stream-ordered allocator/memory gate,
shared buffers/transfers/converged batching and fresh ARM64/SM121/operator/
full-model/fault/matched uninstrumented performance qualification.

## Shared byte owner qualification

The shared C17 `lie_cache_storage` owner implements initial allocation and
per-layer relocation of byte planes. Six focused Debug GCC, Release Clang and
ASan/UBSan/LeakSanitizer CTest executions pass. Thirty-six unchanged-original
HOST cases per configuration match complete cache bytes, operation order,
published capacity/version and the live-buffer peak:108 comparisons and
1,052,040,504 compared bytes. This owner is not yet selected by the CUDA model
state, graph or session. Current model inference still allocates its admitted
final cache extent. This checkpoint establishes neither GPU memory fit nor
model context quality or performance.

## Shared contract

`include/lie/cache_storage.h` exposes an opaque creator-thread owner, plain
byte spans, plane geometry, plans and callbacks. It has no HTTP, Qwen, CUDA,
Torch or C++ type. The shared `lie_core` links the independently reusable static
library. No worker or completion thread is created.

Variable planes allocate `ceil(positions/block_rows)*element_bytes`; a
zero `block_rows` denotes a fixed zeroed element never copied during relocation.
Contiguous plane groups allocate and zero their planes before copying retained
prefixes. Initialization visits all layers of each group before the next group;
relocation visits all groups of each layer before the next layer. This preserves
the cache-plane order in the original `State.__init__` and `State.resize`.
`retire_rank` supplies a checked permutation for retiring completed old planes
within a group; allocation, zero and copy remain in plane order.

Creation allocates metadata only and checks the byte budget before backend
callbacks. Initial positions are `min(initial,limit)`. Growth is
`min(limit,ceil(needed/step)*step)` when needed exceeds current capacity;
an ensure no-op retains capacity/version. Explicit resize, including same-size
resize or shrink, preserves `keep` rows and increments version exactly once
after every layer completes. A target below `keep` refuses before callbacks.
The frozen profile's initial256/step8192 are caller policy, not model-specific
constants embedded in the generic owner.

Checked layout planning reports current/target totals, a new layer and metadata
bytes. Conservative relocation admission is
`max(current_total,target_total)+new_layer`; creation needs only its target
total. Actual live/peak counters count owned payload allocation sizes. Fixed
BF16 dummy scales are included in these actual bytes; original
`State.layer_bytes` omits their constant four bytes per layer. This does not
qualify the complete original memory gate, kept-prefix eviction or GPU allocator
overhead.

## Reactive lifetime

One step submits one group to backend callbacks; a fence covers submitted
zero/copy work and later nonblocking polls determine completion. Old source
allocations remain owned until completion. The owner creates no inference
thread and performs no numerical forward. GPU event/allocator integration and
the cost of these completion boundaries remain unmeasured. HOST byte-order
equality does not establish equivalent CUDA scheduling or a reactive speedup.

No cache view is borrowed while initialization, resize or partial failure is
pending. A caller retains a hold while submitted inference uses READY views;
live holds prohibit resize and close. Relocation never publishes accepted
tokens, history, recurrent parity or model position. Capacity/version publish
only at whole-owner completion.

Backend failure poisons the owner and retains current/new storage, including
an allocation returned alongside an error. Cancellation poisons pending work;
it does not undo completed byte operations or publish partial capacity/version.
Checked close drains all submitted work before releasing any retained storage.
Drain/free failure leaves the handle owned for another close. Foreign-thread
operations refuse before backend callbacks. Context/stream/event resources are
borrowed until checked retirement.

## Original HOST witness and retained failures

`tools/check-cache-storage-original.py` executes the unchanged frozen
`KVCache`, `_rows`, and selected `State` bodies from
TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788 and
recipe4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. Only Torch storage is replaced
with explicitly synthetic NumPy byte arrays; no quantization arithmetic,
CPU/GPU model forward or actual CUDA allocation is performed. The three
consulted original files are checked against the immutable import manifest.

Fixtures use one KV head/head dimension32, index dimension4/ratio4 and1/2/12
attention layers. Both KV8 and BF16 cover growth/no-op, limit clipping, partial
pool blocks, shrink, same-size/empty resize, zero initial capacity and exact
non-step targets. The largest synthetic physical extent is1048583. Entire
newly zeroed slack and retained prefixes are compared, including fixed scales.
The source `cache_bytes` delta also agrees with allocated-cache byte changes.

CPython3.14.7 HOST destruction retires KV planes K,KS,V,VS; the test supplies
that explicit permutation. This is an observed interpreter policy, not a
qualification of the dedicated machine's Python3.12/Torch/CUDA allocator order.
Logging retains integer identities only, avoiding artificial tensor loans.

Each CTest configuration exercises96 injected initialization/resize errors,
plus cancellation, failed drain/free retirement, live holds, foreign-thread
refusal, overflow and admission-before-allocation. Sanitizers retain leak
detection outside the already diagnosed unsupported ptrace sandbox. All
artifacts are persistent in the worktree.

Preparation build2, oracle1 for tuple constants, oracle1 for retirement order/
an unintended last-pool fixture reference, and another diagnostic build2 remain
under separate `evidence/cache-storage-*` directories. Final controls are
`evidence/cache-storage-host-r5` and `evidence/cache-storage-san-r2`; offline
assembly is `evidence/cache-storage-receipt-r1/assemble.py`.
The [source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/cache-storage-host-qualified.json)
binds the ten directly pre/post-hashed component/test/tool files, twelve
artifacts, build flags and raw witnesses. It does not imply complete dependency
tree, ARM64, GPU or model qualification.

## QSA primitive storage and fixed workspace separation

Additive `*_storage` QSA layout/validate/enqueue entries now take actual
`cache_capacity` separately from existing `args.capacity`, which remains the
fixed score-column/workspace extent. Existing public layouts and legacy entry
behavior remain intact. Keys, pooled rows and optional rotary axes use actual
storage; scores retain `ceil(args.capacity/4)` columns. Require
`rows<=context<=cache_capacity<=args.capacity`. DEVICE position faults still
check the context bound before operand access. Pool-only and score-only stages
retain their original separate lifetime and status contracts.

For a fixed admitted extent262151, the primitive describes:

| Actual cache rows | Pooled storage blocks | Fixed score columns |
| ---: | ---: | ---: |
| 256 | 64 | 65538 |
| 8192 | 2048 | 65538 |
| 139264 | 34816 | 65538 |

Four focused HOST tests pass in GCC Debug, Clang Release and ASan/UBSan/LSan:
12 executions.144 native shapes per configuration cover17 through1048583
actual cache rows, fixed extents8199 through1048583,1/33/257/513 rows and all
three existing rotary-span modes. Short spans and overlapping guards refuse;
fixed-stride capacity over insufficient actual cache loans refuses under the
legacy API and succeeds only with the explicit storage API. Invalid storage
geometry leaves layout output unchanged. Pool-only unused spans remain empty.

432 comparisons execute unchanged original `State.__init__`, `KVCache`,
`AttnScratch.__init__` and `qsa_rows` bodies. Shape-only tensors replace
allocation and score/selection launches are explicitly recorded. Actual
index/pool bytes, fixed score bytes/stride and context-derived launch bounds
agree. Native rotary-span cases do not establish vision qualification.
The numerical kernel source body remains SHA-identical to checkpointa8fbe3d;
only HOST validation and additive enqueue wrappers change. These CUDA wrappers
are not compiled or model-selected by the HOST campaign. No new GPU, actual
context quality, memory-fit or performance claim follows.

Raw controls are persistent under `evidence/qsa-storage-host-r1` and
`evidence/qsa-storage-san-r1`. The
[source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/qsa-storage-host-qualified.json)
binds14 directly pre/post-hashed files,24 artifacts/build records and23 raw
files. It is distinct from the byte-owner and actual-model receipts.

## Per-stream multi storage composition

The additive `lie_cuda_attn_multi_storage` ABI1 borrows a base multi descriptor,
an exact HOST U32 capacity vector and its exact sealed DEVICE copy. The base
capacity/context retain the fixed workspace extent. Each stream's six cache
loans in every layer have its actual extent: K/V positions, optional KV8 scales,
indexer rows and ceil(actual/4) pooled blocks. First-stream bindings and duplicate
primitive spans must agree with those exact loans. Bounds, HOST/DEVICE metadata,
positions, guards and all used operand prefixes are validated before dispatch.
The caller supplies sealed DEVICE copies; metadata validation cannot prove
DEVICE contents. Keep the binding and all loans immutable through completion
or checked failed draining. There is no ownership transfer or state commit.

C17 composition retains preparation, pooling, per-sparse-stream score/select
and chunks/merge order. Prep/attention views use actual cache capacity while
QSA/selection retain the fixed score stride. Partial scratch uses original
NCH=ceil(min(fixed,2051)/512). At fixed extents at most2048, score spans are empty
as in original AttnScratch and no score/select dispatch occurs. Explicit LIE
status arrays remain. A submission failure stops immediately; in-place cache
candidates are dirty and retain all loans until draining. No allocation, upload,
worker, wait or accepted frontier is introduced by this composition.

New integer CUDA guards check per-stream DEVICE capacity before prep cache
access, pooling or attention planning. They call the existing numerical bodies;
eleven retained DEVICE function bodies are SHA-identical to6d9544b. These new
guards and enqueue wrappers are source-only in this qualification: no CUDA
compilation, DEVICE fault control or actual model selection is established.

Five focused suites pass in GCC Debug, Clang Release and ASan/UBSan/LSan,
15 executions. Thirty mixed-capacity shapes per configuration cover BF16/KV8,
fixed extents128/1024/8199/262151/1048583, actual256/8192/fixed rotations,
dense/sparse streams and exact compact partial allocations. Unchanged original
Step constructor/layer, State, KVCache, AttnScratch and qsa_rows AST bodies
produce matching HOST table prefixes and views. Shape-only tensors bind fixture
addresses and record DEVICE copies/kernel calls; unused BF16 scale handles
are normalized to zero. This is no numerical CPU/GPU forward or actual1M
context/fit evidence. Retained QSA144-case matrices pass too:90 multi plus432
QSA original comparisons,522 total. Native refusal, alias, unchanged metadata
and every submission-failure boundary controls also pass.

Final raw records are `evidence/multi-storage-host-r2` and
`evidence/multi-storage-san-r2`. The
[source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/multi-storage-host-qualified.json)
binds25 direct pre/post-hashed files,27 artifacts/build records and35 final raw
files. Preparation and provisional r1 records remain separately hashed39 files.
No GPU or remote action occurs; preceding GPU evidence remains bound to its
own sources. This closes the HOST multi contract, not the whole model gate.

## Storage-bound projection and deferred layers

Additive `lie_cuda_attn_multi_storage_binding` ABI1 borrows the existing base
binding plus exact HOST/DEVICE capacities. The block derives its numerical
multi descriptors on the stack; no duplicate descriptor source is accepted.
Input projection, multi prep/pool/sparse scoring/selection/attention, gate and
summed or FP32 partial output projection retain original submission order.
Deferred layers retain initial HC, attention block, second HC, MoE and final
status order. No allocation/upload/worker/wait or accepted frontier is added.

Outer contracts now validate actual cache extents while keeping original fixed
workspace strides. All enclosing QMM/gate/HC/MoE/status loans, HOST owners and
capacity/table/cache/position roles stay disjoint. The previous branch may
reuse released numerical scratch after consumption; retained metadata/cache/
capacity loans cannot alias it. Pending output is an aligned disjoint HOST
descriptor, checked before DEVICE reset/submission and unchanged on every
refusal/failure. Successful submission publishes only that temporary branch
descriptor, not an accepted token/cache frontier. The current graph already
uses separate incoming and local pending descriptors, compatible with this
contract, but has not selected the new storage entry.

Eight focused suites pass in GCC Debug, Clang Release and ASan/UBSan/LSan:
24 executions. Each configuration tests240 composed geometries: BF16/KV8,
1/3 streams, five fixed extents128..1048583, three actual-capacity rotations,
summed/FP32 partial projections and both MoE modes.8347 injected submission
failures per configuration preserve descriptors and stop at the first failed
stage. Every used outer operand is tested against cache/position/capacity and
pending aliases; preceding-branch aliases to retained caches/capacities/tables
and HOST owners refuse before its first HC consumer.

Thirty enclosing-builder cases per configuration compare original Step/layer/
State/AttnScratch HOST tables and views. The separate preceding multi30 and
QSA144 matrices pass too:90+90+432=612 unchanged-original comparisons. These
are shape-only tensors and recorded DEVICE copies/kernel calls, not numerical
forward, actual1M context/fit or throughput. Eleven retained CUDA bodies stay
SHA-identical to6d9544b; the three legacy multi/block/layer C17 runtime sources
remain byte-identical to c0dd5eb. New CUDA guards remain uncompiled and
model-unselected in this HOST campaign.

Raw records are persistent under `evidence/multi-storage-composition-host-r1`
and `evidence/multi-storage-composition-san-r1`. The
[source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/multi-storage-composition-host-qualified.json)
binds47 direct pre/post-hashed files,36 artifacts/build records and47 final raw
files. Seven preparation records retain the fixture pointer-type compiler
failure2 and corrected build/controls0. Preceding component/GPU receipts keep
their original source identities and do not qualify this new composition.

## Integration gates

The primitive/multi/block/deferred-layer splits are HOST-qualified above.
The additive CUDA state/graph now implement the dynamic path above; the
qualified model session/execution/bench still select fixed final allocations.
Whole-prompt/decode-round admission must bind the new path. New per-stream DEVICE
guards still need compilation and actual fault qualification. An undersized
allocation must never be represented as an oversized span.

Real CUDA allocation/zero/copy/ordered retirement and current-version graph
tables are implemented but HOST-qualified only. Subsequent work binds the
original pending-cycle session and actual model; restores original memory
gate/kept-prefix eviction, shared35/7/2083-row buffers, physical banks, transfer
placement and converged batching; then obtains fresh source-bound ARM64/SM121
whole-model and fault evidence. Matched uninstrumented PP/TG and reactive
comparisons follow complete algorithm alignment. The preceding qualified
C1/128K GPU witness is preserved separately and is not reused as qualification
of this new owner. HOST byte/order agreement does not establish equivalence to
the original CUDA stream-ordered allocator/deferred tensor retirement. That
policy must be qualified before introducing completion barriers or freeing
old cache loans in actual inference.
