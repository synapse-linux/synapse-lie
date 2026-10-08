<!-- SPDX-License-Identifier: MIT -->
# Original weight ReadAhead and device preparation

This is source-only work following `9ed9faea`, `12694687`, `91b7a697`,
`acb47984` and `82badd35`. The complete native coordinator and SDK serial
client now select these operations in source. They are uncompiled and untested.
No performance or whole-engine algorithmic
acceptance is inferred. The owner explicitly requested postponing tests until
the remaining functional blocks are completed.

## Original reference and provenance

The complete frozen TensorFold path is authoritative at
17c73e189f5e6a5304cda7ea37f086f9c49b4788, with recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. References are
`src/tensorfold/cuda/direct_read.py`,
`families/qwen4_exp/cuda/reader.py`, `families/qwen4_exp/cuda/qmm.py`,
`cuda/kernels/qmm.py`, `cuda/experts.py` and `cuda/experts_pack.cu` under that
frozen path. The original distribution's Apache-2.0, retained MIT and other
notices stay in `third_party/tensorfold-v061-path/{LICENSE,NOTICE,LICENSES}`.
New ABI/admission/ownership is MIT. Derived algorithm/numerical source files
carry MIT AND Apache-2.0 and identify the exact original source pin.

## Shared ReadAhead control

`lie_weight_runs` groups immutable physical extents without reading payload.
File objects denote unique original shard paths. Files follow first occurrence;
within each file offsets sort stably. A new run starts when the next gap exceeds
1 MiB or its end exceeds 128 MiB from the run's first offset. A single oversized
tensor stays in one run. Existing queued keys are filtered first. Duplicate
keys within a new call are invalid; the real checkpoint name groups are unique.

`lie_weight_ahead` uses eight lazy independent workers and one future per run.
This is separate from `lie_io`'s serial callback worker and batch-only helpers.
Construction creates bounded metadata only and pins the shared direct Reader;
the first queue creates workers. Each worker reads the whole run with the
original pinned-host Reader, submits one GPU upload, clones its GPU tensor cuts
in stable order, records the upload event and publishes its future. Worker
completion proves only submission/record return, not GPU completion.

Named `take` removes its key, waits only that run as original Future.result,
then enqueues a compute-stream wait and returns an explicit GPU tensor loan.
`poll` exposes HOST readiness for reactive cold-load scheduling. Neither call
waits a GPU event on the host. Serving must not invoke the blocking cold take.
Drop removes the key but never cancels a started read. Dropped cuts retire on
their original side queue. Ordinary consumed-loan release requires actual
completion; ordered release instead requires all consumers submitted on the
recorded compute queue and retains GPU reads through shared allocator events.
Nonblocking collect queries actual upload retirement
before returning pinned host storage. Failed release retains concrete handles.

Close refuses consumer loans before mutation, cancels only not-started reads,
then lets started callbacks return and joins their known exited workers. It
drains actual uploads and retains failed packet/host cleanup for retry before
unpinning Reader. Blocking close belongs to original cold shutdown; nonblocking
close leaves a live owner while workers retire. Shared wake notification,
future readiness and watchdog observations never imply GPU completion.

All run host allocations, alignment allowance, packet/raw/cut allocations and
eight 512 KiB worker stacks are admitted before any newly queued payload read.
Reader's own two-slot envelope and model/index/notice/backend/SDK overhead are
separate borrowed parents. The complete admitted future envelope stays charged
until checked retirement, including partially released resources.

## Checkpoint and model queue metadata

The index retains original weight_map insertion ordinals while name-sorted
lookup/binding indices remain stable. Original ordinals map to stable numeric
tensor keys and immutable physical sources. Qwen layer metadata walks that
order, selects the exact decoder or loaded MTP prefix and excludes
`.ngram_embedding.` tensors. Current and next groups use independent queue calls;
the last decoder includes MTP only when loaded. This does not upload mapped
n-gram tables or change the whole-table startup algorithm.

## Device preparation source

`lie_cuda_weight_ahead` uses the shared memory owner's borrowed nonblocking
upload queue, or its separately named legacy private queue. Its resource
callbacks support preparatory workers and the actual side queue. GPU cut
tensors remain distinct allocations, as original clone.
No D2H copy is introduced to reuse the old CPU packing path.

The shared native cached allocator is now implemented in source. Allocation
uses stream-specific pools, 512-byte rounding, native 2 MiB/20 MiB/large-segment
sizing, best-fit selection, splitting and coalescing. Equal-size ordering uses
segment registration then address, including inherited split registration.
A pool mutex serializes metadata and explicit worker borrows admit foreign
upload callbacks; no model forward runs on those workers. record_stream frees
insert per-consumer FIFO events. Incomplete events prevent reuse; failed event
recording retains the exact loan and all partial handles. CUDA events are
reused only after completion and destroyed during checked final close.
Allocator capture/private-pool equivalence remains unqualified.

The native allocation adapter counts rounded outstanding raw/cut requests;
shared physical segment reservation is separately charged to the memory parent
once. `cuda_weight_source` implements original named get/fallback and keeps
bounded loans through GPU preparation. Typed immutable projections expose
whole tensor keys plus relative selected planes for HC/GDN/attention/MoE/PLE/
MTP. Full routed rank-3 arrays can therefore be consumed once per projection.
No GPU payload returns to HOST packing. Source and preparation owners pin
their compute/Reader parents and retain partial resources through close retry.

Typed GPU preparation now implements HC's complete projection-fetch order,
tiled down/up, cscale, then fragment down/up. Separate raw words/scales/biases
cat allocations are performed for each original stack call. GDN's input
stack precedes conv, output-triple fetch, A_log/dt_bias/norm and final output
pack. GDN creates distinct GPU q/v arange, v/k scalar sums and channel cat,
then original qkv and conv index_select even at TP1; no identity copy replaces
those operations. Raw qkv/conv loans retire after selector submission; q/v
locals and selected qkv arrays remain until component return. Both MTP
norms precede either FC read/pack. BF16-to-F32 and optional scalar add are
separate GPU stages with distinct F32 buffers and original ordered raw/
intermediate retirement. Logical transformations/order are source implementations;
Torch intermediate allocations/launch structure are not asserted identical.
Resident output arenas remain caller-owned and ordered temporary retirement
adds no per-tensor HOST fence.

`lie_cuda_weight_pack` supplies original plane cat order followed by separate
packing: words, scales, biases, each in the supplied matrix order. Fragment
packing preserves the original nibble permutation, zero padding to 128 rows,
4096-row chunks and BF16 group-major parameters. HC tiled packing pads words
to 64 rows but leaves parameters unpadded. These native device kernels express
the original bit transformations directly; Torch's intermediate tensors and
launch structure are not claimed identical before matched SDK acceptance.

Expert packing ports the complete original CUDA numerical kernel: nibble
shuffle, weight/parameter indexing, launch bounds and group32/group64 geometry.
Gate/up are packed separately, then stacked in original dimension3 order.
All preparation uses borrowed GPU spans, enqueues on the original packing
stream and requires retained sources after partial submission. No CPU model
forward/dequantization or expert requantization is added.

## Remaining typed components and draft head — source only

Attention now performs input stack, output-triple fetch, four norms and final
output pack. Its RoPE region is deliberately filled by explicit binding of
original globally prepared F32 frequencies at the outer loading point.
MoE builds router first. Shared gate has separate F32 product, bias sum and
BF16 conversion stages, without FMA. Complete routed/shared gate, up and down
tensors are fetched/concatenated in original order, followed by the original
expert kernels and dimension3 gate/up stack. Rank-3 arrays are read once per
projection. Integer broadcast intermediates of Torch dequantize and exact
allocation/launch equivalence are not yet established by SDK evidence.

PLE named GPU reads precede its three explicit GPU-to-HOST I64 copies. Only
actual retirement permits C17 constant-view checks; failure retains embedded
HOST buffers through close retry. No second constant payload read is added.
Table mapping/startup is separately controlled at that point; subsequent conv
precedes key/value and three norms. Complete decoder/MTP compositions preserve
typed order without group publication or inference synchronization.

Reduced draft preparation rereads complete lm_head sources before GPU row
selection and fragment packing. The reusable BF16/U32 selector instantiates
retained PyTorch9186a08b2c bodies: <=16/32-bit SmallIndex, otherwise gather_out
with vectorized16 eligibility or generic128x8. Actual SM/grid limits are
caller-admitted metadata; split64 byte iterators refuse. No frozen vendor or
materialized selector numerical body is changed. These instantiations remain uncompiled.

## Calibration, global RoPE and two-layer window — source only

`lie_cuda_qwen_norm_calibrate` implements original Reader.get, BF16-to-F32,
F32 MeanOps, concrete scalar HOST copy/wait per layer and the original double
fraction/median decision. No conservative CPU weight-reduction interval replaces
the original GPU means. MeanOps is retained separately beside the unchanged
complete ReduceOp, and its F32 accumulation/factor/output geometry extends the
shared reduction contract. Official ReduceMomentKernel.cu at the existing pin
is preserved in `third_party/pytorch-9186a08b2c-mean` with URL/bytes/hash/license.
The native coordinator now selects this GPU calibration before timed embedding
loading; legacy preparation keeps its earlier verifier in its separate path.

Global RoPE preparation follows CPU F64 arange/negation/division/pow, a distinct
F32 conversion and a concretely retired blocking GPU upload. Embedded HOST
source bytes survive failure; a separate scope-owned GPU loan survives each
typed component's temporary retirement, for decoder/MTP frequency binding.
The complete native coordinator invokes this after head/draft and before
MTP. The completed array now transfers into the weight store and is shared by
decoder/MTP attention, rather than copied into native parameter arenas. Raw
GDN norm and PLE conv transfer original source cuts without another D2D copy.
Scalar libm pow versus installed Torch CPU dispatch and complete allocation/
numerical behavior still require deferred acceptance.
[Persistent ownership and actual consumer bindings](CUDA-RESIDENT-ARRAYS.md).

Shared C17 `cuda_weight_window` pins the compute parent and retains two original
layer events. Before a third layer it waits/destroys only the oldest; after
complete decoder/PLE submission it creates/records a new event. Failure keeps
exact handles and the parent pin. Checked close concretely drains the borrowed
queue before destroying uncertain handles. No inference thread is introduced.
Qwen queue metadata now calls original current and next independently, preventing
cross-layer physical run grouping. The native coordinator connects these calls,
named consumers, unused-key drops, touched-shard DONTNEED release and original
every-eighth/final empty-cache points. Successful event-list destruction does
not add a full compute HOST fence; failed windows retain strict checked close.

The existing logprob arange materializer incorrectly sliced the first #else,
which belongs to AT_PER_OPERATOR_HEADERS, and therefore extracted ROCm128.
It now selects the specific USE_ROCM/NVIDIA branch, producing original CUDA64
threads and matching its existing C17 plan. Generated header/provenance are
updated; all other extracted worklets and frozen capsules remain unchanged.
Source generation is not a build, test, numerical or performance measurement.

## Remaining functional work and deferred acceptance

The complete native coordinator is now connected to SDK serial client source.
GPU calibration and every typed body are selected; original Reader, ReadAhead,
two-layer events, draft/global RoPE, shard/cache release and deferred checked PLE
mapping/startup are integrated. It retains failed internal takes before joining
workers and unpinning Reader. The shared notice survives failed loader closure.
[Full contract](CUDA-NATIVE-WEIGHT-LOADING.md).

Original separate component and whole-file table mappings and forward lock
rollback are now selected by deferred native startup, without builds/tests.
Original fixed-parameter header/geometry capacity policy is now selected by
native serial context admission and table locking. Conservative all-read-run
owner bounds remain separate diagnostics. Original automatic idle workspace is
now selected in shared source and native serial resource/prefill wiring.
Independent GPU frequency/parameter ownership is now connected in source.
Original capture/private-pool context is now wired in source. Creator retirement
resolves each allocation's recorded origin, including transferred upload cuts.
Remaining functional work is installed tokenizer/Triton LSE/XGrammar artifacts;
SDK/capture, physical table-lock and capacity acceptance
remain deferred. [Current original estimate scope](CUDA-CAPACITY.md).

Then one grouped focused lifetime/parser/sanitizer and installed SDK campaign
must cover source grouping boundaries/stability, eight independent pending
reads, named future readiness/drop, started-read survival, checked cleanup and
pressure/fault cases; compare GPU prepared bytes against original kernels.
Full original-model State/logit/token/sampling/grammar acceptance and repeated
matched cold/warm long-context PP/TG remain required. No current build, test or
remote/GPU run has been started for this source block.
