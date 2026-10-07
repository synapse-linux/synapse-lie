<!-- SPDX-License-Identifier: MIT -->
# Original weight ReadAhead and device preparation

This is source-only work following `9ed9faea`. It is uncompiled, untested and
not selected by the resident loader. No performance or whole-engine algorithmic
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
their original side queue; consumed loans may release only after actual
consumer completion. Nonblocking collect queries actual upload retirement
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
`.ngram_embedding.` tensors. Current and next groups are queued together;
the last decoder includes MTP only when loaded. This does not upload mapped
n-gram tables or change the whole-table startup algorithm.

## Device preparation source

`lie_cuda_weight_ahead` has one lazy nonblocking side stream on the creator's
device. Its resource callbacks must support preparatory workers and the actual
side queue. GPU cut tensors remain distinct allocations, as original clone.
No D2H copy is introduced to reuse the old CPU packing path.

The backend deliberately requires a shared native cached allocator. It does
not silently substitute uncached cudaMalloc/free or call the creator-only
inference allocator from I/O workers. Complete allocator plan, cross-queue
record/retirement and concrete pool integration remain functional work.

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
forward, dequantization or requantization is added.

## Remaining functional work and deferred acceptance

The resident weight loader still selects the previously qualified embedding
Reader and bounded CPU preparation for other weights. Required next changes:

- Shared native cached allocation on the side stream and consumer stream, with
  original cross-stream lifetime/capture behavior and original empty-cache points.
- Actual current/next queue and named tensor consumers throughout cold loading;
  raw device views must directly feed GPU stacking, packing and normalization.
- Original two-layer compute event ring and exact component/calibration order,
  draft-head reread/device selection and FP64-to-F32 RoPE before MTP.
- Complete peak capacity estimate and original mapping/partial-lock ownership.

Then one grouped focused lifetime/parser/sanitizer and installed SDK campaign
must cover source grouping boundaries/stability, eight independent pending
reads, named future readiness/drop, started-read survival, checked cleanup and
pressure/fault cases; compare GPU prepared bytes against original kernels.
Full original-model State/logit/token/sampling/grammar acceptance and repeated
matched cold/warm long-context PP/TG remain required. No current build, test or
remote/GPU run has been started for this source block.
