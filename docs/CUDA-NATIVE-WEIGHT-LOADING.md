<!-- SPDX-License-Identifier: MIT -->
# Native GPU cold-loading coordinator

FP8/NVFP4 PLE tables now map their physical encoded tensors at `PLE_MAP` and
convert only selected rows in the C17 mapped gather owner. Their scalar table
scale belongs to that host conversion; the GPU PLE embedding scale is one.
NVFP4 retains one block-scale mapping per shard and declines cold page locking
as the original table class does. The requested SSD flag still governs MLX
cold prefetch; full ModelOpt checkpoint prefix/linear admission remains G5.
This path is unbuilt and untested.
[Mapping](ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

BF16 PLE now binds raw table tensor metadata and maps one component per shard
at `PLE_MAP`, preserving the following optional scale and projection/norm load
sequence. It always uses the mapped gather owner. Original requested
`ple_on_ssd` independently suppresses cold page prefetch/lock, even for BF16;
that case creates maps and completes startup without page-read workers.
The existing shared coordinator and failure retirement own those mappings.
The earlier SSD description below applies to affine4 SSDTable. This source
increment is unbuilt and untested.
[Mapping](ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

The additive storage-selected PLE pipeline now supports the original SSD route.
For SSD, `PLE_MAP` opens independent RANDOM buffered file descriptors after
constant checks, scale preparation keeps its existing position, and `PLE`
completes without whole-table page reads. Cold table scratch/source/readers
and mapped bytes are zero; sparse gather scratch/queues remain admitted by the
pipeline. Page locking is a no-op for SSD. Descriptor/pipeline failure ownership
and the shared reactive coordinator remain. This source is unbuilt and untested.
[Operation mapping](ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

Current source additionally restores the optional table-scale operation between
mapping and prefetch. `PLE_MAP` opens the table without starting reads;
`lie_cuda_qwen_ple_scale` performs the original device `.float()` and retired
HOST scalar read; `PLE` starts page I/O. Missing scale is 1 without device work.
The scalar copy destination remains owned on failure, and mapped-but-unstarted
tables close through the existing failure path. This increment is unbuilt and
its focused checks are deferred. The following source-stage history remains
separate from subsequent integration results.
[Implementation mapping](ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

The coordinator source increment follows `82badd35`; the separate table mapping
and forward-lock extension follows `93e40168`. The production
`synapse-lie-bench` source now selects the C17 coordinator through
`LIE_CUDA_NATIVE_WEIGHT_LOADING` for both serial and five-slot collective
clients. The collective connection has only local HOST compilation and focused
CPU-owner checks. No CUDA binary has been rebuilt and no original-weight run
has qualified the new route. GPU campaigns remain postponed until the
remaining functional conversion is complete.

The original flow is TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
recipe 4c0dea8ebe93a1d445d6a716b5a38995ff6e9362 and numerical extraction
pin PyTorch9186a08b2c12b534aa935ca92e3f94834939c06a. Derived coordinator source
identifies the original and retains MIT AND Apache-2.0 notices; upstream sources
and prior qualified evidence are unchanged.

The later [selected MLX cold-weight source ledger](benchmarks/2026-10-09/mlx-cold-weight-source-ledger-r1.json)
pins the original/native files and maps the current single-GPU loading order
and affine4/group32 fragment/tiled coordinates. It narrows the selected source
audit without proving GPU-produced weight bytes, exact I/O scheduling or
performance.

## API and actual source selection

`lie_cuda_qwen_weights_create_native` exclusively borrows a mutable metadata
catalogue and the model-wide queued native cached memory owner. Previous norm
and PLE verification is revoked. Legacy load/unload entry points refuse a native
store; it cannot silently return to CPU packing. Existing group IDs and packed
layouts remain catalogue metadata checks. Native outputs now retain independent
arrays, including transferred raw cuts and one shared global frequency array;
actual inference consumers select them. [Array contract](CUDA-RESIDENT-ARRAYS.md).

`lie_cuda_qwen_weights_load_native_tables` requires a deferred PLE pipeline,
binds its original startup points and seals success/failure. The coordinator
performs this sequence:

1. Construct bounded Reader, upload borrow, ReadAhead, named GPU source,
   preparation scope and two-layer event owner; start no read worker yet.
2. GPU norm BF16-to-F32, original F32 mean, per-layer scalar HOST retirement
   and original double classification, before the original timed load scope.
3. Raw embedding through the original Reader's alternating two pinned slots.
4. Before each decoder, wait the oldest event only when two layers are already
   queued. Queue current and next names independently, preserving their own
   physical run domains and touched-shard membership.
5. Plan catalogue views and acquire independent resident arrays at the original
   typed HC/branch/MoE preparation operations. For
   attached PLE, retire/check its three GPU constant copies, map the table,
   prepare its optional scale and then start page reads; next prepare
   conv/projections/norms. Record the
   layer event after all its work, drop unused current keys, collect completed
   uploads, release touched whole-file pages and empty the native cache every
   eighth decoder.
6. Prepare final mixer, complete head and selected draft. Draft IDs upload
   separately and retire concretely before full-head reread/GPU row selection.
7. Global CPU F64 stages, separate F32 conversion and blocking frequency
   upload; bind decoder attention. Load configured MTP norms/FC/layer/mixer and
   bind its attention. Last decoder already queued MTP; do not queue it again.
8. Close actual cold resources, release final touched shards and empty cache.
   Accept the GPU calibration only with all PLE constants checked; publish all
   group readiness together. Caller retires every started table page read before
   State, conditional locks, capture and warm/reset.

Resident spans stay alive through every submitted GPU consumer. Preparation
temporary and cut retirement records their actual compute use; a callback or
queue counter never proves completion. Successful recorded-layer event-list
destruction adds no extra compute HOST synchronization. Failed/open windows use
strict queue retirement and preserve uncertain handles for retry.

## Failure and parent lifetimes

The store retains the native context before the first resource acquisition.
Failures poison the store and revoke verification; no partial group is ready.
Close retains failed resources and performs: retire pending HOST ID copies and
preparation/public loans; retire internal failed source takes without unpinning
Reader; cancel only unstarted read runs, let started reads return, drain their
actual uploads and join workers; close source/backend and upload borrow; close
events and original Reader; finally release the context. Shared memory and
notice outlive this complete sequence. The client closes the notice after the
weight store, including failed startup.

Deferred PLE create/enable admits metadata and queues without opening table
mappings. Partial map/page-reader startup retains its concrete owner. Mapping
snapshots sum actual retained address-space mappings, including partial creates;
they describe virtual extents, not resident RAM. Started table reads retain maps
through checked retirement even after cancellation or a loading error.

## Original table mapping and partial locks — source only

Deferred startup selects `lie_qwen_ple_host_create_native`, admitted by the
matching host and pipeline native/deferred plans. Each shard creates three
distinct read-only shared component mappings in words/scales/biases order,
then the whole-file shared mapping when that file first appears. Gather keeps
the original whole-file views; page reads and locks use component views in all-
words, all-scales, all-biases order. All mappings receive best-effort RANDOM
advice, borrow pinned file identities and retain failed partial creation/close.
Mapping construction itself reads no payload and creates no inference worker.

The shared C17 source mapping planner floors the file offset to POSIX page
granularity and maps the leading prefix plus component bytes. Buffered span
reads add the mapping's absolute file offset. Each mapping length is counted
separately as virtual address space, including aliases and retained partial
handles; it is never presented as physical RAM. Lock eligibility counts only
the original component payload sum. Legacy eager host maps remain separate.

Lock rollback and unlock follow the original forward array order. Successful
munlock advances `first` and decrements `held`; failure stops with the exact
remaining interval retained for retry. This checked failure retention strengthens
the original's ignored munlock results. Separate component views avoid releasing
a neighbor's page-rounded lock through a shared virtual span. Physical OS lock
acceptance is pending, as are all builds/tests for this source. The lock-set
source ABI appends `first`; all users must rebuild together.

The behavioral references are frozen TensorFold `host_table.py` at the existing
pin, independently inspected [NumPy v2.4.0 memmap](https://github.com/numpy/numpy/blob/v2.4.0/numpy/_core/memmap.py)
and [CPython v3.12.3 POSIX mmap](https://github.com/python/cpython/blob/v3.12.3/Modules/mmapmodule.c).
The latter selects shared read-only views and POSIX page granularity. These are
algorithm references, not an assertion about the installed baseline NumPy
version; v2.4.3 memmap fetches failed and no replacement source was imported.
Existing sampling capsules/pins are unchanged. The new native table composition
retains TensorFold Apache-2.0 and pre-0.6 MIT notices; generic C17 mapping,
admission and checked retirement contracts are independently implemented MIT.

## Admission and metrics limits

The metadata planner builds each original layer's run domains independently.
It admits every complete HOST allocation/alignment clone, rounded GPU raw/cut
request, packet, eight worker stacks, full direct-read fallback and a conservative
preparation envelope. It sums all potential run lifetimes rather than assuming
that unused started reads immediately disappear. Physical native segment
reservation is charged once to the shared pool and remains separately bounded.

Cold owners retain their conservative all-runs finite bounds. Following
`c8253a19`, the actual native serial client source selects original indexed
header/geometry capacity policy for context admission and table lock room;
the conservative owner sum remains a separate diagnostic. Native `--context`
is logical, and physical State capacity adds depth+1. Original receipt uses
resident plus max(loading,cache/workspace) and separate mapped payload.
This is uncompiled/unqualified source, not actual memory fit or a 256K/1M claim.
[Capacity source and selected budgets](CUDA-CAPACITY.md).

`weight_loading_retired` reports calibration and original timed-load nanoseconds,
actual cold workers started/retired, submitted runs, named ahead/direct gets,
named source bytes, oldest-layer waits, best-effort shard advice and cache-release
counts. Named source bytes exclude the embedding's bypass and include calibration
and draft rereads; they are distinct from physical aligned/gapped reader bytes.
`retired` follows successful checked closes. Eight lazy cold-read workers are
preparation I/O, never additional model-forward threads or a reactive speedup.

## Remaining conversion and acceptance

Automatic idle prompt workspace is connected in shared source and native serial
resource/prefill wiring; its installed acceptance remains deferred.
Independent GPU parameters and shared RoPE ownership are connected in source.
Original capture context/private-pool source is integrated separately; installed
tokenizer/Triton LSE/XGrammar artifacts remain functional work. Installed capture
and retained numerical
packing/dequantization launch/intermediate equivalence still needs final SDK
acceptance. Separate table-map/lock source is now connected; physical OS
acceptance remains deferred. Source selection alone establishes no original-model identity,
quality or performance. The final grouped lifetime/parser/sanitizer and original
GPU model campaign, then repeated matched cold/warm long-context PP/TG, stay
deferred. [Conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
