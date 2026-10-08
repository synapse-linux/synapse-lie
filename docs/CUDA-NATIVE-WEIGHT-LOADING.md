<!-- SPDX-License-Identifier: MIT -->
# Native GPU cold-loading coordinator

This source-only increment follows `82badd35`. The SDK-built serial
`synapse-lie-bench` source selects the C17 coordinator through
`LIE_CUDA_NATIVE_WEIGHT_LOADING`; no binary has been rebuilt or tested.
The owner's explicit instruction postpones configure/build/HOST/sanitizer/SDK
and GPU campaigns until the remaining functional conversion is complete.

The original flow is TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
recipe 4c0dea8ebe93a1d445d6a716b5a38995ff6e9362 and numerical extraction
pin PyTorch9186a08b2c12b534aa935ca92e3f94834939c06a. Derived coordinator source
identifies the original and retains MIT AND Apache-2.0 notices; upstream sources
and prior qualified evidence are unchanged.

## API and actual source selection

`lie_cuda_qwen_weights_create_native` exclusively borrows a mutable metadata
catalogue and the model-wide queued native cached memory owner. Previous norm
and PLE verification is revoked. Legacy load/unload entry points refuse a native
store; it cannot silently return to CPU packing. Existing group IDs and packed
arena geometry remain the resident consumer contract.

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
5. Allocate resident views and submit typed HC/branch/MoE preparation. For
   attached PLE, retire/check its three GPU constant copies before mapping and
   starting table page reads; then prepare conv/projections/norms. Record the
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

## Admission and metrics limits

The metadata planner builds each original layer's run domains independently.
It admits every complete HOST allocation/alignment clone, rounded GPU raw/cut
request, packet, eight worker stacks, full direct-read fallback and a conservative
preparation envelope. It sums all potential run lifetimes rather than assuming
that unused started reads immediately disappear. Physical native segment
reservation is charged once to the shared pool and remains separately bounded.

Client accounting separates common storage and the maximum of cold and serving
scopes. Its cold estimate is explicitly a conservative all-runs bound; it can
refuse a workload the original dynamic capacity formula accepts. This is not the
finished original estimator, actual memory-fit evidence or a 256K/1M claim.

`weight_loading_retired` reports calibration and original timed-load nanoseconds,
actual cold workers started/retired, submitted runs, named ahead/direct gets,
named source bytes, oldest-layer waits, best-effort shard advice and cache-release
counts. Named source bytes exclude the embedding's bypass and include calibration
and draft rereads; they are distinct from physical aligned/gapped reader bytes.
`retired` follows successful checked closes. Eight lazy cold-read workers are
preparation I/O, never additional model-forward threads or a reactive speedup.

## Remaining conversion and acceptance

Exact original startup/serving estimates, separate-array table/parameter ownership,
partial physical locks, shared RoPE mapping, SDK capture/private pools and
installed tokenizer/Triton LSE/XGrammar artifacts remain. Retained numerical
packing/dequantization launch/intermediate equivalence still needs final SDK
acceptance. Source selection alone establishes no original-model identity,
quality or performance. The final grouped lifetime/parser/sanitizer and original
GPU model campaign, then repeated matched cold/warm long-context PP/TG, stay
deferred. [Conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
