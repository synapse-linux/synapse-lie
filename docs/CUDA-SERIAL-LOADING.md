<!-- SPDX-License-Identifier: MIT -->
# Original serial cold loading

The frozen original `qwen4_exp/cuda/engine.py`, `weights.py` and
`qwen4_exp/host_table.py` are authoritative at TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. This scope is text MLX world1.

## Required original order

Depth determines whether MTP weights and draft-vocabulary selection are loaded,
including when a request later chooses AR. Depth0 omits MTP loading; positive
depth AR retains the primary MTP model and uses the lazy independent serial
twin. `lie_qwen_model_weights_bind_load` now makes this choice in the shared
core. `checkpoint_config()` preserves the copied checkpoint capability;
`config()` reports effective bound modules for all State/workspace consumers.
Depth0 skips MTP/draft binding and unused draft selection/artifact reads.

Original outer weights order is embedding, each decoder with its attached PLE,
final mixer, main head, draft head/IDs and MTP. The shared
`lie_cuda_qwen_weights_load_text` now selects that outer component order for the
serial bench. It holds embedding's global arena unpublished through decoder
loading, then fills mixer/head at their existing offsets before publishing
group0. It admits the complete packed/temporary/staging envelope before reads.
Creator callbacks before named components support cancellation and the future
PLE page submission point; reentry cannot load, unload, pin or close the store.
Failure retains concrete partial storage through checked stream retirement.
Component readers/packing/uploads remain the existing bounded group path;
this outer ordering alone is not the complete original cold algorithm.

With prefetch enabled and mapped host tables, PLE construction starts table
reads while weights continue loading. The loading owner waits every submitted
read, also on failed loading, and propagates errors before complete Engine
State construction. Array order is all shard words, then scales, then biases:
buffered 16 MiB spans over eight readers, filling the host page cache without
uploading the whole tables. Sparse request read-ahead is separate.

After complete State construction, the engine deduplicates tables by identity,
sums payload bytes and computes `room=capacity_budget-total_bytes_estimate`.
Only if room covers the whole sum does it attempt best-effort page locking.
Each table rolls back earlier component locks if a later component is refused.
If no background reads were submitted, startup prefetches at this point before
locking. Graph warm, synthetic prompt warm/reset and prefix cache follow.

## Shared C core and actual acceptance

`lie_table_pages_plan/prefetch/lock/unlock` in `src/table_pages.c` implement the
array operations independently of model, HTTP and CUDA. A supplied bounded
I/O dispatcher owns its workers. The helper creates no threads and allocates
nothing per call/job. Planning includes every descriptor and a 16 MiB scratch
buffer per possible active reader, up to `min(readers,jobs)`; the original
eight-reader policy needs at most 128 MiB of buffers plus descriptors.

Buffered reads use the already-owned read-only FD and exact component offsets
through ordinary `pread`, retaining the page-cache effect under RANDOM mapping
advice. File checks and exact completion are required. This strengthens original
path reopening/unchecked short reads: LIE retains pinned file identity and
rejects short/mutated reads. No dequantization, requantization or CPU forward
occurs. `lie_qwen_ple_host_page_ranges` projects original component order from
existing mappings, without duplicate maps or payload reads.

Generic lock helpers report system refusal as `OK/locked0`. Failed `munlock`
retains the concrete held prefix for retry. Mapping and mapped-PLE close refuse
outstanding locks before unmapping any retained group. The range array and all
borrowed mappings/FDs survive through checked unlock.

Four focused strict Clang HOST CTests pass, also in Debug ASan/UBSan with leak
detection and halt-on-error unchanged. Synthetic sparse-file controls cover
exact 16 MiB splitting, an actual bounded eight-reader pool, span byte counts,
drain after first-span failure and omitted/duplicated dispatcher jobs. Fake
HOST mlock/munlock controls cover refusal, failed rollback retention/retry and
parent close refusal. Existing weight/mapped PLE and actual serial-owner tests
also pass. These controls do not qualify OS pinning, memory fit, SDK, model
inference or throughput.

`evidence/table-pages-dev-r1` preserves actual commands/exits. The initial
build exit2 records a new Make target selected before CMake regeneration.
Both caches were then regenerated with compiler/sanitizer policy unchanged;
final affected builds and tests pass. A failed documentation patch is retained
separately and changed no source.

## Remaining whole-loader integration

The current benchmark still loads resident weights before constructing the
sparse PLE pipeline. The standalone helper checkpoint does not select the
complete overlapping cold path. Remaining work is transient reader-buffer/
stack admission, submission/retirement during actual weight loading, failed
startup parent retention, and conditional locking after State construction and
before graph warm. Original weight read-ahead (eight readers, 128 MiB runs),
O_DIRECT 64 MiB pieces/two pinned staging pieces, at most two decoder layers
queued ahead of GPU work, fine-grained component read/pack order and RoPE
inverse placement are still separate requirements. Per-matrix/group drains in
the current bounded reader are not those original overlap boundaries.

Seven affected local controls pass, also in ASan/UBSan with leak/halt settings
unchanged. Actual synthetic-file pread traces verify the outer component order;
98 base and 159 MTP resident spans match the existing loader in a deferred-copy
HOST fixture. Thirty-nine named-stage cancellation/copy/drain faults retain
unpublished storage, including failed close/retry. Complete loading budgets
refuse before payload reads/allocations. Original checkpoint/loaded presence
and ignored unused selection have separate controls. These prove no GPU
arithmetic, physical fit, installed SDK or full-model algorithmic parity.
`evidence/text-loading-dev-r1` preserves actual commands/exits. Initial CTest
exit8 identifies an older bench fixture's implicit depth6 assumption; its
intended depth is now explicit and only that ordinary test is repeated.

Original installed tokenizer/LSE/XGrammar artifacts, broader hot-controller
fault controls, full original-weight State/logit/token/grammar/failure parity
and matched repeated performance remain mandatory under fresh coordination
and the original target-host lease. Terminal Bench remains last.
