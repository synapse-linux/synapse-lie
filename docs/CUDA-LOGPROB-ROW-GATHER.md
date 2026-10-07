<!-- SPDX-License-Identifier: MIT -->
# Original selected-row gather fallback — source WIP

This block follows78708f2b on feature/dgx-spark. The concrete capture source now
selects the original index_select gather_out fallback when a chunk has>16
indices or source/result exceed SmallIndex32-bit element indexing. It does not
change original128MiB chunking, numerical operation order or the three HOST
frontiers before State commit. All new source is **uncompiled and untested**.
No SDK/GPU/model/native-fit/performance acceptance is established.

## Original methods and dispatch

The existing SmallIndex ABI1 layout/entry remains unchanged. Additive
lie_cuda_logprob_rows_gather_args wraps that source descriptor and actual
startup max_grid_y; sizes report the original TensorIterator metadata and
selected launch. Plain C17 owns admission, branch/geometry/resource policy,
queue submission and lifetimes. CUDA/C++ contains only attributed original
numerical definitions and a private metadata facade, with no Torch/ATen/Python
runtime or CPU model forward.

The gather fallback retains index.view([rows,1]).expand([rows,columns]), BF16
source restrided on dimension0, original iterator operand order, fastest-column
dimension order and singleton coalescing. Original fast_gather_kernel_eligible
is preserved unchanged and checked against the C17 decision before launch.
When eligible, vectorized_gather_kernel<16,I64> retains original ld.global.v4.u32
and st.global.v4.u32 memory methods, index assertion and byte-offset loop. Its
original launch uses warp32 rounding, at most256 threads, grid.x=selected rows,
and grid.y=min(ceil(row_bytes/4096),actual CUDA maxGridDimY). This hardware value
is queried once during capture admission, without a hot device query.

Ineligible first-dimension cases retain the original generic opaque BF16
scatter/gather lambda and128x8 kernel. Its original selected-dimension index
size/stride are now passed explicitly to a private facade; existing last-axis
I64/BF16 gather still supplies the unchanged source_columns/stride1 values.
Its original ten selected numerical definitions and uniform guard transforms
remain byte-identical to78708f2b, although the surrounding launch facade changes.

Full source spans may exceed SmallIndex's32-bit element extent because the
original gather fallback uses64-bit selected-row addressing. Original
TensorIterator32-bit byte-offset/output cases are admitted; split64-bit iterator
cases still refuse. Source, indices, output and immutable guard are validated
and disjoint before upload/submission. A partial failure preserves existing
capture loans until its checked queue retirement. There is no additional
completion, event, queue, worker, CPU index readback or accepted-State emission.

## Capture admission and memory

The hard16-row capture refusal and fixed16-entry SDK array are removed. Typed
top-k/sort profiles are held in the capture owner's one bounded metadata
allocation, sized for min(max_tokens,original chunk width). All possible chunk
row counts are prepared at admission; nonzero top needs profiles, top0 needs
none. The original width and finite resource ceilings still apply, and no new
query/allocation enters capture/observe/take. Default Qwen depth6 still selects
the unchanged SmallIndex path for at most7 accepted rows per Stream.

## Provenance and pending qualification

The missing vector kernel was located through the official PyTorch CUDA
directory inventory at9186a08b2c12b534aa935ca92e3f94834939c06a. Its unchanged
IndexKernelUtils.cu and LICENSE are independently fetched into
third_party/pytorch-9186a08b2c-index-gather, with exact URL/bytes/SHA256 inventory.
No existing frozen capsule bytes change. Source generation records ten original
memory/eligibility/vector definitions and their selected/materialized hashes,
plus the original launcher source hash. Numerical CUDA definitions retain BSD3
notices; first-party C17 contracts/controllers/source tools are MIT.

Only official source discovery/import, source materialization/identity/format/
archive and a local checkpoint occur. No build, test, sanitizer, CUDA SDK,
original LSE builder, GPU/model/hash/conversion/download, installation, tuning
or remote GPU action occurs. Existing historical receipts keep their original
scope. Evidence is persistent under evidence/logprob-row-gather-dev-r1;
[source receipt](benchmarks/2026-10-07/logprob-row-gather-source/verification.json).

Remaining source blocks are concrete grammar/xgrammar/window pruning/masking/
failure lifecycle and configuration/head/single-engine branches. Then perform
the owner's grouped coherent build/control/lifetime/parser/metric/ASan/UBSan
checks, installed original artifact/SDK numerical and original-weight integrated
State/logit/token/fault/pressure/native-fit qualification, matched repeated
startup/warmup/performance, and Terminal Bench last. Wider selected-row source
coverage removes a functional refusal; it does not demonstrate a speedup or
complete whole-engine1:1 acceptance.
