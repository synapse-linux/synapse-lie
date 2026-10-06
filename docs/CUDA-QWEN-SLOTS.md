<!-- SPDX-License-Identifier: MIT -->
# Original physical State and shared startup

The C17 `lie_cuda_qwen_slots` resource owner creates the actual original
MultiDecoder startup sequence on one already-owned native allocator/compute
queue: buf, optional mbuf, pbuf, shared GDN Scratch, then every State. Default
five slots/depth six preserve 35/35/2083 shared rows, seven per-State replay
rows and initial cache capacity `min(window,256)`. Common head buffers/cache
are allocated when the model has a head even when AR is selected. This storage
does not implement MTP or vision algorithms.

Each physical State owns, in original constructor order:

- Zero DEVICE position and RoPE-offset scalars.
- One contiguous BF16 CONV `[linear_layers,3,(2*nk+nv)*128]` allocation.
- One contiguous F32 REC `[2,linear_layers,nv,128,128]` allocation. Its two
  whole banks are separate from the shared scratch parity; each linear layer
  has an independent HOST `cur`, initially zero.
- Four separate empty K/V/G/B scratch tensors for each linear layer, at
  `depth+1` rows. These are distinct from shared GDN Q/K/V/G/B Scratch.
- Base attention caches: all K/V/KS/VS layer groups, then all index keys,
  then all pooled index keys. BF16 dummy scale scalars are real allocations.
- One global BF16 PLE tail `[(ple_kernel-1)*ngram_size,streams*hidden]`, then
  original I64 EOS history when PLE is present, and an always-present MTP
  position scalar, including models with no MTP head.
- Optional head K/V/KS/VS/index/pool allocations, after the tail/scalar.

Every tensor is an actual separate native request; CONV and REC remain their
original contiguous allocations rather than an interleaved per-layer arena.
Zero-element tensors retain typed shape metadata and make no DEVICE request.
One borrowed whole-group view retains immutable descriptors, actual tensor
loans, common buffers/GDN and HOST bank/history metadata. No numerical CPU
model forward, additional worker/stream/event or per-State startup drain is
introduced. Initialization is submitted/addressable on the same queue;
returning from construction is not HOST completion.

The existing model-independent ordered C17 cache-storage core owns each base
and head cache family. Keeping them separate preserves the original tail/MTP
scalar placement between these families. Whole-group admission precedes any
backend work and reports exact initial payload, conservative maximum cache
relocation/transient payload, pinned backing and bounded auxiliary metadata.
Original cache accounting excludes fixed dummy scale scalars; actual payload
accounting includes them. Native pool segment overhead stays separately
bounded/accounted by its shared owner. None of these bounds establish GPU fit.

Close refuses group consumers, active/ready GDN DEVICE frontiers and a begun
pending core before freeing any State. Actual queue drain retires submitted
initialization and failed consumers. Allocation/zero/cache creation/drain/free/
unpin failure retains a poisoned owner and remaining children for checked
retry. Shared buffers/GDN and allocator pins last through that retirement;
the queue and allocator remain caller-owned. A counter alone is no completion
proof. Creator thread/current device restrictions apply to all owner calls.

Focused GCC Debug, Clang Release and GCC ASan/UBSan/LeakSanitizer qualification
passes 21 CTests each, 63 executions. The full five-State owner checks same
queue/no startup wait, exact requested bytes, independent backing, bank/history
initialization, wrong-owner/device and consumer/frontier/output-alias refusal.
A small actual two-State mixed composition exhausts 433 creation and 297
close endpoint failures per configuration; checked retries leave no resources.

Unchanged original State, GDNScratch, KVCache, check, row_bytes,
NGram.initial_history, `_tensors` and the original MultiDecoder free-list
statement run over inert allocation metadata. Each configuration preserves
48 cases/192 States/43,200 complete tensor shape/dtype/byte/zero/order comparisons,
covering both head geometries, one/five slots, head present/absent, BF16/INT8/
INT4 storage and windows 1/256/262144/1048576. The three retained datasets total
576 States/129,600 tensor comparisons. INT4 here is storage only, not native
INT4 numerical support. Existing Scratch/table controls also pass. Preparation
build exit 2 and CTest exit 8 remain retained with their actual frozen source.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/qwen-slots-host-qualified.json).

Provenance: constructor geometry follows independently frozen TensorFold pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, under
`third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/`.
The existing TensorFold license/notices remain intact; this first-party C17
owner retains MIT/SPDX and does not compile a Python/Torch model dependency.
No frozen source or numerical CUDA body changes in this qualification.

This resource owner is available but not selected by the collective model
graph/bench. The legacy independent state/graph/session path remains separate;
no pointer alias pretends its doubled CONV/per-layer PLE banks are original.
Collective layer/PLE/pending/per-context commit, actual State cache growth and
prefix/request/output composition, MemoryGate after complete startup, original
2067-token warmup twice, fresh CUDA SDK/model and matched uninstrumented PP/TG
remain acceptance gates. No full algorithm, GPU numerics, fit, performance
parity or reactive inference speedup is inferred from HOST constructor tests.
