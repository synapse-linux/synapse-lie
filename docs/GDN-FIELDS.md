<!-- SPDX-License-Identifier: MIT -->
# Separate DeltaNet cycle loans

The subsequent [shared model Scratch/Y factory](CUDA-QWEN-GDN.md) connects
these loans to actual buffer-group/native-allocator ownership and adds the
original transient-Y ordering. This page's fixed-Y constructor remains valid;
its earlier receipt retains its recorded source rather than qualifying the
new factory source. Collective graph/bench selection remains open.

The additive C17 `lie_cuda_gdn_cycle_fields_plan` and
`lie_cuda_gdn_cycle_create_fields` let a cycle borrow twelve separate DEVICE
spans. The previous arena constructor remains available and uses the same
submission, replay, convolution acceptance and event implementation.
The source reference is the independently frozen TensorFold path at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`; upstream sources/notices and
existing numerical CUDA kernels are unchanged by this increment.

| Field | Logical extent |
| --- | --- |
| Q | F32 `[max_rows, nk, 128]` |
| K | F32 `[2, layers, max_rows, nk, 128]` |
| V | BF16 `[2, layers, max_rows, nv, 128]` |
| G, beta | Each F32 `[2, layers, max_rows, nv]` |
| Projection | BF16 `[layers, max_rows, (2*nk+2*nv)*128+2*nv]` |
| Y, OUT | Each BF16 `[max_rows, nv, 128]` |
| XS | Existing packed scale extent, `max_rows*nv*16` bytes |
| Integers, pointers | Bounded original packed round tables |
| Commit counts | Separate I32 `[max_streams]` |

Q/K/V/G/beta follow the frozen original `gdn_multi.Scratch` geometry. Projection,
OUT and XS can now refer to model-window loans rather than duplicate slices in
a private cycle arena. The HOST descriptor is copied. The caller pins the actual
allocations and shared queue through all numerical and acceptance consumers.
Close releases cycle metadata, pinned staging and its event; DEVICE loans
remain owned by the caller. This API creates no numerical allocation, compute
stream or worker, and introduces no submission-time allocation or wait.

Admission validates every complete backing span, element alignment and address
extent before CUDA. All twelve spans must be mutually disjoint and disjoint
from the core, descriptor and output handle. Later state, weight, guard, status
and HOST-result checks exclude complete borrowed spans, including unused
suffixes. The planner sums logical field bytes without arena padding; backing
allocations are separately admitted by their resource owner. Pinned/metadata
budgets retain their meanings. Planners count the enlarged opaque cycle storage.

Layers retain current scratch parity and full-capacity plane strides. Saved
K/V/G/beta use the other parity, independently of selected recurrent-state
pointers. Enqueue validates the canonical cohort and runs front, tree and back
in order. Model completion and irrevocable convolution acceptance use the same
two event frontiers. Failed uploads, stages, event queries, drains, frees or
event destruction retain the owner and loans until checked retirement succeeds.

Ten focused CTests pass in GCC Debug, Clang Release and GCC ASan/UBSan/
LeakSanitizer, thirty executions with leak detection. Both constructors run
the existing multi-round, reordered three-sequence replay, zero-prefix,
suppression/discard and failure campaign. Separate-field controls cover every
short/misaligned/wrapped/core/output loan, every pair's shared prefix/unused
suffix, copied descriptors, both head geometries, original bank/plane addresses,
full-span state/weight/guard/status/result exclusions, budget-before-CUDA refusal
and partial creation retirement. Existing pending, linear-cycle, state, graph
and session controls pass on the same source. Numerical callbacks never access
model operands; these are HOST metadata/submission/lifetime controls.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/gdn-fields-host-qualified.json).

The actual shared Scratch owner and original buffer-group caller remain to be
connected. Y is currently an externally retained max-row loan; original
`gdn.cpp` allocates exact current-row Y with `at::empty` per tree invocation.
That factory ordering, physical state banks/five-slot initialization, collective
PLE/pending/commit and cache/prefix/output policy, original warmup, fresh CUDA
SDK/model acceptance and matched uninstrumented PP/TG remain open. Separate
loans alone establish neither full algorithm parity nor performance gains.
