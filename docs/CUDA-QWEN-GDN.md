<!-- SPDX-License-Identifier: MIT -->
# Original shared DeltaNet Scratch and Y factory

The C17 `lie_cuda_qwen_gdn` owner creates the original five separate empty
Q/K/V/G/beta tensors for all admitted decode rows and both per-layer replay
banks. Geometry follows unchanged TensorFold `gdn_multi.Scratch.__init__` at
the independently frozen pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788`.
Projection, OUT and XS are borrowed from the original buffer group's DECODE
role. The owner holds that group and pins its same native allocator/queue.
Five slots/depth six therefore retain 35-row Scratch capacity at C1 too.
Actual committed states remain separate caller-owned loans.

The additive GDN Y factory now preserves the original allocation order:

1. Validate all available front/tree/back operands and the genuinely absent Y.
2. Submit front on the existing shared queue.
3. Request exactly `current_rows * nv * 128 * 2` bytes from the shared native
   allocator, matching original `gdn.cpp`'s BF16 `[R, NV, 128]` `at::empty`.
4. Validate the actual Y and every retained loan before submitting tree/back.
5. Return Y to that same ordered allocator after successful back submission.

No placeholder DEVICE pointer stands in for an unallocated Y. The existing
complete validators still require actual Y; additive preflight validators
accept only an empty tree/back Y pair. Front/tree/back numerical CUDA bodies
remain unchanged. Linear/pre-MoE validation and canonical cycle binding accept
the factory template, preserving both shared completion/acceptance frontiers.
No inference worker, additional compute stream, unconditional layer-time drain
or per-Y completion event is introduced. The allocator retains its existing
rounding, pressure, reuse and checked retirement policy.

Copied factory operations cannot reenter their cycle. Partial acquisition,
invalid/aliased Y, numerical or retirement failure poisons after the attempted
layer and retains the actual loan/context until a successful failure drain and
checked retirement. A late invalid factory loan reports backend failure rather
than a recoverable caller-input refusal. Complete Y extents exclude retained
fields, state, metadata, stage loans and guard. Q/K constructor alignment now
enforces the tree's existing 16-byte vector requirement before CUDA admission.

Whole fixed/transient/pinned/metadata budgets precede backend work. Fixed
Scratch bytes, maximum transient Y and borrowed window bytes are distinct;
borrowed tensors stay charged by the group. The owner also has three bounded
DEVICE allocations for existing sealed integer/pointer/acceptance metadata and
the cycle's pinned staging/event. These are LIE auxiliary storage: the original
exact-round Tables/pinned tensor allocation factories remain separate work.
There is no startup Y allocation. Holds preserve all resources; close refuses
active/ready frontiers before waiting, and retains partial drain/free/unpin
failures. Group and allocator cannot close while this owner retains them.

Sixteen selected CTests pass in GCC Debug, Clang Release and GCC
ASan/UBSan/LeakSanitizer: 48 executions. Existing legacy/separate-field owners
and new factory owners run reordered cohorts, pending replay, zero counts,
suppression/discard and numerical/event/creation/drain/free failures. Factory
controls cover exact-row size/order, copied operations, reentrancy refusal,
seven invalid/aliased Y cases, partial acquisition, failed retirement and
checked retry. Both ordinary and pre-MoE linear compositions run with actual
factory-backed cycles. The real shared buffer/pool/Scratch/cycle owners run two
36-layer, three-sequence reordered rounds, all 72 Y requests, 21 creation and
16 close faults per configuration, full group output aliases and creator/device
restrictions. These are metadata/submission controls over inert CUDA endpoints;
numerical callbacks never access model payload.

Unchanged original Scratch construction executes over inert tensor metadata
for 32 cases per configuration, including rows 1/7/35/2048, 1/36 layers,
both supported head geometries and one/five stream capacity. The preserved
three datasets contain 96 cases and 480 exact tensor-byte comparisons, with
the original constructor AST and constants source bound. Preparation R1's
CTest exit 8 and exact source are retained: two fixture alias tests mistakenly
treated absent Y as a fixed allocation. Corrected final sources stay unchanged
through both final campaigns.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/gdn-factory-host-qualified.json).

The new model owner has an actual buffer-group/cycle/native-allocator caller,
but the collective model graph and bench do not select it yet. Exact original
round-table allocation, physical state banks/five-slot startup, collective
PLE/pending/commit and cache/prefix/output policy, original warmup and fresh
CUDA SDK/full-model/matched uninstrumented PP/TG qualification remain open.
HOST ownership tests and unchanged CUDA source alone establish no physical
memory fit, full algorithm parity or performance gain.
