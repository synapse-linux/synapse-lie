<!-- SPDX-License-Identifier: MIT -->
# Original shared DeltaNet Scratch and Y factory

The new [original physical startup owner](CUDA-QWEN-SLOTS.md) composes this
actual GDN/buffer/native allocator owner before creating all original States.
Its single CONV/double REC/global PLE constructor layout is HOST-qualified.
Collective graph/bench selection and fresh GPU/full-model/PP-TG remain open;
the historical remaining-gate statements below apply to this component's
earlier source checkpoint.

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

The owner now also uses exact original round-table factories. There are no
startup DEVICE I32/I64/count allocations. Begin requests pinned I32, matching
DEVICE I32 and its nonblocking copy, then pinned/DEVICE I64 and its copy, in the
unchanged `Tables`/`to_device` order. Complete round lengths and replay width
determine the exact logical extents. Immutable DEVICE tables stay retained
through the acceptance frontier or completed discard. The commit count tensor
is acquired only after real acceptance admission and preflight; its descriptor
is genuinely absent before acquisition. Full window validation still requires
actual DEVICE counts. Original per-context model commit composition remains open.

Pinned HOST requests use default upstream power-of-two rounding, exact-size
bins and LIFO reuse, with the recorded read-only PyTorch host allocator pin
`9186a08b2c12b534aa935ca92e3f94834939c06a` and its license retained under
`third_party/pytorch-9186a08b2c-host-cache`. This is a bounded specialization for
the serialized shared cohort, with no compiled PyTorch dependency. The existing
numerical event proves completion before HOST table sources return to their
bins; the acceptance event retires count sources and DEVICE tables before bank
publication. This conservatively retains sources beyond their H2D copy until
the existing frontier, rather than reproducing PyTorch's separate copy events
or its general multi-stream/global HOST allocator. No layer-time HOST wait,
additional worker, copy event or compute queue is introduced. Physical pinned
cache backing remains owned until checked close/drain and is reused across rounds.

Whole fixed/transient/pinned/metadata budgets precede backend work. Fixed
Scratch bytes now cover only the original five tensors. Maximum table loans,
transient Y and borrowed window bytes are distinct; borrowed tensors stay
charged by the group. Pinned admission includes private count/status controls
and a conservative cache ceiling of three blocks per power-of-two bin through
the maximum table size. Two separate cycle controls and two simultaneous
DEVICE table sets are admitted for an old queued result and its successor.
The collective now alternates successive rounds between the two cycle records
and may submit the next cohort while the old acceptance result remains owned.
This is a resource bound and source ownership step, not measured overlap or a
physical-fit result.
The private event/status controls and bounded C17 packing metadata remain LIE
auxiliary storage. Holds preserve all resources; close refuses active/ready
frontiers before waiting and retains partial drain/free/unpin failures. Group
and allocator cannot close while this owner retains them.

The following qualification belongs to the earlier single-cycle source
checkpoint; the current two-cycle increment has not been built or run.
Eighteen selected CTests pass in GCC Debug, Clang Release and GCC
ASan/UBSan/LeakSanitizer: 54 executions. Existing legacy/separate-field owners
and new factory owners run reordered cohorts, pending replay, zero counts,
suppression/discard and numerical/event/creation/drain/free failures. Factory
controls cover exact-row size/order, copied operations, reentrancy refusal,
seven invalid/aliased Y cases, partial acquisition, failed retirement and
checked retry. Both ordinary and pre-MoE linear compositions run with actual
factory-backed cycles. The real shared buffer/pool/Scratch/cycle owners run two
36-layer, three-sequence reordered rounds, all 72 Y requests, 18 creation and
16 close faults per configuration, full group output aliases and creator/device
restrictions. These are metadata/submission controls over inert CUDA endpoints;
numerical callbacks never access model payload.

The actual shared owner also passes 69 acquisition/absent/short/aligned-alias/
wrap/upload/HOST-and-DEVICE-retirement/event-query/failed-drain controls per
configuration, with no premature bank publication. Both numerical and commit
event failures retain sources through a failed drain and checked retry.
Default pinned power-of-two classes, exact-size LIFO reuse, unchanged cached
backing across two rounds and full backing output-alias refusals are checked.
Unchanged original `Tables` and `to_device` execute over integer HOST-array and
inert tensor endpoints without a NumPy/Torch runtime dependency: all 535 table
elements and four I32/I64 nonblocking copies match for two reordered rounds per
configuration (1,605 elements in three retained datasets). No model arithmetic
is run by these endpoints.

Unchanged original Scratch construction executes over inert tensor metadata
for 32 cases per configuration, including rows 1/7/35/2048, 1/36 layers,
both supported head geometries and one/five stream capacity. The preserved
three datasets contain 96 cases and 480 exact tensor-byte comparisons, with
the original constructor AST and constants source bound. Table preparation
exits 8/2/8/8 remain preserved with their actual sources and commands. Final
sources stay unchanged through both final campaigns; binary/object/archive
copies are retained under each campaign's `qualified-artifacts` directory.
[Current source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/gdn-round-table-host-qualified.json).

The earlier [Scratch/Y receipt](benchmarks/2026-10-06/read-ahead/gdn-factory-host-qualified.json)
is historical at `8f7c7002`. A later preparation accidentally rebuilt its Debug
build directory, invalidating 17 of its recorded build-artifact bindings. Its
original receipt, frozen source and raw results remain intact; its current
build directory is no longer proof of those historical artifact hashes. The
incident is retained in `evidence/gdn-round-table-inspection-r1/inspection.json`.
New campaigns refuse existing build directories and preserve separate artifact
copies to avoid recurrence.

The new model owner has an actual buffer-group/cycle/native-allocator caller,
but the collective model graph and bench do not select it yet. Physical state
banks/five-slot startup, collective PLE/pending/per-context commit and cache/
prefix/output policy, original warmup and fresh
CUDA SDK/full-model/matched uninstrumented PP/TG qualification remain open.
HOST ownership tests and unchanged CUDA source alone establish no physical
memory fit, full algorithm parity or performance gain.
