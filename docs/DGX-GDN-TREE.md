<!-- SPDX-License-Identifier: MIT -->
# Original GDN tree and replay path

The complete device body from TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`
`src/tensorfold/cuda/kernels/gdn.cu` is imported into
`kernels/cuda/gdn_tree.cu`, with C17 contracts and raw-pointer CUDA launches.
This covers the original tree/chain kernel and multi-layer replay kernel.
It is **not selected by the model executor**. Source fidelity, host fixtures,
native SM121 compilation and154 private unchanged-original GPU operator
comparisons pass. Model-owner integration/full-model qualification remain open.

## Numerical fidelity and provenance

The original file SHA256 is
`06347072707ee342e4bc45b2f3e9d8fea2042802745c79fd7a038e3d15a1e6e9`.
Its complete extracted numerical body SHA256 is
`5d026b25b1c3fbc4127122130f7108d9ee27b7dde6401dce2087e243263b0863`.
`tools/import-gdn-tree-kernels.py` checks every byte of the imported body,
allowing exactly four additions: a guarded template parameter and an immutable
early guard for each kernel. Removing those additions restores the entire
original body. Unguarded calls select separate compile-time instantiations.

The six original slot/R/warp/chain selections and replay R8/warp4 launch are
checked against the pinned source. Compilation retains `-O3 --fmad=false`:
separate FP32 operations, butterfly ordering, delayed BF16 readout, vector
state loads/stores and prior pending-row replay stay unchanged.

| Slot count | Capacity | Value rows per warp | Warps | Chain |
| --- | --- | --- | --- | --- |
| 0 | 0 | 8 | 4 | yes |
| 1–2 | 2 | 4 | 4 | no |
| 3–4 | 4 | 2 | 4 | no |
| 5–8 | 8 | 2 | 4 | no |
| 9–16 | 16 | 2 | 2 | no |
| 17–32 | 32 | 2 | 1 | no |

The upstream numerical source retains Apache-2.0 under
`third_party/tensorfold-v061-path/LICENSE`; the C contracts, wrappers, import
checker and tests are first-party MIT. The numerical CUDA templates remain
C++; no Torch/ATen types enter the public C ABI. This is not complete C++ removal.

## Owned C boundary and state semantics

`lie/cuda_gdn_tree.h` introduces additive operator ABI1 without changing the
existing executor, generation, state or metrics ABI. The C17 contract validates
geometry, capacities, alignment, nonwrapping pointer prefixes, signed-int
address intermediates, prepared device limits and writable aliases. Readonly
row/count slices can broadcast or overlap; mutable state spans must be disjoint.
All output size metadata remains unchanged on refusal.

The caller supplies a non-default stream, device pointer/index tables and
immutable **host** arrays describing every pointed state and replay layer.
The inference owner must construct and seal those device tables from validated
metadata; the low-level validator does not read their device contents.
Counts, row indices and original plan entries require owner validation before
submission. HOST descriptor arrays are real host memory, not device spans.
These sealing/publication operations are not yet wired into the model owner.

Tree execution first applies accepted rows from the preceding window to each
committed state **in place**. Current-window tree states remain pending unless
the chain explicitly saves its final state. Exact own-state final aliases are
allowed; partial and cross-stream aliases are refused. Multi-layer replay
either copies to an independent output or updates each committed state in place.

No allocation, extra thread, HTTP dependency or host completion wait is added
inside enqueue. Device preparation occurs outside graph capture. Success means
submission only: the owner retains all device buffers, host metadata and stream
through event completion or failure drain. A partially failed kernel may have
mutated committed state; draining is not rollback. The owner must not reuse or
publish uncertain state, or discard prior accepted pending rows when retiring
the current window.

The immutable device U32 guard is checked before every operand read/write,
including pointer tables and pending updates. Nonzero suppresses the entire
kernel. The numerical layer never resets the guard. These contracts preserve
the shared C inference owner's reactive boundary; they do not establish a
reactive throughput gain.

## Verified preparation, 2026-10-05

[Source/host preparation receipt](benchmarks/2026-10-05/dgx-gdn-tree/preparation.json)
binds the actual commands, source hashes and retained failures.

- Five focused CTests pass with GCC Debug, Clang Release and ASan/UBSan:
  GDN block, preceding GDN contract, new tree/replay contract, complete original
  source check and source-check counterexamples.
- Each new contract run checks297 dispatch geometries and153 refusals, plus
  empty-current-window/pending handling, both key types, single/table state,
  broadcast/padded strides, replay output/in-place behavior and exact own-final
  aliases. These are CPU metadata fixtures, not GPU model arithmetic.
- Six source mutations are refused: arithmetic, guard placement, dispatch
  threshold, replay geometry, upstream identity and contraction flags.
- A public C++17 header compile passes. Local sanitizer runs disable LSan for
  the editing environment; the dedicated ARM64 run enables leak detection.

Dedicated `.158` freshly acquires the original persistent lease for
`native-gdn-tree-build-r1`, capsule `5d28654e6f10704b`. SM121 compilation/linking
and ordinary/ASan-UBSan-LSan C17 fixtures complete all three arms/controller0.
Five candidate artifacts are hash bound, including `libgdn-tree.so`. All seven
capsule files,849 original source files,437 preceding compiled source files and
nine qualified artifacts remain unchanged. Reference STOP/configuration and
GPU-free postflight pass; subsequent status finds the supervisor absent and all
three arms terminal. Fifteen collected metadata/log files verify locally.
No model payload, GPU numerical forward, reference restart, installation,
tuning, `.157`/DS4 mutation or publication occurs.

The initial signature-import failure exit1 remains in
`evidence/native-gdn-tree-import-r1`; the original file's `__restrict__` spelling
is preserved by the corrected importer. The earlier local host run also stays
immutable after matching the original wrapper's `max_rows>=1` contract.

## Private GPU qualification, 2026-10-05

The [operator qualification receipt](benchmarks/2026-10-05/dgx-gdn-tree/qualification-summary.json)
binds original fixtures, source/library hashes, actual command logs and complete
local raw verification. The initial142-case proof is retained; the154-case
extension adds12 live-slot stress cases and verifies that every preceding
serialized input/output remains byte identical.

The oracle imports the complete unchanged849-file source capsule and builds
its original extension in a new private persistent cache. Its pinned `gdn.cu`
identity and actual `build.ninja` preserve SM121/`--fmad=false`. No original
source/wrapper is patched or replaced. The native C17 diagnostic loads the
already built `libgdn-tree.so`, reconstructs device tables from real HOST span
arrays, retains operands through synchronization and compares all bytes.
There is no CPU numerical oracle or tolerance acceptance.

The154 cases comprise114 tree/chain and40 three-layer/two-stream replay cases.
They cover all six original selections, BF16/FP32 keys, value dimensions1/7/33/
35/128/513, original16/48-head geometry, single/table state, previous pending
rows with padded/broadcast strides, empty stream/current ranges, chain final
output/own-state aliases, separate/in-place replay, zero counts and zero saved
rows/width. The first matrix forces capacities on valid low-slot original plans.
The extension invokes the unchanged original level-order planner body on complete
binary trees of3/7/15/31/63/127 nodes, keeping1/2/4/8/16/32 live slots. Actual plan
operands read and write through slot31. This deliberately tests a valid original
visiting order; it does not change or qualify a different model planner policy.

Every case has ten executions: ordinary; immutable guard0; guard1; guard1 with
zeroed device pointer tables; captured ordinary/guard0/guard1, each replayed twice
from the same reset operands. Guard1 suppresses writes/pending updates and
preserves inputs/guard bytes. Poisoned pointer tables are deliberate private
fault fixtures outside the normal owner-sealing precondition. The model owner
must still construct legitimate device tables before ordinary submissions.

All six controls complete1540 executions and22700 byte-exact fields each:
ordinary, ASan/UBSan/LSan, CUDA memcheck/initcheck/racecheck/synccheck. Full numerical
outputs/states and readonly operands, physical stride padding, generated tables
and guards are compared. A deliberately changed expected output byte returns99,
proving the comparator refuses a mismatch. Each campaign has nine arms/controller0
with that intentional negative exit retained. The native kernels/library are unchanged
between build preparation, both campaigns and collection.

The private C harness adds diagnostic completion waits/byte transfers/graph
setup; enqueue itself retains its no-allocation/no-thread/no-host-wait contract.
No new production timing/metrics or reactive throughput result follows. Original
weights are not read and no model graph selects this operator yet.

Both immutable collections and independent postflights pass. Local archive
verification checks every468/504 member,142/154 complete raw pairs and all
serialized operands. The extended direct comparison reads645,710,688 numerical
raw bytes and verifies actual slot31 reads/writes and the142 unchanged prior
input/output pairs. Sources, builds, private caches and evidence stay persistent
outside `/tmp`; GPU and original lease are released, with both qualification
supervisors absent. No model or serving process is started.

## Remaining full-path gates

The model owner still needs original multi-stream front/back I/O, prefill
dispatch, sealed pointer/index tables, accepted-row banks and pending-state
publication. Original attention multi/tree execution, batched forwarding,
context growth/PLE read-ahead and model graph selection/fallback remain open.
Private capture/replay correctness does not implement those graph-owner choices.
The final original pending recurrent candidate is still excluded from the
preceding128K equivalent-frontier capture. The previous548-field/logit witness
and new154-case operator proof do not qualify the combined model path.
Full-model numerical/performance requalification and final256K/1M/context/output/
concurrency/quality gates remain required; the original full conversion goal
remains active.
