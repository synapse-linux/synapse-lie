<!-- SPDX-License-Identifier: MIT -->
# Original GDN tree and replay path

The complete device body from TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`
`src/tensorfold/cuda/kernels/gdn.cu` is imported into
`kernels/cuda/gdn_tree.cu`, with C17 contracts and raw-pointer CUDA launches.
This covers the original tree/chain kernel and multi-layer replay kernel.
It is **not selected by the model executor**. Source fidelity, host fixtures
and native SM121 compilation pass; numerical GPU qualification remains open.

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

## Remaining full-path gates

Next compare actual GPU tree/readout/committed/final states with the unchanged
original for all six selections and both key types, covering pending rows,
empty stream ranges, final aliases and multi-layer replay. Guarded suppression,
capture/replay and all four CUDA sanitizer controls still need GPU execution.
Source equality and successful compilation are not those proofs.

The model owner still needs original multi-stream front/back I/O, prefill
dispatch, sealed pointer/index tables, accepted-row banks and pending-state
publication. Original attention multi/tree execution, batched forwarding,
context growth/PLE read-ahead and graph selection/fallback also remain open.
The final original pending recurrent candidate is still excluded from the
preceding128K equivalent-frontier capture. The previous548-field/logit witness
does not qualify this new path. Full-model numerical/performance requalification
and final256K/1M/context/output/concurrency/quality gates remain required.
