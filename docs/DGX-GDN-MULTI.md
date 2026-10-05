<!-- SPDX-License-Identifier: MIT -->
# Original GDN multi front/back and host tables

This additive preparation imports the **complete** pinned original
`qwen4_exp/cuda/gdn_io.cu` numerical namespace, connects it to the already
qualified original tree entry in C17 order `front → tree → back`, and translates
`gdn_multi.Tables`/`keep` host metadata. Private SM121 compilation and host
fixtures pass. It is not selected by the current model executor. Full multi-
round ownership, GPU numerical qualification and the complete model/performance
comparison remain required.

## Complete source fidelity

All upstream identities are from TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`:

| Original source | Complete SHA256 |
| --- | --- |
| `qwen4_exp/cuda/gdn_io.cu` | `fd834e01a4cb181290312bdc02c753518044ce8cf419ac603beb5b13d1e2f63c` |
| `qwen4_exp/cuda/gdn_multi.py` | `8f9721bf2510b312c475d107637e0ee3fba427205d305947a6031700367e90d4` |
| Shared `cuda/kernels/gdn.py` | `84c8cebbadd11fc676ab15757d345ec7db150033e958a37ca2e3db62457264bf` |

`tools/import-gdn-io-kernels.py` compares every byte of the entire original
numerical namespace. Removing the two immutable early guards and their template/
signature parameters reconstructs that whole namespace, SHA256
`da1158beba06bca2a31397589afccb61c83c98b25487bbb53966f2d6196d453c`.
The native translation unit SHA256 is
`4b5b3299521a247ae32b18f586e0bba9ea73024fd765d48a8c01922d272254b1`.
Its complete C ABI wrapper, pointer mapping, device admission and launch code
are independently hash bound. Original NK8/NV24 and NK16/NV48 selections keep
exactly128 GPU threads per block and `-O3 --fmad=false`.

The import preserves convolution tap order, BF16 SiLU/rounding, F32 Q/K warp
normalization, G/BETA rounding, back RMS normalization, gating and group32 sums.
No alternative reduction, arithmetic approximation or partial numerical helper
substitution is introduced. CUDA templates remain C++; public descriptors,
host packing and round composition are C17 and contain no Torch/ATen types.

The copied numerical namespace and translated host packing retain Apache-2.0
with the unchanged upstream LICENSE/NOTICE under
`third_party/tensorfold-v061-path`. New checked contracts, CUDA wrappers,
orchestration and fixtures are first-party MIT. Existing selected kernels,
upstream source and qualified `.158` artifacts remain unchanged.

## Host table and accepted-prefix contracts

`lie/cuda_gdn_tables.h` exposes additive ABI1 with caller-owned host storage.
Every segment is nonempty, as required by the original `schedule` function.
Packing emits exactly the original flattened arrays:

| Storage | Original order |
| --- | --- |
| I32 | SID[R], WIN[R,4], PLAN[R,3], STARTS[n+1], HELD[n,width], COUNTS[n] |
| I64 | CONV[layers,n], selected committed STATE[layers,n] |

Each segment starts its own convolution window. Tap indices below3 address
that stream's history; the remaining indices address global projection rows.
Chain plans visit each global node in order, with source−1 at each root and−2
for its continuation, destination−1, slots0. Pointer order is layer-major/
stream-minor, with convolution pointers preceding recurrent-state pointers.
The recurrent pointer identifies the original **selected per-layer** bank.

Pending indices are validated against the preceding scratch bank's explicit
`saved_nodes`, never against the current window. Order and duplicates are
preserved; width is at least1 and all padding is zero. Pointers fit signed I64;
geometry, loan alignment/capacity/address wrapping and signed table indexing
are checked before mutation. Layout/pack refusals preserve every output/info;
used output prefixes remain disjoint from inputs and each other, and unused
suffixes stay intact. No allocation or CPU model forward occurs.

`keep_pack` produces each accepted global prefix `range(base,base+kept)` and
the next parity `1-cur`, matching original `keep`. It does **not** flip the
scratch owner or publish device state. Publication requires successful whole-
round GPU completion and acceptance. Cancellations/refusals cannot silently
discard earlier accepted pending rows. In-place prior folds cannot be rolled
back after a device failure; uncertain state requires owner poison/drain.

## C17 numerical composition and reactive boundary

`lie/cuda_gdn_io.h` describes every used device span, stream and immutable host
convolution loan. `lie/cuda_gdn_round.h` composes the original front, tree fold/
window and back entries, validating **all three stages before any submission**.
All stages share rows/head geometry, owner device and stream. Front Q/K/V/G/BETA
bind directly to the tree, tree Y to back, and projection P to both IO stages.
Cross-stage aliases cannot overwrite pending operands, committed RS, convolution
history, normalization weights or host loan arrays.

One immutable device U32 guard is propagated through all three entries. Its
early nonzero path precedes every operand/pointer-table read. Submission failure
stops later stages; success means enqueued work, not completed inference. The
owner retains all device/host loans and the stream until event completion or
failed-owner drain. Enqueue introduces no allocation, thread, host wait or HTTP
dependency. These are reactive ownership rules, not a measured reactive speedup.

## Actual preparation, 2026-10-05

The [source-bound receipt](benchmarks/2026-10-05/dgx-gdn-multi/preparation.json)
records actual exits, source identities and retained development failures.

- Nine focused CTests pass with GCC Debug, Clang Release and ASan/UBSan.
  Each round fixture checks32 geometries/48 refusals and partial-stage failure;
  each table fixture checks original layout/padding and46 refusals. Local LSan
  is disabled only for the editing environment.
- The complete namespace checker passes. Twelve source/launch/guard/pointer/
  head/device/compiler corruptions are rejected with actual exit1.
- The unchanged original Python `Tables`, `keep` and shared plan functions are
  executed from their pinned ASTs. Existing NumPy supplies host metadata only;
  the `to_device` boundary is replaced with host slicing/reshape, without Torch,
  CUDA or model arithmetic. Both GCC and Clang match all506 cases,
  **1,989,350 fields / 8,167,632 bytes** per control, including 36-layer selected
  pointer banks, reordered/duplicate preceding rows and accepted prefixes.
- Strict C17 and public C++17 header syntax pass.

Dedicated `.158` freshly acquires the unchanged persistent EX|NB lease
device66306/inode35395086 for `native-gdn-io-build-r1`, capsule
`cbd628562405cd9b`. SM121 compilation/linking and ARM64 ordinary/ASan-UBSan-LSan
round/tables fixtures finish all five arms/controller0. The private
`libgdn-multi.so` SHA256 is
`2afcc0a477abc6a18429291ab312226eab4a27318c6e27d3bbc2bdffffbc50a5`.
It links the unchanged qualified original tree library, whose ABI header is
checked before linking. Nine new artifacts are hash bound.

All12 capsule,849 original,437 preceding and441 current source files and18
retained artifacts verify before/after the build. Reference STOP/full configuration
and GPU-free postflight pass. Subsequent terminal status finds supervisor3539946
absent, all five arms0 and no errors;23 collected metadata/log records verify
locally. The persistent lease is released, never replaced. No numerical GPU run,
model payload/read/hash/conversion, original extension rebuild, dependency
installation, tuning, foreign signal, model/service selection or publication
occurs. Build success is not GPU numerical equality.

The larger 8K/64K cases here are **host metadata**, not context or numerical GPU
qualification. The prior selected128K proof remains bound to its frozen source,
with the final original pending recurrent candidate explicitly excluded.

## Remaining acceptance

1. Qualify complete original front/tree/back output and committed/pending state
   bytes on freshly admitted `.158`, including guarded cancel, graph replay,
   ASan/UBSan/LSan and the four CUDA sanitizers.
2. Wire sealed uploads, two per-layer K/V/G/BETA scratch banks, stable stream
   identities and selected per-layer committed RS into the actual model owner.
   Retain prior accepted rows through folds, cancellation and completion;
   preserve original convolution/KV/history commit ordering.
3. Requalify the complete model including final original pending state, all
   outputs/logits and independent uninstrumented PP/TG. Attention multi/tree,
   batching/context growth, PLE read-ahead, model graphs and broader context/
   output/quality/concurrency/performance gates remain in the full conversion.

Operator source fidelity and host table equality do not satisfy these remaining
model-owner or end-to-end acceptance requirements.
