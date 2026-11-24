<!-- SPDX-License-Identifier: MIT -->
# Original-F32 saved-trace attribution and tiled candidate — R903

2026-11-09. This study reads authenticated R887/R900 saved AR profiles only;
no new GPU/model request,model payload read or compilation is performed by the
reader. Both original traces cover8192physical tokens/four2048-token chunks and
four ordinary decode forwards. Existing physical-Embed phase/indexer guards
replay exactly. The R887 phase proof matches the original collected review.
All names and duration are accounted:52/53prefill families and34decode families.
Interval sums/unions/gaps and the complete per-symbol difference ledger close
exactly. These two retained profiles are not fresh matched ABBA trials and their
8K difference does not close R902's unprofiled2K elapsed difference causally.

| Profiled component | Parent F16, ms | Original F32, ms |
|---|---:|---:|
| 336 target stack prefill projections | 80.532143 | 519.765083 |
| Complete prefill kernel sum | 5094.419304 | 5582.308527 |
| First2048-token chunk target projections,84calls | 20.210629 | 130.660916 |
| 336 target stack decode projections | 7.331247 | 7.664350 |
| Complete decode kernel sum | 136.374239 | 135.995463 |

The target prefill family accounts for439.232940ms of the recorded487.889223ms
kernel-sum difference(90.027%). The other families and all signed differences
remain in `E/r903-original-f32-saved-profile-audit/attribution.json` and
`families.csv`. Original-F32 uses one SGEMM symbol,336calls,with the two reached
M96/M513 launch grids. It owns9.311%of the original-F32 prefill kernel sum.
This makes its delivery/reuse a concrete optimization target. No physical DRAM
bandwidth,occupancy,hardware ceiling or new numerical speed is inferred.
The vendor symbol includes a32x32x8 label;actual vendor ISA/barrier counts and
complete loaded BLAS bytes are not available from that label alone.

## Concrete candidate, not an accepted optimization

`kernels/hip/qwen_flash/f32_projection.hip` implements a first-party SIMT F32
32x32output tile with a K32shared stage,256threads,four outputs per thread and
8448bytes static LDS. All weights/activations/products/accumulators remain F32;
explicit RN FMA consumes K in ascending order. No BF16/F16 packing or activation
narrowing is introduced. Both barriers are uniform,including M513's last tile.
Only the reached rows2048/K2560/M96 or513 envelope is described;other shapes
retain their existing numerical path.

The C17 borrowed-span contract rejects wrong dtype/shape,misalignment,short
spans,pointer-end wrap and output/input overlap without changing the output
plan on failure. Shared `matrix_runtime.cpp execute` reaches the leaf only in
an explicitly compiled `LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC` build after a gfx1151
context check. Normal recipes do not compile/select the new leaf. A failed
accepted enqueue is sticky;there is no fallback re-execution. It allocates
nothing and keeps the existing stream/resource/graph owner and core caller.
This is source wiring,not an observed launch or complete model integration.

Focused actual C17 and C++20header controls pass. The ASan/UBSan binary first
ends with the existing sandbox LSan/ptrace fatal diagnostic;that failure is
preserved. The same binary then passes outside tracing with LSan enabled.
These fixtures are CPU span/ABI validation,not model arithmetic or GPU evidence.

Remaining before any selection:separately admitted masked HIP/C++build and
code-object/ISA review;full original-F32 GPU outputs/FP64/buffer guards/eager and
changed-input graph replay with the existing discriminating oracle;actual
reached model/image proof and matched unprofiled PP2048/TG128 comparison.
No speedup,quality result,default change,reservation or future grant is claimed.
Evidence:`E/r903-original-f32-saved-profile-audit/delivery.json`.

The later [R905 masked build and exact-function ISA](ORIGINAL-F32-TILED-BUILD-R905.md)
now passes. It preserves the old numerical modules and adds one F32module;
this closes compilation/static inspection only. Actual GPU arrays,model
selection and performance remain separate and unverified.
