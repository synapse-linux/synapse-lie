<!-- SPDX-License-Identifier: MIT -->
# First2K routed static audit and output-ownership intake

CPU-only audit of the R520 control/R509 captured executable. Its 36 cached
code objects match the actual embedded images. All six first2K routed
symbols match uniquely; complete function extents and resource metadata
are verified. This is static presence in the control binary, not a new
runtime image-capture claim or performance result. The separate historical
R508 first2K attribution prices these six symbols at 378.228494 ms/288 calls.

| Function | Explicit args | Kernarg bytes | VGPR | SGPR | LDS bytes | Scratch bytes | Static packets | Static barriers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RoutedQ2HalfStorageKernel | 12 | 96 | 96 | 38 | 18560 | 0 | 2641 | 8 |
| RoutedIq2FeatureWideKernel | 12 | 96 | 232 | 36 | 34944 | 0 | 2367 | 18 |
| RoutedIq2FixedBoundsKernel | 12 | 96 | 104 | 26 | 17536 | 0 | 1005 | 10 |
| PackQ2ScaledWaveRowsKernel | 4 | 28 | 30 | 10 | 0 | 0 | 238 | 0 |
| RoutedPadBoundsKernel | 4 | 288 | 13 | 14 | 4096 | 0 | 126 | 1 |
| RoutedScatterKernel | 7 | 304 | 6 | 12 | 0 | 0 | 75 | 0 |

All six report zero VGPR/SGPR spills. The three matrix functions use WMMA.
Static barriers are instruction sites, not dynamic barrier counts or time.
Kernarg segments on the two helpers include hidden ABI slots; their byte
totals are not evidence of hundreds of bytes of user-controlled parameters.

Packing has exactly five static global_load_b128 sites and no compiler
scratch/spills, consistent with the five retained float4 source vectors.
No second required global input pass has been established. This does not
measure physical traffic, cache transactions or achieved bandwidth.

The selected feature-wide IQ2 body uses 232 VGPR and 34944 LDS bytes.
This warrants a lifetime audit; it does not establish an occupancy limit.
R390 wide-BN64 and R447/R450/R455 Q2 fixed-surface results stay separate
and are not reintroduced as untested variants.

## Distinct proposal: wave-owned IQ2 feature-wide output

Current stage ownership and arithmetic stay fixed. Each wave produces its
own 16-feature by 16-token accumulator tile, but the current epilogue
redistributes reads across all waves for CTA-coalesced float2 writes.
A candidate could keep reads inside the producing wave and use the local
HIP wave synchronization primitive with release/acquire fences. The final
block barrier before aliasing compute LDS must remain. No barrier is removed
merely because its buffer is later reused.

The CPU address proof compares all16384 scalar outputs per feature CTA,
all129 tail residues, five feature blocks and identity/permuted/negative
destination maps:1935 cases. Every source wave/lane/element identity agrees;
a deliberately changed source owner is rejected. This is an integer mapping
proof, not a GPU floating-point or synchronization qualification.

Hypothesis: replace the two CTA epilogue barriers per token tile with
wave-local synchronization, without changing K order, accumulators, F32
SwiGLU operation order, values, precision, gathers or global output bytes.
Counter-cost: the write pattern changes from one256-byte contiguous run
per wave/instruction to four64-byte runs on different token rows. That may
increase memory transactions. LDS allocation is still set by compute, so
there is no assumed LDS-footprint or occupancy improvement.

Status: proposal only; no kernel implemented, built, selected or measured.
After the current R520 delivery gate, require a separate private body,
exact control reproduction, compiled resource/ISA audit, rejecting full-array
and FP64 checks, actual changed-input graphs and loaded images, and complete
mixed-route timing before any canonical model comparison/default decision.
Retain the native BN64 tail and all old negative experiments. Stage-by-stage
attribution, rather than the barrier count alone, must decide eligibility.

No normal default, precision, active R520 binary, benchmark protocol or
GPU scope changed. No new throughput, physical bandwidth or occupancy claim.
