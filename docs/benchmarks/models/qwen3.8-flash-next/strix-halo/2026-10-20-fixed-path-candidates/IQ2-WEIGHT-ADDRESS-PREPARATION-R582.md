<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 paired-weight address preparation — R582

Two private M640/K2560/BN128 readers reuse the selected paired numerical body.
The expert base remains64-bit; checked C17 helpers express only the422400-byte
per-expert relative coordinates in32bits. Global32 uses scalar-base global
reads; buffer32 uses the installed typed AMD resource API. Original66-byte
blocks, code/sign/scale values, half-operand rounding, ordered K16 WMMA, stage
ownership, masks and F32 SwiGLU remain. No copied reconstruction/compute body,
new quantization, normal selector or user-facing optimization option.

| Actual static property | Selected/native control | Global32 | Buffer32 |
| --- | ---: | ---: | ---: |
| VGPR | 232 | 228 | 228 |
| SGPR | 36 | 39 | 40 |
| LDS bytes | 34944 | 34944 | 34944 |
| Scratch bytes / compiler spills | 0 | 0 | 0 |
| Complete instruction packets | 2367 | 2355 | 2334 |
| WMMA instructions | 64 | 64 | 64 |
| CTA barrier sites | 18 | 18 | 18 |
| Vector64 global-load sites | 60 | 52 | 44 |
| Scalar-base/offset32 global-load sites | 8 | 16 | 16 |
| Buffer-resource/offset32 load sites | 0 | 0 | 8 |

The private ABI stays96bytes/12arguments/wave32/256threads. The compiled native
control reproduces the saved selected function's complete instruction bytes
and full metadata. Both private objects preserve the exact magnitude/sign
table bytes. Buffer32 actually emits four64-bit code reads and four16-bit scale
reads through bounded resources. Global32 also changes the actual operand form;
it is not merely a source rewrite. Other instruction scheduling can change as
a compiler consequence. Static counts do not measure dynamic memory traffic,
occupancy, elapsed time or model throughput.

## Completed local gates

- Three isolated HIP/C++20 objects compile with the retained original flags;
  no change to product CMake or normal binaries.
- Two C17 tests pass normally and with ASan/UBSan/LSan. Each verifies51200
  reached coordinates against an independent original66-byte struct layout,
  all422400bytes,2048000absolute-address/alignment comparisons and682refusals
  leaving the caller's output unchanged. Expert bases remain64-bit.
- Preprocessing is exact for the normal, previous wave-output and previous
  rounded-half qualification modes, so existing includers retain their bodies.
- Seven compiler refusals cover missing private ownership, BN64, invalid mode,
  both combined numerical axes, another GPU target and an unowned include flag.
- Native/full metadata, table bytes, WMMA/barriers/LDS and actual private
  resource loads verify. Existing R580 protected sources and both executables
  remain hash-identical. Local GPU visibility is masked,nice10,max2CPU jobs;
  peak CPU89.125Cunder98C. All accepted commands exit0; expected refusals1.

## Remaining qualification

The integer fixture does not establish tensor allocation/descriptor ownership,
GPU memory ordering or numerical correctness. Preserve the original valid
borrowed-buffer domains. Raw code/scale transport must check alignment phases
and scale bit patterns; complete mixed-route numerical clients must check full
arrays, FP64 witnesses, poison/canaries, real96-byte argument frames, changed
graph inputs and exact loaded images. Keep native BN64 tails, the original
oracles, both projections and all charged setup/operator costs.

Only actual numerical qualification and complete matched mixed-route timing
can decide whether either private reader should reach a later model comparison.
No bandwidth ceiling, occupancy improvement or speedup is claimed. R580 remains
the only admitted GPU scope, unchanged. MTP stays paused; no future grant.
[Receipt](../../../../../development/validation/qwen-iq2-weight-address-preparation-2026-10-29.json).
