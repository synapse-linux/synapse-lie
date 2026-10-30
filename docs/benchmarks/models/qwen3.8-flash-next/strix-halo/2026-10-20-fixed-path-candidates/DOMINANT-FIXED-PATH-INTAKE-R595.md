<!-- SPDX-License-Identifier: MIT -->
# R595 fixed-path intake from saved original-model traces

CPU-only reanalysis of the R593 private normal-equivalent native control. This
is not a fresh selected-R584 profile, unprofiled throughput run or GPU admission.
All raw CSV bytes, archive, plan, review and actual executable identities verify.

| Reached family | Prefill ms | Kernel share | Calls |
| --- | ---: | ---: | ---: |
| routed experts and preparation | 3010.601 | 28.727% | 2304 |
| dense Q8/F16 matrix projection | 2448.350 | 23.362% | 1744 |
| HC projection and mixing | 2436.745 | 23.251% | 2336 |
| attention and indexer | 1090.998 | 10.410% | 1044 |
| GDN and PLE recurrent state | 975.922 | 9.312% | 2056 |
| Q8 and small dense projection | 386.545 | 3.688% | 668 |
| Q8 activation quantization | 41.217 | 0.393% | 200 |
| normalization | 40.470 | 0.386% | 132 |
| expert router | 23.279 | 0.222% | 384 |
| activation and casts | 10.834 | 0.103% | 32 |
| expert counts and combine | 6.399 | 0.061% | 392 |
| runtime buffer operations | 4.759 | 0.045% | 1936 |
| embedding | 3.919 | 0.037% | 8 |

All56names and13families are classified;10,480.039423ms kernel time plus
62.454901ms gaps equals10,542.494324ms phase span, with zero overlap and residual.
This16K/TG1 diagnostic has eight2048-token prefill chunks. Its one decode step
does not establish sustainedTG128cost or a cause of the earlier AR guard.

## Next distinct P01 axis

The original-Q8 recurrent output projection (36tensors, M2560/K6144, N2048)
owns561.014780ms,5.353174% of this prefill. Actual288calls and every4096x10
grid/256-thread block match the guarded route. Original tensor-table descriptors
price16,711,680bytes per matrix,601,620,480unique stored bytes per chunk.
The native16token cohorts request9,625,927,680weight bytes per chunk; ten feature
tiles request9,059,696,640input bytes. These are logical source-requested bytes,
not observed physical DRAM traffic or a bandwidth ceiling. Tensor pointer
identities were not captured; descriptor/shape/caller matching is the evidence.

The complete native shader binds to an exact image in the actual R593 control
executable and the qualified R584 numerical family:221VGPR,25SGPR,49152LDS,
zero scratch,160byte/12argument frame. Byte-checked3198static packets include
64WMMA and two CTA barrier sites,271low/carry 64bit address-add pairs. Packed
half reconstruction is already present; replacing F32weights with F16 is not
proposed. Static counts neither measure dynamic issue cost nor occupancy.

Prepare a private same-tile, same-argument-frame buffer32weight-address control
over this reached output path. Keep original Q8codes/scales, F16operand rounding,
ordered K16products, LDS lifetime, tails and full F32output. Build matched native
first and verify complete function equality, then numerical/FP64/graph and full
operator gates before any model/default admission. No weight mirror or new
quantization. This extends the accepted SSM address mechanism to a distinct
consumer; R578global32negative and R593IQ2negative do not test it.

R584 remains selected. MTPpaused;2300PP/37ARtargets and broader P01/P05remain
open. CPU-only peak below98C, GPU visibility masked; no new remote scope.

[Receipt](../../../../../development/validation/qwen-dominant-fixed-path-intake-2026-10-30.json).
