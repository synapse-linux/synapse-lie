<!-- SPDX-License-Identifier: MIT -->
# R759: complete current prefill attribution and next bounded hypothesis

CPU/read-only analysis of the two completed R758 diagnostic profiles. The full
R758 model window is now closed and externally verified; normal R757 is selected
locally and R718 is retained. These instrumented durations are not unprofiled
model PP/TG or a causal comparison of the two artifacts. MTP stays paused.
[Actual model result and all contexts](Q8-CU-NORMAL-MODEL256K-R758.md).

Both maps contain all 57 reached names and 213,756 calls over 128 complete
2048-token chunks. The retained family classifier, with the existing exact
role aliases, classifies every name: zero unknown duration. Integer family and
kernel totals reconcile exactly. All signed per-kernel differences reproduce
the frozen R758 pair ledger, with zero residual. Seven deliberate accounting
corruptions are refused. No additional trace or GPU workload was launched.

| Selected control family | Kernel ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
| routed experts and preparation | 373.752898 | 25.2231% | 288 |
| attention and indexer | 310.901588 | 20.9815% | 143.15625 |
| dense Q8/F16 matrix projection | 304.742149 | 20.5659% | 218 |
| HC projection and mixing | 304.498070 | 20.5494% | 292 |
| GDN and PLE recurrent state | 121.199514 | 8.1793% | 257 |
| Q8 and small dense projection | 50.054555 | 3.3780% | 84.90625 |
| normalization | 5.237000 | 0.3534% | 17.90625 |
| Q8 activation quantization | 5.040407 | 0.3402% | 25 |
| expert router | 3.154047 | 0.2129% | 48 |
| activation and casts | 1.351203 | 0.0912% | 4 |
| expert counts and combine | 0.809593 | 0.0546% | 49 |
| embedding | 0.573978 | 0.0387% | 1 |
| runtime buffer operations | 0.471872 | 0.0318% | 242 |

The classification closes the previously unexpanded 5.43% after the top twenty
names. The family table does not price every family's physical traffic and is
not a bandwidth-bound verdict. The checkpoint's Q2 label is not a tensor type.
All families remain open against the approximately 2300 PP / 37 ordinary-AR
objective; the current small Q8 decode benefit is separately being delivered.

## Avoid repeating qualified negatives

The current HC-down operator still costs 87.973952 ms/chunk over 96 calls,
5.9370% of prefill kernel time. Its original F16 tensor is M320/K10240; rows
2048, scale 0.25, SiLU, separate F32/F16 stores and two ordered K16/F32 chains.
The complete current normal image is exactly the image in the retained ISA
audit: 3652 function bytes, 598 static instruction packets, 138 used VGPR,
248 descriptor-reserved VGPR, 50,688 LDS bytes and zero scratch/spills. The
whole-image hash is bound to the R757 normal artifact and R718 native images.
This is not a new runtime HC module capture or occupancy measurement.

Historical results retain their actual scope:

- [BK128](HC-DOWN-STAGE128.md): numerical GPU qualification passed, complete
  operator latency worsened 22.279%, 0/12 faster pairs.
- [Packed wider tile R680](HC-DOWN-PACKED-R680.md): complete outputs passed;
  latency worsened 6.089% versus native and 5.138% versus the matched control.
- [Complete-tile output R683/R685](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md): the
  isolated positive did not transfer to the model. Aligned model loans match
  the later negative component envelope. Do not repeat that path unchanged.
- [SSM CU R750](SSM-CU-MODE-COMPONENT-R750.md): complete correctness passed;
  complete operator latency worsened 3.995%. It stays OFF.

## Price the proposed stage before implementing it

The HC-down unique operand lower bound is 52,428,800 bytes/operator, including
both output representations. CTA reuse makes logical source requests larger;
neither number is measured DRAM traffic.

| K stage | Stages | Barriers/CTA | LDS bytes | Prefetched vector slots/thread | Logical source operand bytes/operator |
|---|---:|---:|---:|---:|---:|
| selected 256 | 40 | 81 | 50688 | 12 | 629145600 |
| proposed 160 | 64 | 129 | 32256 | 8 | 671088640 |
| historical 128 | 80 | 161 | 26112 | 6 | 629145600 |

At BK160, 32 token rows times 20 packets do not divide 256 threads. The
canonical loader reads 128 extra clamped B packets per stage, although it
correctly suppresses their LDS stores. This adds 6.6667% logical operand
requests. BK160 is left unimplemented rather than justified only by reduced
LDS/registers. No physical bandwidth or occupancy conclusion follows.

The distinct private preparation changed only the K16 compiler unroll hint
from2to4, keeping BK256 and the original arithmetic. Actual R763 HIP/10CTests
and R764 complete GPU qualification now close that attempt: latency+1.285531%,
candidateOFF. [Measured result](HC-DOWN-UNROLL4-COMPONENT-R764.md).
The later original-F32 HC coefficient address variant is also GPU-tested:
R76996exact pairs/737856FP64 values/graphs pass, but latency+0.886492%,OFF.
[All latest tests and timings](HC-NEXT-WEIGHTS-COMPONENT-R769.md).
[R760 source, actual CPU tests and remaining GPU gates](HC-DOWN-UNROLL4-PREPARATION-R760.md).

[Every family in both diagnostic arms](CURRENT-PREFILL-COSTS-R759-FAMILIES.csv).
[Every reached kernel in both arms](CURRENT-PREFILL-COSTS-R759-KERNELS.csv).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r759-current-prefill-costs`.
The initial read-only extractor's 8-MiB limit refused the 11.6-MB review record;
the next attempt had an embedded-script syntax error. Both failed exits and
sources remain. The final extractor transfers only hash-bound compact maps;
no frozen review, trace or numerical result was changed. Analysis peak CPU
50.5 C, with GPU visibility masked.
