<!-- SPDX-License-Identifier: MIT -->
# Current fixed-stage costs and HC input reuse: R844

This is CPU-only analysis of the closed R842 control profiles. It does not
alter,interrupt or interpret the still-running R843 unprofiled comparison.
All128 actual prefill chunks,213756 calls and57 reached names reconcile;
no names or duration remain unclassified. Kernel/union/gap/overlap/span
checks close exactly. These are profiled kernel milliseconds per2048
physical tokens,not model PP rates or production bandwidth limits.

| Context | Routed/preparation ms | Dense Q8/F16 ms | HC ms | Attention/indexer ms | All kernels ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 375.824 | 298.691 | 303.641 | 44.396 | 1208.599 |
| 8192 | 378.142 | 296.932 | 303.708 | 138.597 | 1305.890 |
| 32768 | 373.764 | 304.458 | 306.041 | 210.579 | 1382.681 |
| 65536 | 372.974 | 303.904 | 304.940 | 250.499 | 1420.298 |
| 131072 | 374.490 | 304.889 | 306.331 | 320.014 | 1494.082 |
| 262144 | 390.634 | 319.680 | 310.443 | 452.528 | 1668.038 |

The fixed base cost remains large at2K. Context-dependent attention and
indexer growth is a different problem. All13 families,all kernels and
all128 context cells are retained in the local CSVs;the smaller explicit
GDN/PLE,small dense,normalization,cast,router and runtime rows are not
hidden in Other. The separate8K/TG4 profile also prices every AR family
per four actual forwards;it is not an unprofiled decode t/s result.

| Reached operator | Used VGPR | LDS bytes | Scratch bytes | Kernarg bytes | Threads | Static instruction packets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HC-down | 138 | 50688 | 0 | 32 | 256 | 598 |
| SSM-input | 211 | 49152 | 0 | 160 | 256 | 3551 |
| HC-up-mix | 256 | 24576 | 0 | 328 | 512 | 3718 |

Each row binds the exact module SHA256,selected metadata block,actual
trace name and complete ELF function bytes. Disassembly includes all
return blocks and excludes trailing padding. Thirteen negative controls
reject wrong targets,symbols,resources,instruction bytes and unknown
families. This is a focused three-operator static audit,not a complete
model specialization-depth,physical occupancy or DRAM measurement.
The HC-up/mix function already uses256VGPR;more prefetch is not assumed
free. Register counts alone do not establish latency or occupancy.

SSM-input uses original Q8_0 codes/scales,existing F16 operand rounding
and F32 accumulation/convolution. Its72 original matrices contain
1,604,321,280 logical stored bytes. The3,019,898,880-byte expanded-F16
idea is already the R57 negative;it is not a new proposal or a reason
to narrow original F32 values. HC-down weights/inputs are originally
F16,with the existing ordered F32 chains,scale0.25,SiLU and both outputs.

## Distinct proposal: retain the B tile across two feature panels

Native HC-down is M320/K10240/T2048,BM64/BN32/BK256,grid5x64,256threads.
There are96 such calls per prefill chunk. Original unique W,X and both
output spans are6,553,600 +41,943,040 +3,932,160 =52,428,800bytes per
call. The older52,428,800-byte budget already included outputs;this
audit does not mislabel that difference as a model or kernel bug.

A paired-feature-panel hypothesis keeps BM64/BN32/BK256 and uses
three groups with2/2/1 valid panels. Each group retains the same B
tile while processing two original64-feature panels. Exact enumeration
covers every original5x64 output tile once,with no phantom sixth panel.
Logical A requests stay419,430,400bytes;logical B requests would fall
from209,715,200 to125,829,120bytes. This saves83,886,080 source-request
bytes,13.3333% of logical reads,with no new weight mirror. These are
source requests,not observed DRAM traffic or a predicted speedup.

This differs from the failed R497160x64/BK128 geometry. It retains the
native stage and per-panel shape,and changes B residency across panels.
Extra accumulators,barriers,longer CTAs and reduced grid parallelism
are unresolved costs. No HIP candidate has been compiled,selected,
launched or admitted by this record. The next implementation must prove
resource/ABI bounds,original arithmetic,full encoded arrays/FP64 witnesses,
tail/guard/changed-graph behavior and complete-operator timing before
a model comparison. R57/R106/R616/R497/R769 unchanged retries remain
excluded,without treating their mechanisms as permanent vetoes.

R843 continues under its original keeper. Normal R757 remains selected;
MTP optimization is paused. No new GPU scope,build,model payload hash,
format change,hardware tuning,quality claim or future grant. The initial
CPU path-variable publication failure is retained separately;the corrected
analysis and independent table/tile checks pass.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r844-current-stage-and-HC-reuse-audit/` contains bound inputs,tables,
static counts,private raw disassembly,all13negatives and exact byte price.
