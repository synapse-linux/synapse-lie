<!-- SPDX-License-Identifier: MIT -->
# Source-priced SSM tile and K-stage ablation — R487 preparation

The current selected-R482 R483 profile prices the largest individual fixed
SSM operator at618.590ms/144calls across four2048-token chunks,12.040%of prefill.
[Exact current ranking and phase ledgers](CURRENT-PREFILL-R486.md).
This preparation has two explicit records,not an attributed two-axis speed claim:

1. Native BM256/BN128/BK2/WM8/WN1 versus BM128/BN64/BK2/WM4/WN2 changes the
   output working set. Every lane owns32accumulator floats rather than128.
2. On the identical smaller output tile,BK2versusBK4 changes only K staging.
   Native remains the external control; the smaller BK2arm is required to
   distinguish tile effects from larger K stages.

Both preserve original Q8_0 codes/scales,native F16 inputs,reconstruction,
all160ordered K16 WMMA products per output,F32 accumulation,fused four-tap
convolution,32-token boundary/history ownership and separate native boundary.
The complete native160-byte kernel ABI is retained. No scratch-reuse,compact
weight,register-A/B,striped-load,planar-mirror or new precision axis is combined.

| Arm | CTAs/2048 | K stages | Source loop CTA barriers | Logical global weight bytes | Logical input bytes | VGPR | LDS B |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 1024 | 40 | 81920 | 713031680 | 671088640 | 220 | 49152 |
| small_BK2 | 4096 | 40 | 327680 | 1426063360 | 1342177280 | 208 | 36864 |
| small_BK4 | 4096 | 20 | 163840 | 1426063360 | 1342177280 | 242 | 49152 |

These source counts are not dynamic transactions,occupancy or performance.
Both small tiles double the source global operand payload and Q8 decode work.
BK2quadruples source loop barrier instances;BK4halves that versus the matched
small-tile control,but still doubles native. This cost is explicit,not hidden
by comparing only per-CTA packets or register counts. The candidate BK4uses
242VGPR versus native220,so a larger K stage is not automatically better.
No source-work-saving or speed claim follows from these resources.

The native24complete GPU functions/full metadata match both selected R482
and the exact R483 loaded-module expectation. Two private functions are added,
with no spills/private memory,160-byte arguments and256threads. All actual
ELF function bytes are covered by the audit. Numerical CPU work is limited to
address/K-order/ownership fixtures,not CPU model forward.

Six CPU tests pass in normal and ASan/UBSan/LSan modes with leak detection
outside ptrace. The tile map covers8192unique logical coordinates and14338
valid descriptor plans across1024..8192rows. Native/private32-token raw/history
ownership and ragged tails are checked. The actual included C++ entry is
observed for both BKvalues,eight ragged row counts,304pre-enqueue refusals,
borrowed pointers,original boundary grids and both sticky-error positions.
Original C17 policy tests remain green. Local build peak79.250Cunder98C,
GPU visibility masked. No model caller/default/MTP change occurs.

The previous tile64/BK1,WM4/WN2 at the original large tile,wave16,register-A/B,
compact-Q8,B-striped and grid-grouping results keep their distinct scope.
They are not pooled as evidence for these instances. No normal admission
or speed conclusion is granted by compilation. The next stage is a complete
original-operand/FP64/changed-input/actual-graph/loaded-image qualifier and
matched native/small-BK2/small-BK4 operator timing,with all samples retained.
Only a favorable qualified operator can enter the shared model caller and
canonical PP2048/chunk2048/TG128 C1 model comparison.2300PP/37ARremain open.
