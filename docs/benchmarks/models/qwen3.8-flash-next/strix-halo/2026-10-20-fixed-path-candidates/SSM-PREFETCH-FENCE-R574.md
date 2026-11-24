<!-- SPDX-License-Identifier: MIT -->
# SSM prefetch compiler-fence intake — R574

GPU-masked local preparation only. No new device execution, numerical or
performance result. The current R570first2KSSM projection costs153.688ms,
12.709%of kernel time. Existing negative tile/layout/fragment experiments stay.

The private comparison retains BM256/BN128/BK2/WM8/WN1,original Q8 decoding,
half rounding,K16 WMMA order,convolution and both CTA barriers. Only the
compiler scheduling fence after next-stage fetch is omitted in one instance.
Normal preprocessed source is exact across16legacy modes;all24selected native
device functions/fullmetadata and12host entries match the retained R568model.
Two normal/ASan/UBSan/LSan tests validate both real borrowed-pointer entries,
16shapes,304pre-enqueue refusals and32sticky failures per execution.

| Static compiler quantity | Native | Private fenced | Private unfenced |
| --- | ---: | ---: | ---: |
| VGPR | 220 | 220 | 220 |
| LDS bytes | 49152 | 49152 | 49152 |
| Scratch/spills | 0 | 0 | 0 |
| Instruction packets | 3877 | 3877 | 3877 |
| Static WMMA packets | 64 | 64 | 64 |
| K-stage CTA barrier sites | 2 | 2 | 2 |

The initial byte hash differs, but complete instruction-order comparison shows
only one scalar loop increment moving across15other instructions. All global
and LDS loads preserve relative order. The native/private ABI comparison changes
one convolution-argument load offset0x48to0x30;their160/64byte frames must not
be conflated. Lower argument count has not been measured as an improvement.

Thus the intended operand-prefetch reordering is not realized in this build.
There is no claim that the scalar scheduling difference is slow,fast or neutral;
its unmeasured variant remains private. A different source hash alone is too
weak to justify a prefetch-speed claim or automatic model selection. No GPU
window is admitted for this unfulfilled operand hypothesis. NormalR509/R520
and the MTP pause remain. The next distinct intake examines bounded original-Q8
weight addressing,with exact raw bits and true2byte alignment,not another tile.

[Receipt](../../../../../development/validation/qwen-ssm-prefetch-fence-preparation-2026-10-29.json).
