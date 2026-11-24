<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 SSM address comparison — R578

Actual GPU complete operators, exact R575/R576 objects, unchanged original
Q8 codes/scales, F16 operands, ordered WMMA, convolution/history and full160byte
kernel argument frames. This is a component result, not model PP/TG throughput.

| Variant | Matched native ms/call | Candidate ms/call | Latency change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Offset32 global | 4.819809 | 4.843995 | +0.501805% | 2/6 |
| Offset32 buffer | 4.874299 | 4.840707 | -0.689177% | 5/6 |

Each row uses its own paired native control. Do not cross-divide the controls
from the two sequential clients. Buffer AB/BA latency changes are
-0.829449%/-0.548685%; global
AB/BA changes are +0.152408%/+0.853807%.
Keep both warmups and all six measured pairs, including the unfavorable pair.
The complete captured projection+boundary cost includes buffer-resource setup;
CPU transfer, archive and oracle work are outside GPU events. Both arms receive
the same24complete conditioning calls before every event interval.

All16original integer transport cases pass at eight2byte alignment phases,
including all65536half-scale bit patterns and full code/guard bytes. Both
SSM variants pass22full paired arrays/44encoded FP64 witnesses/three changed
graph replays. Total32graph nodes/304argument values/26edges and complete
runtime-loaded images verify.71artifact hashes, exact unchanged independent
post-release CPU replay and two external owned-process/group scans pass.
KFD is empty, boot/modelstat/registry linkage verifies. All10,314,300,288raw
uncompressed bytes remain remotely in hash-verified archives.

Retain the small buffer32 benefit for shared-model prefill qualification;
do not reject it for its size. Global32 regresses and remains private OFF.
The9VGPR static reduction alone did not predict speed: both paths reduce
registers, only buffer improves the paired component mean. Neither occupancy
nor measured DRAM bandwidth/ceiling is established. NormalR509/R520 stay
unchanged until actual shared-core model/resource/AR checks pass. MTP paused.
No new precision conversion, model payload read, install/build/tuning/cleanup
or future grant. The owner waived locks; no lock/port operation is claimed.

Strong `aa1734d539b3bff9184fa489b187b7f2afd154343563108e0734619b8056f49a`; release `ab2d4051936ecebba94d9a5f36ce7bee5eac57b8325582e8fcda896e26a0abd5`.
Released `2026-10-29T16:18:35.924900+00:00`. This records completed scans, not a new
availability or reservation claim.

[All16pair samples](SSM-Q8-ADDRESS-R578-SAMPLES.csv).
[Qualification receipt](../../../../../development/validation/qwen-ssm-q8-address-component-2026-10-29.json).
