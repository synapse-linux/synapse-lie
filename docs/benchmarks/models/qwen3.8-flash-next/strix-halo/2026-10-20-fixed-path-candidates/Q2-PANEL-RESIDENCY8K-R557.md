<!-- SPDX-License-Identifier: MIT -->
# Matched original-Q2 panel residency diagnostic — R557

All24commands, frozen review, complete collection, exact independent CPU replay
and external retirement pass. This diagnostic changes no normal default.
Same R556 executable and execution path, original read-only Qwen Q2 weights,
identical physical inputs, capacity262273/YaRN2, C1 AR/noMTP,
PP2048/chunk2048/TG128, RAM0/liveOFF/SSD0. Three separate8K/TG1 profiles precede
three full-process warmups and eighteen unprofiled walks, in three balanced
ABCCBA/CBAABC/ABCCBAcycles. Six measured samples per state; no sample excluded.
Every walk contains physical2K/4K/6K/8Kfrontiers. Full256K throughput is not
requalified by an8Kdiagnostic even though the full capacity reservation remains.

Baseline allocates no mirror; resident-native and resident-panel both prepare
the same48mirrors, charge15,854,469,120bytes and retain identical owner/loan
lifetimes. Only their prefill consumer selection differs. The original codes,
scales and arithmetic are preserved. Every physical prefix/full128-ID output
vector and the separate profile first tokens pass; no task-quality/full-logit
or F32-fidelity claim follows.

## Unprofiled results

| State | Equal-token PP | AR guard | Minimum run PP | Maximum run PP |
|---|---:|---:|---:|---:|
| baseline | 1603.686549 | 27.737666 | 1602.334572 | 1605.063861 |
| resident-native | 1601.851276 | 27.736413 | 1600.430959 | 1602.695525 |
| resident-panel | 1617.891837 | 27.748533 | 1613.957664 | 1619.796052 |

| Edge | PP change | AR guard change | Positive complete-walk PP pairs |
|---|---:|---:|---:|
| baseline->resident-native | -0.114441% | -0.004518% | 0/6 |
| resident-native->resident-panel | +1.001376% | +0.043697% | 6/6 |
| baseline->resident-panel | +0.885790% | +0.039176% | 6/6 |

Decode dispatch is unchanged in all states; AR is an end-to-end guard.

| Context | Baseline PP | Resident-native PP | Resident-panel PP | Native-to-panel PP change | Positive pairs |
|---:|---:|---:|---:|---:|---:|
| 2048 | 1697.408203 | 1692.554393 | 1708.947898 | +0.968566% | 6/6 |
| 4096 | 1594.092383 | 1593.138560 | 1608.943470 | +0.992061% | 6/6 |
| 6144 | 1566.419918 | 1565.611383 | 1582.583363 | +1.084048% | 6/6 |
| 8192 | 1563.954243 | 1562.822679 | 1577.800490 | +0.958382% | 6/6 |

## All complete-walk samples

| Run | State | Measured | PP | AR |
|---|---|---|---:|---:|
| baseline-warmup | baseline | False | 1609.329542 | 27.695308 |
| resident-native-warmup | resident-native | False | 1604.713867 | 27.759972 |
| resident-panel-warmup | resident-panel | False | 1620.952100 | 27.775854 |
| baseline-e0-a | baseline | True | 1605.063861 | 27.759710 |
| resident-native-e0-a | resident-native | True | 1602.695525 | 27.758006 |
| resident-panel-e0-a | resident-panel | True | 1619.796052 | 27.724636 |
| resident-panel-e0-b | resident-panel | True | 1618.862603 | 27.766814 |
| resident-native-e0-b | resident-native | True | 1600.430959 | 27.696259 |
| baseline-e0-b | baseline | True | 1603.605274 | 27.689849 |
| resident-panel-e1-a | resident-panel | True | 1619.761417 | 27.753414 |
| resident-native-e1-a | resident-native | True | 1601.635822 | 27.749981 |
| baseline-e1-a | baseline | True | 1602.334572 | 27.783220 |
| baseline-e1-b | baseline | True | 1603.592505 | 27.777695 |
| resident-native-e1-b | resident-native | True | 1601.945565 | 27.729534 |
| resident-panel-e1-b | resident-panel | True | 1617.107185 | 27.720608 |
| baseline-e2-a | baseline | True | 1603.824811 | 27.682656 |
| resident-native-e2-a | resident-native | True | 1602.309010 | 27.742348 |
| resident-panel-e2-a | resident-panel | True | 1617.881050 | 27.724299 |
| resident-panel-e2-b | resident-panel | True | 1613.957664 | 27.801610 |
| resident-native-e2-b | resident-native | True | 1602.092683 | 27.742434 |
| baseline-e2-b | baseline | True | 1603.700612 | 27.733209 |

## Separate diagnostic attribution

| State | Pack calls | Pack ms | Down calls | Down ms | Prefill kernels ms | Prefill span ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.000000 | 192 | 596.495731 | 5113.509767 | 5142.823563 |
| resident-native | 48 | 235.718274 | 192 | 599.027905 | 5123.659645 | 5152.006197 |
| resident-panel | 48 | 236.470066 | 192 | 543.351934 | 5079.732479 | 5110.737747 |

| Edge | Down delta ms | Other kernels delta ms | Sum delta ms | Signed closure residual ns |
|---|---:|---:|---:|---:|
| baseline->resident-native | +2.532174 | +7.617704 | +10.149878 | 0 |
| resident-native->resident-panel | -55.675971 | +11.748805 | -43.927166 | 0 |
| baseline->resident-panel | -53.143797 | +19.366509 | -33.777288 | 0 |

Profiles are sequential diagnostic observations, not repeated unprofiled speed or a hardware cause/ceiling. All other normalized dispatch counts/geometries match. Full selected loaded images pass; this does not inventory every device-memory object or establish exact device high-water.

## Charged load and preparation

| Run | Load-to-ready ms | Preparation ms | Mirror bytes |
|---|---:|---:|---:|
| profile-baseline-8192 | 10951.891105 | 0.000000 | 0 |
| profile-resident-native-8192 | 11181.134258 | 426.235170 | 15854469120 |
| profile-resident-panel-8192 | 11154.909359 | 425.714570 | 15854469120 |
| baseline-warmup | 11553.479498 | 0.000000 | 0 |
| resident-native-warmup | 12118.083365 | 431.448590 | 15854469120 |
| resident-panel-warmup | 11841.549935 | 431.592673 | 15854469120 |
| baseline-e0-a | 11245.564400 | 0.000000 | 0 |
| resident-native-e0-a | 11851.914072 | 444.677261 | 15854469120 |
| resident-panel-e0-a | 12168.295226 | 448.207936 | 15854469120 |
| resident-panel-e0-b | 11711.277470 | 446.079159 | 15854469120 |
| resident-native-e0-b | 11513.679125 | 431.571892 | 15854469120 |
| baseline-e0-b | 14432.747650 | 0.000000 | 0 |
| resident-panel-e1-a | 15916.510234 | 431.394079 | 15854469120 |
| resident-native-e1-a | 14742.529562 | 431.692082 | 15854469120 |
| baseline-e1-a | 17374.999430 | 0.000000 | 0 |
| baseline-e1-b | 11969.310079 | 0.000000 | 0 |
| resident-native-e1-b | 12919.508924 | 432.008149 | 15854469120 |
| resident-panel-e1-b | 12141.480229 | 431.631837 | 15854469120 |
| baseline-e2-a | 11838.593757 | 0.000000 | 0 |
| resident-native-e2-a | 12169.612135 | 431.476628 | 15854469120 |
| resident-panel-e2-a | 11795.131976 | 450.826259 | 15854469120 |
| resident-panel-e2-b | 11704.069479 | 431.477859 | 15854469120 |
| resident-native-e2-b | 12121.197398 | 431.492433 | 15854469120 |
| baseline-e2-b | 12377.854278 | 0.000000 | 0 |

## Closure and limits

390 hashes verified; exact saved-review CPU replay,24case exits,independent review and two external owned-process/KFD scans pass. Strong `059f5d6dcb9b8aacfb9482d4bd086ed5f05adb9550d206242c24fb44320b7660`;release `fc30faa80a9e10fad1a19a85cfbca56cee7505f1ee8a9fcfd4854b53efc199d9` at `2026-10-29T05:21:36.859854+00:00`. Plan `ea19d9eb9039721deba4b553324e474d14cb3a4bc657a0b31cd39be1d2855f7f`. Leases=[] under owner-waived-five-fds;no waived-lock operation claimed. Successful close is verified;real-device fault/retry remains separate. No own GPU work/waiter/reservation/futuregrant. Normal R509/R520 stays selected;MTPpaused.

## Decision

Preserve the positive2K..8Kdelivery:net whole-walk PP+0.885790%,all six pairs
favorable,and all four context cells favorable in all six pairs. At identical
resident footprint,consumer PP+1.001376%,all six pairs favorable. Baseline to
resident-native PP-0.114441% in this short scope. Its additional preparation,
module residency and allocation are part of that control;this is not a pure
DRAM-transaction measurement or a cause verdict for the full256K R555regression.

This closes the three-state diagnostic,not normal automatic selection. A shared
phase/context/resource and lifetime policy still needs explicit qualification;
do not fit an arbitrary cutoff to old winning cells or enable panels through256K
from this8Kscope. Keep the useful component and private caller. Normal R509/R520
remains selected;MTPstays paused. No new source algorithm is vetoed by magnitude.
