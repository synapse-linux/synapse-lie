<!-- SPDX-License-Identifier: MIT -->
# R652: actual current-model SSM fixed-grid comparison

Matched original-model PP improves in both order pairs;retain the small benefit for full-context qualification before normal delivery. Normal R648 remains selected;MTP optimization paused.

| Context | Native PP | Fixed4 PP | Change | Native AR | Fixed4 AR |
|---|---:|---:|---:|---:|---:|
| 2K | 1707.180 | 1717.468 | +0.6026% | 27.7158 | 27.7469 |
| 4K | 1603.697 | 1608.506 | +0.2999% | 27.7344 | 27.7646 |
| 6K | 1577.329 | 1581.571 | +0.2689% | 27.7738 | 27.7507 |
| 8K | 1571.678 | 1578.448 | +0.4307% | 27.7513 | 27.7349 |

Rates are tok/s. Complete unprofiled aggregate PP:
**1613.185551 -> 1619.587811 (+0.396871%)**.
Whole-curve AB/BA paired changes:+0.382567%/+0.411183%.
Ordinary AR:27.743810 -> 27.749303;
this is an unchanged-dispatch guard,not an isolated decode effect.

## Actual tests and protocol

Eight original-model commands,two masked preflights and independent frozen
review all exit0. All148artifact hashes,exact unchanged saved-review CPU replay
and two external retirement scans pass. Six unprofiled walks include two
predeclared process warmups and four ABBA measured walks. Every24sample,
all full physical-input/output-ID vectors,all signs and both orders remain.
No sample or warmup is silently dropped from the published sample inventory.
The two warmups are excluded from performance means as frozen beforehand.

PP2048/chunk2048/TG128,C1 ordinary AR/noMTP;physical2K/4K/6K/8K frontiers,
capacity262273/Yarn2,RAM0/liveOFF/SSD0,temporary core snapshots/restoreauto.
The two diagnostic8K/TG1rocprof requests are separate from throughput means.

Both arms use the same executable and37complete GPU images. The current normal
HC panel remains enabled:96packs and600MiB mirrors per model,376 HC consumers
per diagnostic profile. Actual new SSM launches are0/144 OFF/ON;ordinary decode
contains neither targetSSMkernel. Non-target counts/geometry,complete loaded
combined images,unchanged original weight storage and zero payload copies pass.

Thirty focused CPU/ASan/UBSan tests and208 method refusals precede admission.
The real model dispatcher uses the shared C17 exact-shape/disjoint-span owner;
other shapes/tails/decode retain native fallback. Candidate failure is sticky.
All existing full GPU functions/metadata and36other images remain exact;
the newSSMfunction/fullmetadata match the R651GPU-qualified operator. No new
precision conversion or model mutation. R651's separate -2.765112%operator
latency remains component evidence;it is not substituted for this model result.

## Timing attribution and limits

The signed profiled SSM difference is-12.308070ms,
kernel-sum difference-12.788116ms and span difference
-13.479773ms;the exact signed interval ledger closes.
[Full diagnostic ledger](SSM-GRID4-FIXED-MODEL8K-R652-PROFILE.json). [Family/kernel stage intake](SSM-GRID4-FIXED-MODEL8K-R652-STAGES.md). Profile timing is not throughput,
and no cache/occupancy/bandwidth cause or model quality is established.

Run the exact private comparison through256K with all signed context/order samples before any context-specific or normal-default decision. No gain floor or fitted context cutoff. The2300PP/37ordinaryAR
objective remains open. No MTP,HTTP or Terminal Bench quality result is claimed.

## Closure

PlanSHA256 `bfff6f6867a251e232e26e7eefc86d6e6171d35edb7e0e537c9062bbe04fa98d`.
StrongSHA256 `f78222f2294ca212937cf4de75c62bb49fdc7e01603e77c8f822b3c98586edd1`.
ReleaseSHA256 `c1ba20564eeb5d1973ef08f05753bf26209b6007c97ba0589beedc6d9a9de25c` at `2026-10-31T10:16:13.059490+00:00`.
Two external scans verify ownedPID/start/groups absent,KFDempty,unchanged
boot/modelstat and exact registry release tail. Scans precede CPUreplay;
no later fresh scan,portavailability,peer notice or waived lock action claimed.
Owner-waivedleases=[]/ports=[];no remaining owned GPUwork or futuregrant.
Observed CPUpeak79.500C,GPUpeak79.000C,no tuning.

[Every warmup/measured sample](SSM-GRID4-FIXED-MODEL8K-R652-SAMPLES.csv).
[Frozen scope](SSM-GRID4-FIXED-MODEL8K-R652-PLAN.md).
[Bound result receipt](../../../../../development/validation/qwen-ssm-grid4-fixed-model8k-r652-2026-10-31.json).
