<!-- SPDX-License-Identifier: MIT -->
# R626: actual HC-down raw-buffer GPU result

**Full numerical qualification passes; the candidate is slower and stays private OFF.**
R625 static instruction reductions do not become a speed claim. R623's separately qualified SSM prefill improvement is unaffected and remains accepted for normal shared-core delivery.

| Complete operator | Mean ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|
| Native current fixed surface | 0.727548076 | Reference | — |
| Original F16 raw-buffer128 candidate | 0.760330054 | +4.505816% | 0/12 |

No original-model inference, PP/TG throughput or decode speed is measured. This variant changes only operand addressing at M320/K10240/T2048,64x32/BK256/NBUF1,eight wave32/256threads. Same F16 bits,ordered K16 FP32 chains,scale0.25,SiLU,F32 then RN-half,both stores and all barriers. No new quantization or precision narrowing.

## Actual qualification and closure

One actual GPU fixture and frozen independent review exit0.120 complete array pairs pass(104selected-shape/16separately labelled native fallback),216FP64 witnesses,guards/immutable operands,36deliberate one-bit defects rejected,168timed complete arrays and three changed-input graph replays. Eight actual graph nodes bind32explicit pointer arguments and five edges. Parent and candidate are distinct symbols in the same exact captured loaded module; no runtime capture of the generic fallback module is claimed.

All33artifact hashes verify(32local plus the remotely retained complete raw archive). An independently executed GPU-masked CPU replay consumes every saved array and exactly reproduces the frozen review. Two external scans verify owned PID/start/groups absent,KFDempty,model-stat/boot/registry/strong/release links. These scans precede the CPU replay; no extra scan is claimed. Leases=[]/ports=[] are owner-waived,not checks performed.

## Every timing pair

Three distinct W/Xbanks,48complete calls per event,500ms equal idle and64three-bank graph replays(192calls) per arm outside events. Two declared warmup pairs remain visible and are excluded from the12measured-pair means. No slow sample is discarded.

| Round | Warmup | First | Native ms/call | Candidate ms/call | Latency change |
|---:|---|---|---:|---:|---:|
| 0 | yes | native | 0.704297067 | 0.729393165 | +3.563283% |
| 1 | yes | candidate | 0.720097621 | 0.759604056 | +5.486261% |
| 2 | no | native | 0.720104217 | 0.765316485 | +6.278573% |
| 3 | no | candidate | 0.723735015 | 0.745021183 | +2.941155% |
| 4 | no | native | 0.735162973 | 0.767218908 | +4.360385% |
| 5 | no | candidate | 0.718935092 | 0.761846462 | +5.968741% |
| 6 | no | native | 0.733345588 | 0.749232690 | +2.166387% |
| 7 | no | candidate | 0.732349715 | 0.766515573 | +4.665238% |
| 8 | no | native | 0.725015004 | 0.774849573 | +6.873591% |
| 9 | no | candidate | 0.718971729 | 0.753853400 | +4.851605% |
| 10 | no | native | 0.722999971 | 0.755616665 | +4.511299% |
| 11 | no | candidate | 0.733153104 | 0.758517504 | +3.459632% |
| 12 | no | native | 0.737267177 | 0.746641079 | +1.271439% |
| 13 | no | candidate | 0.729537327 | 0.779331127 | +6.825394% |

[Every raw event and normalized sample](HC-DOWN-BUFFER-COMPONENT-R626-SAMPLES.csv).

Native-first: 0.728982488to0.759812567ms/call(+4.229193%).
Candidate-first: 0.726113664to0.760847542ms/call(+4.783532%).

## Decision and scope limits

The raw-buffer candidate loses in every measured pair and both orders,so no unchanged model benchmark or default promotion follows. Static packets598to577 and usedVGPR138to126 did not improve runtime;reservedVGPR remains248,SGPR rises17to25,LDS50688/scratch0 stay unchanged. This result does not identify cache,instruction-latency or occupancy cause and does not veto raw buffers in other operators or shapes.

CPU/GPU peaks77.375/45.000C;CPU limit100C. Strong `abc5cb646c74ae63c5b2823581774e62801e2fcf0e5650e9bce33b8e5ff408bb`;release `8d34fa1207972754e5b64342e78292e0548579d00bf29ba7cfa2c9ed3ac45c2b` at`2026-10-30T18:22:44.768818+00:00`. No own GPUjob or futuregrant remains.

Deliver the accepted R623 ordinary-prefill LDS layout through the normal shared C17/kernel-plan/source/build path,retaining current control/numerics and unsupported-shape fallback;MTP paused. Reprice the next measured hotspot after delivery.

[Actual result receipt](../../../../../development/validation/qwen-hc-down-buffer-component-r626-2026-10-30.json).
[CPU/preparation checkpoint and unchanged numerical object](HC-DOWN-BUFFER-QUALIFIER-R626-PREPARATION.md).

- [Collected hashes, actual exits and external verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/verification.json).
- [Exact full saved-array CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/remote-full-array-replay.json).
- [Frozen actual reviewer result](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/lie-hc-down-buffer-20261030-r626/independent-review.json).
