<!-- SPDX-License-Identifier: MIT -->
# Shared HC MoE wave-owned normalization — R495 complete GPU result

Selected register-even control and new wave-owned scale fold are numerically
qualified, but the candidate has **no measured operator gain**. Keep the
selected kernel and normal R482. No new model PP/TG measurement or promotion.

| Complete operator, 2048 rows | Control | Candidate | Change |
|---|---:|---:|---:|
| Mean GPU latency per call | 1.815407177 ms | 1.815697173 ms | +0.015974% |

Only2/6pairs improve;both order strata have opposite signs. All two warmup
pairs and six measured pairs remain in [the pair table](HC-MOE-WAVE-SCALE-R495-PAIRS.csv).
Equal stream-ordered input/output resets precede each arm. GPU events surround
two complete in-place continuations;copies,full-array/FP64 checks,graphs and
post-work HSA capture are outside timing. No slow samples are discarded.
This operator result is not a normal/model throughput,context-curve or AR result.

The private object has12HCfunctions,including all11selected-parent functions
unchanged. Both actual loaded code images match the audited co-resident module.
The captured one-node graphs check all16arguments per arm,11borrowed pointers,
actual256-thread geometry,gate513,hidden2560,parts3,used10,epsilon and distinct
parent/candidate functions. Metadata maximum1024is not actual launch geometry.
Three changed-input graphs each execute two in-place continuations.

96complete parent/candidate output pairs match exactly,including guards and
the F32 residual/scales/next-injection plus existing F16 publication. Independent
FP64 witnesses check737856values across36complete rows;used1/10/32,all-zero
inputs,rows16/17/95/96/127/128/2047/2048/2049 and tails remain.32timed full-array
checks match the saved second continuation. The original F32 rounding,width,
expert/reduction/injection order and all4barriers remain;no new compression,
quantization or activation narrowing.

Static VGPR91to77 and reciprocal-root packets4to1 did not produce useful
measured acceleration. They establish neither occupancy nor a bandwidth limit.
Do not retry this unchanged candidate or turn its source reduction into PP.
The shared exact source extraction remains valid;normal23HCfunction bodies/
metadata and selected R482 binaries/archive stay unchanged.

Six frontend tests plus six binding/policy/entry tests pass,including normal
and untraced ASan/UBSan/LSan with leaks enabled. Host graph-contract tests reject
84bad actual values/geometries;protocol tests reject missing/malformed graph
evidence and retain slow samples. Initial CPUrecord-placement failure(exit8)
and postrelease replay-wrapper key failure(exit1) are retained. The final
wrapper uses the unchanged frozen review's native key;it does not alter GPU
data,numerical gates,sample selection or the saved review. Exact complete-array
CPU replay succeeds and independently rehashes all29artifacts,28local plus
the full1,669,204,888-byte raw gzip retained on.157.

Driver,fixture,frozen independent review,strong closure,release,external check
and final full-array replay all exit0. CPU/GPU peaks
84.250/39.000C.
Strong `942b1ebf7c1c7f75fed5c0adaa2ca77b06ac594791f15705dbd9d5d278a067e4`;release `687a4e9c3970a48d52874038bd69aee87948bd7c8d91787f5cb61aa3e6ecda3f`.
Two external owned PID/start/group scans and KFD are empty,boot/model-stat/
registry match. Leases are waived and unoperated;ports not requested/checked.
No owned job or future grant remains.

P05 remains open:continue at the remaining projection/writeback/normalized-
consumer boundary using current HC348.333ms down and396.389ms Q8producer+mix
costs. Price actual materializations and readers before another kernel;avoid
repeating the negative HCtile and scalar-fold axes.2300PP/37ordinaryAR remain
open;MTP paused.

[Full scope,raw samples,source hashes and closure](../../../../../development/validation/qwen-hc-moe-wave-scale-component-2026-10-28.json).
