<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 depth-two prefetch screen

## Result — 2026-10-12

The Kyojin-shaped IQ2 prefetch-depth-two variant did not improve the matched
16K prefill screen and remains unpromoted. The original GLM Q2 model was run on
`.157` with the same physical 16,384-token prompt, C1/AR, context capacity
16,512, eight 2,048-token prefill calls, TG128, cache off, one repetition and
no MTP. The only binary setting changed was
`LIE_GLM53_IQ2_PREFETCH_DEPTH2` (OFF in control, ON in candidate); all four
requests completed 128 decode tokens.

| Order | Arm | PP tok/s | TG tok/s | PP ms | TG ms | First token ms | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Control A | 431.296 | 13.591 | 37,987.810 | 9,418.267 | 53,482.650 | 63,175.262 |
| 2 | Candidate A | 429.230 | 13.592 | 38,170.717 | 9,417.026 | 39,847.951 | 49,532.329 |
| 3 | Candidate B | 428.840 | 13.595 | 38,205.389 | 9,415.113 | 39,569.995 | 49,263.677 |
| 4 | Control B | 430.817 | 13.591 | 38,030.083 | 9,418.213 | 39,412.633 | 49,110.816 |
| **Elapsed aggregate** | **Control** | **431.056** | **13.591** | | | | |
| **Elapsed aggregate** | **Candidate** | **429.035** | **13.594** | | | | |

Against the matched control, the candidate changes aggregate PP by **−0.469%**
(−2.022 tok/s) and TG by **+0.023%** (+0.003 tok/s). This is a small PP
regression and a negligible decode movement, not a useful speedup. The separate
October 11 reference was 428.599 PP / 12.195 TG tok/s; this screen does not
establish a causal improvement over that baseline. It leaves the approximately
600 PP tok/s objective far away: the candidate would still need about 39.9%
more throughput at this exact point.

This was an ABBA screen with two requests per arm, not a statistical
qualification. The first control reports 53.483 s first-token latency and
63.175 s total time while its canonical prefill and decode timers are 37.988 s
and 9.418 s; the other samples have about 39.4–39.8 s first-token latency and
49.1–49.5 s total time. Preserve that discrepancy as a diagnostic. The PP
comparison uses the canonical `prefill_ns` timer; the first-token outlier does
not change the PP result. No output equality or numerical threshold was used
as a performance gate.

The Kyojin adaptation remains useful as a tested negative result: its extra
depth-two register/prefetch schedule, layered on the already-enabled compact
prefetch and IQ2 scale reuse, did not transfer into a measured whole-model PP
gain for this original-IQ2 route. Keep the option available for further
shape-specific analysis, but do not enable it by default. The next work should
return to the larger measured P1 costs in the [full Kyojin roadmap](GLM53-KYOJIN-PORT-ROADMAP.md),
especially dense Q8/I8 WMMA and DSA sparse PV, rather than spending another
screen on this same toggle.

The CPU reviewer exited 0, verified the physical-token list, cache-off geometry,
eight prefill calls, all four process exit codes and each binary identity; it
did not impose a numerical/output-ID gate. All 37 collected artifacts match
their SHA inventory. Strong closure passed, all five original locks were
released, and an external post-release check reacquired/released those locks,
found two empty process/group scans, empty KFD, free ports 8000/19880 and
unchanged model metadata. No future grant remains.

Frozen plan SHA256:
`0313efd1eeed7f9b2c474b3b7769f3b7fece7a35b4a7660e8ff93b8b38552863`.
Independent-review SHA256:
`72f32ebb8dae2d844e82d058f979a0494eaa49926c6a416d4b8b9b98ae1b87f2`.
Strong-closure SHA256:
`68bac5e7cfc25eae3452db579e82f9021444dd4fabf8959cab0950a8b034b8a5`.
Five-FD release SHA256:
`6865cd2a7f815bc83c4f250c0de3a236049f39860a5cd3ee6449ed6be616ec73`.
External post-release verification is retained with the [complete evidence](../evidence/glm53-iq2-prefetch-depth2-core16k-157-20261012-r3/).
[Structured results](../config/glm53-iq2-prefetch-depth2-core16k-157-20261012-r3-results.json).
