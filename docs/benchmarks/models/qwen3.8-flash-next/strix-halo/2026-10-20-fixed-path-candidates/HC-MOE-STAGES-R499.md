<!-- SPDX-License-Identifier: MIT -->
# Selected HC MoE issued-work intervals — R499

Full synthetic qualification and exact saved-array replay pass. The timer and instrument-perturbation bounds qualify these wave intervals. Normal R482, the model caller, MTP pause and selected PP/TG remain unchanged. This is neither a new model benchmark nor a production optimization admission.

## Qualified intervals

All six measured2048-row rounds are pooled; both warmup rounds and all other rows/graph records remain saved. The first four phases pool98,304wave samples each. Only wave0 performs the final fold, so that row pools12,288samples. Times overlap across waves/CTAs and include existing barrier waits: do not add them into operator/model latency, traffic or stall attribution. No durable-store completion is measured.

| Issued-work phase | Median us | P95 us | Max us | Samples |
|---|---:|---:|---:|---:|
| Gate/injection prep + routed/shared experts + barrier | 47.931069 | 59.593227 | 79.150386 | 98304 |
| Residual + norm partials + barrier | 21.080052 | 30.337642 | 37.791804 | 98304 |
| Scale + normalized half/LDS + barrier | 11.982767 | 21.801423 | 33.022743 | 98304 |
| Next-injection dots/wave partials + barrier | 14.948402 | 24.927362 | 49.654343 | 98304 |
| Final fold/store issue, wave0 only | 1.001904 | 2.284340 | 11.822463 | 12288 |

The first phase is the largest observed interval. This narrows the next source investigation to expert accumulation/preparation, without proving whether its cost is loads, arithmetic, dependencies or waiting. [Every wave-position distribution](HC-MOE-STAGES-R499-WAVES.csv) is retained; none is discarded.

## Instrument validity and the next control

Complete-operator control 1.794241667 ms/call versus marked 1.717646162 ms/call; signed instrument delta -4.268963%. All six signs are negative; individual changes remain within the predeclared10% bound, aggregate within5%. This apparent speedup is an instrumentation observation, not an admitted product gain.

The independent affine-composition oracle verifies512clock checksums. All six long-minus-short slopes qualify; maximum rate discrepancy 0.405113%, against the predeclared10% bound. Reported wall-clock rate is 99810kHz; one tick is 0.010019036us. Event differences fit the host envelope.

Current marked ISA has six timer reads/six64-bit stamp stores and98more static packets. Other instruction selections also differ; this does not identify a runtime cause. First test a separate clock-free compiler-boundary control before attributing the negative instrument delta to scheduling or carrying it into the model. Do not promote timestamp writes as an optimization. Independently, the expert-preparation phase remains the largest source interval to examine.

## Numerical, binding and closure evidence

All96complete F32/F16 array pairs match the selected parent, including two in-place continuations. Independent first-continuation FP64 witnesses cover737,856values over three rows in each of12encoded cases. Zero/asymmetric/tail inputs, guards, negative bit controls and32timed full-output checks pass. Three changed-input graph replays retain both continuations. All32timestamp spans, unused tails and guards pass; zero-resolution intervals would remain reported rather than silently treated as useful zero-cost work.

Two actual graph nodes bind all33argument values: original16in the control, original16plus the marker pointer in the candidate. All23pointer values, allowed INJECT/NEXT alias, distinct functions and actual256thread geometry pass. The whole loaded13-function HSA image matches after timed work; its calibration function is co-resident, and all calibration outputs are independently checked. Private metadata does not establish achieved occupancy.

The frozen keeper, numerical fixture and independent review exit0. Full remote GPU-masked CPU replay is identical, with the complete raw archive hash checked before/after. All34inventory hashes verify:33local metadata/code/timestamp files and one remote raw archive. Raw arrays remain remote and are not copied locally. Thirteen CTest cases, untraced ASan/UBSan/LSan with leak detection, the additional image-reader negative controls and all immutable source/image fingerprints pass. No dtype narrowing, requantization or model payload mutation/hash occurs.

Plan `fc54d8e86123483e74efd6d47df7ff5523a0c54f3b71b831136f0564fb59e33e`. Admitted `2026-10-28T01:09:57.509606+00:00`, supervisor 132042/start55096076; released `2026-10-28T01:10:28.293708+00:00`. CPU/GPU peaks 84.375/43.000C. Strong `34cf966e0966df6a8fc00f92e46b446b4b4c31105e5bc3c272455a913a5e12fb`; release `30892e4be97ff863cf747a32cd299838d2239623ca8f3940878583e92d52904b`.

Two independent external scans find owned PID/start/groups absent and KFD empty. Boot/model-stat/registry receipts match. Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were not assigned or checked. No owned job, transfer, waiter, reservation or future grant remains. P05 and2300PP/37ordinaryAR remain open.

[Full sources, samples and receipts](../../../../../development/validation/qwen-hc-moe-stages-component-2026-10-28.json).
