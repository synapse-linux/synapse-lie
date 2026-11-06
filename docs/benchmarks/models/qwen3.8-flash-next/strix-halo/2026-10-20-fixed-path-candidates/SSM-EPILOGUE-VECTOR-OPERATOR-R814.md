<!-- SPDX-License-Identifier: MIT -->
# SSM vector epilogue: complete GPU comparison — R814

Native parity passes. Complete operator latency is **4.596427061
to 4.600020256 ms/call (+0.078174%)**.
Candidate is faster in 3/6 measured pairs. The order strata oppose;no isolated benefit is demonstrated. Keep native selected and retain all counterevidence.
Normal R757 remains selected; no model PP/TG or task-quality result is inferred.

## Complete numerical and execution evidence

The saved R813 client uses the exact R812 private object and the selected R757
native SSM object. No numerical or host rebuild occurs in R814. Original Q8_0
codes/scales,F16 inputs/reconstruction,ordered F32 WMMA,four-tap F32 rounding,
history/tail semantics,fixed4 grid and160-byte/twelve-argument projection remain.
Only the convolution epilogue's four-vector unroll policy differs.

All 22 complete output pairs and 44 FP64 witness pairs pass, including full guards,
required stores,finite values and boundary/history/tails. Ten pairs from five
2048-row cases use the private candidate; six neighboring row counts are native
controls,not private qualification. Three changed-input graph replays,full
borrowed argument/dependency checks,and48timed complete-array checks pass.
Both actual loaded HSA modules equal their complete expected images;the
extraction sentinel is excluded from the client.

Workload,frozen independent review and driver exit0. All31
collected artifact hashes verify. A separate GPU-masked local CPU replay reads
the complete original array archive and reproduces the exact frozen review,
rehashing every artifact before and after. No benchmark,harness,model state or
numerical tolerance is changed by collection/replay.

## Matched timings and all samples

GPU events include projection/convolution and the boundary kernel. Every arm
executes three complete calls with three distinct weight banks,after24equal
conditioning calls per arm/round. Eight alternating native-first/candidate-first
pairs retain two predeclared warmups and six measured pairs. Copies,archive
writes and numerical checking are outside the timing events. These are complete
operator milliseconds,not model tok/s,physical bandwidth or measured occupancy.

| Round | Warmup | First | Native ms/call | Candidate ms/call | Latency change |
| ---: | :---: | --- | ---: | ---: | ---: |
| 0 | yes | native | 4.429245 | 4.404752 | -0.552974% |
| 1 | yes | candidate | 4.563761 | 4.558775 | -0.109269% |
| 2 | no | native | 4.607587 | 4.592041 | -0.337396% |
| 3 | no | candidate | 4.571668 | 4.599494 | +0.608662% |
| 4 | no | native | 4.622000 | 4.601000 | -0.454339% |
| 5 | no | candidate | 4.583227 | 4.609733 | +0.578322% |
| 6 | no | native | 4.605614 | 4.589174 | -0.356957% |
| 7 | no | candidate | 4.588467 | 4.608680 | +0.440514% |

Native-first mean change: -0.382976%;candidate-first:
+0.542405%. No slow sample is removed and no
minimum gain threshold is applied. [Exact sample CSV](SSM-EPILOGUE-VECTOR-OPERATOR-R814.csv).

The sign follows the declared order: all three native-first pairs favor the
candidate, while all three candidate-first pairs favor native. This is not a
context/shape envelope that a production selector could use. Preserve both
strata and the candidate as evidence; no unchanged model retry or promotion
follows from this order interaction.

The R812 static audit reduces function code19936to10316bytes and packets3551
to1719,with VGPR211/LDS49152/no-spill unchanged and SGPR23to24. Static exp/rcp
packets128to32represent the retained four-iteration loop,not reduced dynamic
math. This does not establish which hardware effect explains the measured
latency;instruction-cache behavior,stalls,occupancy and physical DRAM traffic
remain unmeasured. The prior R802 selected trace charges this leaf149.622449ms
per2048-token chunk(36calls,10.089214%of the prefill kernel sum).

## Closure and next gate

Plan `3877f37853d96b99b9c24c3a468d0f608407a91e14d07c18b85c7af7f7e99061`;strong `8cb5309ac8218cf21cdf69391d306cbd762876e47914ef655994df4c8536a7fe`;
release `71255bff34f8b98744b5c8669ec21824dab4f87a357aee21fcb01e0789dc6ad8` at `2026-11-06T17:55:49.110992+00:00`.
Sampled remote CPU/GPU peaks are 74.500/
61.000 C under the CPU100 C bound; local
complete CPU replay peaks at 91.000 C under98 C.
Two external scans verify all owned PID/start/groups absent,KFD empty,unchanged
boot/model metadata and matching registry/receipt links. Owner-waived leases
and ports remain empty;no waived check is claimed. External scans precede the
local CPU replay;no later live scan is implied. No owned GPU workload,model
request,build,installation,tuning,cleanup,normal promotion or future grant remains.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r811-ssm-epilogue-vector-preparation/`,
`r812-ssm-epilogue-vector-build/`,`r813-ssm-epilogue-vector-link/`,and
`r814-ssm-epilogue-vector-operator/`. Complete arrays,binaries and codeobjects
stay in local evidence,outside Git;compact recipes,receipts and results are kept.
