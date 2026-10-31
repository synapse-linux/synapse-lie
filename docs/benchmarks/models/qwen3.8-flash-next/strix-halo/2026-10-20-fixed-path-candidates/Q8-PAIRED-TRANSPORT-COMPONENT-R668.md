<!-- SPDX-License-Identifier: MIT -->
# R668: complete current-Q8 paired LDS GPU test

The complete numerical/graph/image gate passes. Neither reached shape has
a supported latency benefit;the private variant remains OFF. No unchanged
model retry or normal selection follows. This tests operator milliseconds,
not original-model PP/TG or task quality.

| M, K2560 | Current native ms/call | Paired LDS ms/call | Latency change | Faster pairs |
|---:|---:|---:|---:|---:|
| 16384 | 0.191551685 | 0.191663727 | +0.058492% | 2/12 |
| 13312 | 0.156865606 | 0.157053412 | +0.119725% | 5/12 |

| M | Native-first latency change | Candidate-first latency change |
|---:|---:|---:|
| 16384 | +0.054261% | +0.062724% |
| 13312 | -0.031708% | +0.271457% |

All28pairs,including four declared warmups and every slower/faster pair,
are preserved. M13312 native-first has a small favorable sign while the
reverse order is unfavorable;it is not a qualified shape-specific gain.
There is no minimum gain threshold or timing-fitted context cutoff.
Three distinct original-Q8 banks,8equal conditioning graph replays per
arm,32three-bank timed graph replays/96complete calls per arm. Copies,
archive,oracles and graph construction are outside the GPU event interval.
No particular occupancy/cache/bandwidth cause or statistical significance
is inferred from these small observed costs.

## Actual execution and correctness

The exact audited R667 numerical object is linked without recompilation.
All96current native functions/full metadata are preserved;the complete
97-function module is byte-verified inside the executable and in both
actually loaded storage roles. The actual graphs bind5graphs/14nodes,
nine edges and42original pointer values. Both entries use64threads and
one output row/CTA. Original Q8_0/Q8_1 values,DP4A,rounded F32 products,
ten ordered FMA updates,butterfly,one barrier and2560LDSbytes remain.
Only product/scale LDS layout differs. No new precision narrowing occurs.

All103complete output pairs,19encoded operand cases,76independent FP64
witnesses,168timed full-array checks,guards/tails,21invalid bindings and
three changed-input graph replays pass. Wrong-output controls still fail.
These are synthetic original-format operator checks,not a model-quality
qualification. The smaller154-packet/35VGPR static body does not prove a
speedup over175packets/36VGPR;the actual complete operator is decisive.

## Collection and retirement

Masked preflight,fixture,frozen reviewer,original driver and independent
full saved CPU replay all exit0.29artifact hashes verify:28small files
are local,the complete719,534,664-byte gzip stays remote and is rehashed
before/after full CPU replay. Replay reproduces the unchanged frozen review.
Two external scans find ownedPID/start/groups absent,KFDempty,unchanged
boot/modelstat and exact registry/strong/release links. Scans precedeCPU
replay;no extra later scan or waived-lock/port operation is claimed.
Observed CPU/GPU peaks65.250/50.000C,CPUbound100C. Owner waiver:
leases=[]/ports=[];no owned GPUjob,lease,waiter,reservation or futuregrant.
No model inference,remote build/install/tuning/conversion/cleanup occurs.

Three qualifier reader CTests,60method/20fresh-state controls and the real
exit7 child test pass. Wrong numerical-object digest is refused before
linking. The original numerical/graph/timing fixture and FP64/archive
helpers remain byte-identical;only opt-in metadata/dispatch is added.

Do not rerun this unchanged instance or add a model caller. Preserve all
prior layout/scale/row/address counterevidence without vetoing the Q8
family. Continue source-priced current Q8/HC fixed-path delivery analysis
for a distinct byte/work reduction. Normal R654 remains selected;MTP
optimization stays paused;the2300PP/37ordinaryAR objective remains open.

Plan `83d9a5400f8fd703a6439e89aac4fcce41902bd1762bdf5b3ee1e8f2a32cda58`.
Strong `bf3a434b9eb173eea2a0102cb805b2a931723cace00cfdc1e78fdcf4b6a1b2a7`.
Release `3e304f7fac6a979e8af046197fdde3c4e9d2fe4f7f74ffe05e514f9d0283de35` at `2026-10-31T16:51:48.278628+00:00`.

[Every warmup and measured sample](Q8-PAIRED-TRANSPORT-COMPONENT-R668-SAMPLES.csv).
[Source,actual CPU tests and ISA](Q8-PAIRED-TRANSPORT-PREPARATION-R667.md).
[Current complete phase attribution](CURRENT-PHASE-COSTS-R663.md).
