<!-- SPDX-License-Identifier: MIT -->
# Original-half Q8 scale transport — R438 measured negative

Keep the private scale transport outside normal selection. It passes the full
GPU numerical/graph/loaded-image gate, but both actual shapes regress in all
12measured pairs. No model caller/default, PP/AR or MTP change is admitted.
Selected R420/R421 remains the normal shared bench/server reference.

## Complete original-operand qualification

All103 complete guarded parent/private output pairs are bit-identical. Nineteen
original encoded records,76 independent FP64 witnesses,168 timed full outputs
and19 one-bit rejection controls pass. The maximum FP64 absolute deviation is
0.47426700592, accepted against the unchanged scale-aware oracle;
parent/private bits are exact. Zero/subnormal/asymmetric operands, both reached
M16384/M13312,K2560 shapes, inactive tails, immutable operands and three changed
input replays remain. No original-F32 model/task-quality claim follows.

Five actual graphs,14nodes,42raw pointer arguments and nine dependencies pass.
Both numerical functions are in the exact same complete audited vector module;
both loaded HSA storage roles match it. Original Q8_0/Q8_1 codes/scales, rounded
products, ten ordered FMA updates and the native butterfly remain unchanged.
This experiment transports an already-half scale; it does not quantize the
model or narrow F32 model weights/activations.

## Matched complete-operator timing

Three distinct weight/input banks per shape, equal eight-graph per-arm
conditioning,32three-bank graph replays/96complete calls inside each GPU event
interval. Fourteen AB/BA pairs retain the first two as declared warmups; no
slower sample is dropped. All full timed outputs match their saved references.
Copies/archive/host oracle/graph construction are excluded. This is complete
Q8 operator latency, not model PP/TG; positive delta means slower.

| M | Order | Native ms/call | Private ms/call | Latency delta | Faster pairs |
|---:|---|---:|---:|---:|---:|
| 16384 | all | 0.191830019 | 0.193126344 | +0.6758% | 0/12 |
| 16384 | AB | 0.191781862 | 0.193094956 | +0.6847% | 0/6 |
| 16384 | BA | 0.191878176 | 0.193157733 | +0.6669% | 0/6 |
| 13312 | all | 0.156866136 | 0.157767601 | +0.5747% | 0/12 |
| 13312 | AB | 0.156829228 | 0.157742394 | +0.5823% | 0/6 |
| 13312 | BA | 0.156903044 | 0.157792807 | +0.5671% | 0/6 |

Both AB and BA regress. Fewer LDS requests/allocation and two fewer VGPRs did
not produce a benefit in this scope.175to218static packets and half conversion/
publication addressing remain plausible costs, not a measured causal
attribution. Physical DRAM transactions/occupancy/clock-normalized effect are
unmeasured. This rejects the tested half-storage implementation, not every
scale-deduplication or Q8 specialization algorithm. No unchanged GPU retry or
full-model performance window follows this negative instance.

[Every warm/measured pair](Q8-COMPACT-SCALES-R438-SAMPLES.csv).
[Means/ranges and all order strata](Q8-COMPACT-SCALES-R438-TIMES.csv).

## Closure and independent replay

Run `lie-q8-compact-scales-20261027-r438`, plan SHA256
`311ff07d83ad72cc2978e9078346a11a34bf406399b3634d255b2ef947107ebb`.
Admitted2026-10-27T03:58:44.556820+00:00, supervisor115986/start47469285.
Released2026-10-27T03:58:53.845728+00:00. Fixture, frozen CPU review, keeper/SSH/driver,
external checker and separate post-release full-array CPU replay all exit0.

Strong SHA256 `4f52b3384a627dd9f3f711ad0903669fee2fc1b352a6845fd9976bdb0208ca5d`.
Release SHA256 `6383aedf28f77c8ba5c52f52b0e536d4b7415095a8c35952a7b8a70e7115a81f`.

All26inventory hashes verify:25metadata/code files locally and the complete
719,534,664-byte gzip remotely. Raw SHA256
`11b35c90c13910e85c1318bc01178a3cf01f6d21b88c780dd548dbdd53ea6714`.
Uncompressed layout793,509,064bytes. The independent
GPU-masked CPU replay rehashes every artifact, rereads every full array/proof
and exactly reproduces the frozen review. Raw arrays remain remote without
a second local copy. Both owned PID/start/group scans are empty, KFD empty,
boot/model metadata unchanged and registry tail matches release. Observed
CPU/GPU peaks71.000/51.000C. Leases=[]/owner-waived-five-fds;
no waived-lock operation or future grant. Both tool sessions are terminal.

Normal bench/server/archive hashes remain exact. Broader Q8/HC, original-F32/
task-quality, serving/concurrency and2300PP/37AR remain open. MTP stays paused.
Next audit the actual static extra instructions before choosing a distinct
original-F32 scale-delivery or larger fixed-path axis; do not infer a physical
bandwidth ceiling from logical bytes/time.

[Frozen protocol](Q8-COMPACT-SCALES-R438-PLAN.md).
[Complete receipt](../../../../../development/validation/qwen-q8-compact-scales-component-2026-10-27.json).
