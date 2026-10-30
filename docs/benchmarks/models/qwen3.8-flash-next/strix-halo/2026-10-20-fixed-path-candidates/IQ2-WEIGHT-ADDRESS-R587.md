<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 address delivery — R587

Exact R582global32/buffer32 numerical objects with unchanged BN128control
and BN64tails. Original66-byte IQ2values,K16/WMMA/F32/SwiGLU,activation,
masks/row order and barriers stay. No new quantization or precision narrowing.
The scalar64-bit expert base and bounded32-bit offsets change address delivery only.

| Address mode | Gather | Native ms | Candidate ms | Latency change | Faster pairs | AB change | BA change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| global32 | gather0 | 222.149774 | 221.816999 | -0.149798% | 5/6 | -0.200498% | -0.099101% |
| global32 | gather1 | 222.098819 | 221.961776 | -0.061703% | 4/6 | +0.047742% | -0.170947% |
| buffer32 | gather0 | 222.818907 | 226.145075 | +1.492768% | 0/6 | +1.666346% | +1.319696% |
| buffer32 | gather1 | 222.370938 | 225.993741 | +1.629171% | 0/6 | +1.720525% | +1.538003% |

Each observation is the complete48mixed-operator/96kernel eager stream-sync
latency with separate banks,including unchanged tails. Two conditioning
passes and three repeats/arm;retain two declared warm and six measured
balanced AB/BApairs. These are operator milliseconds,not model tokens/s.
[All32warm/measured pairs](IQ2-WEIGHT-ADDRESS-R587-SAMPLES.csv). No gain floor.

## Full qualification

24raw guarded records observe every original scale/code group across eight
even alignments/three readers and all65536half-scale bit patterns. Four
complete mixed cases retain1740full output/reference pairs,6528encoded FP64
witnesses,12changed-input graph replays and84invalid enqueues. Actual four
graphs bind768nodes/9216arguments/764edges. All complete loaded images match.
Original full numerical/graph/timing readers are unchanged. Separate profiles
check each192kernel pass and exactly close wide+tail+gap/span deltas.
Profiles are not throughput samples;no measured DRAM/occupancy cause is claimed.

## Decisions

- global32: `MIXED_COMPONENT_RETAINED_PRIVATE_ONLY`. Both gather/order strata remain explicit.
- buffer32: `COMPONENT_REGRESSION_PRIVATE_OFF`. Both gather/order strata remain explicit.

A component positive requires a later shared-model caller and matched
PP2048/chunk2048/TG128 qualification. No private result selects a product.
NormalR584stays selected;MTPpaused,no new model-quality/PP/TG claim.

All9commands/frozen review/keeper exit0,360hashes and exact full saved-array CPUreplay pass.
Five full compressed raw archives remain hash-verified on .157;metadata is
collected locally,no local raw-array-copy claim. Two external owned PID/start/
group scans,KFD/boot/modelstat/registry linkage pass before CPUreplay.
No additional post-replay external scan is claimed. Leases=[]under owner
waiver,no lock/port operation or futuregrant. No remote build/install/
tuning/foreign cleanup or model payload access. CPU100C.
Thermal peaks: `{"amdgpu/temp1_input": 78.0, "k10temp/temp1_input": 82.375}`.
Strong`b86de386ff928b7c9816a340bac0118fb0d9d54ed959289f8b1138fe974f67d2`;release`8022591470dc89961524ffb42d955339dde62ed0aec849446fdf88c05fdde0b0`.
