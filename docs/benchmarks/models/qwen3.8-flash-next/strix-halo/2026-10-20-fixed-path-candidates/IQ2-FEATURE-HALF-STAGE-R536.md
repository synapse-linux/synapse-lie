<!-- SPDX-License-Identifier: MIT -->
# IQ2 producer-side rounded operands — R536

Status: `NEGATIVE_KEEP_R509`. The original frozen four-case workload, independent review,
full saved-array CPU replay and external owned-process retirement pass. This is
complete-operator evidence over captured mixed routes with synthetic operands;
no model inference, new PP/TG, task-quality result or normal default change.
R509 remains selected and MTP optimization stays paused.

## Measured complete operator

Both arms retain the selected BN128 feature-wide body and original BN64 tails.
Only candidate rounded scale/packed-half reconstruction moves to the existing
producer and is published once for replicated consumers. Original decoded IQ2,
rounded F16 operands, K16/F32/SwiGLU order, activation layout and barriers stay.
48 distinct weight banks and the captured wide-before-tail route remain. Eight
balanced AB/BA rounds retain two declared warm and six measured pairs, with two
conditioning passes and three eager complete48-operator passes per arm.
Preparation, array writes and CPU oracles remain outside the timing scope.

| Gather | Control ms | Candidate ms | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| gather0 | 221.634261 | 239.584873 | +8.099204% | 0/6 |
| gather1 | 222.311270 | 240.300908 | +8.092094% | 0/6 |

[Every warm and measured sample](IQ2-FEATURE-HALF-STAGE-R536-SAMPLES.csv).
These are operator milliseconds, not model tokens/s. No observation is dropped
and no arbitrary minimum-gain threshold is applied.

## Independent numerical, graph and image gates

870 complete output/reference pairs, 3264 independently encoded FP64 witnesses,
six changed-input graph replays and 42 invalid enqueues preserving output pass.
Two actual graphs bind 384 nodes, 4608 argument values and 382 edges. All three
whole runtime images match exact objects in every process. Both wide arms keep
128features/grid.x5/256threads; unchanged BN64 tails keep grid.x10. The original
numerical and timing oracles remain unchanged. The distinct half-stage protocol
rejects older output-ownership data. Frozen review0 and identical CPU replay0
verify 150 hashes before/after replay. Raw arrays remain
hashed on .157; metadata and images are collected locally.

## Separate profile attribution

Signed candidate minus control milliseconds; complete wide+tail kernel sums and
inter-kernel gaps close the profiled span. These intrusive one-pass profiles
are separate from balanced eager timing and establish no throughput speed.

| Profile | Wide delta ms | Tail delta ms | Gap delta ms | Span delta ms | Residual ns |
|---|---:|---:|---:|---:|---:|
| profile0 | +20.395434 | -3.247519 | -1.303017 | +15.844898 | 0 |
| profile1 | +19.999641 | -2.901920 | -1.270021 | +15.827700 | 0 |

Static reconstruction permutes96to48 and packed-half FMAs64to32 are paid with
LDS34944to49280bytes and more requested LDS traffic. VGPR232/SGPR36, zero
scratch/spills, WMMA64 and barrier18sites stay. The result does not establish an
occupancy, physical-traffic, bandwidth or clock cause.

## Scope and closure

Run `lie-q2-iq2-feature-half-stage-20261028-r536`, plan `7b1cabe3002fab7fe958c31e5c168217dfc86adf604799e5acfc761fec7dc637`. Four original cases,
masked preflight, keeper, frozen review and CPU replay exit0. All raw/current
metadata identities verify. Two external owned PID/start/group scans are empty,
KFD empty, boot/model-stat/registry receipts match. CPU100C bound; keeper-observed
thermal peaks: `{"amdgpu/temp1_input": 78.0, "k10temp/temp1_input": 85.125}`. No port was assigned or
checked. `leases=[]`, `owner-waived-five-fds`; no waived-lock operation claimed.
No remote build/install/tuning, model payload hash/copy, foreign cleanup or
future grant. Strong `169f5296d3feea06aa2c725be1dbadbea3ac748a35b1e460fdd76534d04e6a29`; release `61cd97513f2fe0632a3c325162ef2a9b6248b5e86f5627fe0c14b300b81d77b3`.

The external verifier ran after GPU closure and before independent CPU replay;
no additional post-replay scan is claimed. Selected bench/server/captured hashes
remain exact. Broader P02 and 2300PP/37AR goals remain open. Only a useful
qualified component proceeds to shared-model admission and matched
PP2048/chunk2048/TG128 corpus walks; this private result cannot set a default.
