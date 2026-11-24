<!-- SPDX-License-Identifier: MIT -->
# Complete HC local-chain comparisons — R545

Decision: `MATCHED_SIGNAL_NATIVE_REGRESSION_PRIVATE`. Both complete GPU numerical scopes, frozen review,
identical saved-array CPU replay and external retirement pass. Keep the matched
geometry improvement as positive evidence; this exact configuration remains
private OFF because it does not beat selected R509. R509/R520 and MTP pause stay.
No new model PP/TG, task-quality or precision-policy claim.

## Matched complete-chain timings

| Comparison | Order | Control ms/chain | Local ms/chain | Latency change | Faster pairs |
|---|---|---:|---:|---:|---:|
| native-local | all | 3.380164 | 3.719865 | +10.049846% | 0/6 |
| native-local | AB | 3.369508 | 3.727904 | +10.636443% | 0/3 |
| native-local | BA | 3.390820 | 3.711826 | +9.466935% | 0/3 |
| matched-local | all | 3.823118 | 3.778427 | -1.168966% | 6/6 |
| matched-local | AB | 3.823009 | 3.776614 | -1.213570% | 3/3 |
| matched-local | BA | 3.823227 | 3.780240 | -1.124364% | 3/3 |

[All sixteen warm/measured samples](HC-LOCAL-CHAIN-R545-SAMPLES.csv) and
[means/ranges by comparison and order](HC-LOCAL-CHAIN-R545-TIMES.csv).
Each comparison is an independent same-process protocol with three distinct
operand/output banks,24conditioning and96timed complete chains per arm. Both
predeclared warm rounds and all six measured AB/BA pairs stay,including every
slow sample and complete timed continuation. Do not pool candidate times across
the two processes or infer a direct native-versus-matched timing edge.

Native/local compares BM256/BN128/512threads against BM128/BN64/256threads.
Matched/local compares BM128/BN64/512threads against BM128/BN64/256threads.
The latter isolates local ownership of the two original K16 chains at equal
tile geometry;both order strata improve. The former measures the complete
deliverable against the selected kernel;every pair loses. The small positive
edge is retained,not rejected for its size. It does not admit the slower whole
configuration or imply a model speedup.

## What changed and what remains unproven

The private candidate keeps separate original low/high accumulation arrays in
one wave,then the same rounded F32 sum,four ordered mix FMAs,normalization and
F32/F16 stores. Selected producer/in-place injection and down are unchanged.
Actual shared half tails,HC-gate guarded views/unused gap and outer guards stay.
R543 resources and requested-byte tradeoffs are charged:local181VGPR/18KiBLDS/
zero spills versus matched114VGPR,while the retile requests twice the native
A+Bbytes across CTAs. This scope has no internal per-stage profile;these source
budgets do not identify physical traffic,occupancy or a causal cache/LDS/stall
explanation for the observed whole-chain changes. No unmeasured ceiling.

Positive follow-up stays inside P05:price a native-footprint chain/owner layout
that retains the matched benefit without the losing retile,before a new variant.
Keep original rounding and qualify registers,actual caller and full chain. Do
not repeat R545 unchanged or run its losing configuration through a model curve.
Broader P05/2300PP/37AR objectives remain open.

## Numerical, artifact and ownership evidence

Both clients exit0;68records/544full GPU pairs/6256FP64summaries/6changed-input
replays/24invalid enqueues pass. Actual48graph nodes bind592arguments and42edges.
Cross-client complete output hashes match as well as every within-client pair.
Both whole loaded HC/down images match;the role named parent contains selected
producer and all mixers,and candidate is the unchanged down module. These names
do not mean separate variant modules. No shader is rebuilt during qualification.

All50artifacts are hash-verified before/after exact independent CPU replay;
48metadata/image artifacts are collected locally. Both raw archives remain on
.157,total20600840368compressed bytes,20900907056uncompressed
bytes. Fixture,reviewer,driver,external verifier and CPU replay exit0. Published
on2026-10-29Europe/Rome;actual admission/release timestamps below are UTC.

Plan `3ad5c0c23ec7ad6df808b8e5ba9110ce4490a96095d590e2f38294a8600298b3`,run `lie-hc-local-chain-20261028-r545`. Admission
`2026-10-28T23:00:36.919925+00:00`,release`2026-10-28T23:04:15.950919+00:00`.
Strong`64611c2727ebf078b4aeed4a4183e9eab0ddad5ba537c89d18515f070246f8ba`,release`b93f889e32f10d0b4f1d5fdba4ccfc7aa5df805d4185c6ee57f575550be9fde1`. Two frozen external
post-GPU/pre-CPU-replay scans find owned PID/start/groups and KFD absent;
boot/model-stat/registry match. No additional later scan is claimed. Peaks mC:
`{"amdgpu/temp1_input": 56000, "k10temp/temp1_input": 74625}`,CPU limit100C. No port is assigned or checked.

Leases=[]/owner-waived-five-fds,no waived-lock acquisition/release claim. No own
GPU job,waiter,reservation,future grant,model inference/payload hash/conversion,
remote build/install/tuning,foreign cleanup or MTP resumption.
