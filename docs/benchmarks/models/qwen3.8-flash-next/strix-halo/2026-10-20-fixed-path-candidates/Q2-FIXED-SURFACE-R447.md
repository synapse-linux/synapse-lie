<!-- SPDX-License-Identifier: MIT -->
# Q2 fixed caller surface — R446/R447 result

R447 passes complete operator numerics and shows a small favorable aggregate
in both routing distributions. Order-conditioned means conflict. Retain both
positive aggregates and every contrary sample; the normal model remains R420.
The next step is an explicitly isolated common-model diagnostic and canonical
PP2048/chunk2048/TG128 comparison, not rejection because the gain is small.
No model tok/s improvement or stable routing/context selector is established.

## Measured complete operator

| Distribution | Order | Native ms | Fixed-surface ms | Latency change | Favorable pairs |
|---|---|---:|---:|---:|---:|
| uniform | all | 2.925106 | 2.913856 | -0.3846% | 3/6 |
| uniform | AB | 2.909578 | 2.923933 | +0.4934% | 0/3 |
| uniform | BA | 2.940633 | 2.903779 | -1.2533% | 3/3 |
| skew | all | 2.926752 | 2.909045 | -0.6050% | 4/6 |
| skew | AB | 2.930877 | 2.893376 | -1.2795% | 3/3 |
| skew | BA | 2.922627 | 2.924714 | +0.0714% | 1/3 |

Lower latency is better. Eight AB/BA pairs per distribution, first two declared
warmups and six measured; each arm has two conditioning calls and eight full
eager-stream calls. Timing includes enqueue and synchronization. Every timed
output is compared in full after the pair, outside the timing span. All warm
and slow samples remain in [SAMPLES](Q2-FIXED-SURFACE-R447-SAMPLES.csv);
[TIMES](Q2-FIXED-SURFACE-R447-TIMES.csv) includes each order and min/max.
No post-hoc routing/context threshold or minimum gain cutoff is fitted.

## What changed and what did not

Only facts already fixed by the actual C17 scaled-half Q2 caller become compile
time constants: M2560/K640, aliased row maps, null optional gate/output and half
output. The private signature has seven actual pointer arguments versus twelve
parent arguments. Native cooperative loads/staging, original Q2 codes/scales,
F32 coefficient arithmetic, native palette rounding, K16 WMMA order, masks,
inverse scatter and unaligned output fallback remain. The R444 palette-owner
experiment is excluded. No new quantization, narrowing, model layout or mirror.

R446 actual static packets2641to1303, kernarg96to56bytes,SGPR38to29;VGPR96,
LDS18560,zero scratch/spills remain. Static barrier count8to2 reflects removed
unused paths, not removal of required dynamic stage barriers. Static dead-code
savings are not dynamic instruction/traffic, occupancy or speed measurements.
All42normal native bodies/full metadata and the prior R433/R444 private
functions remain exact. Six normal/sanitizer caller/entry tests pass.
[Preparation](Q2-FIXED-SURFACE-R446.md).

## Numerical and runtime proof

33complete guarded half-output pairs,1,903,382,658compared bytes per arm and
1056encoded FP64 witnesses pass. Q2_K M2560/logicalK640/physical768,512experts,
BM128/BN48/BK2,256threads/wave32. Sparse/empty/skewed routes, tails, nonpadded
descriptors, unaligned half output and complete zero inputs pass. Three changed
input graph replays verify actual12parent/7private arguments and one dependency.
Both complete loaded modules and actual numerical functions match pinned images.

Three CPU reader groups pass including malformed argument frames/modules/edges;
original full-array/FP64/timing helpers remain AST-identical.57method refusals,
16fresh-state refusals and exact child exit7 propagation pass. Fixture, frozen
CPU review, keeper/foreground, external verification and independent GPU-masked
full-array CPU replay all exit0.28artifact hashes verify;27metadata/code artifacts
are local. The complete3,806,766,372-byte array layout is retained remotely in
a2,038,240,371-byte lossless gzip, fully replayed without a second local copy.
No task-quality or original-F32 fidelity claim follows this parent-exact test.

## Owned closure

Plan SHA256 `672fc6f170e8d8effb5bf12cd06efe69bc80d598afd10b261855c74879c1a41d`.
Admitted `2026-10-27T06:11:45.599302+00:00`, supervisor `117226`/start `48264226`.
Released `2026-10-27T06:12:09.511454+00:00`.
Strong SHA256 `c54c1f2f795135dc50873be269afa5a92932c54b258f3d05ebbae0e496192d5c`.
Release SHA256 `372fa92a6dd58a79e3a83f5dda49fffc3d8d1ba06702f3fb7b71e10fad15df4d`.

Two independent scans verify all owned PID/start/groups absent, KFD empty,
unchanged boot/model metadata and exact release registry tail. CPU peak72.750C,
GPU55C. Standing leases=[]/owner-waived-five-fds: no waived lock operation or
future grant. Both foreground and collection handles are terminal. No model
inference, remote build/install/tuning, model payload hash/conversion/mutation,
service change or foreign cleanup. MTP remains paused.

## Remaining acceptance

- Preserve the positive full-operator result and qualify it in the actual shared
  C17/bench/server caller, ordinary2048-token prefill only, with native AR/MTP
  and unsupported-shape fallbacks. Do not combine another numerical candidate.
- Verify the exact R447 numerical function in the model module, actual dispatch
  and fixed input/cache/reset behavior, then canonical corpus-walk/AR guards.
- Model/default delivery, broader P03/HC/fixed work,2300PP/37AR, original precision,
  task quality and serving/concurrency remain open. No whole-goal completion.

[Structured result](../../../../../development/validation/qwen-q2-fixed-surface-component-2026-10-27.json).
[Frozen scope](Q2-FIXED-SURFACE-R447-PLAN.md).
