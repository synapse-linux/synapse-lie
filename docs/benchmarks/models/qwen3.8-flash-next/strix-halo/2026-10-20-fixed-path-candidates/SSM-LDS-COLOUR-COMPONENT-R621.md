<!-- SPDX-License-Identifier: MIT -->
# R621: actual K32-coloured LDS GPU comparison

Subsequent [R622 original-model corpus-walk](SSM-LDS-COLOUR-MODEL8K-R622.md)
now provides the shared C17 runtime caller and actual2K–8K PP/TG results.
This report retains the component scope and its original failed-review history.

R621 executes R620's private SSM address permutation on `.157`/gfx1151.
The actual GPU fixture exits0. The frozen reviewer, driver and collector exit1:
the array reader omitted the new schema from its allowlist and planned-operator
class, before reading logs/arrays. These original failures remain preserved.
A corrected GPU-masked CPU replay of the same hash-verified raw output passes;
it also reproduces the original assertion. No numerical oracle, GPU binary,
original saved file, sample or performance bound was changed. There was one
GPU command, with no unchanged GPU retry.

The recovered complete operator mean is **4.823040 to4.743649ms**, a
**1.646083% latency reduction**, with all6 measured pairs improving. The
candidate remains private for a shared-core original-model comparison; no PP/TG
or task-quality improvement is established and R584 stays selected,MTPpaused.

## What was actually tested

The exact R620 immutable26-function object is linked without recompilation.
Its25 native bodies/metadata remain exact. Parent/candidate are selected-buffer2
SSM Q8/F16 projection plus F32 convolution and boundary/history handling, at
M16384/K2560,2048tokens. BM256/BN128/BK2/WM8/WN1,256threads,wave32,12arguments/
160bytes,49152LDS bytes,211used/248reserved VGPR,zero scratch and ordered math
are unchanged. Only the A/B LDS slot permutation differs. No model access,
weight conversion, tuning or remote compilation occurs.

- Five R620 source CPU/sanitizer tests precede this scope. R621's11 focused
  reviewer/C17 graph/ASan+UBSan tests pass, together with60 method refusals and
  20 fresh-state controls. The corrected11-test run also passes. A new real-
  reader parser regression rejects invalid plans and reaches the log read for
  the valid new schema; absent arrays never count as numerical qualification.
- The actual fixture emits77 records:11cases/22 complete output pairs,44 FP64
  witnesses, tails/history/guards,3 replays with changed inputs and coefficients,
  122880 independently checked coefficient values, full loaded-image identity
  and complete graph arguments.48 timed output comparisons pass.22 deliberate
  one-bit array corruptions are rejected by the unchanged numeric oracle.
- Every one of34 inventory hashes is verified before and after the complete
  CPU replay.33 non-array artifacts are collected locally. The original raw
  archive remains remotely retained; no multi-GB duplicate was required.
- Two external scans verify retired owned PID/start/groups and empty KFD;
  release/strong/registry/boot/model-stat links pass. FiveFD/port checks are
  owner-waived (`leases=[]`, `ports=[]`), not claimed as performed. No own GPU
  work remains. CPU recovery peaks at76C under the100C limit.

## Every timing sample

HIP events time three complete operators over three distinct weight banks per
arm. Eight conditioning graph replays/24calls per arm occur outside each event.
The two declared warmups are retained and excluded from the following means;
no measured sample is dropped. The table divides each event by three calls.

| Round | Warmup | First | Native ms/operator | Candidate ms/operator | Latency delta |
|---|---|---|---:|---:|---:|
| 0 | yes | native | 4.679972 | 4.632880 | -1.006248% |
| 1 | yes | candidate | 4.798676 | 4.734544 | -1.336440% |
| 2 | no | native | 4.806596 | 4.746251 | -1.255462% |
| 3 | no | candidate | 4.789970 | 4.763210 | -0.558656% |
| 4 | no | native | 4.843635 | 4.708958 | -2.780487% |
| 5 | no | candidate | 4.842648 | 4.753877 | -1.833113% |
| 6 | no | native | 4.849915 | 4.742064 | -2.223753% |
| 7 | no | candidate | 4.805476 | 4.747531 | -1.205811% |

[All raw event and normalized samples](SSM-LDS-COLOUR-COMPONENT-R621-SAMPLES.csv)
include the declared warmups. Native-first and candidate-first strata both
improve:4.833382to4.732425ms(-2.088750%) and4.812698to4.754873ms(-1.201513%).
Six-pair individual improvements range from0.558656% to2.780487%. This is a
matched component observation, not proof of whole-model throughput or reduced
physical bank conflicts. The R620 source-derived service model remains a
hypothesis about mechanism; no hardware LDS counter claim follows.

## Failure, recovery and retained evidence

The frozen full-array reader fails at`review-ssm-wave16.py:271`. Only its new
schema acceptance and planned-operator classification are corrected; the CPU
recovery window reader points at that isolated corrected copy. Array bitwise,
FP64, required-store, guard, coefficient, module and graph checks are identical.
The previous mocked wrapper regression did not exercise this inner schema gate;
the additional real-reader test does. No original file or exit code is rewritten.

- [Frozen fixture/reviewer and collected metadata](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r621-ssm-lds-colour-component/lie-ssm-lds-colour-20261030-r621/independent-review.json).
- [Frozen failure/closure verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r621-ssm-lds-colour-component/verification.json).
- [Corrected complete saved-array CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r621-ssm-lds-colour-component/cpu-review-recovery/CPU-recovery-result.json).
- [CPU recovery source manifest](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r621-ssm-lds-colour-component/cpu-review-recovery/manifest.json).
- [Focused11-test log](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r621-ssm-lds-colour-component/reviewer-correction-ctest/command.log).
- [Machine-readable qualification receipt](../../../../../development/validation/qwen-ssm-lds-colour-component-r621-2026-10-30.json).

Frozen plan SHA256:`06242aaf7762e91475621c91cda3f87e406c6aa1c6b83e88ea325dcbbc6dd0ff`.
Strong closure:`8ef3bd4205180b9385875c644f7ed8e6105d1839859e6d59f026984549f94b98`.
Release:`f86db00b27b0d737ef036693132c1baa5d4129705b8157c23d82be643cc94097` at`2026-10-30T15:51:11.301332+00:00`.

The original frozen window remains failed; numeric/timing qualification above
comes from the separately recorded corrected CPU recovery of its completed GPU
outputs. R620 is the preparation record and R621 is its actual GPU follow-up.
Next is the same private variant through the shared C17 caller and canonical
model corpus-walk/attribution; no default promotion before that comparison.
