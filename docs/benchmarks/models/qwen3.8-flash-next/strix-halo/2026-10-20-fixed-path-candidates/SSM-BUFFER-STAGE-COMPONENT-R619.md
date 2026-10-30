<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer SSM stage observation R619

The completion-order correction is qualified on GPU. R618's failure remains
preserved in commit8fa4c8cec and its original report. R619 reuses the exact R617
numerical object and27-function loaded module;none of the numerical kernels
are recompiled or changed. This qualifies a diagnostic,not a faster kernel.
R584 stays selected and MTP stays paused.

## Completion-order defect and regression

The blank-buffer check previously read through a default-stream host copy
before retiring the reset queued on its owned nonblocking stream. The CPU
fixture now defers that reset instead of completing it immediately:the old
owner aborts with the same `Rejected schedule wrote stage samples` error.
The correction waits for this stream before reading and propagates completion
failure. Tests still catch a write queued after the reset and leave a foreign
stream unretired. The guard remains in place. This fence is outside numerical
graph capture and GPU timing events. Its ordering follows [HIP stream
synchronization](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html).

19focused CTests pass,normally and with ASan/UBSan. Legacy SSM3-marker and
HC6-marker capture owners are covered alongside the new4-marker protocol.
60method,20fresh-state and8failed-predecessor controls pass. The old CPU abort
and actual failed R618 release remain failures,not rewritten as success.

## Actual GPU result

Frozen run`lie-ssm-buffer-stages-20261030-r619`,plan SHA256
`7d02d384a5f9b46306c74698ced302e64f5260eed53fa3a90cf6094d7d9aab07`. One synthetic original-Q8/F16/F32 SSM fixture:

- 22full-array pairs bit-exact,44independent FP64 witnesses and3changed
 activation/coefficient graph replays pass.
- 48timed full-output comparisons,22invalid-binding refusals and full graph
 argument/edge/stamp-span and loaded-image checks pass.
- 16clock calibrations and6clock argument refusals pass. The maximum measured
 long-minus-short event/clock slope error is0.225368% against the frozen10% bound.
- 19complete timestamp records pass,including numerical tails and8timing rounds.
- Actual fixture,frozen reviewer,driver,collector and exact saved CPUreplay exit0.
 38remote inventory hashes,37local hashes and two external retirement scans pass.

## Observation perturbation,not optimization

Complete native operator:4.876595344ms/call.
Same operator with four markers:4.922123222ms/call.
Instrumentation cost:+0.933600%,within the predeclared
absolute mean5%/individual10% observation bounds. Neither bound was relaxed.
This is not model PP/TG or an admitted optimization gain. All8rounds,including
2declared warmups and6measured pairs,are in [the timing CSV](SSM-BUFFER-STAGE-R619-SAMPLES.csv).

| Interval per wave | Median across six round medians,us | Range of round medians,us |
|---|---:|---:|
| First lookahead issue | 0.480914 | 0.480914–0.480914 |
| Remaining K loop through final barrier | 155.305080 | 154.653842–155.535517 |
| Convolution/transpose/store issue | 22.282336 | 21.440737–22.723174 |

[All19interval records and p95values](SSM-BUFFER-STAGE-R619-INTERVALS.csv) are
retained. Each timing record describes the final call of its three-call
graph replay; GPU events cover all three complete calls. Waves overlap:their
durations cannot be summed into whole-operator time or interpreted as additive
stage percentages. The loop interval includes
reconstruction,operand movement,WMMA and waits;it does not isolate them.
Store completion is not sampled. No occupancy,DRAM limit or resource cause is
established. The next audit targets this loop,using these observations and the
current-parent negatives rather than another unmeasured tile enlargement.

## Closure and analysis provenance

Strong SHA256`f444a3220d0b10cb3b049d1ec41942976f1815d3b6c617f668a4ddbc568539f1`;
release SHA256`7e92e8c4ba247370f2c5a5b0ebfe342f640477c5046c71a40d1187f2c531236c`,
at`2026-10-30T15:09:18.462846+00:00`. External scans find owned PID/start/groups absent,
KFDempty,boot/model-stat unchanged and registry tail exact. Observed workload/
review CPU/GPU peaks are74.250/62.000C against CPU100C.
Waived leases and ports are empty;no waived check is claimed. No owned GPUjob
or futuregrant remains. External scans precede the exact CPUreplay;no later
scan is claimed. No model inference,quality test or new model benchmark occurs.

The frozen collector incorrectly labels successful observation review as
`operator_performance_assessed=true`. Its original result is preserved;the
scope reconciliation uses the frozen review's explicitfalse and records
observation perturbation separately. No speed claim relies on that label.
A copied legacy compile helper initially targeted prior R618 audit paths;its
outputs stayed byte-identical. A supplemental corrected helper verifies actual
R619 compilation and retains its source/command/exit0. Neither audit issue
changes the executed GPU binary,oracles or observations.

[Delivery receipt](../../../../../development/validation/qwen-ssm-buffer-stage-component-r619-2026-10-30.json),
[actual frozen review](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r619-ssm-buffer-stage-component/lie-ssm-buffer-stages-20261030-r619/independent-review.json),
[CPU test log](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r619-ssm-buffer-stage-component/qualifier-CTest.log),
and[external closure](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r619-ssm-buffer-stage-component/external-check.json) bind the complete evidence.
