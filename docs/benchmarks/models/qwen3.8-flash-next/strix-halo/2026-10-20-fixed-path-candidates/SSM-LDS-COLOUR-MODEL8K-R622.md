<!-- SPDX-License-Identifier: MIT -->
# R622: actual original-model LDS-layout comparison

The subsequent [R623 full 2K–256K comparison](SSM-LDS-COLOUR-MODEL256K-R623.md)
is complete. This report retains R622's separate short-model results and its
decision at that checkpoint; current delivery status is in the
[latest experiment/test checklist](LATEST-EXPERIMENT-TESTS.md).

Matched PP aggregate and both whole-curve order pairs improve; retain for the full256K curve before any normal/context-specific admission. R584 remains selected,MTPpaused. No speed target is declared met.
This is R621's actual shared-core model follow-up,not an isolated operator test.

| Context | Parent PP | Candidate PP | PP change | Parent AR | Candidate AR | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1698.960 | 1705.821 | +0.403839% | 27.75561 | 27.73013 | -0.091795% |
| 4K | 1596.663 | 1600.240 | +0.224033% | 27.75649 | 27.74630 | -0.036700% |
| 6K | 1568.963 | 1576.960 | +0.509711% | 27.75976 | 27.74408 | -0.056471% |
| 8K | 1563.998 | 1572.774 | +0.561084% | 27.76252 | 27.74123 | -0.076695% |

Rates are tok/s. Matched unprofiled aggregate PP:
1605.360509 to1612.197869
(+0.425908%);ordinary AR:27.758592
to27.740433(-0.065419%).
PP whole-curve paired changes:+0.398974%/+0.452844%.
AR paired changes:-0.214043%/
+0.083524%. Ordinary AR GPU dispatch
is unchanged;its rate change is a measured guard,not an isolated decode gain.

| Run | PP tok/s | AR tok/s |
|---|---:|---:|
| control-a | 1605.734904 | 27.770120 |
| candidate-a | 1612.141375 | 27.710680 |
| candidate-b | 1612.254367 | 27.770250 |
| control-b | 1604.986288 | 27.747074 |

[All24 unprofiled frontiers,including the two declared process warmups](SSM-LDS-COLOUR-MODEL8K-R622-SAMPLES.csv)
remain published. No slow sample is excluded,no minimum gain floor or fitted
context cutoff is used. Profile durations below are separate from throughput.

## Fixed protocol and real integration

Original Qwen3.8 Flash-Next antirez Q2,fixed physical IDs,C1AR,noMTP:
`--suite corpus-walk-core --prefill-chunk 2048 --ctx-start 2048 --ctx-max 8192
--step-incr 2048 --gen-tokens 128 --users 1 --warmups 0 --repetitions 1
--ctx-alloc 262273 --rope-scaling yarn2 --ignore-eos --kv-live-session-cache off
--kv-cache-ram-mb 0 --restore auto`.
The same captured executable/path/module is used OFF/ON;only private
`LIE_DIAG_SSM_LDS_COLOUR=0/1` changes. Snapshot/reset semantics and output
lengths match the established R611/R600 method. Original payload remains read-
only and is not hashed. Two8K/TG1 profiles precede two process warmups and
control/candidate/candidate/control walks. Whole2400s/CPU100C bounds hold.

The qualified R620/R621 numerical module is reused without kernel compilation.
Its25native functions/full metadata,12retained host bodies and35other complete
GPUimages stay exact. Bench/server/captured client share the model/core archive
and fatbin. One direct model enqueue and a shared C17 exact2048-row
M16384/K2560/channels10240/taps4 borrowed-span/shape/alignment/non-overlap plan
select the new path. The historical coefficient candidate forwards to this
same C17 envelope;policy is not duplicated. Other shapes/tails/AR retain native
fallback;selected enqueue failures never retry native numerical work.
20normal/sanitizer caller tests,205method refusals and31fresh/recovery-state
controls pass. The failed R621 frozen review remains failed;its corrected
hash-verified complete CPU replay establishes the numeric prerequisite.

The actual candidate profile executes144LDS-colour calls,36 per2048-token
chunk,with native256threads/grid16x64. Complete target-module identities,
all other kernel counts/geometries and ordinary AR counts match. All physical
prefixes and full128 output-ID streams match the retained reference. This is
not a task-quality assessment or a new model precision/quantization policy.

## Measured attribution and closure

Target SSM projection sum changes by-0.101679ms
across four chunks. Complete prefill kernel sum changes by
+10.936509ms and span by+13.560989ms.
The [complete signed kernel/union/overlap/gap/span ledger](SSM-LDS-COLOUR-MODEL8K-R622-PROFILE.json)
closes with zero residual. The target change is only-0.101679ms across four
chunks;the full profiled span changes+13.560989ms,opposite to the unprofiled
PP comparison. The isolated R621 gain is therefore not independently reproduced
in magnitude by this single pair of instrumented model traces. Retain this
counterevidence;no causal resource/bank-conflict explanation is established.
Unchanged families and inter-kernel gaps remain
visible;the profile saving is not the unprofiled model speedup. No bandwidth,
occupancy or physical LDS bank-conflict cause is inferred from these timings.

All8model commands,both masked preflights,frozen review,driver,collection and
exact saved CPU replay exit0. All148 collected hashes verify.
Two external scans verify owned PID/start/groups absent,KFDempty and exact
boot/registry/receipt/model-stat links. These scans precede CPU replay;no later
scan is claimed. CPU/GPU peaks82.250/77.000C.
Owner-waived leases=[],ports=[];no waived check claimed. No remote build,
install,tuning,conversion,foreign cleanup or future grant;no own GPU work remains.

Next:Qualify this exact private OFF/ON caller through the full2K-256K curve with the same PP2048/chunk2048/TG128 C1AR protocol and unchanged AR guard. Preserve the small positive without a minimum gain floor;R584 remains selected and MTP stays paused.

Plan SHA256:`a2eb512d2d1c9c976fa4dd79fc7bee05c6bc214c8f976e25bca6d3ac68b55353`.
Strong:`b03c13bb90737427fae84240e5d12dc49fa018931eba37dcc08e7d77608572ea`.
Release:`8ae294df1b70f1c5cb199146ea0b5503440032d2274f575ea1cc761eed11a20e` at`2026-10-30T16:17:04.747620+00:00`.
[Machine-readable result](../../../../../development/validation/qwen-ssm-lds-colour-model8k-2026-10-30.json).

Direct test evidence:

- [CPU build and20-test command exits](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/host-commands.json).
- [Shared-client/module preservation proof](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/source-and-shared-client-check.json).
- [205 rejecting method controls](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/method-checks.json).
- [Collected artifact/closure verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/verification.json).
- [Exact saved reviewer CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/independent-exact-CPU-replay.json).
