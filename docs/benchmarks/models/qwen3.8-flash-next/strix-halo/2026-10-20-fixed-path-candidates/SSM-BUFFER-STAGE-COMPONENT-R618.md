<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer SSM stage fixture R618: actual GPU failure

Run `lie-ssm-buffer-stages-20261030-r618` actually ran on `.157`.
Frozen plan SHA256:
`f9d06e472aa8c3ef98614e0e0328b50b73069233f4e0f13f3c8b6955e77cff85`.
The numerical fixture, owned driver and collection each exited 1. The fixture
did not time out. This is an incomplete diagnostic,not a numerical pass or a
performance measurement. R584 stays selected and MTP stays paused.

## Tests that actually ran

| Scope | Retained outcome |
|---|---|
| CPU qualification | 17/17 focused CTests pass,including normal and ASan/UBSan variants |
| Method and fresh-state checks | 60 method negatives and 20 fresh-state negatives pass;CPU only |
| GPU preflight | Saved masked build-info succeeds |
| GPU numerical fixture | Seven direct cases,rows 1024/1025/1055/1056/2047/2048/2049,and three changed captured-graph replays log zero mismatches and intact guards |
| GPU rejection checks | 22 refusals logged before the stage-buffer blank assertion fails |
| Complete numerical/clock review | Not reached;full-array independent CPU replay not performed |
| Timings | Not reached;no calibrated stage-interval or complete-operator perturbation result |
| Retirement and release | Two independent external scans pass;owned PID/group absent,KFD empty,model metadata unchanged,registry tail matches release |

The exact stderr is:

```text
SSM wave16 fixture: Rejected schedule wrote stage samples
```

The final fixture record is `complete=false,cases=10,graph_replays=3,
refusals=22,closed=true,archive_closed=true,performance_assessed=false`.
The 11th case and measured rounds were not reached. The preserved partial
array logs and clock samples do not qualify the whole instrument. The failure
does not establish that model inference or the selected numerical kernel is
incorrect. Its cause still needs a discriminating check before another attempt.

## Original evidence

All links below point into
`evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/`:

- [17-test CTest log](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/qualifier-CTest.log).
- [Actual GPU fixture stderr](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/lie-ssm-buffer-stages-20261030-r618/numerical/fixture.stderr.log).
- [Partial GPU fixture records](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/lie-ssm-buffer-stages-20261030-r618/numerical/fixture.jsonl).
- [Actual driver exit](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/actual-window-driver-result.json).
- [Collection/hash verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/verification.json).
- [Independent external retirement check](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r618-ssm-buffer-stage-component/external-check.json).
- [Machine-readable delivery receipt](../../../../../development/validation/qwen-ssm-buffer-stage-component-2026-10-30.json).

There are 30 remote inventory entries. Collection verifies 29 local artifacts;
the full compressed array remains remote and was not independently replayed.
Strong closure SHA256:
`90f53af0a31e1eb41f4cc3ca83c0c27471383c118037ee3085f698402ee3207a`.
Release SHA256:
`a911e54a4c3d812407c83be3278068ee213ad23fe9de7399402aa3da83c7f326`.
Release time is `2026-10-30T14:50:41.713222+00:00`.
The owner waived the five leases and port gates;their lists are empty,and no
lease or port test is claimed. No owned GPU work remains from this scope.

The next gate is to diagnose and correct the fixture failure with a focused
regression test,then freeze a new attempt against this release. Calibration,
full numerical review and measurement perturbation must pass before reading
stage intervals as evidence. No unchanged retry or model benchmark was run.
