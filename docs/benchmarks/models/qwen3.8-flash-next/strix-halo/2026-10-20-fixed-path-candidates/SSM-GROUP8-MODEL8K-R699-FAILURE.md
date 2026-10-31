<!-- SPDX-License-Identifier: MIT -->
# R698/R699: shared-model group8 integration and failed first control

Follow-up [R700](SSM-GROUP8-HOST-FIX-R700.md) corrects the host lookup and
stale selector; [R701](SSM-GROUP8-MODEL8K-R701.md) completes the separate fresh
model comparison. This original failed attempt remains failed.

The model benchmark was attempted and failed. There is no new PP/TG result.
R697's complete-operator gain remains valid in its measured scope; normal
R654 remains selected. The group8 model candidate is not promoted.

| Check | Actual result |
|---|---|
| R698 C17 submission, host residency and sanitizer fixtures | 14 pass |
| Public CMake binding refusals | 14 pass |
| Bench, server and captured-bench host links | Complete; original 37 GPU images plus qualified private image preserved |
| R699 method / fresh-state controls | 205 / 22 pass |
| First original-Q2 8K control profile | Model and driver exit 1 |
| Remaining candidate profile, warmups and four measured ABBA walks | Not started; stop-first-failure honored |
| New model PP/TG or task quality | Not measured |
| Collected hashes / external retirement | 30/30 verify; two empty owned-process/group/KFD scans |

The actual model error is `core job failed: HC normalized-view ownership changed`.
The model initialized and executed GPU work: its partial trace contains 1855
dispatches. Neither the target `DenseF16SsmGrid4FixedKernel` nor the candidate
`DenseF16SsmGrid8Kernel` appears. Failure precedes the target projection in
this trace; this does not yet identify which host or integration change caused
the HC ownership check to fail. The check must not be removed or bypassed.

Both planned arms use the same saved executable and original numerical objects.
The frozen intent was `LIE_DIAG_SSM_GROUP8` OFF/ON, but the saved launcher and
reader incorrectly retained `LIE_DIAG_OUTPUT_COMPLETE_TILE`; no candidate
command ran. This additional defect and the HIP lookup-key correction are
preserved in [R700](SSM-GROUP8-HOST-FIX-R700.md). The planned benchmark retains C1 ordinary
AR, PP2048/chunk2048/TG128, physical 2K/4K/6K/8K frontiers, cache RAM0/liveOFF,
no MTP and the existing temporary checkpoint measurement policy. No throughput
is derived from the aborted profile, build checks or R697 operator timing.

The immediate remaining work is to diagnose the saved HC ownership failure,
qualify the correction, then run a freshly frozen model comparison. Actual
candidate launches, numerical outputs and complete loaded-image validation in
the model remain open. No unchanged retry or new optimization is qualified by
this failure.

## Preserved evidence and closure

Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r699-ssm-group8-model8k/`.
`audit-failure.py` independently rehashes the plan, all 30 inventory artifacts,
strong/release links, failed command, partial trace and saved external scans.
Its successful audit means the failed workload was preserved and retired; it
does not turn the model result into PASS. No new live scan is claimed.

Plan `35b6cc0697d49dbb20d258fce40a8a3bc11bd4e89957299cb74a295884c2b31b`.
Strong `e7a74ffb774055d1162375278ed399e7a47700090e7e624e6bf333f8b34e9ed7`.
Release `5e303560b6c1c7ecd7c5cdca4baf1b5a1d55183a1c77d7bab1c2b25eef0ad787`
at `2026-10-31T23:25:57.869484+00:00` (November 1 locally).
Owner-waived leases/ports are empty; no lock acquisition is claimed. No owned
job, waiter, reservation or future grant remains from this scope.

[Latest experiments and measured samples](LATEST-EXPERIMENT-TESTS.md).
[R697 successful complete-operator test](SSM-GRID8-COMPONENT-R697.md).
