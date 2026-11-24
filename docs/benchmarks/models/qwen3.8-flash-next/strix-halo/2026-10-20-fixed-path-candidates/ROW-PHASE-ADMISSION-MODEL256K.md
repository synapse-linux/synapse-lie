<!-- SPDX-License-Identifier: MIT -->
# Phase-aware row admission: original-model comparison through256K

The six logical original-Qwen Q2 C1 AR walks cover128physical depths
from2K through256K each:768actual model points,including256declared
warmup points and512measured ABBA points. PP2048/chunk2048/TG128,
ctx262273/YARN2,exact physical IDs and native outputs,RAM0/liveOFF/SSD0,
carried-prefix snapshots,ignoreEOS,noMTP. Same private executable OFF/ON;
no numerical module or benchmark change. NormalR223 remains unchanged.

**Two-window comparison:** originalR269completed both warmups/control-a,
then failed on observer BrokenPipe. Its failed strong/release and unknown
local exits remain unchanged. R270executes only candidate-a/candidate-b/
control-b after a2837.350212s release-to-admission gap.
This is not an uninterrupted original run; possible process/page-cache
history effects accompany every interpretation,including small gains.

## Complete-walk descriptive rates

The following aggregate divides total useful tokens by summed core time
over all128depths and both samples. It is not an isolated kernel speed
or a substitute for individual contexts. Both adjacent-pair signs follow.

| Phase | OFF tok/s | ON tok/s | Change% | PairA/B change% |
|:---|---:|---:|---:|:---|
| PP | 817.393 | 805.927 | -1.403 | +2.282/-4.738 |
| AR | 26.545 | 26.471 | -0.279 | +0.004/-0.561 |

## Selected landmarks, with every intermediate point retained

| Context | PP OFF | PP ON | PP change% | PP pairs A/B% | AR OFF | AR ON | AR change% | AR pairs A/B% |
|---:|---:|---:|---:|:---|---:|---:|---:|:---|
| 2K | 750.274 | 800.116 | +6.643 | +6.368/+6.881 | 27.493 | 24.197 | -11.988 | +0.146/-21.383 |
| 4K | 721.417 | 736.428 | +2.081 | +5.929/-1.475 | 27.549 | 24.945 | -9.453 | +0.157/-17.418 |
| 8K | 703.929 | 710.548 | +0.940 | +3.737/-1.478 | 27.366 | 27.533 | +0.609 | +1.701/-0.467 |
| 16K | 719.751 | 771.165 | +7.143 | +3.896/+10.296 | 27.472 | 27.630 | +0.578 | +0.018/+1.134 |
| 32K | 762.245 | 818.089 | +7.326 | +6.685/+7.955 | 27.516 | 27.337 | -0.652 | +0.086/-1.379 |
| 64K | 858.843 | 900.381 | +4.836 | +4.124/+5.535 | 27.247 | 27.242 | -0.017 | +0.014/-0.048 |
| 128K | 974.777 | 1046.113 | +7.318 | +8.249/+6.542 | 26.605 | 26.602 | -0.010 | +0.035/-0.056 |
| 256K | 652.120 | 616.431 | -5.473 | -4.127/-6.758 | 25.421 | 25.402 | -0.073 | -0.039/-0.107 |

The [full128-depth table](ROW-PHASE-ADMISSION-MODEL256K-COMPARISON.csv),
[all768actual points](ROW-PHASE-ADMISSION-MODEL256K-POINTS.csv),
[whole-reader counters](ROW-PHASE-ADMISSION-MODEL256K-READER.csv) and
[separate load/process/snapshot costs](ROW-PHASE-ADMISSION-MODEL256K-COSTS.csv)
retain all favorable and regressing results. No minimum-gain veto is applied.

Snapshot capture/restore,load-to-ready and post-main image inspection
are outside the PP/AR rates. Wrapper elapsed includes image inspection
and CPU case review,so it is not pure inference time. The retention
policy leaves original encoded bits,lookup/read/decode order,cache
payload and worker count intact;whole-reader counters do not prove
phase-specific hit counts. A prefill policy may affect later AR cache.

## Qualification and limits

All six model/wrapper/per-case checks are0;the combined frozen review
and exact read-only two-root CPU replay pass. Original loaded images,
all native output vectors and both source inventories verify. R270
strong SHA256`b8b90a3a8f3e734c9a51f3e69dbacdacdaed4c407ab63627114e73bb1b839092`;release`cfb613869614e1d22d258494d4bef8af7826fd8273d424a445ec09a5af597b62`.
Two external owned-process/group scans and KFD are empty;model metadata
and exact registry release match. Standing original-FD waiver applies:
leases=[];no lock-acquisition/release/reacquisition claim or future grant.

This report does not promote a normal default or fit a context gate.
Shared C17 normal bench/server integration and actual product comparison
remain distinct from this private mechanism comparison. Task quality,
current composition concurrency and broader16families remain open;
MTP optimization stays paused. The observer gap prevents treating the
two windows as one uninterrupted qualification.

[Exact review,commands,receipts,all comparisons and postprocessing source](../../../../../development/validation/qwen-row-phase-admission-complete-model256k-2026-10-23.json).

## Selection decision and retained anomalies

Global admission is not supported. The policy reduces actual whole-reader
read calls0.828575%and encoded bytes21,984,000B across the four measured walks,
with unchanged5,703,976Bowned/6,490,408Bpeak per reader. Fewer reads and roughly
halved cache publications do not establish a whole-model gain.

The descriptive10K..128Kcohort improves PP4.858%with both aggregate pairs
favorable(+3.703/+5.968%). All54both-pair-positive PPcells in this cohort are
retained;none is rejected for small magnitude. AR changes-0.012308%,with
opposite pair signs(+0.036357/-0.060844%). This is a useful prospective
bounded-policy lead,not a qualified guarantee of AR non-regression.

At130K..256K,PP changes-6.518%and AR-0.113543%. The PPpair signs differ
(+0.937/-12.968%),while both aggregate ARpairs regress. At256K itself,PP
regresses in both pairs(-4.127/-6.758%). The first2K/4KARevents account for
64.716%of net added ARcore time;they remain in every table and aggregate.
No storage,thermal or kernel cause is assigned without discriminating evidence.

The cohort limits above summarize saved data;they are not a predeclared
qualification or a fitted selector. Nine isolated contexts have both PPand AR
pairs favorable. Those are preserved too,without constructing a fragmented
winner-only lookup table. Unchanged decode GPUdispatch does not eliminate
interference through cache contents left by prefill.

The next intervention must bind the actual immutable head layout and explicit
per-request phase/context through the shared C17owner used by bench/server.
The existing private setter is cold-only and cannot be changed after any
submission. Preserve native fallback for unknown layouts,shapes,phases or
cohorts;then remeasure the complete history and activation/deactivation
boundaries. No normal promotion or context gate is implemented by this audit.
[Cohort durations,both pair signs,resource counters and audit source](../../../../../development/validation/qwen-row-phase-admission-decision-2026-10-23.json).
