<!-- SPDX-License-Identifier: MIT -->
# R701: actual shared-core SSM group8 model comparison

The aggregate model prefill result is positive in both orders. Retain the measured gain; broader-context qualification and normal admission remain open.

All eight original-model commands, both masked preflights and independent
review exit0. All 147 artifact hashes, exact saved CPU replay and two
external retirement scans pass. NormalR654 remains selected; MTP paused.

| Context | Group4 PP tok/s | Group8 PP tok/s | PP change | Group4 AR tok/s | Group8 AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1707.326 | 1713.729 | +0.374993% | 27.0873 | 27.7599 | +2.483173% |
| 4K | 1598.325 | 1607.176 | +0.553781% | 27.2392 | 27.7682 | +1.942190% |
| 6K | 1569.938 | 1580.393 | +0.665913% | 27.7914 | 27.7746 | -0.060310% |
| 8K | 1570.295 | 1574.726 | +0.282192% | 27.7899 | 27.7644 | -0.092030% |
| Aggregate | 1609.556 | 1617.130 | +0.470563% | 27.4733 | 27.7668 | +1.068385% |

Whole-curve PP AB/BA: +0.024602% / +0.917574%.
AR AB/BA: +2.238742% / -0.101835%.
At4K/6K both PP pairs are positive; at2K/8K signs oppose. The aggregate
positive does not establish uniform improvement. The first control's2K/4K AR
cells are slower than its later cells; the positive aggregate AR is therefore
not a decode speedup claim. Both6K/8K AR pairs are slightly negative and remain
explicit guards for confirmation. No outlier is excluded or attributed to an
unmeasured hardware/host mechanism.

AR is an unchanged-dispatch guard. All24 warmup/measured frontier samples and
all context/order strata remain. Rates are total physical tokens divided by
summed integer phase times. No minimum gain floor, removed slow sample or
context selector fitted to these rows.

## Actual kernel selection and unchanged measurement

Same saved binary/path/fatbin; only LIE_DIAG_SSM_GROUP8 differs. Two8K
diagnostic traces are separate from two process warmups and four unprofiled
ABBA walks. C1 ordinary AR, PP2048/chunk2048/TG128, physical2K/4K/6K/8K,
same input IDs, capacity262273/Yarn2, RAM0/liveOFF/SSD0/restoreauto and
temporary snapshot policy retained. No front-end or timing-protocol change.
Every complete128-ID walk output and diagnostic first output passes.

Each profiled chunk executes36 native group4 target calls in OFF or36 exact
group8 calls in ON:144/profile, zero opposite calls and zero target AR calls.
All other prefill counts/geometries and ordinary decode counts match.
The complete selected native and private loaded images match both arms;
this is not a complete runtime census of all modules. Both arms retain96 HC
preparation calls and the same600MiB mirror. Bench/server/captured share the
C17 submit owner and38 unchanged numerical images.

R700's host lookup-key correction restores successful model control and
candidate execution with the HC ownership guard unchanged. The original
R699 invalid HIP error code was not directly captured; its failed bridge,
partial trace and failed result remain. The stale output-selector launcher
was independently rejected and replaced before this fresh frozen window.
No numerical recompilation, model precision change, new quantization or
original-weight mutation occurs.

## Profile attribution, separate from throughput

| Context | Group4 target ms | Group8 target ms | Delta ms | Faster individual target calls |
|---|---:|---:|---:|---:|
| 2K | 145.382159 | 145.944839 | +0.562680 | 13/36 |
| 4K | 145.195333 | 145.115176 | -0.080157 | 20/36 |
| 6K | 145.601899 | 145.653603 | +0.051704 | 13/36 |
| 8K | 145.691877 | 145.683241 | -0.008636 | 18/36 |

Target delta 525591ns; other kernels
961721ns. The signed kernel/overlap/gap/span ledger
closes with zero residual. Every144 ordinal pair is retained. Ordinal pairing
does not identify a tensor pointer; no cache/physical-bandwidth/occupancy cause
is proven. Synthetic operator events and model kernel intervals differ in
timing scope. R697's positive component is retained in its measured scope.

## Tests and retirement

R700:14 host/sanitizer CTests, compiler-generated key proof, actual compiled
bridge interceptor and actual old-key SIGABRT rejection. R701:211 method
refusals,22 fresh-state refusals,24 unchanged owned helpers, archive roundtrip
and real nonzero child-exit preservation. The saved remote reviewer replays
exactly against collected hashes. Postprocessing does not edit frozen files.

CPU/GPU sampled peaks 78.625/78.000C; CPU bound100C.
Driver elapsed 277.608s, one supervisor and no restart. Two
external scans verify owned PID/start/groups absent,KFD empty,boot/modelstat
unchanged and exact registry/receipt links. Scans precede saved CPU replay;
no later live scan or waived-lock action is claimed. Owner-waived leases/ports
are empty; no owned job/waiter/reservation/future grant remains. No remote
build/install/tuning/cleanup or task-quality qualification.

Retain the small positive without a gain floor. Qualify the same supported variant through256K before normal admission; preserve every context/order loss and unchanged AR guards.

Plan `e25bd920495bcf84dd91082adad1ce425255c7788a1fd85ba031eab9db309a5e`.
Strong `727cacd2295861ac151bfe46b912d4f8e35b912abc16eb99303c271dd7357433`.
Release `7e77c9aeb4c65ef85b8a63b730a58e38e21a307832dd26840999d7499a2f9e39` at `2026-10-31T23:48:12.585748+00:00`.

[Every sample](SSM-GROUP8-MODEL8K-R701-SAMPLES.csv).
[Every context/order](SSM-GROUP8-MODEL8K-R701-ORDERS.csv).
[Every profiled target interval](SSM-GROUP8-MODEL8K-R701-PROFILE-CALLS.csv).
[Host correction](SSM-GROUP8-HOST-FIX-R700.md).
[Preserved R699 failure](SSM-GROUP8-MODEL8K-R699-FAILURE.md).
[Positive operator result](SSM-GRID8-COMPONENT-R697.md).

## Current family attribution for the next optimization

Both saved R701 traces are reclassified with the pinned existing family rules;
194 kernel rows and58 family rows account for all trace time, zero unknown.
These are diagnostic kernel sums per2048-token chunk or per one observed AR
step, not fresh unprofiled rates or physical-memory bandwidth.

| Phase | Family | ms/unit | Kernel-time share |
|---|---|---:|---:|
| prefill | routed experts and preparation | 376.212393 | 29.595% |
| prefill | HC projection and mixing | 302.388038 | 23.787% |
| prefill | dense Q8/F16 matrix projection | 297.673592 | 23.417% |
| prefill | GDN and PLE recurrent state | 122.619891 | 9.646% |
| prefill | attention and indexer | 108.376758 | 8.525% |
| decode | Q8 and small dense projection | 18.847039 | 55.408% |
| decode | HC projection and mixing | 7.015931 | 20.626% |
| decode | routed experts and preparation | 4.731764 | 13.911% |
| decode | GDN and PLE recurrent state | 1.205173 | 3.543% |
| decode | attention and indexer | 1.138934 | 3.348% |

The largest family is routed work; among fixed paths HC and dense projections
remain substantial. Ordinary decode is dominated by Q8/small dense work and
HC. The positive group8 candidate and its full-context gate remain retained;
further candidates must address these current measured costs, preserve original
formats and qualify actual callers separately. Kernel count and unmeasured
bandwidth ceilings do not set the priority.

[All current family rows](SSM-GROUP8-MODEL8K-R701-FAMILIES.csv).
[All current kernel rows](SSM-GROUP8-MODEL8K-R701-KERNELS.csv).
